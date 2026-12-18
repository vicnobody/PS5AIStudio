import Darwin
import Foundation

public struct ChiakiHostCredentials: Equatable, Sendable {
    public let nickname: String
    public let hostIP: String
    public let registKey: String
    public let morningKey: Data
    public let isPS5: Bool
    public let hostID: String?

    public static let lastHostIPDefaultsKey = "PS5AIStudio.lastHostIP"

    public init(
        nickname: String,
        hostIP: String,
        registKey: String,
        morningKey: Data,
        isPS5: Bool = true,
        hostID: String? = nil
    ) {
        self.nickname = nickname
        self.hostIP = hostIP
        self.registKey = registKey
        self.morningKey = morningKey
        self.isPS5 = isPS5
        self.hostID = hostID
    }

    public static func loadSavedHostIP() -> String? {
        guard let ip = UserDefaults.standard.string(forKey: lastHostIPDefaultsKey)?
            .trimmingCharacters(in: .whitespacesAndNewlines),
              !ip.isEmpty else {
            return nil
        }
        return ip
    }

    public static func saveHostIP(_ ip: String) {
        let trimmed = ip.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        UserDefaults.standard.set(trimmed, forKey: lastHostIPDefaultsKey)
    }

    /// Reads the paired PS5 credentials directly from chiaki-ng's macOS plist
    /// (`~/Library/Preferences/com.chiaki.Chiaki.plist`) so the user does not need to re-pair.
    public static func loadFromChiakiPlist(defaultHostIP: String = "192.168.1.100") -> ChiakiHostCredentials? {
        let plistURL = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Preferences/com.chiaki.Chiaki.plist")
        guard let data = try? Data(contentsOf: plistURL),
              let dict = try? PropertyListSerialization.propertyList(from: data, format: nil) as? [String: Any] else {
            return nil
        }

        let nickname = (dict["registered_hosts.1.server_nickname"] as? String) ?? "PS5"
        guard let rpKeyData = dict["registered_hosts.1.rp_key"] as? Data,
              rpKeyData.count >= 16,
              let registKeyData = dict["registered_hosts.1.rp_regist_key"] as? Data else {
            return nil
        }

        let registKey = String(data: registKeyData, encoding: .utf8)?
            .trimmingCharacters(in: CharacterSet(charactersIn: "\0 \r\n")) ?? ""
        guard !registKey.isEmpty else { return nil }

        let target = (dict["registered_hosts.1.target"] as? Int) ?? 1_000_100
        let isPS5 = target >= 1_000_000

        let hostID: String?
        if let macData = dict["registered_hosts.1.server_mac"] as? Data, macData.count == 6 {
            hostID = macData.map { String(format: "%02X", $0) }.joined()
        } else {
            hostID = nil
        }

        return ChiakiHostCredentials(
            nickname: nickname,
            hostIP: loadSavedHostIP() ?? defaultHostIP,
            registKey: registKey,
            morningKey: Data(rpKeyData.prefix(16)),
            isPS5: isPS5,
            hostID: hostID
        )
    }

    public struct DiscoveredConsole: Equatable, Sendable {
        public let ip: String
        public let hostName: String?
        public let hostID: String?
        public let isStandby: Bool
    }

    /// Broadcasts a PS5 Remote Play UDP discovery probe (port 9302) across active IPv4 LAN subnets
    /// and returns the matching (or first discovered) PS5 console.
    public static func discoverPS5OnLAN(
        expectedHostID: String? = nil,
        timeoutSeconds: TimeInterval = 1.5
    ) -> DiscoveredConsole? {
        let sock = Darwin.socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP)
        guard sock >= 0 else { return nil }
        defer { Darwin.close(sock) }

        var broadcastEnable: Int32 = 1
        _ = setsockopt(sock, SOL_SOCKET, SO_BROADCAST, &broadcastEnable, socklen_t(MemoryLayout<Int32>.size))

        var tv = timeval(tv_sec: 0, tv_usec: 300_000) // 300ms recv chunk
        _ = setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, &tv, socklen_t(MemoryLayout<timeval>.size))

        var broadcastTargets = activeIPv4BroadcastAddresses()
        if !broadcastTargets.contains("255.255.255.255") {
            broadcastTargets.append("255.255.255.255")
        }

        let probe = Array("SRCH * HTTP/1.1\ndevice-discovery-protocol-version:00030010\n".utf8)
        for targetIP in broadcastTargets {
            var addr = sockaddr_in()
            addr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
            addr.sin_family = sa_family_t(AF_INET)
            addr.sin_port = UInt16(9302).bigEndian
            guard inet_pton(AF_INET, targetIP, &addr.sin_addr) == 1 else { continue }
            _ = probe.withUnsafeBytes { rawBuf in
                withUnsafePointer(to: &addr) { ptr in
                    ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) { saPtr in
                        sendto(sock, rawBuf.baseAddress, rawBuf.count, 0, saPtr, socklen_t(MemoryLayout<sockaddr_in>.size))
                    }
                }
            }
        }

        let normalizedExpected = expectedHostID?.uppercased()
        let deadline = Date().timeIntervalSinceReferenceDate + max(0.3, timeoutSeconds)
        var fallbackConsole: DiscoveredConsole?
        var recvBuf = [UInt8](repeating: 0, count: 2048)

        while Date().timeIntervalSinceReferenceDate < deadline {
            var senderAddr = sockaddr_in()
            var senderLen = socklen_t(MemoryLayout<sockaddr_in>.size)
            let n = withUnsafeMutablePointer(to: &senderAddr) { ptr in
                ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) { saPtr in
                    recvfrom(sock, &recvBuf, recvBuf.count, 0, saPtr, &senderLen)
                }
            }
            guard n > 0 else { continue }

            var ipBuf = [CChar](repeating: 0, count: Int(INET_ADDRSTRLEN))
            guard inet_ntop(AF_INET, &senderAddr.sin_addr, &ipBuf, socklen_t(INET_ADDRSTRLEN)) != nil else {
                continue
            }
            let ip = String(cString: ipBuf)
            let text = String(decoding: recvBuf[0..<n], as: UTF8.self)
            let lines = text.split(whereSeparator: \.isNewline).map(String.init)
            let statusLine = lines.first ?? ""
            var headers: [String: String] = [:]
            for line in lines.dropFirst() {
                if let idx = line.firstIndex(of: ":") {
                    let k = line[..<idx].trimmingCharacters(in: .whitespaces).lowercased()
                    let v = line[line.index(after: idx)...].trimmingCharacters(in: .whitespaces)
                    headers[k] = v
                }
            }

            let foundID = headers["host-id"]?.uppercased()
            let console = DiscoveredConsole(
                ip: ip,
                hostName: headers["host-name"],
                hostID: foundID,
                isStandby: statusLine.contains("620")
            )

            if let expected = normalizedExpected, foundID == expected {
                return console
            }
            if fallbackConsole == nil {
                fallbackConsole = console
            }
        }

        return fallbackConsole
    }

    private static func activeIPv4BroadcastAddresses() -> [String] {
        var result: [String] = []
        var ifaddrPtr: UnsafeMutablePointer<ifaddrs>?
        guard getifaddrs(&ifaddrPtr) == 0, let first = ifaddrPtr else { return result }
        defer { freeifaddrs(ifaddrPtr) }

        var ptr: UnsafeMutablePointer<ifaddrs>? = first
        while let current = ptr {
            let flags = Int32(current.pointee.ifa_flags)
            let isUp = (flags & IFF_UP) != 0
            let isLoopback = (flags & IFF_LOOPBACK) != 0
            let hasBroadcast = (flags & IFF_BROADCAST) != 0
            if isUp && !isLoopback && hasBroadcast,
               let addr = current.pointee.ifa_addr,
               addr.pointee.sa_family == UInt8(AF_INET),
               let bcast = current.pointee.ifa_dstaddr,
               bcast.pointee.sa_family == UInt8(AF_INET) {
                var sin = bcast.withMemoryRebound(to: sockaddr_in.self, capacity: 1) { $0.pointee }
                var buf = [CChar](repeating: 0, count: Int(INET_ADDRSTRLEN))
                if inet_ntop(AF_INET, &sin.sin_addr, &buf, socklen_t(INET_ADDRSTRLEN)) != nil {
                    let ip = String(cString: buf)
                    if !result.contains(ip) {
                        result.append(ip)
                    }
                }
            }
            ptr = current.pointee.ifa_next
        }
        return result
    }
}
