import Foundation

public struct ChiakiHostCredentials: Equatable, Sendable {
    public let nickname: String
    public let hostIP: String
    public let registKey: String
    public let morningKey: Data
    public let isPS5: Bool

    public init(
        nickname: String,
        hostIP: String,
        registKey: String,
        morningKey: Data,
        isPS5: Bool = true
    ) {
        self.nickname = nickname
        self.hostIP = hostIP
        self.registKey = registKey
        self.morningKey = morningKey
        self.isPS5 = isPS5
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

        return ChiakiHostCredentials(
            nickname: nickname,
            hostIP: defaultHostIP,
            registKey: registKey,
            morningKey: Data(rpKeyData.prefix(16)),
            isPS5: isPS5
        )
    }
}
