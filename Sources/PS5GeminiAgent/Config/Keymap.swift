import CoreGraphics
import Foundation

public enum KeymapError: Error, LocalizedError, Equatable {
    case fileNotFound(path: String)
    case unreadableFile(path: String, reason: String)
    case invalidJSON(reason: String)
    case emptyWindowOwnerKeyword
    case emptyKeys

    public var errorDescription: String? {
        switch self {
        case .fileNotFound(let path):
            return "找不到按鍵映射檔：\(path)"
        case .unreadableFile(let path, let reason):
            return "無法讀取按鍵映射檔「\(path)」：\(reason)"
        case .invalidJSON(let reason):
            return "按鍵映射檔 JSON 格式錯誤：\(reason)"
        case .emptyWindowOwnerKeyword:
            return "按鍵映射檔的 windowOwnerKeyword 不可為空。"
        case .emptyKeys:
            return "按鍵映射檔的 keys 映射表不可為空。"
        }
    }
}

public struct Keymap: Codable, Equatable, Sendable {
    public let windowOwnerKeyword: String
    public let keys: [String: UInt16]

    public init(windowOwnerKeyword: String, keys: [String: UInt16]) {
        self.windowOwnerKeyword = windowOwnerKeyword
        self.keys = keys
    }

    public static let chiakiDefault = Keymap(
        windowOwnerKeyword: "chiaki",
        keys: [
            "move_forward": 126, // Up Arrow
            "move_back": 125,    // Down Arrow
            "move_left": 123,    // Left Arrow
            "move_right": 124,   // Right Arrow
            "cross": 36,         // Return
            "circle": 51,        // Backspace
            "square": 42,        // Backslash
            "triangle": 8,       // C
            "l1": 19,            // 2
            "r1": 20,            // 3
            "options": 31,       // O
            "touchpad": 17       // T
        ]
    )

    public static let `default` = Keymap(
        windowOwnerKeyword: "chiaki",
        keys: [
            "move_forward": 13,
            "move_back": 1,
            "move_left": 0,
            "move_right": 2,
            "cross": 40,
            "circle": 37,
            "square": 38,
            "triangle": 34,
            "l1": 12,
            "r1": 14,
            "options": 36,
            "touchpad": 17
        ]
    )

    public var availableKeyNames: [String] {
        keys.keys.sorted()
    }

    public static func load(fromPath path: String?) throws -> Keymap {
        guard let path, !path.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            return .default
        }
        let url = URL(fileURLWithPath: path)
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw KeymapError.fileNotFound(path: path)
        }
        let data: Data
        do {
            data = try Data(contentsOf: url)
        } catch {
            throw KeymapError.unreadableFile(path: path, reason: error.localizedDescription)
        }
        return try decode(from: data)
    }

    public static func decode(from data: Data) throws -> Keymap {
        let decoded: Keymap
        do {
            decoded = try JSONDecoder().decode(Keymap.self, from: data)
        } catch {
            throw KeymapError.invalidJSON(reason: error.localizedDescription)
        }
        try decoded.validate()
        return decoded
    }

    public func validate() throws {
        if windowOwnerKeyword.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            throw KeymapError.emptyWindowOwnerKeyword
        }
        if keys.isEmpty {
            throw KeymapError.emptyKeys
        }
    }

    public struct KeyResolution: Equatable, Sendable {
        public let validKeyNames: [String]
        public let keyCodes: [CGKeyCode]
        public let unknownKeyNames: [String]
    }

    public func resolve(keyNames: [String]) -> KeyResolution {
        var seen = Set<String>()
        var validNames: [String] = []
        var codes: [CGKeyCode] = []
        var unknown: [String] = []

        for rawName in keyNames {
            let name = rawName.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !name.isEmpty else { continue }
            guard seen.insert(name).inserted else { continue }

            if let code = keys[name] {
                validNames.append(name)
                codes.append(CGKeyCode(code))
            } else {
                unknown.append(name)
            }
        }

        return KeyResolution(
            validKeyNames: validNames,
            keyCodes: codes,
            unknownKeyNames: unknown
        )
    }
}
