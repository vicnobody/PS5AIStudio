import Foundation

public enum CLIMode: Equatable, Sendable {
    case help
    case nativeApp
}

public enum ConfigError: Error, LocalizedError, Equatable {
    case missingValue(flag: String)
    case unknownArgument(String)

    public var errorDescription: String? {
        switch self {
        case .missingValue(let flag):
            return "參數 \(flag) 缺少對應的數值。請使用 --help 查看用法。"
        case .unknownArgument(let arg):
            return "無法辨識的參數：「\(arg)」。請使用 --help 查看用法。"
        }
    }
}

public struct AppConfig: Equatable, Sendable {
    public let mode: CLIMode
    public let goal: String?

    public init(
        mode: CLIMode,
        goal: String? = nil
    ) {
        self.mode = mode
        self.goal = goal
    }

    public static func parse(arguments: [String]) throws -> AppConfig {
        let args = Array(arguments.dropFirst())
        if args.isEmpty {
            return AppConfig(mode: .help)
        }

        var goal: String?
        var isNativeApp = false
        var showHelp = false

        var index = 0
        while index < args.count {
            let arg = args[index]
            switch arg {
            case "-h", "--help":
                showHelp = true
            case "--goal":
                index += 1
                guard index < args.count else { throw ConfigError.missingValue(flag: "--goal") }
                goal = args[index]
            case "--app":
                isNativeApp = true
            default:
                throw ConfigError.unknownArgument(arg)
            }
            index += 1
        }

        if showHelp {
            return AppConfig(mode: .help, goal: goal)
        }
        if isNativeApp {
            return AppConfig(mode: .nativeApp, goal: goal)
        }
        return AppConfig(mode: .help, goal: goal)
    }

    public static var helpText: String {
        """
        PS5 AI Studio — macOS 原生 PS5 Remote Play + V3 世界模型 (ANE + Minimal Core v0.1)

        用法:
          PS5GeminiAgent --app [--goal "<預設目標>"]
          PS5GeminiAgent --wake [PS5_IP]
          PS5GeminiAgent --help

        選項:
          --app             啟動原生 macOS SwiftUI App（內嵌 libchiaki 60 FPS 硬解 + V3 世界模型 + LAN API :8766）
          --goal "<text>"   指定初始 V3 任務目標
          --wake [IP]       透過 chiaki-ng 配對資訊喚醒休眠中的 PS5
          -h, --help        顯示此說明訊息
        """
    }
}
