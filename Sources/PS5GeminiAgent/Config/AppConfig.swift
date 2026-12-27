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
    public let worldModelEngine: String?

    public init(
        mode: CLIMode,
        goal: String? = nil,
        worldModelEngine: String? = nil
    ) {
        self.mode = mode
        self.goal = goal
        self.worldModelEngine = worldModelEngine
    }

    public static func parse(arguments: [String]) throws -> AppConfig {
        let args = Array(arguments.dropFirst())
        if args.isEmpty {
            return AppConfig(mode: .help)
        }

        var goal: String?
        var worldModelEngine: String?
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
            case "--engine":
                index += 1
                guard index < args.count else { throw ConfigError.missingValue(flag: "--engine") }
                worldModelEngine = args[index]
            case "--app":
                isNativeApp = true
            default:
                throw ConfigError.unknownArgument(arg)
            }
            index += 1
        }

        if showHelp {
            return AppConfig(mode: .help, goal: goal, worldModelEngine: worldModelEngine)
        }
        if isNativeApp {
            return AppConfig(mode: .nativeApp, goal: goal, worldModelEngine: worldModelEngine)
        }
        return AppConfig(mode: .help, goal: goal, worldModelEngine: worldModelEngine)
    }

    public static var helpText: String {
        """
        PS5 AI Studio — macOS 原生 PS5 Remote Play + V3/V4 世界模型 (ANE + Minimal Core v0.1)

        用法:
          PS5GeminiAgent --app [--goal "<預設目標>"] [--engine <auto|v3|v4>]
          PS5GeminiAgent --wake [PS5_IP]
          PS5GeminiAgent --help

        選項:
          --app               啟動原生 macOS SwiftUI App（內嵌 libchiaki 60 FPS 硬解 + V3/V4 世界模型 + LAN API :8766）
          --goal "<text>"     指定初始世界模型任務目標
          --engine <mode>     指定世界模型引擎偏好（auto / v3 / v4；若 V4 尚未安裝會自動退回 V3.3）
          --wake [IP]         透過 chiaki-ng 配對資訊喚醒休眠中的 PS5
          -h, --help          顯示此說明訊息
        """
    }
}
