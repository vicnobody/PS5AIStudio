import Foundation

public enum CLIMode: Equatable, Sendable {
    case help
    case testCapture(outputPath: String)
    case testInput(keys: [String], duration: Double)
    case agentLoop
    case mcpServer
    case webStudio(port: UInt16)
    case nativeApp
}

public enum ConfigError: Error, LocalizedError, Equatable {
    case missingValue(flag: String)
    case invalidNumber(flag: String, value: String)
    case unknownArgument(String)
    case missingGoal
    case missingAPIKey

    public var errorDescription: String? {
        switch self {
        case .missingValue(let flag):
            return "參數 \(flag) 缺少對應的數值。請使用 --help 查看用法。"
        case .invalidNumber(let flag, let value):
            return "參數 \(flag) 的數值無效：「\(value)」。"
        case .unknownArgument(let arg):
            return "無法辨識的參數：「\(arg)」。請使用 --help 查看用法。"
        case .missingGoal:
            return "執行主迴圈模式時必須提供 --goal \"<目標描述>\"，或改用 --test-capture / --test-input / --mcp。"
        case .missingAPIKey:
            return """
            找不到環境變數 GEMINI_API_KEY。
            請先設定 API Key 後再執行：
              export GEMINI_API_KEY="your-api-key"
            """
        }
    }
}

public struct AppConfig: Equatable, Sendable {
    public let mode: CLIMode
    public let goal: String?
    public let model: String
    public let maxSteps: Int
    public let intervalSeconds: Double
    public let isLive: Bool
    public let keymapPath: String?
    public let saveFramesDir: String?
    public let apiKey: String?

    public init(
        mode: CLIMode,
        goal: String? = nil,
        model: String = "gemini-3.5-flash-lite",
        maxSteps: Int = 20,
        intervalSeconds: Double = 0.3,
        isLive: Bool = false,
        keymapPath: String? = nil,
        saveFramesDir: String? = nil,
        apiKey: String? = nil
    ) {
        self.mode = mode
        self.goal = goal
        self.model = model
        self.maxSteps = maxSteps
        self.intervalSeconds = intervalSeconds
        self.isLive = isLive
        self.keymapPath = keymapPath
        self.saveFramesDir = saveFramesDir
        self.apiKey = apiKey
    }

    public static func parse(
        arguments: [String],
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) throws -> AppConfig {
        let args = Array(arguments.dropFirst())
        if args.isEmpty {
            return AppConfig(
                mode: .help,
                apiKey: nonEmpty(environment["GEMINI_API_KEY"]) ?? loadAPIKeyFromDotEnv()
            )
        }

        var goal: String?
        var model = "gemini-3.5-flash-lite"
        var maxSteps = 20
        var intervalSeconds = 0.3
        var isLive = false
        var keymapPath: String?
        var saveFramesDir: String?

        var testCapture = false
        var outPath = "/tmp/test_frame.jpg"
        var testInputKeys: [String]?
        var testInputDuration = 0.2
        var isMCP = false
        var isWeb = false
        var isNativeApp = false
        var webPort: UInt16 = 8765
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
            case "--model":
                index += 1
                guard index < args.count else { throw ConfigError.missingValue(flag: "--model") }
                model = args[index]
            case "--max-steps":
                index += 1
                guard index < args.count else { throw ConfigError.missingValue(flag: "--max-steps") }
                guard let parsed = Int(args[index]), parsed > 0 else {
                    throw ConfigError.invalidNumber(flag: "--max-steps", value: args[index])
                }
                maxSteps = parsed
            case "--interval":
                index += 1
                guard index < args.count else { throw ConfigError.missingValue(flag: "--interval") }
                guard let parsed = Double(args[index]), parsed >= 0 else {
                    throw ConfigError.invalidNumber(flag: "--interval", value: args[index])
                }
                intervalSeconds = parsed
            case "--live":
                isLive = true
            case "--dry-run":
                isLive = false
            case "--keymap":
                index += 1
                guard index < args.count else { throw ConfigError.missingValue(flag: "--keymap") }
                keymapPath = args[index]
            case "--save-frames":
                index += 1
                guard index < args.count else { throw ConfigError.missingValue(flag: "--save-frames") }
                saveFramesDir = args[index]
            case "--test-capture":
                testCapture = true
            case "--out":
                index += 1
                guard index < args.count else { throw ConfigError.missingValue(flag: "--out") }
                outPath = args[index]
            case "--test-input":
                index += 1
                guard index < args.count else { throw ConfigError.missingValue(flag: "--test-input") }
                testInputKeys = args[index]
                    .split(separator: ",")
                    .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
                    .filter { !$0.isEmpty }
            case "--duration":
                index += 1
                guard index < args.count else { throw ConfigError.missingValue(flag: "--duration") }
                guard let parsed = Double(args[index]) else {
                    throw ConfigError.invalidNumber(flag: "--duration", value: args[index])
                }
                testInputDuration = parsed
            case "--mcp":
                isMCP = true
            case "--web":
                isWeb = true
            case "--app":
                isNativeApp = true
            case "--port":
                index += 1
                guard index < args.count else { throw ConfigError.missingValue(flag: "--port") }
                guard let parsed = UInt16(args[index]), parsed > 0 else {
                    throw ConfigError.invalidNumber(flag: "--port", value: args[index])
                }
                webPort = parsed
            default:
                throw ConfigError.unknownArgument(arg)
            }
            index += 1
        }

        let apiKey = nonEmpty(environment["GEMINI_API_KEY"]) ?? loadAPIKeyFromDotEnv()

        if showHelp {
            return AppConfig(
                mode: .help,
                goal: goal,
                model: model,
                maxSteps: maxSteps,
                intervalSeconds: intervalSeconds,
                isLive: isLive,
                keymapPath: keymapPath,
                saveFramesDir: saveFramesDir,
                apiKey: apiKey
            )
        }

        if isNativeApp {
            return AppConfig(
                mode: .nativeApp,
                goal: goal,
                model: model,
                maxSteps: maxSteps,
                intervalSeconds: intervalSeconds,
                isLive: isLive,
                keymapPath: keymapPath,
                saveFramesDir: saveFramesDir,
                apiKey: apiKey
            )
        }

        if isWeb {
            return AppConfig(
                mode: .webStudio(port: webPort),
                goal: goal,
                model: model,
                maxSteps: maxSteps,
                intervalSeconds: intervalSeconds,
                isLive: isLive,
                keymapPath: keymapPath,
                saveFramesDir: saveFramesDir,
                apiKey: apiKey
            )
        }

        if isMCP {
            return AppConfig(
                mode: .mcpServer,
                goal: goal,
                model: model,
                maxSteps: maxSteps,
                intervalSeconds: intervalSeconds,
                isLive: isLive,
                keymapPath: keymapPath,
                saveFramesDir: saveFramesDir,
                apiKey: apiKey
            )
        }

        if testCapture {
            return AppConfig(
                mode: .testCapture(outputPath: outPath),
                goal: goal,
                model: model,
                maxSteps: maxSteps,
                intervalSeconds: intervalSeconds,
                isLive: isLive,
                keymapPath: keymapPath,
                saveFramesDir: saveFramesDir,
                apiKey: apiKey
            )
        }

        if let keys = testInputKeys {
            return AppConfig(
                mode: .testInput(keys: keys, duration: testInputDuration),
                goal: goal,
                model: model,
                maxSteps: maxSteps,
                intervalSeconds: intervalSeconds,
                isLive: isLive,
                keymapPath: keymapPath,
                saveFramesDir: saveFramesDir,
                apiKey: apiKey
            )
        }

        guard let goal, !goal.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw ConfigError.missingGoal
        }

        return AppConfig(
            mode: .agentLoop,
            goal: goal,
            model: model,
            maxSteps: maxSteps,
            intervalSeconds: intervalSeconds,
            isLive: isLive,
            keymapPath: keymapPath,
            saveFramesDir: saveFramesDir,
            apiKey: apiKey
        )
    }

    public static var helpText: String {
        """
        PS5GeminiAgent — macOS 原生 PS5 Remote Play + Gemini AI 自動操作工具

        用法:
          swift run PS5GeminiAgent --goal "<目標描述>" [選項]
          swift run PS5GeminiAgent --test-capture [--out /tmp/test_frame.jpg] [--keymap <path>]
          swift run PS5GeminiAgent --test-input <key1[,key2]> [--duration 0.2] [--keymap <path>]
          swift run PS5GeminiAgent --mcp [--keymap <path>] [--live]
          swift run PS5GeminiAgent --web [--port 8765] [--goal "<預設目標>"] [--live]
          swift run PS5GeminiAgent --app [--goal "<預設目標>"]

        主要選項:
          --goal "<text>"        AI 操作目標（主迴圈模式必填）
          --model <model_id>     Gemini 模型名稱（預設: gemini-3.5-flash-lite）
          --max-steps <int>      最大執行步數（預設: 20）
          --interval <seconds>   每步間隔秒數（預設: 0.3）
          --live                 啟用真實按鍵送出（未指定時預設為安全 dry-run 模式，絕不送出 CGEvent）
          --dry-run              明確指定僅觀察與印出決策，不送出任何按鍵（預設）
          --keymap <path>        自訂 JSON 按鍵映射檔路徑（參考 config/keymap.example.json）
          --save-frames <dir>    將每步截圖與決策 JSON 存檔至指定目錄供除錯分析

        診斷與擴充模式:
          --test-capture         擷取一張 chiaki-ng 視窗截圖並存為 JPEG（驗證螢幕錄製權限）
          --out <path>           搭配 --test-capture 指定輸出路徑（預設: /tmp/test_frame.jpg）
          --test-input <keys>    送出測試按鍵，支援逗號分隔複合鍵（例如: cross 或 move_forward,cross）
          --duration <seconds>   搭配 --test-input 指定按住秒數（限幅 0.08~2.0，預設: 0.2）
          --mcp                  啟動 Stdio JSON-RPC 2.0 MCP Server（供 Gemini CLI 呼叫）
          --web                  啟動 30 FPS Swift Web 控制台（左：即時畫面 / 右：AI 指令 / 上：目標與 Token 費用）
          --app                  啟動原生 macOS SwiftUI App（直接內嵌 libchiaki 60 FPS 硬解 + 60 Hz 直連手把，免開 chiaki-ng）
          --port <port>          搭配 --web 指定本機連接埠（預設: 8765）
          -h, --help             顯示此說明訊息

        安全機制:
          • 預設為 dry-run 模式，除非明確加上 --live，否則絕不發送任何 CGEvent 按鍵。
          • 所有按鍵時長皆由 SafetyGuard 強制限制於 0.08 ~ 2.0 秒之間。
          • 執行中隨時按下 Ctrl+C（SIGINT）會於 1 秒內自動釋放所有按住中的按鍵並安全退出。

        環境變數:
          GEMINI_API_KEY         Google Gemini API Key（主迴圈模式必填）
        """
    }

    private static func nonEmpty(_ value: String?) -> String? {
        guard let trimmed = value?.trimmingCharacters(in: .whitespacesAndNewlines),
              !trimmed.isEmpty else {
            return nil
        }
        return trimmed
    }

    private static func loadAPIKeyFromDotEnv(
        directory: String = FileManager.default.currentDirectoryPath
    ) -> String? {
        var candidateDirs = [directory]
        if let bundleProjectDir = Bundle.main.object(forInfoDictionaryKey: "PS5StudioProjectDir") as? String,
           !bundleProjectDir.isEmpty,
           !candidateDirs.contains(bundleProjectDir) {
            candidateDirs.append(bundleProjectDir)
        }
        for dir in candidateDirs {
            let envURL = URL(fileURLWithPath: dir).appendingPathComponent(".env")
            guard let content = try? String(contentsOf: envURL, encoding: .utf8) else {
                continue
            }
            for rawLine in content.components(separatedBy: .newlines) {
                let line = rawLine.trimmingCharacters(in: .whitespacesAndNewlines)
                if line.isEmpty || line.hasPrefix("#") { continue }
                let cleaned = line.hasPrefix("export ") ? String(line.dropFirst(7)).trimmingCharacters(in: .whitespaces) : line
                guard cleaned.hasPrefix("GEMINI_API_KEY=") else { continue }
                var value = String(cleaned.dropFirst("GEMINI_API_KEY=".count))
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                if (value.hasPrefix("\"") && value.hasSuffix("\"")) ||
                    (value.hasPrefix("'") && value.hasSuffix("'")) {
                    value = String(value.dropFirst().dropLast())
                }
                if let valid = nonEmpty(value) {
                    return valid
                }
            }
        }
        return nil
    }
}
