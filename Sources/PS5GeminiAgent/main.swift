import AppKit
import CLibChiaki
import CoreGraphics
import Foundation

_ = CGMainDisplayID()
_ = NSApplication.shared

private func printError(_ message: String) {
    if let data = ("錯誤：\(message)\n").data(using: .utf8) {
        FileHandle.standardError.write(data)
    }
}

private func runCLI() -> Int32 {
    if CommandLine.arguments.count >= 2 && CommandLine.arguments[1] == "--wake" {
        guard let creds = ChiakiHostCredentials.loadFromChiakiPlist() else {
            printError("找不到 chiaki-ng 配對資料，無法喚醒 PS5。")
            return 1
        }
        let targetIP = CommandLine.arguments.count >= 3 ? CommandLine.arguments[2] : creds.hostIP
        _ = chiaki_bridge_global_init()
        let ok = targetIP.withCString { h in
            creds.registKey.withCString { r in
                chiaki_bridge_wakeup(h, r, creds.isPS5)
            }
        }
        if ok {
            print("⚡ 已成功送出 PS5 喚醒封包至 \(creds.nickname) (\(targetIP))！請等候約 10–15 秒待主機開機。")
            return 0
        } else {
            printError("送出喚醒封包失敗（目標：\(targetIP)）。")
            return 1
        }
    }

    do {
        let config = try AppConfig.parse(arguments: CommandLine.arguments)
        switch config.mode {
        case .help:
            print(AppConfig.helpText)
            return 0
        case .nativeApp:
            return 0
        }
    } catch {
        printError(error.localizedDescription)
        return 1
    }
}

let isLaunchedFromAppBundle = Bundle.main.bundlePath.hasSuffix(".app")
if isLaunchedFromAppBundle,
   let projectDir = Bundle.main.object(forInfoDictionaryKey: "PS5StudioProjectDir") as? String,
   !projectDir.isEmpty {
    FileManager.default.changeCurrentDirectoryPath(projectDir)
}

let filteredArgs = CommandLine.arguments.filter { !$0.hasPrefix("-psn_") }
let parsedForApp = try? AppConfig.parse(arguments: filteredArgs)
let shouldLaunchNativeApp: Bool = {
    if case .nativeApp = parsedForApp?.mode { return true }
    if isLaunchedFromAppBundle && filteredArgs.count <= 1 { return true }
    return false
}()

if shouldLaunchNativeApp {
    MainActor.assumeIsolated {
        let controller = NativeStudioWindowController(
            initialGoal: parsedForApp?.goal ?? "找一輛車並開去噴漆店賣掉",
            initialEnginePreference: WorldModelEngineSelection.parse(parsedForApp?.worldModelEngine)
        )
        controller.runAppLoop()
    }
    exit(0)
}

exit(runCLI())
