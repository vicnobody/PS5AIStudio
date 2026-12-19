import AppKit
import CLibChiaki
import CoreGraphics
import Foundation

// Initialize WindowServer / CoreGraphics connection on main thread so
// ScreenCaptureKit (SCContentFilter) never hits CGS_REQUIRE_INIT in CLI mode.
_ = CGMainDisplayID()
_ = NSApplication.shared

private func printError(_ message: String) {
    if let data = ("錯誤：\(message)\n").data(using: .utf8) {
        FileHandle.standardError.write(data)
    }
}

private func runCLI() async -> Int32 {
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

    if CommandLine.arguments.count >= 2
        && (CommandLine.arguments[1] == "--replay-video" || CommandLine.arguments[1] == "--replay-list") {
        return ReplayAudit.runCLI(args: Array(CommandLine.arguments.dropFirst(1)))
    }

    if CommandLine.arguments.count >= 3 && CommandLine.arguments[1] == "--test-ane" {
        let paths = Array(CommandLine.arguments.dropFirst(2))
        let perceptor = ANEPerceptor(loadDepthModelAsync: false)
        print("⏳ 載入 Apple CoreML DepthAnythingV2SmallF16 (M4 ANE)...")
        perceptor.loadDepthModelSync()
        print("✅ Depth Model Loaded: \(perceptor.hasDepthModel)")
        var pid = MinimapHSVPIDController()
        for path in paths {
            guard let img = NSImage(contentsOfFile: path),
                  let cg = img.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
                print("⚠️ 無法讀取圖片：\(path)")
                continue
            }
            let ane = perceptor.analyze(cgImage: cg, runOCR: true, runDepth: true)
            let gps = pid.step(cgImage: cg, dt: 0.033)
            let name = URL(fileURLWithPath: path).lastPathComponent
            print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
            print("🖼️ \(name) (\(cg.width)x\(cg.height))")
            print("   ⚡ Vision ANE: \(ane.visionLatencyMs)ms | Depth3D ANE: \(ane.depthLatencyMs)ms")
            print("   🧍 角色偵測: detected=\(ane.characterDetected) humans=\(ane.humanCount) x=\(String(format: "%.2f", ane.characterCenterX)) camRightX=\(ane.cameraCenterRightX)")
            print("   🛣️ 3D道路深度: L=\(Int(ane.depthLeftOpen*100))% C=\(Int(ane.depthCenterOpen*100))% R=\(Int(ane.depthRightOpen*100))% steerBias=\(String(format: "%.2f", ane.depthSteerBias)) collision=\(ane.frontCollisionRisk)")
            print("   🗺️ HSV小地圖: gps=\(gps.gpsDetected) near=\(String(format: "%.2f", gps.nearOffset)) curv=\(String(format: "%.2f", gps.curvature)) PID_LX=\(gps.leftX) police=\(gps.policeAlert)")
            print("   🔘 按鈕提示OCR: detected=\(ane.promptDetected) btn=\(ane.promptSuggestedButton) text=\"\(ane.promptText)\"")
        }
        return 0
    }

    do {
        let config = try AppConfig.parse(arguments: CommandLine.arguments)
        let keymap = try Keymap.load(fromPath: config.keymapPath)

        switch config.mode {
        case .help:
            print(AppConfig.helpText)
            return 0

        case .testCapture(let outputPath):
            let locator = WindowLocator()
            let capturer = FrameCapturer()
            let window = try await locator.locateWindow(ownerKeyword: keymap.windowOwnerKeyword)
            let data = try await capturer.captureJPEG(from: window)
            let outURL = URL(fileURLWithPath: outputPath)
            try FileManager.default.createDirectory(
                at: outURL.deletingLastPathComponent(),
                withIntermediateDirectories: true
            )
            try data.write(to: outURL)
            print("已成功擷取視窗「\(window.info.ownerName)」(\(Int(window.info.frame.width))x\(Int(window.info.frame.height)))，JPEG (\(data.count) bytes) 已儲存至：\(outputPath)")
            return 0

        case .testInput(let keys, let duration):
            let inputController = InputController()
            let safetyGuard = SafetyGuard(isLive: true, inputController: inputController)
            safetyGuard.installSignalHandlers()
            defer {
                safetyGuard.emergencyReleaseAllKeys()
                safetyGuard.uninstallSignalHandlers()
            }

            let sanitized = safetyGuard.sanitizeAction(keys: keys, duration: duration, keymap: keymap)
            if sanitized.isWait {
                throw InputError.noValidKeys(requested: keys)
            }

            let locator = WindowLocator()
            let window = try await locator.locateWindow(ownerKeyword: keymap.windowOwnerKeyword)
            print("即將向視窗「\(window.info.ownerName)」(PID: \(window.info.ownerPID)) 送出按鍵 [\(sanitized.validKeyNames.joined(separator: " + "))]，持續 \(String(format: "%.2f", sanitized.clampedDuration)) 秒...")
            try await safetyGuard.executeAction(
                keys: sanitized.validKeyNames,
                duration: sanitized.clampedDuration,
                keymap: keymap,
                targetPID: window.info.ownerPID
            )
            print("測試按鍵已送出並釋放完成。")
            return 0

        case .agentLoop:
            guard let goal = config.goal else {
                throw ConfigError.missingGoal
            }
            guard let apiKey = config.apiKey else {
                throw ConfigError.missingAPIKey
            }

            let inputController = InputController()
            let safetyGuard = SafetyGuard(isLive: config.isLive, inputController: inputController)
            safetyGuard.installSignalHandlers()
            defer {
                safetyGuard.emergencyReleaseAllKeys()
                safetyGuard.uninstallSignalHandlers()
            }

            let geminiClient = GeminiClient(apiKey: apiKey, model: config.model)
            let loop = AgentLoop(
                goal: goal,
                maxSteps: config.maxSteps,
                intervalSeconds: config.intervalSeconds,
                keymap: keymap,
                saveFramesDir: config.saveFramesDir,
                frameProvider: LiveFrameProvider(),
                geminiClient: geminiClient,
                safetyGuard: safetyGuard
            )
            try await loop.run()
            return 0

        case .mcpServer:
            let inputController = InputController()
            let safetyGuard = SafetyGuard(isLive: config.isLive, inputController: inputController)
            safetyGuard.installSignalHandlers()
            defer {
                safetyGuard.emergencyReleaseAllKeys()
                safetyGuard.uninstallSignalHandlers()
            }

            let server = MCPServer(
                keymap: keymap,
                frameProvider: LiveFrameProvider(),
                safetyGuard: safetyGuard
            )
            await server.runStdioLoop()
            return 0

        case .webStudio(let port):
            let inputController = InputController()
            let safetyGuard = SafetyGuard(isLive: config.isLive, inputController: inputController)
            let webKeymap = config.keymapPath != nil ? keymap : Keymap.chiakiDefault
            let webModel = CommandLine.arguments.contains("--model") ? config.model : "gemini-decision-2"
            let orchestrator = WebAgentOrchestrator(
                apiKey: config.apiKey,
                keymap: webKeymap,
                initialGoal: config.goal ?? "玩 GTA6，探索城市並順利推進遊戲",
                model: webModel,
                isLive: config.isLive,
                intervalSeconds: CommandLine.arguments.contains("--interval") ? config.intervalSeconds : 0.6,
                targetFPS: 30,
                inputController: inputController
            )
            let server = WebServer(port: port, orchestrator: orchestrator)
            safetyGuard.installSignalHandlers { _ in
                orchestrator.releaseAllHeldKeys()
                server.stop()
                let msg = "\n[PS5GeminiAgent] 收到中斷訊號，已釋放所有按鍵並關閉 Web 控制台。\n"
                FileHandle.standardError.write(Data(msg.utf8))
                exit(0)
            }
            defer {
                orchestrator.releaseAllHeldKeys()
                server.stop()
                safetyGuard.uninstallSignalHandlers()
            }

            await orchestrator.boot()
            try server.start()

            // Keep Web Studio running until SIGINT / SIGTERM
            while !Task.isCancelled {
                try await Task.sleep(nanoseconds: 1_000_000_000)
            }
            await orchestrator.shutdown()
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
            apiKey: parsedForApp?.apiKey,
            initialGoal: parsedForApp?.goal ?? "玩 GTA6，進入遊戲並探索城市"
        )
        controller.runAppLoop()
    }
    exit(0)
}

let exitSemaphore = DispatchSemaphore(value: 0)
var exitCode: Int32 = 0
Task {
    exitCode = await runCLI()
    exitSemaphore.signal()
}
exitSemaphore.wait()
exit(exitCode)
