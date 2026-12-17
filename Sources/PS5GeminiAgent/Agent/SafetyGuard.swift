import CoreGraphics
import Foundation

public struct SanitizedAction: Equatable, Sendable {
    public let validKeyNames: [String]
    public let keyCodes: [CGKeyCode]
    public let unknownKeyNames: [String]
    public let clampedDuration: Double
    public let wasClamped: Bool

    public var isWait: Bool {
        keyCodes.isEmpty
    }
}

public final class SafetyGuard: @unchecked Sendable {
    public static let minDuration: Double = 0.08
    public static let maxDuration: Double = 2.0

    public let isLive: Bool
    private let inputController: any InputControlling
    private let lock = NSLock()
    private var signalSources: [DispatchSourceSignal] = []

    public init(isLive: Bool = false, inputController: any InputControlling) {
        self.isLive = isLive
        self.inputController = inputController
    }

    deinit {
        uninstallSignalHandlers()
    }

    public static func clampDuration(_ duration: Double) -> Double {
        guard duration.isFinite else {
            return minDuration
        }
        return min(max(duration, minDuration), maxDuration)
    }

    public func sanitizeAction(
        keys: [String],
        duration: Double,
        keymap: Keymap
    ) -> SanitizedAction {
        let resolution = keymap.resolve(keyNames: keys)
        let clamped = Self.clampDuration(duration)
        let wasClamped = !duration.isFinite || abs(clamped - duration) > 1e-9

        return SanitizedAction(
            validKeyNames: resolution.validKeyNames,
            keyCodes: resolution.keyCodes,
            unknownKeyNames: resolution.unknownKeyNames,
            clampedDuration: clamped,
            wasClamped: wasClamped
        )
    }

    @discardableResult
    public func executeAction(
        keys: [String],
        duration: Double,
        keymap: Keymap,
        targetPID: pid_t? = nil
    ) async throws -> SanitizedAction {
        let action = sanitizeAction(keys: keys, duration: duration, keymap: keymap)

        guard isLive else {
            return action
        }

        if action.isWait {
            try await inputController.pressKeys([], duration: action.clampedDuration)
            return action
        }

        if let pid = targetPID {
            _ = inputController.focusWindow(pid: pid)
            // Short pause so macOS completes focus transfer before CGEvent dispatch.
            try await Task.sleep(nanoseconds: 50_000_000)
        }

        try await inputController.pressKeys(action.keyCodes, duration: action.clampedDuration)
        return action
    }

    public func emergencyReleaseAllKeys() {
        inputController.releaseAllActiveKeys()
    }

    public func installSignalHandlers(
        onSignal: (@Sendable (Int32) -> Void)? = nil
    ) {
        lock.lock()
        defer { lock.unlock() }

        guard signalSources.isEmpty else { return }

        let signalsToCatch: [Int32] = [SIGINT, SIGTERM]
        let queue = DispatchQueue(label: "com.ps5geminiagent.safetyguard.signals", qos: .userInteractive)

        for sig in signalsToCatch {
            signal(sig, SIG_IGN)
            let source = DispatchSource.makeSignalSource(signal: sig, queue: queue)
            source.setEventHandler { [weak self] in
                self?.inputController.releaseAllActiveKeys()
                if let onSignal {
                    onSignal(sig)
                } else {
                    let message = "\n[SafetyGuard] 收到中斷訊號 (\(sig))，已自動釋放所有按住中的按鍵並安全結束。\n"
                    FileHandle.standardError.write(Data(message.utf8))
                    exit(0)
                }
            }
            source.resume()
            signalSources.append(source)
        }
    }

    public func uninstallSignalHandlers() {
        lock.lock()
        let sources = signalSources
        signalSources.removeAll()
        lock.unlock()

        for source in sources {
            source.cancel()
        }
        signal(SIGINT, SIG_DFL)
        signal(SIGTERM, SIG_DFL)
    }
}
