import AppKit
import ApplicationServices
import CoreGraphics
import Foundation

public enum InputError: Error, LocalizedError, Equatable {
    case accessibilityPermissionDenied
    case eventCreationFailed(keyCode: CGKeyCode, keyDown: Bool)
    case noValidKeys(requested: [String])

    public var errorDescription: String? {
        switch self {
        case .accessibilityPermissionDenied:
            return """
            尚未授權「輔助使用（Accessibility）」權限，無法送出模擬按鍵。請依以下步驟設定：
            1. 開啟「系統設定 → 隱私權與安全性 → 輔助使用」。
            2. 新增並勾選您目前使用的終端機應用程式（例如 Terminal、iTerm2 或 IDE 內建終端機）。
            3. 重新啟動終端機後再試一次。
            """
        case .eventCreationFailed(let keyCode, let keyDown):
            return "建立 CGEvent 鍵盤事件失敗（keyCode: \(keyCode), keyDown: \(keyDown)）。"
        case .noValidKeys(let requested):
            return "找不到有效的按鍵名稱：\(requested.joined(separator: ", "))。請確認 keymap 設定。"
        }
    }
}

public protocol KeyEventPosting: Sendable {
    func hasAccessibilityPermission() -> Bool
    func activateApplication(pid: pid_t) -> Bool
    func postKeyEvent(keyCode: CGKeyCode, keyDown: Bool) throws
}

public struct SystemKeyEventPoster: KeyEventPosting {
    public init() {}

    public func hasAccessibilityPermission() -> Bool {
        AXIsProcessTrusted()
    }

    public func activateApplication(pid: pid_t) -> Bool {
        guard let app = NSRunningApplication(processIdentifier: pid) else {
            return false
        }
        return app.activate(options: [])
    }

    public func postKeyEvent(keyCode: CGKeyCode, keyDown: Bool) throws {
        try postKeyEvent(keyCode: keyCode, keyDown: keyDown, targetPID: nil)
    }

    public func postKeyEvent(keyCode: CGKeyCode, keyDown: Bool, targetPID: pid_t?) throws {
        guard let event = CGEvent(
            keyboardEventSource: nil,
            virtualKey: keyCode,
            keyDown: keyDown
        ) else {
            throw InputError.eventCreationFailed(keyCode: keyCode, keyDown: keyDown)
        }
        if let pid = targetPID {
            event.postToPid(pid)
        } else {
            event.post(tap: .cghidEventTap)
        }
    }
}

public protocol InputControlling: Sendable {
    @discardableResult
    func focusWindow(pid: pid_t) -> Bool
    func pressKeys(_ keyCodes: [CGKeyCode], duration: Double) async throws
    func releaseAllActiveKeys()
    var activeKeyCodesSnapshot: Set<CGKeyCode> { get }
}

public final class InputController: InputControlling, @unchecked Sendable {
    private let poster: any KeyEventPosting
    private let lock = NSLock()
    private var activeKeyCodes: Set<CGKeyCode> = []

    public init(poster: any KeyEventPosting = SystemKeyEventPoster()) {
        self.poster = poster
    }

    public var activeKeyCodesSnapshot: Set<CGKeyCode> {
        lock.lock()
        defer { lock.unlock() }
        return activeKeyCodes
    }

    @discardableResult
    public func focusWindow(pid: pid_t) -> Bool {
        poster.activateApplication(pid: pid)
    }

    public func pressKeys(_ keyCodes: [CGKeyCode], duration: Double) async throws {
        guard !keyCodes.isEmpty else {
            if duration > 0 {
                let nanos = UInt64((duration * 1_000_000_000).rounded())
                try await Task.sleep(nanoseconds: nanos)
            }
            return
        }

        guard poster.hasAccessibilityPermission() else {
            throw InputError.accessibilityPermissionDenied
        }

        var pressedInOrder: [CGKeyCode] = []
        do {
            for keyCode in keyCodes {
                try poster.postKeyEvent(keyCode: keyCode, keyDown: true)
                _ = lock.withLock {
                    activeKeyCodes.insert(keyCode)
                }
                pressedInOrder.append(keyCode)
            }

            if duration > 0 {
                let nanos = UInt64((duration * 1_000_000_000).rounded())
                try await Task.sleep(nanoseconds: nanos)
            }
        } catch {
            releaseSpecificKeys(pressedInOrder.reversed())
            throw error
        }

        releaseSpecificKeys(pressedInOrder.reversed())
    }

    public func releaseAllActiveKeys() {
        lock.lock()
        let keysToRelease = Array(activeKeyCodes)
        activeKeyCodes.removeAll()
        lock.unlock()

        for keyCode in keysToRelease {
            try? poster.postKeyEvent(keyCode: keyCode, keyDown: false)
        }
    }

    private func releaseSpecificKeys(_ keyCodes: [CGKeyCode]) {
        for keyCode in keyCodes {
            let shouldRelease: Bool
            lock.lock()
            shouldRelease = activeKeyCodes.remove(keyCode) != nil
            lock.unlock()

            if shouldRelease {
                try? poster.postKeyEvent(keyCode: keyCode, keyDown: false)
            }
        }
    }
}
