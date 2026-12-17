import CoreGraphics
import Foundation
import ScreenCaptureKit

public struct WindowInfo: Equatable, Sendable {
    public let windowID: CGWindowID
    public let ownerPID: pid_t
    public let ownerName: String
    public let title: String
    public let frame: CGRect

    public init(
        windowID: CGWindowID,
        ownerPID: pid_t,
        ownerName: String,
        title: String,
        frame: CGRect
    ) {
        self.windowID = windowID
        self.ownerPID = ownerPID
        self.ownerName = ownerName
        self.title = title
        self.frame = frame
    }
}

public struct LocatedWindow: @unchecked Sendable {
    public let scWindow: SCWindow
    public let info: WindowInfo

    public init(scWindow: SCWindow, info: WindowInfo) {
        self.scWindow = scWindow
        self.info = info
    }
}

public enum CaptureError: Error, LocalizedError {
    case screenRecordingPermissionDenied(underlying: Error?)
    case windowNotFound(keyword: String)
    case windowOffScreenOrFullscreen(ownerName: String)
    case captureFailed(underlying: Error)
    case resizeFailed
    case jpegEncodingFailed

    public var errorDescription: String? {
        switch self {
        case .screenRecordingPermissionDenied:
            return """
            無法存取螢幕錄製權限，請依以下步驟排查：
            1. 開啟「系統設定 → 隱私權與安全性 → 螢幕錄製」。
            2. 勾選您目前使用的終端機應用程式（例如 Terminal、iTerm2 或 IDE 內建終端機）。
            3. 完全關閉並重新開啟終端機後再試一次。
            """
        case .windowNotFound(let keyword):
            return """
            找不到符合關鍵字「\(keyword)」且寬度大於 200px 的可視視窗，請確認：
            1. chiaki-ng 已啟動並已連線至 PS5 顯示串流畫面。
            2. chiaki-ng 視窗未被最小化，且位於目前桌面的可視範圍內。
            3. 若使用自訂 keymap，請檢查其中的 windowOwnerKeyword 設定是否正確。
            """
        case .windowOffScreenOrFullscreen(let ownerName):
            return """
            偵測到「\(ownerName)」視窗目前位於另一個全螢幕空間（Fullscreen Space）或已最小化，導致 macOS 無法擷取畫面。請依以下方式處理：
            1. 切換到 chiaki-ng 視窗，按 F11（或 Control + Command + F）退出全螢幕，改為一般視窗模式。
            2. 確認 chiaki-ng 與終端機在同一個桌面空間（不需要最上層，只要不最小化、不獨立全螢幕即可）。
            """
        case .captureFailed(let underlying):
            return "擷取視窗畫面失敗：\(underlying.localizedDescription)"
        case .resizeFailed:
            return "在記憶體中縮放截圖失敗。"
        case .jpegEncodingFailed:
            return "將截圖編碼為 JPEG 格式失敗。"
        }
    }
}

public protocol WindowLocating: Sendable {
    func locateWindow(ownerKeyword: String, minimumWidth: CGFloat) async throws -> LocatedWindow
}

public struct WindowLocator: WindowLocating {
    public init() {}

    public func locateWindow(
        ownerKeyword: String,
        minimumWidth: CGFloat = 200
    ) async throws -> LocatedWindow {
        guard CGPreflightScreenCaptureAccess() else {
            throw CaptureError.screenRecordingPermissionDenied(underlying: nil)
        }

        let content: SCShareableContent
        do {
            content = try await SCShareableContent.excludingDesktopWindows(
                false,
                onScreenWindowsOnly: false
            )
        } catch {
            if Self.isPermissionError(error) {
                throw CaptureError.screenRecordingPermissionDenied(underlying: error)
            }
            throw CaptureError.captureFailed(underlying: error)
        }

        let normalizedKeyword = ownerKeyword.lowercased()
        let allMatchingWindows = content.windows.filter { window in
            guard let app = window.owningApplication else { return false }
            let appName = app.applicationName.lowercased()
            let bundleID = app.bundleIdentifier.lowercased()
            let title = (window.title ?? "").lowercased()
            let matchesOwner = appName.contains(normalizedKeyword)
                || bundleID.contains(normalizedKeyword)
                || title.contains(normalizedKeyword)
            return matchesOwner && window.windowLayer == 0 && window.frame.width > minimumWidth
        }

        // Prefer on-screen windows first, then fall back to off-space/background windows.
        let onScreenMatches = allMatchingWindows.filter { $0.isOnScreen }
        let candidates = onScreenMatches.isEmpty ? allMatchingWindows : onScreenMatches

        // Prefer the active stream window ("chiaki-ng | Stream" / largest normal window).
        guard let selected = candidates.max(by: { lhs, rhs in
            let lhsStreamBonus: CGFloat = (lhs.title ?? "").lowercased().contains("stream") ? 1e9 : 0
            let rhsStreamBonus: CGFloat = (rhs.title ?? "").lowercased().contains("stream") ? 1e9 : 0
            return (lhs.frame.width * lhs.frame.height + lhsStreamBonus) < (rhs.frame.width * rhs.frame.height + rhsStreamBonus)
        }), let ownerApp = selected.owningApplication else {
            throw CaptureError.windowNotFound(keyword: ownerKeyword)
        }

        let info = WindowInfo(
            windowID: selected.windowID,
            ownerPID: ownerApp.processID,
            ownerName: ownerApp.applicationName,
            title: selected.title ?? "",
            frame: selected.frame
        )
        return LocatedWindow(scWindow: selected, info: info)
    }

    static func isPermissionError(_ error: Error) -> Bool {
        let nsError = error as NSError
        // SCStreamError.userDeclined == -3801
        if nsError.domain == SCStreamErrorDomain && nsError.code == -3801 {
            return true
        }
        let message = nsError.localizedDescription.lowercased()
        return message.contains("declined") || message.contains("permission") || message.contains("tcc")
    }
}
