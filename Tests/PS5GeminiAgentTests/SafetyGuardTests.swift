import CoreGraphics
import Foundation
import Testing
@testable import PS5GeminiAgent

private final class MockKeyEventPoster: KeyEventPosting, @unchecked Sendable {
    struct PostedEvent: Equatable {
        let keyCode: CGKeyCode
        let keyDown: Bool
    }

    private let lock = NSLock()
    var accessibilityGranted = true
    private(set) var activatedPIDs: [pid_t] = []
    private(set) var events: [PostedEvent] = []

    func hasAccessibilityPermission() -> Bool {
        accessibilityGranted
    }

    func activateApplication(pid: pid_t) -> Bool {
        lock.lock()
        activatedPIDs.append(pid)
        lock.unlock()
        return true
    }

    func postKeyEvent(keyCode: CGKeyCode, keyDown: Bool) throws {
        lock.lock()
        events.append(PostedEvent(keyCode: keyCode, keyDown: keyDown))
        lock.unlock()
    }
}

@Suite("SafetyGuard & InputController Tests")
struct SafetyGuardTests {
    @Test("Clamps duration boundaries for negative, too small, too large, NaN, and infinity")
    func clampsDurationBoundaries() {
        #expect(SafetyGuard.clampDuration(-5.0) == SafetyGuard.minDuration)
        #expect(SafetyGuard.clampDuration(0.0) == SafetyGuard.minDuration)
        #expect(SafetyGuard.clampDuration(0.01) == SafetyGuard.minDuration)
        #expect(SafetyGuard.clampDuration(0.5) == 0.5)
        #expect(SafetyGuard.clampDuration(2.0) == 2.0)
        #expect(SafetyGuard.clampDuration(99.0) == SafetyGuard.maxDuration)
        #expect(SafetyGuard.clampDuration(.nan) == SafetyGuard.minDuration)
        #expect(SafetyGuard.clampDuration(.infinity) == SafetyGuard.minDuration)
        #expect(SafetyGuard.clampDuration(-.infinity) == SafetyGuard.minDuration)
    }

    @Test("Dry-run mode never dispatches any CGEvent or activates window")
    func dryRunNeverSendsInput() async throws {
        let poster = MockKeyEventPoster()
        let controller = InputController(poster: poster)
        let guardObj = SafetyGuard(isLive: false, inputController: controller)

        let action = try await guardObj.executeAction(
            keys: ["move_forward", "cross"],
            duration: 5.0,
            keymap: .default,
            targetPID: 12345
        )

        #expect(action.validKeyNames == ["move_forward", "cross"])
        #expect(action.clampedDuration == 2.0)
        #expect(action.wasClamped == true)
        #expect(poster.events.isEmpty)
        #expect(poster.activatedPIDs.isEmpty)
        #expect(controller.activeKeyCodesSnapshot.isEmpty)
    }

    @Test("Live mode sends compound keyDown then keyUp in reverse order and clears active keys")
    func liveModeSendsCompoundKeysCleanly() async throws {
        let poster = MockKeyEventPoster()
        let controller = InputController(poster: poster)
        let guardObj = SafetyGuard(isLive: true, inputController: controller)

        let action = try await guardObj.executeAction(
            keys: ["move_forward", "cross"],
            duration: 0.08,
            keymap: .default,
            targetPID: 4242
        )

        #expect(action.keyCodes == [13, 40])
        #expect(poster.activatedPIDs == [4242])
        #expect(poster.events == [
            .init(keyCode: 13, keyDown: true),
            .init(keyCode: 40, keyDown: true),
            .init(keyCode: 40, keyDown: false),
            .init(keyCode: 13, keyDown: false)
        ])
        #expect(controller.activeKeyCodesSnapshot.isEmpty)
    }

    @Test("Empty keys represents wait and dispatches zero keyboard events even in live mode")
    func emptyKeysDispatchesNoEvents() async throws {
        let poster = MockKeyEventPoster()
        let controller = InputController(poster: poster)
        let guardObj = SafetyGuard(isLive: true, inputController: controller)

        let action = try await guardObj.executeAction(
            keys: [],
            duration: 0.08,
            keymap: .default,
            targetPID: 4242
        )

        #expect(action.isWait)
        #expect(poster.events.isEmpty)
        #expect(poster.activatedPIDs.isEmpty)
    }

    @Test("Emergency release clears stuck active keys on cancellation")
    func emergencyReleaseReleasesActiveKeysOnCancellation() async throws {
        let poster = MockKeyEventPoster()
        let controller = InputController(poster: poster)

        let task = Task {
            try await controller.pressKeys([13, 40], duration: 1.5)
        }

        // Allow keyDown events to fire
        try await Task.sleep(nanoseconds: 50_000_000)
        #expect(controller.activeKeyCodesSnapshot == Set([13, 40]))

        task.cancel()
        _ = await task.result

        #expect(controller.activeKeyCodesSnapshot.isEmpty)
        let keyUps = poster.events.filter { !$0.keyDown }.map(\.keyCode)
        #expect(Set(keyUps) == Set([13, 40]))
    }

    @Test("Throws accessibilityPermissionDenied when Accessibility is not granted")
    func throwsWhenAccessibilityDenied() async {
        let poster = MockKeyEventPoster()
        poster.accessibilityGranted = false
        let controller = InputController(poster: poster)

        await #expect(throws: InputError.accessibilityPermissionDenied) {
            try await controller.pressKeys([40], duration: 0.08)
        }
    }
}
