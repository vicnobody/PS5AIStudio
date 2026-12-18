import CLibChiaki
import Foundation
import GameController

/// Snapshot of a physical PS5 DualSense / Xbox / MFi gamepad connected to macOS via USB-C or Bluetooth.
public struct PhysicalGamepadState: Equatable, Sendable {
    public let connected: Bool
    public let controllerName: String
    public let isActive: Bool       // True whenever any stick/trigger/button exceeds deadzone (Human Takeover!)
    public let buttons: UInt32      // CB_BTN_* bitmask ready for libchiaki
    public let l2State: UInt8       // 0..255
    public let r2State: UInt8       // 0..255
    public let leftX: Int16         // -32768..32767
    public let leftY: Int16         // -32768..32767 (note: chiaki Y-down is positive, GCController Y-up is positive -> inverted)
    public let rightX: Int16
    public let rightY: Int16
    public let activeKeyNames: Set<String>
    public let shareJustPressed: Bool

    public static let disconnected = PhysicalGamepadState(
        connected: false,
        controllerName: "",
        isActive: false,
        buttons: 0,
        l2State: 0,
        r2State: 0,
        leftX: 0,
        leftY: 0,
        rightX: 0,
        rightY: 0,
        activeKeyNames: [],
        shareJustPressed: false
    )
}

/// Native macOS `GameController.framework` manager for zero-latency 60Hz DualSense reading.
/// Supports USB-C & Bluetooth DualSense controllers, automatic human-takeover detection,
/// and Create/Share button edge detection to start/stop training episode recording!
public final class PhysicalGamepadManager: @unchecked Sendable {
    private let lock = NSLock()
    private var activeController: GCController?
    private var prevSharePressed = false
    private var observers: [NSObjectProtocol] = []

    public init() {
        GCController.shouldMonitorBackgroundEvents = true
        refreshConnectedController()

        let nc = NotificationCenter.default
        let obs1 = nc.addObserver(forName: .GCControllerDidConnect, object: nil, queue: .main) { [weak self] _ in
            self?.refreshConnectedController()
        }
        let obs2 = nc.addObserver(forName: .GCControllerDidDisconnect, object: nil, queue: .main) { [weak self] _ in
            self?.refreshConnectedController()
        }
        observers = [obs1, obs2]
        GCController.startWirelessControllerDiscovery(completionHandler: nil)
    }

    deinit {
        for o in observers {
            NotificationCenter.default.removeObserver(o)
        }
    }

    public func refreshConnectedController() {
        let all = GCController.controllers()
        // Prefer DualSense / DualShock if multiple controllers exist
        let preferred = all.first(where: { ($0.productCategory.lowercased().contains("dualsense")) || ($0.vendorName?.lowercased().contains("sony") == true) })
            ?? all.first(where: { $0.extendedGamepad != nil })
        lock.withLock {
            activeController = preferred
        }
    }

    private var lastRefreshTime: TimeInterval = 0

    /// Polls current controller state at 60Hz (<0.05ms).
    public func poll() -> PhysicalGamepadState {
        var controller: GCController? = lock.withLock { activeController }
        if controller == nil {
            let now = Date().timeIntervalSinceReferenceDate
            let shouldRefresh: Bool = lock.withLock {
                if now - lastRefreshTime >= 0.5 {
                    lastRefreshTime = now
                    return true
                }
                return false
            }
            if shouldRefresh {
                refreshConnectedController()
                controller = lock.withLock { activeController }
            }
        }
        guard let controller, let gp = controller.extendedGamepad else {
            return .disconnected
        }

        let deadzone: Float = 0.08
        func applyDeadzone(_ v: Float) -> Float {
            abs(v) < deadzone ? 0 : v
        }

        let lxF = applyDeadzone(gp.leftThumbstick.xAxis.value)
        // GCController Y is +1 = UP, -1 = DOWN; Chiaki/DualSense Y is -32767 = UP, +32767 = DOWN!
        let lyF = applyDeadzone(-gp.leftThumbstick.yAxis.value)
        let rxF = applyDeadzone(gp.rightThumbstick.xAxis.value)
        let ryF = applyDeadzone(-gp.rightThumbstick.yAxis.value)

        let lx = Int16(max(-32767, min(32767, Int((lxF * 32767.0).rounded()))))
        let ly = Int16(max(-32767, min(32767, Int((lyF * 32767.0).rounded()))))
        let rx = Int16(max(-32767, min(32767, Int((rxF * 32767.0).rounded()))))
        let ry = Int16(max(-32767, min(32767, Int((ryF * 32767.0).rounded()))))

        let l2Val = gp.leftTrigger.value > 0.04 ? gp.leftTrigger.value : 0
        let r2Val = gp.rightTrigger.value > 0.04 ? gp.rightTrigger.value : 0
        let l2 = UInt8(clamping: Int((l2Val * 255.0).rounded()))
        let r2 = UInt8(clamping: Int((r2Val * 255.0).rounded()))

        var buttons: UInt32 = 0
        var keys = Set<String>()

        if gp.buttonA.isPressed { buttons |= UInt32(CB_BTN_CROSS); keys.insert("cross") }
        if gp.buttonB.isPressed { buttons |= UInt32(CB_BTN_CIRCLE); keys.insert("circle") }
        if gp.buttonX.isPressed { buttons |= UInt32(CB_BTN_SQUARE); keys.insert("square") }
        if gp.buttonY.isPressed { buttons |= UInt32(CB_BTN_TRIANGLE); keys.insert("triangle") }
        if gp.leftShoulder.isPressed { buttons |= UInt32(CB_BTN_L1); keys.insert("l1") }
        if gp.rightShoulder.isPressed { buttons |= UInt32(CB_BTN_R1); keys.insert("r1") }
        if gp.leftThumbstickButton?.isPressed == true { buttons |= UInt32(CB_BTN_L3); keys.insert("l3") }
        if gp.rightThumbstickButton?.isPressed == true { buttons |= UInt32(CB_BTN_R3); keys.insert("r3") }
        if gp.dpad.up.isPressed { buttons |= UInt32(CB_BTN_DPAD_UP); keys.insert("dpad_up") }
        if gp.dpad.down.isPressed { buttons |= UInt32(CB_BTN_DPAD_DOWN); keys.insert("dpad_down") }
        if gp.dpad.left.isPressed { buttons |= UInt32(CB_BTN_DPAD_LEFT); keys.insert("dpad_left") }
        if gp.dpad.right.isPressed { buttons |= UInt32(CB_BTN_DPAD_RIGHT); keys.insert("dpad_right") }
        if gp.buttonMenu.isPressed { buttons |= UInt32(CB_BTN_OPTIONS); keys.insert("options") }

        if let dualSense = gp as? GCDualSenseGamepad {
            if dualSense.touchpadButton.isPressed {
                buttons |= UInt32(CB_BTN_TOUCHPAD)
                keys.insert("touchpad")
            }
        }

        if r2 > 0 { keys.insert("r2") }
        if l2 > 0 { keys.insert("l2") }

        let sharePressed = gp.buttonOptions?.isPressed ?? false
        let shareEdge: Bool = lock.withLock {
            let edge = sharePressed && !prevSharePressed
            prevSharePressed = sharePressed
            return edge
        }

        let isActive = (buttons != 0) || (l2 > 8) || (r2 > 8)
            || abs(Int(lx)) > 2600 || abs(Int(ly)) > 2600
            || abs(Int(rx)) > 2600 || abs(Int(ry)) > 2600

        let name = controller.vendorName ?? controller.productCategory
        return PhysicalGamepadState(
            connected: true,
            controllerName: name,
            isActive: isActive,
            buttons: buttons,
            l2State: l2,
            r2State: r2,
            leftX: lx,
            leftY: ly,
            rightX: rx,
            rightY: ry,
            activeKeyNames: keys,
            shareJustPressed: shareEdge
        )
    }
}
