import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers

/// Ultra-fast (<1ms) native CoreGraphics Computer Vision telemetry extracted every frame at 30–60 FPS.
/// Feeds crisp structured text state into local 4-bit d1-omni-600M (avoiding the 155ms ViT bottleneck)
/// while background async vision updates high-level scene semantics!
public struct FastCVTelemetry: Codable, Equatable, Sendable {
    /// Lateral GPS route offset on the bottom-left minimap: -1.0 (hard left) ... 0.0 (straight) ... +1.0 (hard right).
    public let gpsOffset: Double
    /// Confidence (0.0...1.0) that a yellow/purple GPS route line was detected ahead on the minimap.
    public let gpsConfidence: Double
    /// True if red+blue flashing police pixels are detected on the minimap.
    public let policeAlert: Bool
    /// Ratio (0.0...1.0) of saturated red pixels in the center HUD (for L/R lockpick red sweet-spot).
    public let redGlowRatio: Double
    /// Normalized 64x36 frame-to-frame pixel difference.
    public let pixelDiff: Double

    public var gpsDirectionWord: String {
        guard gpsConfidence >= 0.08 else { return "none" }
        if gpsOffset <= -0.35 { return "hard_left" }
        if gpsOffset <= -0.12 { return "slight_left" }
        if gpsOffset >= 0.35 { return "hard_right" }
        if gpsOffset >= 0.12 { return "slight_right" }
        return "straight"
    }

    public func compactStateLine(scene: String, stuckSeconds: Double, shortGoal: String) -> String {
        let off = String(format: "%.2f", gpsOffset)
        let diff = String(format: "%.3f", pixelDiff)
        let stuck = String(format: "%.1f", stuckSeconds)
        return "scene=\(scene) gps=\(gpsDirectionWord)(\(off)) police=\(policeAlert ? 1 : 0) red_glow=\(redGlowRatio > 0.04 ? 1 : 0) diff=\(diff) stuck_s=\(stuck) goal=\(shortGoal)"
    }
}

/// Local computed telemetry injected as JSON text into Jev (`gemini-decision-2`)
/// so the fast classifier immediately knows if the car/player is stuck or moving.
public struct DrivingTelemetry: Codable, Equatable, Sendable {
    public let lastThrottle: String
    public let lastSteer: String
    public let pixelDiff: Double
    public let pixelDiffLowSeconds: Double
    public let watchdogActive: Bool

    public init(
        lastThrottle: String = "none",
        lastSteer: String = "straight",
        pixelDiff: Double = 0.0,
        pixelDiffLowSeconds: Double = 0.0,
        watchdogActive: Bool = false
    ) {
        self.lastThrottle = lastThrottle
        self.lastSteer = lastSteer
        self.pixelDiff = pixelDiff
        self.pixelDiffLowSeconds = pixelDiffLowSeconds
        self.watchdogActive = watchdogActive
    }

    public var compactJSONString: String {
        let roundedDiff = (pixelDiff * 1000).rounded() / 1000
        let roundedLow = (pixelDiffLowSeconds * 10).rounded() / 10
        return """
        {"last_throttle":"\(lastThrottle)","last_steer":"\(lastSteer)","pixel_diff":\(roundedDiff),"pixel_diff_low_seconds":\(roundedLow),"watchdog_active":\(watchdogActive)}
        """
    }
}

/// Hardcoded local unstuck override command emitted by `StuckWatchdog`.
public struct UnstuckCommand: Equatable, Sendable {
    public let l2State: UInt8
    public let r2State: UInt8
    public let leftX: Int16
    public let leftY: Int16
    public let remainingSeconds: Double
    public let reason: String

    public init(
        l2State: UInt8,
        r2State: UInt8,
        leftX: Int16,
        leftY: Int16,
        remainingSeconds: Double,
        reason: String
    ) {
        self.l2State = l2State
        self.r2State = r2State
        self.leftX = leftX
        self.leftY = leftY
        self.remainingSeconds = remainingSeconds
        self.reason = reason
    }
}

/// Local pixel-diff Stuck Watchdog.
/// If throttle/movement is active while the screen barely changes for >= 1.5s,
/// immediately overrides AI with: release gas -> reverse 0.85s + full steering lock -> hand back control.
public struct StuckWatchdog: Sendable {
    public let pixelDiffThreshold: Double
    public let triggerSeconds: Double
    public let reverseDuration: Double

    public private(set) var lowDiffSeconds: Double = 0.0
    public private(set) var isUnstuckActive: Bool = false
    public private(set) var unstuckRemainingSeconds: Double = 0.0
    public private(set) var lastPixelDiff: Double = 0.0
    private var nextSteerSign: Int16 = -1 // Alternates full-left (-32000) and full-right (+32000)

    public init(
        pixelDiffThreshold: Double = 0.016,
        triggerSeconds: Double = 1.5,
        reverseDuration: Double = 0.85
    ) {
        self.pixelDiffThreshold = pixelDiffThreshold
        self.triggerSeconds = triggerSeconds
        self.reverseDuration = reverseDuration
    }

    public mutating func reset() {
        lowDiffSeconds = 0.0
        isUnstuckActive = false
        unstuckRemainingSeconds = 0.0
    }

    /// Updates watchdog state and returns a hardcoded `UnstuckCommand` whenever an unstuck override is active.
    public mutating func update(
        dt: Double,
        pixelDiff: Double,
        isCommandingMovement: Bool,
        obstacleBlocked: Bool = false
    ) -> UnstuckCommand? {
        let clampedDt = max(0.0, min(dt, 1.5))
        lastPixelDiff = pixelDiff

        if isUnstuckActive {
            unstuckRemainingSeconds -= clampedDt
            if unstuckRemainingSeconds <= 0 {
                isUnstuckActive = false
                unstuckRemainingSeconds = 0
                lowDiffSeconds = 0
                return nil
            }
            let steerValue: Int16 = nextSteerSign * 32000
            let dirLabel = steerValue < 0 ? "左打死" : "右打死"
            return UnstuckCommand(
                l2State: 255,
                r2State: 0,
                leftX: steerValue,
                leftY: 22000, // Also pulls back on-foot if stuck walking into a wall
                remainingSeconds: unstuckRemainingSeconds,
                reason: "Watchdog 脫困：鬆油門 + 倒車 + 方向盤\(dirLabel)（剩餘 \(String(format: "%.2f", unstuckRemainingSeconds))s）"
            )
        }

        guard isCommandingMovement else {
            lowDiffSeconds = max(0, lowDiffSeconds - clampedDt * 2.0)
            return nil
        }

        if pixelDiff < pixelDiffThreshold {
            lowDiffSeconds += clampedDt
        } else if obstacleBlocked {
            // Even if camera is slightly shaking against a bumper, obstacleBlocked speeds up trigger
            lowDiffSeconds += clampedDt * 1.25
        } else {
            lowDiffSeconds = 0.0
        }

        if lowDiffSeconds >= triggerSeconds {
            isUnstuckActive = true
            unstuckRemainingSeconds = reverseDuration
            nextSteerSign = (nextSteerSign < 0) ? 1 : -1
            let steerValue: Int16 = nextSteerSign * 32000
            let dirLabel = steerValue < 0 ? "左打死" : "右打死"
            return UnstuckCommand(
                l2State: 255,
                r2State: 0,
                leftX: steerValue,
                leftY: 22000,
                remainingSeconds: unstuckRemainingSeconds,
                reason: "Watchdog 觸發（畫面卡住 \(String(format: "%.1f", lowDiffSeconds))s）→ 鬆油門倒車 + \(dirLabel)"
            )
        }

        return nil
    }
}

/// Pure-Swift analog controller mapping + Cornering Throttle Cap physics guard.
public enum DrivingPhysicsGuard {
    /// Analog throttle cap during hard turns (30%–50% of 255 -> 108 ≈ 42%) so GTA vehicles don't understeer into walls.
    public static let hardTurnMaxR2: UInt8 = 108
    public static let slightTurnMaxR2: UInt8 = 215

    public struct AnalogControllerOutput: Codable, Equatable, Sendable {
        public let r2State: UInt8
        public let l2State: UInt8
        public let leftX: Int16
        public let leftY: Int16
        public let rightX: Int16
        public let rightY: Int16
        public let buttons: [String]
        public let pulseTimeout: Double
        public let corneringCapped: Bool

        public init(
            r2State: UInt8,
            l2State: UInt8,
            leftX: Int16,
            leftY: Int16,
            rightX: Int16,
            rightY: Int16,
            buttons: [String],
            pulseTimeout: Double,
            corneringCapped: Bool
        ) {
            self.r2State = r2State
            self.l2State = l2State
            self.leftX = leftX
            self.leftY = leftY
            self.rightX = rightX
            self.rightY = rightY
            self.buttons = buttons
            self.pulseTimeout = pulseTimeout
            self.corneringCapped = corneringCapped
        }
    }

    public static func computeOutput(
        scene: String,
        throttle: String,
        steer: String,
        obstacle: String,
        button: String
    ) -> AnalogControllerOutput {
        var r2: UInt8 = 0
        var l2: UInt8 = 0
        var lx: Int16 = 0
        var ly: Int16 = 0
        var rx: Int16 = 0
        let ry: Int16 = 0
        var buttons: [String] = []
        var pulseTimeout: Double = 0.28
        var corneringCapped = false

        // 1. Handle cracking minigame & special buttons first
        if button != "none" {
            buttons.append(button)
        }

        if scene == "cracking_minigame" {
            // NEVER press triangle/circle during lockpicking (it aborts the car-door / safe unlock animation!)
            buttons.removeAll { $0 == "triangle" || $0 == "circle" }
            if steer == "l_sweep_cw" || steer == "l_hold_here" {
                buttons.append(steer)
            }
            return AnalogControllerOutput(
                r2State: 0, l2State: 0,
                leftX: 0, leftY: 0, rightX: 0, rightY: 0,
                buttons: buttons,
                pulseTimeout: 0.60,
                corneringCapped: false
            )
        }

        if scene == "menu_or_cutscene" {
            // In menus, allow D-pad/stick navigation via steer + button tap
            if steer == "slight_left" || steer == "hard_left" { buttons.append("move_left") }
            if steer == "slight_right" || steer == "hard_right" { buttons.append("move_right") }
            if throttle == "full_gas" || throttle == "cruise_half" { buttons.append("move_forward") }
            if throttle == "reverse" { buttons.append("move_back") }
            return AnalogControllerOutput(
                r2State: 0, l2State: 0,
                leftX: 0, leftY: 0, rightX: 0, rightY: 0,
                buttons: buttons,
                pulseTimeout: 0.18,
                corneringCapped: false
            )
        }

        // 2. Lateral Steering (Left Stick X) + Driving Camera Alignment (Right Stick X)
        switch steer {
        case "slight_left":
            lx = -13500
            if scene == "driving" { rx = -5200 }
        case "hard_left":
            lx = -30500
            if scene == "driving" { rx = -11500 }
        case "slight_right":
            lx = 13500
            if scene == "driving" { rx = 5200 }
        case "hard_right":
            lx = 30500
            if scene == "driving" { rx = 11500 }
        case "camera_left":
            rx = -26000
        case "camera_right":
            rx = 26000
        default:
            lx = 0
        }

        // 3. Longitudinal Control (Driving vs On-Foot / Combat)
        if scene == "driving" {
            // Safety guard: never press triangle (exit vehicle) while actively throttling forward in a moving car
            if throttle == "full_gas" || throttle == "cruise_half" {
                buttons.removeAll { $0 == "triangle" }
            }

            // Prevent d1 reverse bias unless actually blocked_wall
            let effectiveThrottle = (throttle == "reverse" && obstacle != "blocked_wall") ? "cruise_half" : throttle
            switch effectiveThrottle {
            case "full_gas":
                r2 = 255
                pulseTimeout = 0.28
            case "cruise_half":
                r2 = 128
                pulseTimeout = 0.30
            case "tap_brake":
                r2 = 0
                l2 = 170
                pulseTimeout = 0.20
            case "reverse":
                r2 = 0
                l2 = 255
                pulseTimeout = 0.35
            default:
                r2 = 0
                l2 = 0
                pulseTimeout = 0.22
            }

            // Gentle obstacle protection: avoid slamming full 100% brake/reverse on false-positive depth spikes.
            // Only apply moderate braking (l2=110) if blocked_wall is flagged while pressing gas; full reverse only when throttle=="reverse".
            if obstacle == "blocked_wall" && r2 > 0 {
                r2 = 0
                l2 = 110
                pulseTimeout = 0.22
            }

            // Cornering Throttle Cap: never enter a hard turn at full throttle!
            if (steer == "hard_left" || steer == "hard_right") && r2 > hardTurnMaxR2 {
                r2 = hardTurnMaxR2
                corneringCapped = true
            } else if (steer == "slight_left" || steer == "slight_right") && r2 > slightTurnMaxR2 {
                r2 = slightTurnMaxR2
                corneringCapped = true
            }

            // Veering off road: also trim throttle to keep control
            if obstacle == "veering_off_road" && r2 > 130 {
                r2 = 130
                corneringCapped = true
            }
        } else {
            // On foot / combat
            switch throttle {
            case "full_gas":
                ly = -30500
                buttons.append("cross") // GTA 6 Run/Sprint (NEVER L3 stealth crouch during normal exploration!)
                pulseTimeout = 0.32
            case "cruise_half":
                ly = -26500
                buttons.append("cross") // Default brisk jog/run on foot
                pulseTimeout = 0.30
            case "tap_brake":
                ly = 0
                pulseTimeout = 0.18
            case "reverse":
                ly = 28000
                pulseTimeout = 0.30
            default:
                // On-foot default: walk steadily forward when not blocked (prevents freezing when 600M picks throttle="none")
                if scene == "on_foot" && obstacle != "blocked_wall" && button == "none" {
                    ly = -24500
                    pulseTimeout = 0.28
                } else {
                    ly = 0
                    pulseTimeout = 0.22
                }
            }

            if scene == "combat" && button == "aim_shoot" {
                l2 = 255
                r2 = 255
                buttons.removeAll { $0 == "aim_shoot" }
                pulseTimeout = 0.26
            }
        }

        return AnalogControllerOutput(
            r2State: r2,
            l2State: l2,
            leftX: lx,
            leftY: ly,
            rightX: rx,
            rightY: ry,
            buttons: buttons,
            pulseTimeout: pulseTimeout,
            corneringCapped: corneringCapped
        )
    }
}

/// Zero-copy CV telemetry computed directly on VideoToolbox's `CVPixelBuffer` (kCVPixelFormatType_32BGRA)
/// in <0.15ms at 30–60 FPS — NO CIImage, NO CGImage, NO JPEG screenshot overhead!
/// Compact 60Hz structural obstacle footprint (pillars, walls, fences, curbs) stored on `DirectCVFrame`.
public struct CVNearbyObstacle: Codable, Equatable, Sendable, Identifiable {
    public var id: String { "\(source)_\(Int((x * 1000).rounded()))_\(Int((y * 1000).rounded()))" }
    public let x: Double
    public let y: Double
    public let w: Double
    public let h: Double
    public let distM: Double
    public let lateralM: Double
    public let source: String
    public let threat: Int

    public init(x: Double, y: Double, w: Double, h: Double, distM: Double, lateralM: Double, source: String, threat: Int) {
        self.x = x; self.y = y; self.w = w; self.h = h
        self.distM = distM; self.lateralM = lateralM
        self.source = source; self.threat = threat
    }
}

public struct DirectCVFrame: Codable, Equatable, Sendable {
    public let timestamp: TimeInterval
    public let width: Int
    public let height: Int
    public let gpsDetected: Bool
    public let nearOffset: Double
    public let farOffset: Double
    public let curvature: Double
    public let policeAlert: Bool
    public let redGlowRatio: Double
    public let pixelDiff: Double
    public let forwardLeftOpen: Double    // 0.0 (blocked/cluttered) ... 1.0 (open)
    public let forwardCenterOpen: Double
    public let forwardRightOpen: Double
    public let avgBrightness: Double
    public let skyRatio: Double           // 0.0 (indoor/tunnel) ... 1.0 (wide sky/flying)
    public let damageVignette: Double     // 0.0 (safe) ... 1.0 (red gunfire damage border)
    public let isSlowMoDesaturated: Bool  // True when GTA Focus slow-motion desaturates the frame
    public let lateralFlow: Double        // -1.0 (world shifting left / turning right) ... +1.0 (turning left)
    public let squarePinkRatio: Double    // PlayStation □ Square QTE prompt pink/magenta pulse ratio in center HUD
    public let topLeftHealthPct: Int      // Top-left health bar fill estimate (-1 = HUD hidden, 0..100)
    public let topLeftHealthBars: Int     // Quantized GTA 6 HP bars (-1 = HUD hidden, 0..3 max 3 bars)
    public let topLeftHealthMaxBars: Int  // Detected max HP bar slots (2 or 3, capped at 3)
    public let topLeftHealthBarsFloat: Double // Continuous bar fill (-1.0 = hidden, 0.0..3.0)
    public let topLeftHealthCritical: Bool    // True when in critical red-flashing low HP state
    public let topLeftStaminaPct: Int     // Top-left stamina/energy bar fill estimate (0..100)
    public let topRightWantedStars: Int   // Top-right police wanted stars estimate (0..5)
    public let edgeThreatDirection: String // "none" | "left" | "right" | "top" | "bottom" | "all_red" | "police_edge"
    public let edgePoliceFlash: Bool      // Red+blue police light reflection along screen borders
    // Minimap red/blue police vision-cone / search-zone spatial telemetry (60Hz zero-copy HSV)
    public let policeZoneRatio: Double    // 0.0..1.0 fraction of minimap covered by red/blue police cones
    public let policeCentroidX: Double    // -1.0 (left) .. +1.0 (right) center of red/blue police zone
    public let policeCentroidY: Double    // -1.0 (ahead/top) .. +1.0 (behind/bottom)
    public let policeEscapeSteerX: Double // -1.0 (flee hard left) .. +1.0 (flee hard right) away from red/blue zone
    // Top Compass visual gyroscope + calibrated Bottom-Left Minimap Road & Store telemetry + Spin-in-Place descriptors
    public let compassYawDelta: Double    // Instantaneous horizontal shift of top compass bar (-1.0..+1.0; + = turning right)
    public let minimapRoadLeft: Double    // 0.0..1.0 road-surface fraction in forward-left minimap sector
    public let minimapRoadCenter: Double  // 0.0..1.0 road-surface fraction in forward-center minimap sector
    public let minimapRoadRight: Double   // 0.0..1.0 road-surface fraction in forward-right minimap sector
    public let minimapRoadSteerX: Double  // -1.0 (road bends left) .. +1.0 (road bends right)
    public let minimapStoreCount: Int     // Visible purple/pink/yellow shop/POI blips on minimap
    public let nearestStoreSteerX: Double // -1.0..+1.0 bearing toward nearest minimap store blip
    public let lumaDescriptor: [UInt8]    // 16x12 (192B) downsampled world appearance descriptor for Visual Loop Closure
    public let minimapPatch: [UInt8]      // 8x8 (64B) minimap center patch for spatial translation vs. spinning check
    // CV03 v2.0: Wanted Star Color + 5 Heat Red-Circles + Minimap Red Zone (<0.15ms zero-copy)
    public let wantedStarState: WantedStarState
    public let heatFlags: HeatFlags
    public let inMinimapRedZone: Bool
    // 60Hz Zero-Copy Minimap (N) North-Badge Compass Heading (0°=N, 90°=E, 180°=S, 270°=W; -1 = unseen)
    public let compassHeadingDeg: Double
    public let compassCardinal: String
    public let compassCardinalX: Double
    // 60Hz Offline-Calibrated Pure Pursuit (connected minimap BFS) + Stanley CTE + Arrow Heading + Miami Drivable Asphalt Road Mask
    public let purePursuitDetected: Bool
    public let purePursuitSteer: Double       // -1.0 (left) .. +1.0 (right) along connected teal path
    public let purePursuitHeadingDeg: Double  // -180..+180 deg relative to car nose (|deg|>=125 -> U-turn!)
    public let purePursuitCteM: Double        // Signed Cross-Track Error in meters (+ = route RIGHT of car)
    public let purePursuitTangentDeg: Double  // Local route tangent heading relative to car nose
    public let purePursuitCurvatureDeg: Double // Upcoming bend angle (near->far->horizon) for pre-corner braking
    public let purePursuitArrowDeg: Double    // Minimap player triangle arrow heading (-180..+180 deg, 0=UP)
    public let purePursuitArrowDetected: Bool // True whenever minimap player arrow is detected (even without GPS!)
    public let purePursuitLookaheadM: Double  // Lookahead distance along route in meters
    public let roadOpenL: Double              // 0..1 lower-band smooth asphalt fraction (left)
    public let roadOpenC: Double              // 0..1 lower-band smooth asphalt fraction (ahead of hood)
    public let roadOpenR: Double              // 0..1 lower-band smooth asphalt fraction (right)
    // 60Hz FSD Lane Corridor Aiming + Structural Nearby Obstacles (feeds unchanged S0 & live HUD overlay!)
    public let laneDetected: Bool
    public let laneAimX: Double
    public let laneAimOffset: Double
    public let laneConfidence: Double
    public let laneLeftBands: [Double]
    public let laneRightBands: [Double]
    public let laneCenterBands: [Double]
    public let obstacleAvoidShift: Double
    public let cvObstacles: [CVNearbyObstacle]
    // Ordered ego-car-frame BEV GPS polyline from minimap (latM = +right, distM = +ahead)
    public let purePursuitBevLatM: [Double]
    public let purePursuitBevDistM: [Double]
    // Top Compass Bar 60Hz Early Police Direction & Objective Bearing Telemetry
    public let topCompassPoliceDetected: Bool
    public let topCompassPoliceOffsetX: Double
    public let topCompassPoliceRatio: Double
    public let topCompassWaypointDetected: Bool
    public let topCompassWaypointOffsetX: Double
    // 16x16 Ego-Aligned Minimap Road & Map Occupancy Grid for Unified BEV (0=offroad/wall, 1=road, 2=gps, 3=police, 4=shop)
    public let minimapBevGrid: [UInt8]

    public init(
        timestamp: TimeInterval,
        width: Int,
        height: Int,
        gpsDetected: Bool,
        nearOffset: Double,
        farOffset: Double,
        curvature: Double,
        policeAlert: Bool,
        redGlowRatio: Double,
        pixelDiff: Double,
        forwardLeftOpen: Double,
        forwardCenterOpen: Double,
        forwardRightOpen: Double,
        avgBrightness: Double,
        skyRatio: Double = 0.25,
        damageVignette: Double = 0.0,
        isSlowMoDesaturated: Bool = false,
        lateralFlow: Double = 0.0,
        squarePinkRatio: Double = 0.0,
        topLeftHealthPct: Int = -1,
        topLeftHealthBars: Int = -1,
        topLeftHealthMaxBars: Int = 2,
        topLeftHealthBarsFloat: Double = -1.0,
        topLeftHealthCritical: Bool = false,
        topLeftStaminaPct: Int = 100,
        topRightWantedStars: Int = 0,
        edgeThreatDirection: String = "none",
        edgePoliceFlash: Bool = false,
        policeZoneRatio: Double = 0.0,
        policeCentroidX: Double = 0.0,
        policeCentroidY: Double = 0.0,
        policeEscapeSteerX: Double = 0.0,
        compassYawDelta: Double = 0.0,
        minimapRoadLeft: Double = 0.33,
        minimapRoadCenter: Double = 0.33,
        minimapRoadRight: Double = 0.33,
        minimapRoadSteerX: Double = 0.0,
        minimapStoreCount: Int = 0,
        nearestStoreSteerX: Double = 0.0,
        lumaDescriptor: [UInt8] = [],
        minimapPatch: [UInt8] = [],
        wantedStarState: WantedStarState = .none,
        heatFlags: HeatFlags = .none,
        inMinimapRedZone: Bool = false,
        compassHeadingDeg: Double = -1.0,
        compassCardinal: String = "",
        compassCardinalX: Double = 0.5,
        purePursuitDetected: Bool = false,
        purePursuitSteer: Double = 0.0,
        purePursuitHeadingDeg: Double = 0.0,
        purePursuitCteM: Double = 0.0,
        purePursuitTangentDeg: Double = 0.0,
        purePursuitCurvatureDeg: Double = 0.0,
        purePursuitArrowDeg: Double = 0.0,
        purePursuitArrowDetected: Bool = false,
        purePursuitLookaheadM: Double = 10.5,
        roadOpenL: Double = 0.35,
        roadOpenC: Double = 0.35,
        roadOpenR: Double = 0.35,
        laneDetected: Bool = false,
        laneAimX: Double = 0.50,
        laneAimOffset: Double = 0.0,
        laneConfidence: Double = 0.0,
        laneLeftBands: [Double] = [],
        laneRightBands: [Double] = [],
        laneCenterBands: [Double] = [],
        obstacleAvoidShift: Double = 0.0,
        cvObstacles: [CVNearbyObstacle] = [],
        purePursuitBevLatM: [Double] = [],
        purePursuitBevDistM: [Double] = [],
        topCompassPoliceDetected: Bool = false,
        topCompassPoliceOffsetX: Double = 0.0,
        topCompassPoliceRatio: Double = 0.0,
        topCompassWaypointDetected: Bool = false,
        topCompassWaypointOffsetX: Double = 0.0,
        minimapBevGrid: [UInt8] = []
    ) {
        self.timestamp = timestamp
        self.width = width
        self.height = height
        self.gpsDetected = gpsDetected
        self.nearOffset = nearOffset
        self.farOffset = farOffset
        self.curvature = curvature
        self.policeAlert = policeAlert
        self.redGlowRatio = redGlowRatio
        self.pixelDiff = pixelDiff
        self.forwardLeftOpen = forwardLeftOpen
        self.forwardCenterOpen = forwardCenterOpen
        self.forwardRightOpen = forwardRightOpen
        self.avgBrightness = avgBrightness
        self.skyRatio = skyRatio
        self.damageVignette = damageVignette
        self.isSlowMoDesaturated = isSlowMoDesaturated
        self.lateralFlow = lateralFlow
        self.squarePinkRatio = squarePinkRatio
        self.topLeftHealthPct = topLeftHealthPct
        self.topLeftHealthBars = topLeftHealthBars
        self.topLeftHealthMaxBars = topLeftHealthMaxBars
        self.topLeftHealthBarsFloat = topLeftHealthBarsFloat
        self.topLeftHealthCritical = topLeftHealthCritical
        self.topLeftStaminaPct = topLeftStaminaPct
        self.topRightWantedStars = topRightWantedStars
        self.edgeThreatDirection = edgeThreatDirection
        self.edgePoliceFlash = edgePoliceFlash
        self.policeZoneRatio = policeZoneRatio
        self.policeCentroidX = policeCentroidX
        self.policeCentroidY = policeCentroidY
        self.policeEscapeSteerX = policeEscapeSteerX
        self.compassYawDelta = compassYawDelta
        self.minimapRoadLeft = minimapRoadLeft
        self.minimapRoadCenter = minimapRoadCenter
        self.minimapRoadRight = minimapRoadRight
        self.minimapRoadSteerX = minimapRoadSteerX
        self.minimapStoreCount = minimapStoreCount
        self.nearestStoreSteerX = nearestStoreSteerX
        self.lumaDescriptor = lumaDescriptor
        self.minimapPatch = minimapPatch
        self.wantedStarState = wantedStarState
        self.heatFlags = heatFlags
        self.inMinimapRedZone = inMinimapRedZone
        self.compassHeadingDeg = compassHeadingDeg
        self.compassCardinal = compassCardinal
        self.compassCardinalX = compassCardinalX
        self.purePursuitDetected = purePursuitDetected
        self.purePursuitSteer = purePursuitSteer
        self.purePursuitHeadingDeg = purePursuitHeadingDeg
        self.purePursuitCteM = purePursuitCteM
        self.purePursuitTangentDeg = purePursuitTangentDeg
        self.purePursuitCurvatureDeg = purePursuitCurvatureDeg
        self.purePursuitArrowDeg = purePursuitArrowDeg
        self.purePursuitArrowDetected = purePursuitArrowDetected
        self.purePursuitLookaheadM = purePursuitLookaheadM
        self.roadOpenL = roadOpenL
        self.roadOpenC = roadOpenC
        self.roadOpenR = roadOpenR
        self.laneDetected = laneDetected
        self.laneAimX = laneAimX
        self.laneAimOffset = laneAimOffset
        self.laneConfidence = laneConfidence
        self.laneLeftBands = laneLeftBands
        self.laneRightBands = laneRightBands
        self.laneCenterBands = laneCenterBands
        self.obstacleAvoidShift = obstacleAvoidShift
        self.cvObstacles = cvObstacles
        self.purePursuitBevLatM = purePursuitBevLatM
        self.purePursuitBevDistM = purePursuitBevDistM
        self.topCompassPoliceDetected = topCompassPoliceDetected
        self.topCompassPoliceOffsetX = topCompassPoliceOffsetX
        self.topCompassPoliceRatio = topCompassPoliceRatio
        self.topCompassWaypointDetected = topCompassWaypointDetected
        self.topCompassWaypointOffsetX = topCompassWaypointOffsetX
        self.minimapBevGrid = minimapBevGrid
    }

    public static let empty = DirectCVFrame(
        timestamp: 0, width: 0, height: 0,
        gpsDetected: false, nearOffset: 0, farOffset: 0, curvature: 0,
        policeAlert: false, redGlowRatio: 0, pixelDiff: 0.1,
        forwardLeftOpen: 1, forwardCenterOpen: 1, forwardRightOpen: 1, avgBrightness: 0.5,
        skyRatio: 0.25, damageVignette: 0.0, isSlowMoDesaturated: false, lateralFlow: 0.0,
        squarePinkRatio: 0.0
    )

    public var bestOpenDirection: String {
        if forwardCenterOpen >= 0.55 { return "center" }
        if forwardLeftOpen > forwardRightOpen + 0.08 { return "left" }
        if forwardRightOpen > forwardLeftOpen + 0.08 { return "right" }
        return "blocked"
    }

    public var gpsWord: String {
        guard gpsDetected else { return "none" }
        if nearOffset <= -0.35 { return "hard_left" }
        if nearOffset <= -0.12 { return "slight_left" }
        if nearOffset >= 0.35 { return "hard_right" }
        if nearOffset >= 0.12 { return "slight_right" }
        return "straight"
    }

    public func richCVText(scene: String, stuckSeconds: Double, shortGoal: String) -> String {
        let off = String(format: "%.2f", nearOffset)
        let curv = String(format: "%.2f", curvature)
        let diff = String(format: "%.3f", pixelDiff)
        let stuck = String(format: "%.1f", stuckSeconds)
        let bright = String(format: "%.2f", avgBrightness)
        return "scene=\(scene) gps=\(gpsWord)(\(off),curv=\(curv)) road_open=\(bestOpenDirection)(L:\(Int(forwardLeftOpen*100))%,C:\(Int(forwardCenterOpen*100))%,R:\(Int(forwardRightOpen*100))%) police=\(policeAlert ? 1 : 0) red_glow=\(redGlowRatio > 0.04 ? 1 : 0) diff=\(diff) stuck_s=\(stuck) bright=\(bright) goal=\(shortGoal)"
    }
}

/// Real-time HSV Color-Mask + Multi-Band Lookahead + PID Steering Controller
/// (ported from classic pygta5 / Alzaib OpenCV+PID architecture into zero-copy native Swift at 60 FPS).
public struct MinimapPIDOutput: Codable, Equatable, Sendable {
    public let gpsDetected: Bool
    public let nearOffset: Double      // -1.0 (left) ... +1.0 (right) just ahead of car
    public let farOffset: Double       // -1.0 (left) ... +1.0 (right) lookahead for upcoming corners
    public let curvature: Double       // |farOffset - nearOffset| -> predicts sharp turn ahead!
    public let pidSteer: Double        // -1.0 ... +1.0 smooth PID steering command
    public let r2Throttle: UInt8       // curvature-aware analog throttle
    public let l2Brake: UInt8          // corner-entry braking if curvature is extreme
    public let leftX: Int16            // direct DualSense analog stick X
    public let policeAlert: Bool
}

public struct MinimapHSVPIDController: Sendable {
    public var kp: Double = 0.88
    public var ki: Double = 0.04
    public var kd: Double = 0.24

    private var integral: Double = 0.0
    private var previousError: Double = 0.0

    public init(kp: Double = 0.88, ki: Double = 0.04, kd: Double = 0.24) {
        self.kp = kp
        self.ki = ki
        self.kd = kd
    }

    public mutating func reset() {
        integral = 0.0
        previousError = 0.0
    }

    /// Converts 8-bit RGB (0...255) to HSV: h in [0, 360), s in [0, 1], v in [0, 1].
    public static func rgbToHSV(r: Int, g: Int, b: Int) -> (h: Double, s: Double, v: Double) {
        let rf = Double(r) / 255.0
        let gf = Double(g) / 255.0
        let bf = Double(b) / 255.0
        let maxC = max(rf, max(gf, bf))
        let minC = min(rf, min(gf, bf))
        let delta = maxC - minC

        let v = maxC
        let s = maxC > 0.0001 ? (delta / maxC) : 0.0

        var h = 0.0
        if delta > 0.0001 {
            if maxC == rf {
                h = 60.0 * (((gf - bf) / delta).truncatingRemainder(dividingBy: 6.0))
            } else if maxC == gf {
                h = 60.0 * (((bf - rf) / delta) + 2.0)
            } else {
                h = 60.0 * (((rf - gf) / delta) + 4.0)
            }
            if h < 0 { h += 360.0 }
        }
        return (h, s, v)
    }

    /// Matches GTA VI minimap GPS route colors in HSV space (calibrated from PS5 Slim Vice City gameplay):
    /// - Green / Mint-Green / Cyan-Turquoise GTA 6 GPS waypoint route: H in [95, 205], S >= 0.38, V >= 0.55
    /// - Yellow/Gold mission route: H in [36, 68], S >= 0.45, V >= 0.58
    /// - Purple/Magenta custom waypoint: H in [265, 325], S >= 0.35, V >= 0.45
    public static func isGTAGPSRouteHSV(h: Double, s: Double, v: Double) -> Bool {
        let isGreenCyanGTA6Route = (h >= 95.0 && h <= 205.0) && s >= 0.38 && v >= 0.55
        let isYellowRoute = (h >= 36.0 && h <= 68.0) && s >= 0.45 && v >= 0.58
        let isPurpleWaypoint = (h >= 265.0 && h <= 325.0) && s >= 0.35 && v >= 0.45
        return isGreenCyanGTA6Route || isYellowRoute || isPurpleWaypoint
    }

    /// Zero-copy PID step driven directly by `DirectCVFrame` (<0.01ms, zero CGImage overhead!).
    public mutating func step(cv: DirectCVFrame, dt: Double = 0.033) -> MinimapPIDOutput {
        guard cv.gpsDetected else {
            integral *= 0.85
            previousError *= 0.85
            // Even without GPS, use 3-zone forward free-space detector to gently steer around obstacles!
            let avoidSteer: Double
            if cv.bestOpenDirection == "left" {
                avoidSteer = -0.45
            } else if cv.bestOpenDirection == "right" {
                avoidSteer = 0.45
            } else {
                avoidSteer = 0.0
            }
            let lx = Int16((avoidSteer * 30000.0).rounded())
            let r2: UInt8 = cv.bestOpenDirection == "blocked" ? 0 : (abs(avoidSteer) > 0.1 ? 120 : 155)
            let l2: UInt8 = cv.bestOpenDirection == "blocked" ? 160 : 0
            return MinimapPIDOutput(
                gpsDetected: false,
                nearOffset: 0,
                farOffset: 0,
                curvature: 0,
                pidSteer: avoidSteer,
                r2Throttle: r2,
                l2Brake: l2,
                leftX: lx,
                policeAlert: cv.policeAlert
            )
        }

        let error = cv.nearOffset * 0.65 + cv.farOffset * 0.35
        let clampedDt = max(0.01, min(0.25, dt))
        integral = max(-0.5, min(0.5, integral + error * clampedDt))
        let derivative = (error - previousError) / clampedDt
        previousError = error

        let rawPID = kp * error + ki * integral + kd * max(-2.0, min(2.0, derivative))
        let pidSteer = max(-1.0, min(1.0, rawPID))
        let leftX = Int16((pidSteer * 31000.0).rounded())

        let absSteer = abs(pidSteer)
        let r2: UInt8
        let l2: UInt8
        if absSteer >= 0.75 || cv.curvature >= 0.55 {
            r2 = 95
            l2 = cv.curvature >= 0.70 ? 90 : 0
        } else if absSteer >= 0.35 || cv.curvature >= 0.30 {
            r2 = 145
            l2 = 0
        } else {
            r2 = 235
            l2 = 0
        }

        return MinimapPIDOutput(
            gpsDetected: true,
            nearOffset: cv.nearOffset,
            farOffset: cv.farOffset,
            curvature: cv.curvature,
            pidSteer: pidSteer,
            r2Throttle: r2,
            l2Brake: l2,
            leftX: leftX,
            policeAlert: cv.policeAlert
        )
    }

    /// Runs `<0.6ms` HSV minimap extraction + multi-band lookahead + PID steering calculation.
    public mutating func step(cgImage: CGImage, dt: Double = 0.033) -> MinimapPIDOutput {
        let w = cgImage.width
        let h = cgImage.height
        guard w >= 160, h >= 90 else {
            return MinimapPIDOutput(gpsDetected: false, nearOffset: 0, farOffset: 0, curvature: 0, pidSteer: 0, r2Throttle: 120, l2Brake: 0, leftX: 0, policeAlert: false)
        }

        // Calibrated to real PS5 GTA 6 bottom-left minimap (x: 1.5%..17.8%, y: 81%..97.8%)
        let minimapRect = CGRect(
            x: Int(Double(w) * 0.015),
            y: Int(Double(h) * 0.81),
            width: max(32, Int(Double(w) * 0.163)),
            height: max(32, Int(Double(h) * 0.168))
        )

        guard let miniCrop = cgImage.cropping(to: minimapRect),
              let rgba = VisionPreprocessor.downsampleRGBAForPID(miniCrop, width: 48, height: 48) else {
            return MinimapPIDOutput(gpsDetected: false, nearOffset: 0, farOffset: 0, curvature: 0, pidSteer: 0, r2Throttle: 120, l2Brake: 0, leftX: 0, policeAlert: false)
        }

        var nearSumX = 0.0
        var nearCount = 0
        var farSumX = 0.0
        var farCount = 0
        var redAlert = 0
        var blueAlert = 0

        // Row 0 = top of minimap (far ahead), Row 32 = player car center
        for row in 2..<34 {
            let isFarBand = row < 18
            for col in 2..<46 {
                let idx = (row * 48 + col) * 4
                let r = Int(rgba[idx])
                let g = Int(rgba[idx + 1])
                let b = Int(rgba[idx + 2])
                let hsv = Self.rgbToHSV(r: r, g: g, b: b)

                if Self.isGTAGPSRouteHSV(h: hsv.h, s: hsv.s, v: hsv.v) {
                    let normX = (Double(col) / 47.0) * 2.0 - 1.0
                    if isFarBand {
                        farSumX += normX
                        farCount += 1
                    } else {
                        nearSumX += normX
                        nearCount += 1
                    }
                }

                // Flashing police red/blue HSV detection
                if (hsv.h <= 15.0 || hsv.h >= 345.0) && hsv.s >= 0.70 && hsv.v >= 0.70 { redAlert += 1 }
                if (hsv.h >= 210.0 && hsv.h <= 255.0) && hsv.s >= 0.70 && hsv.v >= 0.70 { blueAlert += 1 }
            }
        }

        let policeAlert = (redAlert >= 5 && blueAlert >= 5)
        let totalGPS = nearCount + farCount
        guard totalGPS >= 4 else {
            // No GPS route set (free roaming): gently cruise straight with slight decay on PID
            integral *= 0.85
            previousError *= 0.85
            return MinimapPIDOutput(
                gpsDetected: false,
                nearOffset: 0,
                farOffset: 0,
                curvature: 0,
                pidSteer: 0,
                r2Throttle: 145, // Smooth free-roam cruise
                l2Brake: 0,
                leftX: 0,
                policeAlert: policeAlert
            )
        }

        let nearOffset = nearCount > 0 ? max(-1.0, min(1.0, nearSumX / Double(nearCount))) : (farSumX / Double(max(1, farCount)))
        let farOffset = farCount > 0 ? max(-1.0, min(1.0, farSumX / Double(farCount))) : nearOffset
        let curvature = abs(farOffset - nearOffset)

        // Blended lookahead error: 65% near path + 35% far corner anticipation
        let error = nearOffset * 0.65 + farOffset * 0.35
        let clampedDt = max(0.01, min(0.25, dt))
        integral = max(-0.5, min(0.5, integral + error * clampedDt))
        let derivative = (error - previousError) / clampedDt
        previousError = error

        let rawPID = kp * error + ki * integral + kd * max(-2.0, min(2.0, derivative))
        let pidSteer = max(-1.0, min(1.0, rawPID))
        let leftX = Int16((pidSteer * 31000.0).rounded())

        // Curvature-aware throttle & cornering brake (never understeer into walls!)
        let absSteer = abs(pidSteer)
        let r2: UInt8
        let l2: UInt8
        if absSteer >= 0.75 || curvature >= 0.55 {
            r2 = 95   // ~37% throttle through sharp 90° turn
            l2 = curvature >= 0.70 ? 90 : 0
        } else if absSteer >= 0.35 || curvature >= 0.30 {
            r2 = 145  // ~57% cruise through medium curve
            l2 = 0
        } else {
            r2 = 235  // Fast cruise on straightaways
            l2 = 0
        }

        return MinimapPIDOutput(
            gpsDetected: true,
            nearOffset: nearOffset,
            farOffset: farOffset,
            curvature: curvature,
            pidSteer: pidSteer,
            r2Throttle: r2,
            l2Brake: l2,
            leftX: leftX,
            policeAlert: policeAlert
        )
    }
}

/// Dynamic Visual Attention ROI: lets AI/Meta-Agent choose WHERE to zoom in 2.5x
/// instead of always cropping the fixed bottom-left minimap!
public enum AttentionROI: String, Codable, Equatable, CaseIterable, Sendable {
    case auto
    case minimap_gps
    case center_zoom
    case top_left_prompt
    case bottom_right_hud
    case horizon_road

    public var labelZh: String {
        switch self {
        case .auto: return "自動焦點"
        case .minimap_gps: return "左下小地圖"
        case .center_zoom: return "中央特寫(開鎖/目標)"
        case .top_left_prompt: return "左上提示框"
        case .bottom_right_hud: return "右下手機/HUD"
        case .horizon_road: return "前方遠景道路"
        }
    }

    public func resolved(forScene scene: String, promptDetected: Bool) -> AttentionROI {
        guard self == .auto else { return self }
        if scene == "cracking_minigame" { return .center_zoom }
        if promptDetected { return .top_left_prompt }
        if scene == "driving" { return .minimap_gps }
        if scene == "menu_or_cutscene" { return .center_zoom }
        return .center_zoom
    }

    /// Top-left normalized crop rectangle (x, y, width, height) in [0, 1].
    public var normalizedRect: CGRect {
        switch self {
        case .minimap_gps, .auto:
            return CGRect(x: 0.01, y: 0.70, width: 0.24, height: 0.28)
        case .center_zoom:
            return CGRect(x: 0.26, y: 0.22, width: 0.48, height: 0.56)
        case .top_left_prompt:
            return CGRect(x: 0.01, y: 0.02, width: 0.44, height: 0.34)
        case .bottom_right_hud:
            return CGRect(x: 0.58, y: 0.46, width: 0.41, height: 0.52)
        case .horizon_road:
            return CGRect(x: 0.20, y: 0.20, width: 0.60, height: 0.44)
        }
    }
}

/// Fast in-memory CoreGraphics vision preprocessor (zero disk I/O):
/// 1. Stitches enlarged bottom-left GTA Minimap + crisp forward road/HUD view into one JPEG.
/// 2. Computes 64×36 grayscale pixel diff (<0.4ms) for the local Stuck Watchdog.
public enum VisionPreprocessor {
    /// Builds a dedicated 4-in-1 Tactical Composite Sheet (`768×540`) exclusively for the Local Generative VLM
    /// (e.g. `Qwen2.5-VL-3B-Instruct-6bit`), making it immediately distinguishable from Jev's single-frame input
    /// while giving the VLM zoomed Minimap, zoomed Top-Right HUD, and temporal `T-Ns` comparison!
    /// Layout:
    /// - Top purple banner (768×16): distinct visual header for Local VLM
    /// - Main view (768×384): current full gameplay frame
    /// - Bottom 3 zoomed tiles (each 252×136 with color-coded borders):
    ///   - Bottom-Left (cyan): zoomed bottom-left Minimap (x: 1%..24%, y: 72%..98%)
    ///   - Bottom-Center (yellow): zoomed top-right HUD (x: 72%..99%, y: 1%..22%)
    ///   - Bottom-Right (purple): previous frame (`T-Ns`) for temporal progress / stuck detection
    public static func makeLocalVLMTacticalSheet(
        current cgImage: CGImage,
        previous prevImage: CGImage? = nil,
        quality: Double = 0.72
    ) -> Data? {
        let w = cgImage.width
        let h = cgImage.height
        guard w >= 160, h >= 90 else { return nil }

        let canvasW = 768
        let canvasH = 540
        let bannerH = 16
        let mainH = 384
        let stripY = 4
        let tileH = canvasH - bannerH - mainH - 8 // 132
        let tileW = (canvasW - 16) / 3            // 250

        let colorSpace = CGColorSpaceCreateDeviceRGB()
        guard let ctx = CGContext(
            data: nil,
            width: canvasW,
            height: canvasH,
            bitsPerComponent: 8,
            bytesPerRow: canvasW * 4,
            space: colorSpace,
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        ) else { return nil }

        ctx.interpolationQuality = .medium
        // Dark slate background
        ctx.setFillColor(CGColor(red: 0.06, green: 0.05, blue: 0.11, alpha: 1.0))
        ctx.fill(CGRect(x: 0, y: 0, width: canvasW, height: canvasH))

        // Top distinct purple banner (CoreGraphics y=0 is bottom, so top is canvasH - bannerH)
        ctx.setFillColor(CGColor(red: 0.56, green: 0.24, blue: 0.88, alpha: 1.0))
        ctx.fill(CGRect(x: 0, y: canvasH - bannerH, width: canvasW, height: bannerH))

        // Main gameplay frame right below the purple banner
        let mainRect = CGRect(x: 0, y: canvasH - bannerH - mainH, width: canvasW, height: mainH)
        ctx.draw(cgImage, in: mainRect)

        // Bottom-Left: Zoomed Minimap + Turn-by-Turn Banner right above it (x: 1%..19%, y: 74%..98%)
        let minimapCropRect = CGRect(
            x: Int(Double(w) * 0.01),
            y: Int(Double(h) * 0.74),
            width: max(32, Int(Double(w) * 0.18)),
            height: max(32, Int(Double(h) * 0.24))
        )
        let tile1 = CGRect(x: 4, y: stripY, width: tileW, height: tileH)
        if let mmCrop = cgImage.cropping(to: minimapCropRect) {
            ctx.draw(mmCrop, in: tile1)
        }
        ctx.setStrokeColor(CGColor(red: 0.15, green: 0.85, blue: 0.95, alpha: 1.0))
        ctx.setLineWidth(3.0)
        ctx.stroke(tile1)

        // Bottom-Center: Zoomed Top-Right HUD (top-left origin crop -> x: 0.72..0.99, y: 0.01..0.22)
        let hudCropRect = CGRect(
            x: Int(Double(w) * 0.72),
            y: Int(Double(h) * 0.01),
            width: max(32, Int(Double(w) * 0.27)),
            height: max(24, Int(Double(h) * 0.21))
        )
        let tile2 = CGRect(x: 8 + tileW, y: stripY, width: tileW, height: tileH)
        if let hudCrop = cgImage.cropping(to: hudCropRect) {
            ctx.draw(hudCrop, in: tile2)
        }
        ctx.setStrokeColor(CGColor(red: 0.98, green: 0.82, blue: 0.22, alpha: 1.0))
        ctx.setLineWidth(3.0)
        ctx.stroke(tile2)

        // Bottom-Right: Previous frame (T-Ns) for temporal comparison
        let tile3 = CGRect(x: 12 + tileW * 2, y: stripY, width: tileW, height: tileH)
        if let prev = prevImage {
            ctx.draw(prev, in: tile3)
        } else {
            ctx.draw(cgImage, in: tile3)
        }
        ctx.setStrokeColor(CGColor(red: 0.78, green: 0.36, blue: 0.96, alpha: 1.0))
        ctx.setLineWidth(3.0)
        ctx.stroke(tile3)

        guard let outImage = ctx.makeImage() else { return nil }
        let mutableData = NSMutableData()
        guard let dest = CGImageDestinationCreateWithData(mutableData, UTType.jpeg.identifier as CFString, 1, nil) else {
            return nil
        }
        let opts: [CFString: Any] = [kCGImageDestinationLossyCompressionQuality: quality]
        CGImageDestinationAddImage(dest, outImage, opts as CFDictionary)
        guard CGImageDestinationFinalize(dest) else { return nil }
        return mutableData as Data
    }

    /// Creates a dynamic-attention 2-panel or 3-panel spatial composite JPEG:
    /// - When `depthHeatmap` is nil:
    ///   - Left panel (360×360): 2.5x zoomed crop of the active `AttentionROI`.
    ///   - Right panel (640×360): Full context gameplay & HUD view.
    /// - When `depthHeatmap` is provided (3-Panel Spatial Physics Composite):
    ///   - Top-Left (360×178): 2.5x zoomed crop of the active `AttentionROI` (minimap GPS / lockpick / prompt).
    ///   - Bottom-Left (360×178): Live `DepthAnythingV2` colorized 3D depth heatmap (RED/YELLOW = close obstacle, BLUE = open space).
    ///   - Right (640×360): Full context gameplay & HUD view.
    public static func makeCompositeDrivingFrame(
        from cgImage: CGImage,
        attention: AttentionROI = .minimap_gps,
        scene: String = "driving",
        promptDetected: Bool = false,
        depthHeatmap: CGImage? = nil,
        quality: Double = 0.65
    ) -> Data? {
        let w = cgImage.width
        let h = cgImage.height
        guard w >= 160, h >= 90 else { return nil }

        let activeROI = attention.resolved(forScene: scene, promptDetected: promptDetected)
        let norm = activeROI.normalizedRect

        // CGImage.cropping(to:) uses top-left origin (0,0).
        let focusRect = CGRect(
            x: Int(Double(w) * norm.origin.x),
            y: Int(Double(h) * norm.origin.y),
            width: max(32, Int(Double(w) * norm.size.width)),
            height: max(32, Int(Double(h) * norm.size.height))
        )

        // Full context gameplay view (~x: 0.02...0.98, y: 0.06...0.88)
        let roadRect = CGRect(
            x: Int(Double(w) * 0.02),
            y: Int(Double(h) * 0.06),
            width: max(64, Int(Double(w) * 0.96)),
            height: max(64, Int(Double(h) * 0.82))
        )

        guard let focusCrop = cgImage.cropping(to: focusRect),
              let roadCrop = cgImage.cropping(to: roadRect) else {
            return nil
        }

        let canvasW = 1004 // 360 (left stack) + 4 (divider) + 640 (full context)
        let canvasH = 360
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        let bitmapInfo = CGImageAlphaInfo.noneSkipLast.rawValue

        guard let ctx = CGContext(
            data: nil,
            width: canvasW,
            height: canvasH,
            bitsPerComponent: 8,
            bytesPerRow: canvasW * 4,
            space: colorSpace,
            bitmapInfo: bitmapInfo
        ) else {
            return nil
        }

        ctx.interpolationQuality = .medium
        ctx.setFillColor(red: 0.05, green: 0.07, blue: 0.11, alpha: 1.0)
        ctx.fill(CGRect(x: 0, y: 0, width: canvasW, height: canvasH))

        if let depthHeatmap {
            // CoreGraphics origin is bottom-left:
            // Top-Left (y: 182...360): 2.5x Attention Zoom (Minimap / Lockpick / Prompt)
            ctx.draw(focusCrop, in: CGRect(x: 0, y: 182, width: 360, height: 178))
            // Horizontal purple divider (y: 178...182)
            ctx.setFillColor(red: 0.72, green: 0.32, blue: 1.0, alpha: 1.0)
            ctx.fill(CGRect(x: 0, y: 178, width: 360, height: 4))
            // Bottom-Left (y: 0...178): DepthAnythingV2 3D Heatmap (RED/YELLOW=close wall/car, BLUE=open)
            ctx.draw(depthHeatmap, in: CGRect(x: 0, y: 0, width: 360, height: 178))
        } else {
            // Draw dynamic 2.5x Attention Zoom on the LEFT (x: 0...360)
            ctx.draw(focusCrop, in: CGRect(x: 0, y: 0, width: 360, height: 360))
        }

        // Bright 4px divider separating Left stack vs Full Context (RIGHT)
        ctx.setFillColor(red: 0.0, green: 0.85, blue: 1.0, alpha: 1.0)
        ctx.fill(CGRect(x: 360, y: 0, width: 4, height: canvasH))

        // Draw full context view on the RIGHT (x: 364...1004)
        ctx.draw(roadCrop, in: CGRect(x: 364, y: 0, width: 640, height: 360))

        guard let stitched = ctx.makeImage() else { return nil }
        return encodeJPEGDirect(stitched, quality: quality)
    }

    /// Ultra-fast (<1ms) RGBA computer vision scan on the 540p/720p CGImage:
    /// 1. Bottom-left minimap (48x48): detects yellow/purple GPS route steering offset & flashing red/blue police icons.
    /// 2. Center HUD (32x32): detects saturated red lockpick sweet-spot glow.
    /// 3. Full frame (64x36): computes frame-to-frame pixelDiff.
    public static func analyzeFastCV(previous: CGImage?, current: CGImage) -> FastCVTelemetry {
        let w = current.width
        let h = current.height
        let diff = previous.map { computePixelDiff(previous: $0, current: current) } ?? 0.1

        guard w >= 160, h >= 90 else {
            return FastCVTelemetry(gpsOffset: 0, gpsConfidence: 0, policeAlert: false, redGlowRatio: 0, pixelDiff: diff)
        }

        // 1. Minimap ROI: bottom-left (x: 0.01...0.23, y: 0.72...0.97)
        // Calibrated to real PS5 GTA 6 bottom-left minimap (x: 1.5%..17.8%, y: 81%..97.8%)
        let minimapRect = CGRect(
            x: Int(Double(w) * 0.015),
            y: Int(Double(h) * 0.81),
            width: max(32, Int(Double(w) * 0.163)),
            height: max(32, Int(Double(h) * 0.168))
        )
        var gpsOffset = 0.0
        var gpsConf = 0.0
        var policeAlert = false

        if let miniCrop = current.cropping(to: minimapRect),
           let rgba = downsampleRGBA(miniCrop, width: 48, height: 48) {
            var weightedX = 0.0
            var gpsCount = 0
            var redAlertCount = 0
            var blueAlertCount = 0

            // Scan upper 65% of minimap (ahead of the player arrow) for yellow/gold/purple GPS route
            for row in 0..<48 {
                let isAhead = row < 32
                for col in 0..<48 {
                    let idx = (row * 48 + col) * 4
                    let r = Int(rgba[idx])
                    let g = Int(rgba[idx + 1])
                    let b = Int(rgba[idx + 2])

                    // GTA 6 Green / Mint-Green / Cyan GPS waypoint line, Yellow/Gold mission route, or Purple/Magenta waypoint
                    let isGreenCyanGPS = g > 160 && r < 155 && (g - r) > 45 && (g - b) > -55
                    let isYellowGPS = r > 185 && g > 155 && b < 95 && (r - b) > 95
                    let isPurpleGPS = r > 145 && g < 95 && b > 165
                    if isAhead && (isGreenCyanGPS || isYellowGPS || isPurpleGPS) {
                        let normX = (Double(col) / 47.0) * 2.0 - 1.0 // -1.0 (left) ... +1.0 (right)
                        weightedX += normX
                        gpsCount += 1
                    }

                    // Police flashing red/blue dots on minimap
                    if r > 210 && g < 75 && b < 75 { redAlertCount += 1 }
                    if b > 210 && r < 75 && g < 120 { blueAlertCount += 1 }
                }
            }

            if gpsCount >= 4 {
                gpsOffset = max(-1.0, min(1.0, weightedX / Double(gpsCount)))
                gpsConf = min(1.0, Double(gpsCount) / 35.0)
            }
            policeAlert = (redAlertCount >= 6 && blueAlertCount >= 6)
        }

        // 2. Center HUD ROI (x: 0.30...0.70, y: 0.28...0.72) for red lockpick sweet-spot glow
        let centerRect = CGRect(
            x: Int(Double(w) * 0.30),
            y: Int(Double(h) * 0.28),
            width: max(32, Int(Double(w) * 0.40)),
            height: max(32, Int(Double(h) * 0.44))
        )
        var redGlowRatio = 0.0
        if let centerCrop = current.cropping(to: centerRect),
           let rgba = downsampleRGBA(centerCrop, width: 32, height: 32) {
            var redPixels = 0
            let total = 32 * 32
            for i in 0..<total {
                let idx = i * 4
                let r = Int(rgba[idx])
                let g = Int(rgba[idx + 1])
                let b = Int(rgba[idx + 2])
                if r > 205 && g < 70 && b < 70 {
                    redPixels += 1
                }
            }
            redGlowRatio = Double(redPixels) / Double(total)
        }

        return FastCVTelemetry(
            gpsOffset: gpsOffset,
            gpsConfidence: gpsConf,
            policeAlert: policeAlert,
            redGlowRatio: redGlowRatio,
            pixelDiff: diff
        )
    }

    public static func downsampleRGBAForPID(_ image: CGImage, width: Int, height: Int) -> [UInt8]? {
        downsampleRGBA(image, width: width, height: height)
    }

    private static func downsampleRGBA(_ image: CGImage, width: Int, height: Int) -> [UInt8]? {
        var buffer = [UInt8](repeating: 0, count: width * height * 4)
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        let ok = buffer.withUnsafeMutableBytes { rawPtr -> Bool in
            guard let base = rawPtr.baseAddress,
                  let ctx = CGContext(
                    data: base,
                    width: width,
                    height: height,
                    bitsPerComponent: 8,
                    bytesPerRow: width * 4,
                    space: colorSpace,
                    bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue
                  ) else {
                return false
            }
            ctx.interpolationQuality = .low
            ctx.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
            return true
        }
        return ok ? buffer : nil
    }

    /// Computes normalized Mean Absolute Difference (0.0...1.0) between two frames
    /// by downsampling both to 64×36 grayscale in memory (<0.4ms on Apple Silicon).
    public static func computePixelDiff(previous: CGImage, current: CGImage) -> Double {
        let sampleW = 64
        let sampleH = 36
        guard let bufA = downsampleGrayscale(previous, width: sampleW, height: sampleH),
              let bufB = downsampleGrayscale(current, width: sampleW, height: sampleH),
              bufA.count == bufB.count, !bufA.isEmpty else {
            return 1.0
        }

        var sumDiff: Int = 0
        for i in 0..<bufA.count {
            sumDiff += abs(Int(bufA[i]) - Int(bufB[i]))
        }
        return Double(sumDiff) / (Double(bufA.count) * 255.0)
    }

    private static func downsampleGrayscale(_ image: CGImage, width: Int, height: Int) -> [UInt8]? {
        var buffer = [UInt8](repeating: 0, count: width * height)
        let colorSpace = CGColorSpaceCreateDeviceGray()
        let ok = buffer.withUnsafeMutableBytes { rawPtr -> Bool in
            guard let base = rawPtr.baseAddress,
                  let ctx = CGContext(
                    data: base,
                    width: width,
                    height: height,
                    bitsPerComponent: 8,
                    bytesPerRow: width,
                    space: colorSpace,
                    bitmapInfo: CGImageAlphaInfo.none.rawValue
                  ) else {
                return false
            }
            ctx.interpolationQuality = .low
            ctx.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
            return true
        }
        return ok ? buffer : nil
    }

    private static func encodeJPEGDirect(_ image: CGImage, quality: Double) -> Data? {
        let outData = NSMutableData()
        guard let dest = CGImageDestinationCreateWithData(
            outData as CFMutableData,
            UTType.jpeg.identifier as CFString,
            1,
            nil
        ) else {
            return nil
        }
        let opts: [CFString: Any] = [
            kCGImageDestinationLossyCompressionQuality: max(0.2, min(1.0, quality))
        ]
        CGImageDestinationAddImage(dest, image, opts as CFDictionary)
        guard CGImageDestinationFinalize(dest) else { return nil }
        return outData as Data
    }
}

/// 4-Phase Closed-Loop Precision Analog Stick Controller for GTA VI Slim Jim / Car-Door & Safe Lockpicking:
/// 1. `search`          — Smooth steady 360° sweep (~58°/sec at 60 Hz) pushing stick 100% outward.
/// 2. `fineApproach`    — Instant 4x slowdown (~15°/sec) the moment ANY warm red/orange glow appears, climbing to peak.
/// 3. `backtrackToPeak` — If glow drops after a peak (overshoot), micro-reverses straight back to the exact brightest angle!
/// 4. `lockedHold`      — Rock-solid dead-center freeze on `peakAngle` until lock pops (or auto-resumes if pin shifts).
public struct LockpickPrecisionController: Sendable {
    public enum Phase: String, Sendable {
        case search
        case fineApproach
        case backtrackToPeak
        case lockedHold
    }

    public private(set) var phase: Phase = .search
    public private(set) var angle: Double = 0.0          // radians [0, 2π)
    public private(set) var peakAngle: Double = 0.0
    public private(set) var peakGlow: Double = 0.0
    public private(set) var noGlowSweepRad: Double = 0.0 // radians swept in .search without seeing glow
    public private(set) var hasSeenGlowThisSession: Bool = false
    private var lostGlowFrames: Int = 0
    private var direction: Double = 1.0                  // +1 CW, -1 CCW

    // Tuned for fast, reliable 60 Hz DualSense lockpicking on GTA VI Slim Jim & Safe dials:
    // Fast ~100°/s sweep when no glow -> instant 5x brake to ~19°/s on first warm glow -> exact peak lock!
    public let searchStepRad: Double = 0.029             // ~100°/sec (full 360° in ~3.6s)
    public let fineStepRad: Double = 0.0055              // ~19°/sec (ultra-fine precision!)
    public let approachThreshold: Double = 0.010         // Genuine warm orange/red lock approach glow (ignores 0.2% store labels)
    public let lockThreshold: Double = 0.028             // Bright red sweet-spot lock
    public let lostFramesToResume: Int = 24              // ~0.40s without glow -> next pin!

    public init() {}

    public mutating func reset(startingAngle: Double = 0.0) {
        phase = .search
        angle = Self.normalizeAngle(startingAngle)
        peakAngle = angle
        peakGlow = 0.0
        noGlowSweepRad = 0.0
        hasSeenGlowThisSession = false
        lostGlowFrames = 0
        direction = 1.0
    }

    /// Advances 1 tick at 60 Hz using the continuous `redGlowRatio` from `H264HardwareDecoder`
    /// and returns the exact DualSense `(x, y)` analog stick vector + human-readable status.
    public mutating func step(redGlow: Double) -> (x: Int16, y: Int16, phase: Phase, angleDeg: Int) {
        switch phase {
        case .search:
            if redGlow >= lockThreshold {
                peakGlow = redGlow
                peakAngle = angle
                lostGlowFrames = 0
                noGlowSweepRad = 0
                hasSeenGlowThisSession = true
                phase = .lockedHold
            } else if redGlow >= approachThreshold {
                peakGlow = redGlow
                peakAngle = angle
                lostGlowFrames = 0
                noGlowSweepRad = 0
                hasSeenGlowThisSession = true
                phase = .fineApproach
                angle = Self.normalizeAngle(angle + direction * fineStepRad)
            } else {
                angle = Self.normalizeAngle(angle + direction * searchStepRad)
                noGlowSweepRad += searchStepRad
            }

        case .fineApproach:
            noGlowSweepRad = 0
            hasSeenGlowThisSession = true
            if redGlow >= peakGlow {
                peakGlow = redGlow
                peakAngle = angle
                lostGlowFrames = 0
                if redGlow >= lockThreshold {
                    phase = .lockedHold
                } else {
                    angle = Self.normalizeAngle(angle + direction * fineStepRad)
                }
            } else if peakGlow >= approachThreshold * 1.4 && redGlow < peakGlow * 0.80 {
                // Overshot the brightest red sweet-spot! Reverse straight back to peakAngle!
                phase = .backtrackToPeak
            } else if redGlow < approachThreshold * 0.5 {
                lostGlowFrames += 1
                if lostGlowFrames >= 10 {
                    peakGlow = 0
                    lostGlowFrames = 0
                    phase = .search
                } else {
                    angle = Self.normalizeAngle(angle + direction * fineStepRad)
                }
            } else {
                angle = Self.normalizeAngle(angle + direction * fineStepRad)
            }

        case .backtrackToPeak:
            noGlowSweepRad = 0
            hasSeenGlowThisSession = true
            let diff = Self.shortestSignedAngleDiff(from: angle, to: peakAngle)
            if abs(diff) <= fineStepRad * 1.5 || redGlow >= lockThreshold {
                angle = peakAngle
                if redGlow > peakGlow { peakGlow = redGlow }
                lostGlowFrames = 0
                phase = .lockedHold
            } else {
                let step = diff > 0 ? fineStepRad : -fineStepRad
                angle = Self.normalizeAngle(angle + step)
            }

        case .lockedHold:
            angle = peakAngle
            noGlowSweepRad = 0
            hasSeenGlowThisSession = true
            if redGlow >= approachThreshold * 0.8 {
                lostGlowFrames = 0
                if redGlow > peakGlow { peakGlow = redGlow }
            } else {
                lostGlowFrames += 1
                if lostGlowFrames >= lostFramesToResume {
                    // Lock shifted to next pin or completed -> resume clean fast search
                    peakGlow = 0.0
                    lostGlowFrames = 0
                    phase = .search
                    angle = Self.normalizeAngle(angle + direction * searchStepRad)
                }
            }
        }

        let mag = 31500.0
        let stickX = Int16((cos(angle) * mag).rounded())
        let stickY = Int16((sin(angle) * mag).rounded())
        let deg = Int(((angle * 180.0 / .pi).rounded()).truncatingRemainder(dividingBy: 360.0))
        return (stickX, stickY, phase, deg < 0 ? deg + 360 : deg)
    }

    private static func normalizeAngle(_ a: Double) -> Double {
        let twoPi = Double.pi * 2.0
        var v = a.truncatingRemainder(dividingBy: twoPi)
        if v < 0 { v += twoPi }
        return v
    }

    private static func shortestSignedAngleDiff(from a: Double, to b: Double) -> Double {
        var diff = (b - a).truncatingRemainder(dividingBy: Double.pi * 2.0)
        if diff > Double.pi { diff -= Double.pi * 2.0 }
        if diff < -Double.pi { diff += Double.pi * 2.0 }
        return diff
    }
}
