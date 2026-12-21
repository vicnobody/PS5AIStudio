import Foundation

// MARK: - CoreContracts: Zero-UI, Sendable + Codable Data Contracts
// Every UI (SwiftUI Desktop + Web Dashboard) and every Policy communicates ONLY through
// immutable snapshots and commands defined here. No SwiftUI / CoreML / Chiaki imports allowed.

/// A single pre-projected physical lane cross-section in ego-relative meters.
public struct BEVLaneBandPoint: Sendable, Codable, Equatable {
    public let leftLatM: Double
    public let rightLatM: Double
    public let centerLatM: Double
    public let distM: Double

    public init(leftLatM: Double, rightLatM: Double, centerLatM: Double, distM: Double) {
        self.leftLatM = leftLatM
        self.rightLatM = rightLatM
        self.centerLatM = centerLatM
        self.distM = distM
    }
}

/// A single pre-projected 2D BEV metric point `(latM, distM)`.
public struct BEVMetricPoint: Sendable, Codable, Equatable {
    public let latM: Double
    public let distM: Double

    public init(latM: Double, distM: Double) {
        self.latM = latM
        self.distM = distM
    }
}

/// A single obstacle ready for direct BEV radar rendering (already metric-calibrated).
public struct BEVObstacleItem: Sendable, Codable, Equatable {
    public let lateralM: Double
    public let distM: Double
    public let widthM: Double
    public let source: String
    public let threat: String
    public let isMemoryGhost: Bool
    public let fadeAlpha: Double
    public let vxMps: Double
    public let vzMps: Double
    public let ttcSeconds: Double?

    public init(
        lateralM: Double, distM: Double, widthM: Double,
        source: String, threat: String, isMemoryGhost: Bool,
        fadeAlpha: Double, vxMps: Double, vzMps: Double, ttcSeconds: Double?
    ) {
        self.lateralM = lateralM
        self.distM = distM
        self.widthM = widthM
        self.source = source
        self.threat = threat
        self.isMemoryGhost = isMemoryGhost
        self.fadeAlpha = fadeAlpha
        self.vxMps = vxMps
        self.vzMps = vzMps
        self.ttcSeconds = ttcSeconds
    }
}

/// A single labeled world-memory entity (YOLO + FastViT-T8 vehicle subtype) ready for BEV display.
public struct BEVWorldMemoryItem: Sendable, Codable, Equatable {
    public let trackId: Int
    public let label: String
    public let fineLabelZh: String
    public let xRightM: Double
    public let zForwardM: Double
    public let visible: Bool

    public init(trackId: Int, label: String, fineLabelZh: String, xRightM: Double, zForwardM: Double, visible: Bool) {
        self.trackId = trackId
        self.label = label
        self.fineLabelZh = fineLabelZh
        self.xRightM = xRightM
        self.zForwardM = zForwardM
        self.visible = visible
    }
}

/// Complete, immutable, UI-ready snapshot for rendering the 60 FPS circular BEV radar.
/// SwiftUI / Web UI reads ONLY this struct — zero pinhole math or perception coupling inside Views!
public struct BEVRenderSnapshot: Sendable, Codable, Equatable {
    public let snapshotTimestamp: TimeInterval
    public let isMenuSuppressed: Bool
    public let hasFSD: Bool
    public let laneWidthM: Double
    public let laneLeftType: String
    public let laneRightType: String
    public let laneBands: [BEVLaneBandPoint]
    public let navRoutePoints: [BEVMetricPoint]
    public let hasNavRoute: Bool
    public let egoTrail: [BEVMetricPoint]
    public let obstacles: [BEVObstacleItem]
    public let memoryGhostCount: Int
    public let worldMemory: [BEVWorldMemoryItem]
    public let headingDeg: Double
    public let steer: Double
    public let avoidShift: Double
    public let targetActive: Bool
    public let targetLateralM: Double
    public let targetDistM: Double
    public let horizonAimActive: Bool
    public let horizonAimLatM: Double
    public let horizonAimDistM: Double
    public let horizonEvadingVehicle: Bool
    public let horizonNavAligned: Bool

    public static let empty = BEVRenderSnapshot(
        snapshotTimestamp: 0,
        isMenuSuppressed: false,
        hasFSD: false,
        laneWidthM: 3.6,
        laneLeftType: "PRIOR",
        laneRightType: "PRIOR",
        laneBands: [],
        navRoutePoints: [],
        hasNavRoute: false,
        egoTrail: [],
        obstacles: [],
        memoryGhostCount: 0,
        worldMemory: [],
        headingDeg: 0,
        steer: 0,
        avoidShift: 0,
        targetActive: false,
        targetLateralM: 0,
        targetDistM: 0,
        horizonAimActive: false,
        horizonAimLatM: 0,
        horizonAimDistM: 0,
        horizonEvadingVehicle: false,
        horizonNavAligned: false
    )
}

// MARK: - Pure-Function Action Policy Contracts (Decoupled Decision Layer)

/// Immutable perception + state summary fed into pure-function `ActionPolicy` modules.
public struct WorldStateSnapshot: Sendable, Equatable {
    public let now: TimeInterval
    public let isConnected: Bool
    public let isAIRunning: Bool
    public let isLiveControl: Bool
    public let isHumanTakingOver: Bool
    public let isMenuOrPaused: Bool
    public let isDriving: Bool
    public let movingForward: Bool
    public let rightStickActive: Bool
    public let cameraAlignment: Double
    public let cameraNeedsRecenter: Bool
    public let cameraAlignmentSummaryZh: String
    public let carGyroYawDeg: Double

    public init(
        now: TimeInterval,
        isConnected: Bool,
        isAIRunning: Bool,
        isLiveControl: Bool,
        isHumanTakingOver: Bool,
        isMenuOrPaused: Bool,
        isDriving: Bool,
        movingForward: Bool,
        rightStickActive: Bool,
        cameraAlignment: Double,
        cameraNeedsRecenter: Bool,
        cameraAlignmentSummaryZh: String,
        carGyroYawDeg: Double
    ) {
        self.now = now
        self.isConnected = isConnected
        self.isAIRunning = isAIRunning
        self.isLiveControl = isLiveControl
        self.isHumanTakingOver = isHumanTakingOver
        self.isMenuOrPaused = isMenuOrPaused
        self.isDriving = isDriving
        self.movingForward = movingForward
        self.rightStickActive = rightStickActive
        self.cameraAlignment = cameraAlignment
        self.cameraNeedsRecenter = cameraNeedsRecenter
        self.cameraAlignmentSummaryZh = cameraAlignmentSummaryZh
        self.carGyroYawDeg = carGyroYawDeg
    }
}

/// Priority tiers for `PolicyArbiter` conflict resolution.
public enum ActionPolicyPriority: Int, Sendable, Comparable, Codable {
    case idle = 0
    case cruising = 10
    case cameraRecenter = 30
    case menuNavigation = 50
    case safetyOverride = 80
    case qteReflex = 100

    public static func < (lhs: ActionPolicyPriority, rhs: ActionPolicyPriority) -> Bool {
        lhs.rawValue < rhs.rawValue
    }
}

/// Output emitted by any decoupled `ActionPolicy`.
public struct ActionProposal: Sendable, Equatable, Codable {
    public let policyId: String
    public let active: Bool
    public let priority: ActionPolicyPriority
    public let command: String        // e.g. "none", "double_tap_r3", "steer_brake", "menu_nav"
    public let reasonZh: String

    public static let none = ActionProposal(
        policyId: "none", active: false, priority: .idle, command: "none", reasonZh: ""
    )

    public init(policyId: String, active: Bool, priority: ActionPolicyPriority, command: String, reasonZh: String) {
        self.policyId = policyId
        self.active = active
        self.priority = priority
        self.command = command
        self.reasonZh = reasonZh
    }
}

/// Common interface implemented by every modular decision policy (`DrivingPolicy`, `CameraRecenterPolicy`, etc.).
public protocol ActionPolicy: Sendable {
    var policyId: String { get }
    func decide(world: WorldStateSnapshot) -> ActionProposal
}

// MARK: - Unified UI → Runtime Command Enum

public enum StudioCommand: Sendable, Equatable {
    case connect
    case disconnect
    case startAI
    case stopAI
    case toggleLiveControl
    case doubleTapR3(reason: String)
    case pauseForVLM(reason: String)
    case setFSDLiveHUD(Bool)
}
