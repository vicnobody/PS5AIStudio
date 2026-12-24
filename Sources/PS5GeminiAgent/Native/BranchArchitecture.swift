import CLibChiaki
import CoreGraphics
import Foundation

// MARK: - 0. High-Level Situation Analyzer & 3 Simplified Engine Presets

/// High-level gameplay situation classified by Tier-1 Jev Router so the user and downstream
/// branches immediately understand *what is happening* (roaming, driving, objective, fleeing, hiding, disguise, etc.).
public enum GameplaySituation: String, CaseIterable, Codable, Identifiable, Sendable {
    case roaming = "roaming"
    case drivingCruising = "driving_cruising"
    case completingObjective = "completing_objective"
    case fleeingPursuit = "fleeing_pursuit"
    case hidingStealth = "hiding_stealth"
    case needDisguiseSwap = "need_disguise_swap"
    case combatEngagement = "combat_engagement"
    case menuPlanning = "menu_planning"
    case cutsceneWatching = "cutscene_watching"

    public var id: String { rawValue }

    public var displayNameZh: String {
        switch self {
        case .roaming: return "🚶 閒逛探索"
        case .drivingCruising: return "🚗 開車巡航"
        case .completingObjective: return "🎯 執行目標中"
        case .fleeingPursuit: return "🏃 逃跑／甩開追兵"
        case .hidingStealth: return "🕵️ 躲藏避風頭"
        case .needDisguiseSwap: return "🎭 需要變裝／換車"
        case .combatEngagement: return "⚔️ 戰鬥交火"
        case .menuPlanning: return "📋 選單／地圖規劃"
        case .cutsceneWatching: return "🎬 觀看劇情過場"
        }
    }

    public var tacticHintZh: String {
        switch self {
        case .roaming: return "自由探索周邊，偵測到載具或提示鍵可互動"
        case .drivingCruising: return "沿導航線巡航，過彎限速與 3D 避障"
        case .completingObjective: return "專注朝任務標記／目標點推進"
        case .fleeingPursuit: return "切 30Hz 高速脫離紅藍警燈視線"
        case .hidingStealth: return "降速躲進暗巷或掩體，靜止等警星消退"
        case .needDisguiseSwap: return "尋找換車或服飾店變裝以解除通緝／任務限制"
        case .combatEngagement: return "切戰鬥分支授權瞄射並尋找掩體"
        case .menuPlanning: return "時間暫停，關閉 Depth/YOLO 改用 Local VLM 視覺選單導航 (免 OCR)"
        case .cutsceneWatching: return "靜音保護，所有按鍵歸零不亂跳劇情"
        }
    }
}

/// Simplified 4-option AI Engine Mode for the Studio right sidebar & engine monitor.
public enum StudioEnginePreset: String, CaseIterable, Codable, Identifiable, Sendable {
    case pureLocal = "pure-local"
    case localWorldModelV2 = "local-world-model-v2"
    case localPlusCloud = "local-plus-cloud"
    case cloudJevFlash = "cloud-jev-flash"

    public var id: String { rawValue }

    public var displayNameZh: String {
        switch self {
        case .pureLocal: return "🏠 1. 純本地（S0+Jev+VLM）"
        case .localWorldModelV2: return "🧠 2. 本地 ML 世界模型 (V3)"
        case .localPlusCloud: return "⚡ 3. 本地 + 雲端（糾錯）"
        case .cloudJevFlash: return "☁️ 4. 雲端 Jev + Flash"
        }
    }

    public var shortTag: String {
        switch self {
        case .pureLocal: return "純本地 S0+Jev+VLM"
        case .localWorldModelV2: return "ML世界模型 V3"
        case .localPlusCloud: return "本地+雲端糾錯"
        case .cloudJevFlash: return "雲端 Jev+Flash"
        }
    }

    public var allowsCloud: Bool {
        self == .localPlusCloud || self == .cloudJevFlash
    }

    public var usesLocalJev: Bool {
        self == .pureLocal || self == .localPlusCloud
    }
}

// MARK: - 1. Multi-Branch Definitions & Contract Metadata

/// Specification describing each branch's Input / Model / Explicit Output Contract
/// rendered directly in the Debug Inspector UI.
public struct BranchContractSpec: Identifiable, Equatable, Sendable {
    public var id: String { branch.rawValue }
    public let branch: AgentBranch
    public let priorityTag: String
    public let inputsZh: String
    public let modelZh: String
    public let outputContractZh: String
    public let targetHzText: String
    public let r2Allowed: Bool
}

/// Distinct gameplay branches in PS5AIStudio, each with its own perception inputs,
/// latency budget, and strictly typed action output space.
public enum AgentBranch: String, CaseIterable, Codable, Identifiable, Sendable {
    case humanTakeover = "human_takeover"
    case reflexInterrupt = "reflex_interrupt"
    case driving = "driving"
    case onFootCV = "on_foot_cv"
    case combat = "combat"
    case menuOCR = "menu_ocr"
    case wantedEvasion = "wanted_evasion"
    case cutsceneDialogue = "cutscene_dialogue"
    case cloudEscalation = "cloud_escalation"

    public var id: String { rawValue }

    public var displayNameZh: String {
        switch self {
        case .humanTakeover: return "🎮 P0 實體手把接管"
        case .reflexInterrupt: return "⚡ P1 反射中斷 (QTE/脫困)"
        case .driving: return "🚗 開車專精 (System 0 + Depth)"
        case .onFootCV: return "🚶 步行與 CV 互動"
        case .combat: return "🎯 戰鬥與掩體"
        case .menuOCR: return "📋 VLM 選單"
        case .wantedEvasion: return "🚨 通緝躲警察"
        case .cutsceneDialogue: return "🎬 過場 / 對話靜音"
        case .cloudEscalation: return "☁️ 雲端大腦急救"
        }
    }

    public var shortTag: String {
        switch self {
        case .humanTakeover: return "P0 手把"
        case .reflexInterrupt: return "P1 反射"
        case .driving: return "開車 S0"
        case .onFootCV: return "步行 CV"
        case .combat: return "戰鬥"
        case .menuOCR: return "VLM 選單"
        case .wantedEvasion: return "躲警察"
        case .cutsceneDialogue: return "過場靜音"
        case .cloudEscalation: return "雲端急救"
        }
    }

    public var datasetCategory: String {
        switch self {
        case .driving, .wantedEvasion: return "driving"
        case .onFootCV: return "on_foot"
        case .combat: return "combat"
        case .menuOCR: return "menu"
        case .reflexInterrupt: return "cracking"
        default: return "general"
        }
    }

    public var contract: BranchContractSpec {
        switch self {
        case .humanTakeover:
            return BranchContractSpec(
                branch: self, priorityTag: "P0",
                inputsZh: "實體 DualSense (USB-C / 藍牙)",
                modelZh: "PhysicalGamepadManager (直通)",
                outputContractZh: "19 維原始 DualSense 按鍵＋搖桿 (並同步寫入訓練集)",
                targetHzText: "60 Hz", r2Allowed: true
            )
        case .reflexInterrupt:
            return BranchContractSpec(
                branch: self, priorityTag: "P1",
                inputsZh: "中心色塊 (粉紅□/紅點) + 光流幀差",
                modelZh: "Layer-0 QTE / StuckWatchdog",
                outputContractZh: "短時脈衝：連打□ / 鎖角掃描 / 倒車脫困 (非載具禁L2)",
                targetHzText: "60 Hz", r2Allowed: false
            )
        case .driving:
            return BranchContractSpec(
                branch: self, priorityTag: "A",
                inputsZh: "Classic 小地圖導航線 + Depth3D + YOLO",
                modelZh: "System 0 (Pure Pursuit) / ACT",
                outputContractZh: "純載具向量：steer(LX), throttle(R2), brake(L2), handbrake(✕)",
                targetHzText: "30 Hz", r2Allowed: true
            )
        case .onFootCV:
            return BranchContractSpec(
                branch: self, priorityTag: "B",
                inputsZh: "角色置中 + YOLO物件 + Depth3D",
                modelZh: "ANE CV + OnFootCVPolicy",
                outputContractZh: "move(LX,LY), sprint(✕), camYaw(RX), interactBtn • 🔒禁R2/L2",
                targetHzText: "10 Hz", r2Allowed: false
            )
        case .combat:
            return BranchContractSpec(
                branch: self, priorityTag: "C",
                inputsZh: "敵人位置 + 準星偏移 + Depth3D",
                modelZh: "CombatPolicy (瞄射鎖定)",
                outputContractZh: "aim(RX,RY), ADS(L2), fire(R2 授權), cover(R1), reload(○)",
                targetHzText: "30 Hz", r2Allowed: true
            )
        case .menuOCR:
            return BranchContractSpec(
                branch: self, priorityTag: "D",
                inputsZh: "關鍵幀畫面 + 任務目標 (免 OCR)",
                modelZh: "Local VLM 視覺選單導航 (免 OCR)",
                outputContractZh: "離散 UI：dpad_up/down/left/right, ✕確認, ○返回, options, wait",
                targetHzText: "0Hz重感 / VLM 選單", r2Allowed: false
            )
        case .wantedEvasion:
            return BranchContractSpec(
                branch: self, priorityTag: "E",
                inputsZh: "小地圖紅藍警示 + Depth3D + 是否在車內",
                modelZh: "載具→DrivingS0(甩警) / 步行→OnFoot(奔逃)",
                outputContractZh: "依載具狀態動態切換（在車內才開放R2，步行鎖R2純奔跑）",
                targetHzText: "30 Hz", r2Allowed: true
            )
        case .cutsceneDialogue:
            return BranchContractSpec(
                branch: self, priorityTag: "F",
                inputsZh: "過場/字幕狀態 (Depth/YOLO=0Hz)",
                modelZh: "靜音保護守衛",
                outputContractZh: "🔇 強制全歸零（不亂按跳過、不誤開槍）",
                targetHzText: "0Hz重感", r2Allowed: false
            )
        case .cloudEscalation:
            return BranchContractSpec(
                branch: self, priorityTag: "G",
                inputsZh: "960px 關鍵幀 + 任務目標 + 卡死摘要",
                modelZh: "Cloud Gemini (事件觸發，平常休眠)",
                outputContractZh: "高層決策：next_goal / switch_branch / 脫困巨集 (不直打方向盤)",
                targetHzText: "事件觸發", r2Allowed: false
            )
        }
    }

    public static let selectableBranches: [AgentBranch] = [
        .driving, .onFootCV, .combat, .menuOCR, .wantedEvasion, .cutsceneDialogue
    ]
}

// MARK: - 2. Adaptive Perception Hz Budget (30 / 10 / 5 / 0 Hz)

public enum PerceptionTier: String, Codable, Sendable {
    case burst30Hz = "burst_30hz"
    case normal10Hz = "normal_10hz"
    case idle5Hz = "idle_5hz"
    case menuOnly0Hz = "menu_0hz"
    case qteReflex = "qte_reflex"

    public var badgeText: String {
        switch self {
        case .burst30Hz: return "🔥 30Hz 高速/緊急"
        case .normal10Hz: return "⚡ 10Hz 日常"
        case .idle5Hz: return "🌙 5Hz 低動態省電"
        case .menuOnly0Hz: return "📋 0Hz 重感 (VLM 選單)"
        case .qteReflex: return "⚡ QTE 60Hz直掃"
        }
    }
}

public struct PerceptionBudget: Equatable, Sendable {
    public let tier: PerceptionTier
    public let targetHz: Double       // 30 / 10 / 5 / 0 (for heavy Depth+YOLO)
    public let depthHz: Double
    public let yoloHz: Double
    public let humanHz: Double
    public let ocrHz: Double
    public let enableDepth: Bool
    public let enableYOLO: Bool
    public let enableHuman: Bool
    public let enableOCR: Bool
    public let reason: String

    public static let initialNormal = PerceptionBudget(
        tier: .normal10Hz, targetHz: 10, depthHz: 10, yoloHz: 10, humanHz: 10, ocrHz: 0,
        enableDepth: true, enableYOLO: true, enableHuman: true, enableOCR: false,
        reason: "日常步行預設"
    )

    public var compactSensorLine: String {
        let d = enableDepth ? "\(Int(depthHz))Hz" : "0Hz"
        let y = enableYOLO ? "\(Int(yoloHz))Hz" : "0Hz"
        let o = enableOCR ? String(format: "%.1fHz", ocrHz) : "OFF"
        return "Depth:\(d) • YOLO:\(y) • OCR:\(o)"
    }
}

/// Computes dynamic perception frequency (30 / 10 / 5 / 0 Hz) based on active branch,
/// Jev urgency, pixel motion energy, and instant wake-up burst triggers.
public final class AdaptivePerceptionScheduler: @unchecked Sendable {
    private let lock = NSLock()
    private var burstStart: TimeInterval = 0
    private var burstUntil: TimeInterval = 0
    private var burstCooldownUntil: TimeInterval = 0
    private var lowMotionSince: TimeInterval = 0
    private var currentBudget: PerceptionBudget = .initialNormal

    public init() {}

    public func triggerBurst(duration: TimeInterval = 1.5, now: TimeInterval = Date().timeIntervalSinceReferenceDate) {
        lock.withLock {
            // Anti-spam cooldown: prevent 60Hz callers (e.g. held button or cached Jev state) from pinning 30Hz forever
            if now < burstCooldownUntil { return }
            let clamped = min(max(0.2, duration), 2.0)
            if now >= burstUntil {
                burstStart = now
                burstUntil = now + clamped
            } else {
                let maxBurstEnd = burstStart + 3.0
                if now + clamped <= maxBurstEnd {
                    burstUntil = max(burstUntil, now + clamped)
                } else {
                    burstUntil = max(burstUntil, maxBurstEnd)
                    burstCooldownUntil = maxBurstEnd + 1.5
                }
            }
        }
    }

    public func latestBudget() -> PerceptionBudget {
        lock.withLock { currentBudget }
    }

    public func update(
        branch: AgentBranch,
        pixelDiff: Double,
        frontCollisionRisk: Bool,
        brakeL2: UInt8,
        speedPolicy: String,
        isQTEActive: Bool,
        isAIRunning: Bool = true,
        now: TimeInterval = Date().timeIntervalSinceReferenceDate
    ) -> PerceptionBudget {
        let budget: PerceptionBudget = lock.withLock {
            if isQTEActive || branch == .reflexInterrupt {
                return PerceptionBudget(
                    tier: .qteReflex, targetHz: 0, depthHz: 0, yoloHz: 0, humanHz: 0, ocrHz: 0,
                    enableDepth: false, enableYOLO: false, enableHuman: false, enableOCR: false,
                    reason: "QTE 反射優先，關閉重型視覺"
                )
            }

            if branch == .menuOCR {
                return PerceptionBudget(
                    tier: .idle5Hz, targetHz: 1, depthHz: 0, yoloHz: 1, humanHz: 0, ocrHz: 0,
                    enableDepth: false, enableYOLO: true, enableHuman: false, enableOCR: false,
                    reason: "VLM 選單導航（關閉 3D Depth，1Hz YOLO 守衛省 NPU）"
                )
            }

            if branch == .cutsceneDialogue {
                return PerceptionBudget(
                    tier: .idle5Hz, targetHz: 1, depthHz: 0, yoloHz: 1, humanHz: 1, ocrHz: 0,
                    enableDepth: false, enableYOLO: true, enableHuman: true, enableOCR: false,
                    reason: "過場對話（關閉 Depth，1Hz 低頻守衛復原）"
                )
            }

            // Standby (AI paused / idle): true zero-compute idle (0 Hz ANE) so NPU stays 100% free!
            if !isAIRunning {
                burstStart = 0
                burstUntil = 0
                if lowMotionSince == 0 { lowMotionSince = now }
                return PerceptionBudget(
                    tier: .qteReflex, targetHz: 0, depthHz: 0, yoloHz: 0, humanHz: 0, ocrHz: 0,
                    enableDepth: false, enableYOLO: false, enableHuman: false, enableOCR: false,
                    reason: "⏸ 待命歸零 0Hz（未啟動 AI，釋放 ANE）"
                )
            }

            // Physical human takeover: never burn 30Hz; keep calm 6Hz (or 2Hz when stationary) for shadow telemetry
            if branch == .humanTakeover {
                burstStart = 0
                burstUntil = 0
                if pixelDiff < 0.018 {
                    if lowMotionSince == 0 { lowMotionSince = now }
                    if (now - lowMotionSince) >= 1.2 {
                        return PerceptionBudget(
                            tier: .idle5Hz, targetHz: 2, depthHz: 2, yoloHz: 2, humanHz: 2, ocrHz: 0,
                            enableDepth: true, enableYOLO: true, enableHuman: true, enableOCR: false,
                            reason: "人類接管靜止省電 2Hz"
                        )
                    }
                } else {
                    lowMotionSince = 0
                }
                return PerceptionBudget(
                    tier: .normal10Hz, targetHz: 6, depthHz: 6, yoloHz: 6, humanHz: 6, ocrHz: 0,
                    enableDepth: true, enableYOLO: true, enableHuman: true, enableOCR: false,
                    reason: "人類接管監測 6Hz"
                )
            }

            // Combat & wanted evasion: cap at 15Hz Depth + 10Hz YOLO (<55% ANE so it never saturates or spills to GPU!)
            if branch == .wantedEvasion || branch == .combat {
                lowMotionSince = 0
                return PerceptionBudget(
                    tier: .burst30Hz, targetHz: 15, depthHz: 15, yoloHz: 10, humanHz: 8, ocrHz: 0,
                    enableDepth: true, enableYOLO: true, enableHuman: true, enableOCR: false,
                    reason: branch == .combat ? "戰鬥交火 15Hz（ANE 防搶佔上限）" : "通緝逃逸 15Hz（ANE 防搶佔上限）"
                )
            }

            // Driving: cap urgent burst at 15Hz Depth + 10Hz YOLO (<55% ANE); calm cruising 8Hz, stopped 3Hz
            if branch == .driving {
                let urgentDriving = frontCollisionRisk || brakeL2 > 140 || speedPolicy == "fast_evade" || pixelDiff > 0.09
                if urgentDriving {
                    lowMotionSince = 0
                    burstUntil = max(burstUntil, now + 0.8)
                    return PerceptionBudget(
                        tier: .burst30Hz, targetHz: 15, depthHz: 15, yoloHz: 10, humanHz: 6, ocrHz: 0,
                        enableDepth: true, enableYOLO: true, enableHuman: true, enableOCR: false,
                        reason: frontCollisionRisk ? "駕駛緊急避障 15Hz（防 ANE 滿載）" : "高速駕駛 15Hz（防 ANE 滿載）"
                    )
                }
                if now < burstUntil {
                    lowMotionSince = 0
                    return PerceptionBudget(
                        tier: .burst30Hz, targetHz: 15, depthHz: 15, yoloHz: 10, humanHz: 6, ocrHz: 0,
                        enableDepth: true, enableYOLO: true, enableHuman: true, enableOCR: false,
                        reason: "駕駛突發事件 15Hz（防 ANE 滿載）"
                    )
                }
                if pixelDiff < 0.015 {
                    if lowMotionSince == 0 { lowMotionSince = now }
                    if (now - lowMotionSince) >= 1.5 {
                        return PerceptionBudget(
                            tier: .idle5Hz, targetHz: 5, depthHz: 4, yoloHz: 5, humanHz: 5, ocrHz: 0,
                            enableDepth: true, enableYOLO: true, enableHuman: true, enableOCR: false,
                            reason: "停車低動態 5Hz"
                        )
                    }
                } else {
                    lowMotionSince = 0
                }
                return PerceptionBudget(
                    tier: .normal10Hz, targetHz: 10, depthHz: 10, yoloHz: 10, humanHz: 10, ocrHz: 0,
                    enableDepth: true, enableYOLO: true, enableHuman: true, enableOCR: false,
                    reason: "一般巡航 10Hz"
                )
            }

            // On-foot / general: ignore wall/NPC frontCollisionRisk & stale burst spam;
            // only burst to 30Hz on genuine high-energy scene cut or explicit fast_evade
            if pixelDiff > 0.14 || speedPolicy == "fast_evade" {
                lowMotionSince = 0
                return PerceptionBudget(
                    tier: .burst30Hz, targetHz: 30, depthHz: 30, yoloHz: 20, humanHz: 10, ocrHz: 0,
                    enableDepth: true, enableYOLO: true, enableHuman: true, enableOCR: false,
                    reason: "步行緊急反應 30Hz"
                )
            }

            // On-foot / idle hysteresis (cleanly drops to 5Hz when stationary / low motion)
            if pixelDiff < 0.018 {
                if lowMotionSince == 0 { lowMotionSince = now }
                if (now - lowMotionSince) >= 1.2 {
                    return PerceptionBudget(
                        tier: .idle5Hz, targetHz: 5, depthHz: 4, yoloHz: 5, humanHz: 5, ocrHz: 0,
                        enableDepth: true, enableYOLO: true, enableHuman: true, enableOCR: false,
                        reason: "低動態省電 5Hz（保留人物/車輛守衛）"
                    )
                }
            } else {
                lowMotionSince = 0
            }

            return PerceptionBudget(
                tier: .normal10Hz, targetHz: 10, depthHz: 10, yoloHz: 10, humanHz: 10, ocrHz: 0,
                enableDepth: true, enableYOLO: true, enableHuman: true, enableOCR: false,
                reason: "日常步行 10Hz"
            )
        }

        lock.withLock { currentBudget = budget }
        return budget
    }
}

// MARK: - 3. Per-Branch Strictly Typed Output Contracts

public struct DrivingBranchOutput: Equatable, Sendable {
    public let steer: Double        // -1.0 (full left) ... +1.0 (full right)
    public let throttle: Double     // 0.0 ... 1.0 (R2)
    public let brake: Double        // 0.0 ... 1.0 (L2)
    public let handbrake: Bool      // Cross (✕) in GTA 6 (R1 is shoot from car!)
    public let cameraYaw: Double    // -1.0 ... +1.0 (RX: smooth camera follow to keep car hood facing forward)
    public let targetSpeed: Double  // 0.0 ... 1.0
    public let reason: String

    public init(
        steer: Double,
        throttle: Double,
        brake: Double,
        handbrake: Bool,
        cameraYaw: Double = 0.0,
        targetSpeed: Double,
        reason: String
    ) {
        self.steer = steer
        self.throttle = throttle
        self.brake = brake
        self.handbrake = handbrake
        self.cameraYaw = cameraYaw
        self.targetSpeed = targetSpeed
        self.reason = reason
    }

    public var summaryText: String {
        let hb = handbrake ? " [手煞]" : ""
        let cam = abs(cameraYaw) > 0.06 ? String(format: " camR=%+.2f", cameraYaw) : ""
        return String(
            format: "steer=%+.2f gas=%.0f%% brk=%.0f%%%@%@ • %@",
            steer, throttle * 100, brake * 100, hb, cam, reason
        )
    }
}

public struct OnFootBranchOutput: Equatable, Sendable {
    public let moveX: Double          // -1.0 ... +1.0 (Left Stick X)
    public let moveY: Double          // -1.0 (forward) ... +1.0 (back) (Left Stick Y)
    public let sprint: Bool           // Cross
    public let cameraYaw: Double      // -1.0 ... +1.0 (Right Stick X)
    public let interactButton: String?
    public let reason: String

    public var summaryText: String {
        let btn = interactButton.map { " btn=\($0)" } ?? ""
        let sp = sprint ? " [衝刺]" : ""
        return String(
            format: "move=(%+.2f,%+.2f) cam=%+.2f%@%@ • 🔒R2鎖定 • %@",
            moveX, moveY, cameraYaw, sp, btn, reason
        )
    }
}

public struct CombatBranchOutput: Equatable, Sendable {
    public let aimYaw: Double
    public let aimPitch: Double
    public let aimL2: Bool
    public let fireR2: Bool
    public let coverR1: Bool
    public let reloadCircle: Bool
    public let reason: String

    public var summaryText: String {
        var tags: [String] = []
        if aimL2 { tags.append("L2瞄準") }
        if fireR2 { tags.append("R2射擊") }
        if coverR1 { tags.append("R1掩體") }
        if reloadCircle { tags.append("○換彈") }
        let tagText = tags.isEmpty ? "警戒" : tags.joined(separator: "+")
        return String(format: "aim=(%+.2f,%+.2f) [%@] • %@", aimYaw, aimPitch, tagText, reason)
    }
}

public struct MenuBranchOutput: Equatable, Sendable {
    public let dpadKey: String?
    public let confirm: Bool
    public let cancel: Bool
    public let tabShift: Int
    public let matchedOCRText: String?
    public let reason: String

    public var summaryText: String {
        var parts: [String] = []
        if let d = dpadKey { parts.append(d) }
        if confirm { parts.append("cross(確認)") }
        if cancel { parts.append("circle(返回)") }
        if tabShift < 0 { parts.append("L1") }
        if tabShift > 0 { parts.append("R1") }
        if let t = matchedOCRText, !t.isEmpty { parts.append("OCR:\"\(t)\"") }
        if parts.isEmpty { parts.append("觀察選單中") }
        return "\(parts.joined(separator: " + ")) • \(reason)"
    }
}

public enum BranchOutput: Sendable {
    case driving(DrivingBranchOutput)
    case onFoot(OnFootBranchOutput)
    case combat(CombatBranchOutput)
    case menu(MenuBranchOutput)
    case wantedEvasion(DrivingBranchOutput)
    case cutsceneHold(reason: String)

    public var branch: AgentBranch {
        switch self {
        case .driving: return .driving
        case .onFoot: return .onFootCV
        case .combat: return .combat
        case .menu: return .menuOCR
        case .wantedEvasion: return .wantedEvasion
        case .cutsceneHold: return .cutsceneDialogue
        }
    }

    public var summaryText: String {
        switch self {
        case .driving(let o): return o.summaryText
        case .onFoot(let o): return o.summaryText
        case .combat(let o): return o.summaryText
        case .menu(let o): return o.summaryText
        case .wantedEvasion(let o): return "🚨 " + o.summaryText
        case .cutsceneHold(let r): return "🔇 靜音待命 • \(r)"
        }
    }
}

// MARK: - 4. Mode Router (Fail-Safe On-Foot Default + Hysteresis)

public struct BranchRoutingInput: Sendable {
    public let ane: ANEPerceptionResult
    public let gps: MinimapPIDOutput?
    public let fastCV: FastCVTelemetry?
    public let cachedVisionScene: String
    public let visionSceneIsFresh: Bool
    public let isConfirmedDriving: Bool
    public let isHumanTakingOver: Bool
    public let isReflexActive: Bool
    public let isCloudEscalating: Bool
    public let lockedBranch: AgentBranch?
    public let hud: HUDPerceptionOutput
    public let underFire: Bool

    public init(
        ane: ANEPerceptionResult,
        gps: MinimapPIDOutput?,
        fastCV: FastCVTelemetry?,
        cachedVisionScene: String,
        visionSceneIsFresh: Bool,
        isConfirmedDriving: Bool,
        isHumanTakingOver: Bool,
        isReflexActive: Bool,
        isCloudEscalating: Bool,
        lockedBranch: AgentBranch?,
        hud: HUDPerceptionOutput = .empty,
        underFire: Bool = false
    ) {
        self.ane = ane
        self.gps = gps
        self.fastCV = fastCV
        self.cachedVisionScene = cachedVisionScene
        self.visionSceneIsFresh = visionSceneIsFresh
        self.isConfirmedDriving = isConfirmedDriving
        self.isHumanTakingOver = isHumanTakingOver
        self.isReflexActive = isReflexActive
        self.isCloudEscalating = isCloudEscalating
        self.lockedBranch = lockedBranch
        self.hud = hud
        self.underFire = underFire
    }
}

public final class BranchModeRouter: @unchecked Sendable {
    private var currentBranch: AgentBranch = .onFootCV // Fail-safe: NEVER default to driving (R2 = shoot on foot!)
    private var candidateBranch: AgentBranch?
    private var candidateStreak: Int = 0
    private let hysteresisFrames: Int

    public init(hysteresisFrames: Int = 3) {
        self.hysteresisFrames = max(1, hysteresisFrames)
    }

    public func reset() {
        currentBranch = .onFootCV
        candidateBranch = nil
        candidateStreak = 0
    }

    public func route(_ input: BranchRoutingInput) -> AgentBranch {
        if input.isHumanTakingOver { return .humanTakeover }
        if input.isReflexActive { return .reflexInterrupt }
        if let locked = input.lockedBranch {
            currentBranch = locked
            return locked
        }
        if input.isCloudEscalating { return .cloudEscalation }

        let rawTarget = inferTargetBranch(input)
        if rawTarget == currentBranch {
            candidateBranch = nil
            candidateStreak = 0
            return currentBranch
        }

        if candidateBranch == rawTarget {
            candidateStreak += 1
        } else {
            candidateBranch = rawTarget
            candidateStreak = 1
        }

        if candidateStreak >= hysteresisFrames {
            currentBranch = rawTarget
            candidateBranch = nil
            candidateStreak = 0
        }
        return currentBranch
    }

    private func inferTargetBranch(_ input: BranchRoutingInput) -> AgentBranch {
        let isMenuScreen = (input.visionSceneIsFresh && input.cachedVisionScene == "menu")
            || (input.ane.cvMode == "menu_or_cutscene" && input.ane.cvModeReason != "cinematic_letterbox")

        // Fix #062 (Defect E4): Never stay trapped in shop/map/pause menu while under fire or solid_white cops spotted us!
        if isMenuScreen && (input.underFire || input.hud.starState == .solidWhite) {
            return .reflexInterrupt
        }
        if isMenuScreen {
            return .menuOCR
        }
        if (input.visionSceneIsFresh && input.cachedVisionScene == "cutscene")
            || (input.ane.cvMode == "menu_or_cutscene" && input.ane.cvModeReason == "cinematic_letterbox") {
            return .cutsceneDialogue
        }

        if input.underFire || (input.visionSceneIsFresh && input.cachedVisionScene == "combat") {
            return .combat
        }

        // Fix Defects E5/E6/E7/E8: Route to wantedEvasion on ANY star color (solidWhite/greyFlash/hollow), wantedStars>=1,
        // or Heat inside minimap red zone — never rely solely on minimap red+blue flash!
        let policeAlert = (input.gps?.policeAlert == true)
            || (input.fastCV?.policeAlert == true)
            || input.hud.wantedStars >= 1
            || input.hud.starState != .none
            || (input.hud.inMinimapRedZone && input.hud.heat.anyActive)
        if policeAlert {
            return .wantedEvasion
        }

        // Unified protagonist height threshold (0.36 with ego car, 0.24 otherwise) matching VehicleSafetyGate — eliminates dual-FSM brain-split!
        let hasPlayerCar = input.ane.detectedObjects.contains { obj in
            let cx = obj.x + obj.w * 0.5
            return obj.isVehicle && obj.w >= 0.22 && cx >= 0.26 && cx <= 0.74 && obj.y2 >= 0.56
        }
        let protagonistOnFoot = input.ane.characterDetected
            && (hasPlayerCar ? input.ane.characterBoxH >= 0.36 : input.ane.characterBoxH >= 0.24)
        if protagonistOnFoot || input.ane.cvMode == "on_foot" {
            return .onFootCV
        }

        if input.isConfirmedDriving || input.ane.cvMode == "driving" || hasPlayerCar {
            return .driving
        }

        return .onFootCV
    }
}

// MARK: - 5. Specialized Branch Policies

public enum DrivingSystem0Policy {
    public static func infer(
        gps: MinimapPIDOutput?,
        ane: ANEPerceptionResult,
        evadePolice: Bool = false
    ) -> DrivingBranchOutput {
        var steer: Double = 0.0
        var throttle: Double = 0.58
        var brake: Double = 0.0
        var handbrake = false
        var reasons: [String] = []

        if let gps, gps.gpsDetected {
            let pidSteer = Double(gps.leftX) / 32767.0
            steer = max(-1.0, min(1.0, pidSteer))
            let absCurv = abs(gps.curvature)
            if absCurv > 0.55 {
                throttle = 0.22
                brake = 0.35
                handbrake = absCurv > 0.80
                reasons.append("急彎減速")
            } else if absCurv > 0.25 {
                throttle = 0.45
                reasons.append("過彎巡航")
            } else {
                throttle = evadePolice ? 0.92 : 0.72
                reasons.append(evadePolice ? "高速甩警" : "直線巡航")
            }
        } else {
            throttle = evadePolice ? 0.75 : 0.45
            reasons.append("無導航線沿道路")
        }

        if ane.depthAvailable {
            if ane.frontCollisionRisk {
                throttle = 0.0
                brake = 0.75
                steer = max(-1.0, min(1.0, steer * 0.4 + ane.depthSteerBias * 0.85))
                reasons.append("3D避障煞車")
            } else if abs(ane.depthSteerBias) > 0.22 {
                steer = max(-1.0, min(1.0, steer * 0.75 + ane.depthSteerBias * 0.35))
                reasons.append("深度微調")
            }
        }

        // Active Right-Stick Camera Alignment: smoothly swing RX behind the turning car & toward road ahead
        // so the vehicle hood always faces forward in the center of the camera view.
        var rawCamYaw = abs(steer) > 0.10 ? steer * 0.45 : 0.0
        if let gps, gps.gpsDetected, abs(gps.nearOffset) > 0.15 {
            rawCamYaw += gps.nearOffset * 0.22
        } else if ane.depthAvailable, abs(ane.depthSteerBias) > 0.25 {
            rawCamYaw += ane.depthSteerBias * 0.18
        }
        let cameraYaw = max(-0.55, min(0.55, rawCamYaw))

        return DrivingBranchOutput(
            steer: steer,
            throttle: throttle,
            brake: brake,
            handbrake: handbrake,
            cameraYaw: cameraYaw,
            targetSpeed: throttle,
            reason: reasons.joined(separator: "+")
        )
    }
}

public enum OnFootCVPolicy {
    public static func infer(
        ane: ANEPerceptionResult,
        evadePolice: Bool = false,
        gps: DirectCVFrame? = nil
    ) -> OnFootBranchOutput {
        var camYaw = max(-1.0, min(1.0, Double(ane.cameraCenterRightX) / 32767.0))
        let interact: String? = (ane.promptDetected && ane.promptSuggestedButton != "none")
            ? ane.promptSuggestedButton
            : nil

        var moveX = 0.0
        var moveY = -0.78
        var reason = evadePolice ? "步行奔逃躲警" : "步行前進"

        if let interact {
            moveY = 0.0
            reason = "偵測提示鍵(\(interact))"
        } else if ane.depthAvailable && ane.frontCollisionRisk {
            moveX = ane.depthSteerBias >= 0 ? 0.8 : -0.8
            moveY = -0.25
            reason = "繞開前方障礙"
        } else if let g = gps, g.gpsDetected {
            // Waypoint active: head directly toward the green/cyan GPS route direction!
            let gpsErr = max(-1.0, min(1.0, g.nearOffset * 0.65 + g.farOffset * 0.35))
            moveX = max(-0.85, min(0.85, gpsErr * 0.85))
            moveY = -0.90
            camYaw = max(-0.65, min(0.65, gpsErr * 0.55))
            reason = String(format: "沿綠色導航前進(%+.2f)", gpsErr)
        } else if ane.depthAvailable && abs(ane.depthSteerBias) > 0.2 {
            moveX = max(-0.7, min(0.7, ane.depthSteerBias * 0.6))
            reason = evadePolice ? "鑽巷躲警" : "沿開闊路徑步行"
        }

        return OnFootBranchOutput(
            moveX: moveX,
            moveY: moveY,
            sprint: interact == nil && (!ane.frontCollisionRisk || evadePolice),
            cameraYaw: camYaw,
            interactButton: interact,
            reason: reason
        )
    }
}

public enum MenuOCRClosedLoopPolicy {
    public static func infer(ane: ANEPerceptionResult, shortTermGoal: String) -> MenuBranchOutput {
        let goalLower = shortTermGoal.lowercased()
        let wantsMap = goalLower.contains("地圖") || goalLower.contains("map") || goalLower.contains("目的地") || goalLower.contains("導航")

        for text in ane.allOCRTexts {
            let lower = text.lowercased()
            if wantsMap && (lower.contains("map") || lower.contains("地圖")) {
                return MenuBranchOutput(
                    dpadKey: nil, confirm: true, cancel: false, tabShift: 0,
                    matchedOCRText: text, reason: "對準地圖項目確認"
                )
            }
            if !wantsMap && (lower.contains("resume") || lower.contains("繼續")) {
                return MenuBranchOutput(
                    dpadKey: nil, confirm: true, cancel: false, tabShift: 0,
                    matchedOCRText: text, reason: "返回遊戲"
                )
            }
        }

        return MenuBranchOutput(
            dpadKey: nil, confirm: false, cancel: !wantsMap, tabShift: 0,
            matchedOCRText: ane.allOCRTexts.first,
            reason: wantsMap ? "等待選單 OCR 定位目標" : "非目標選單，準備返回"
        )
    }
}

// MARK: - 6. Safety Arbiter (Unified 19-Dim Output + Hard R2/L2 Zero on Non-Driving Exit)

public struct ArbitratedControllerPacket: Sendable {
    public let buttons: UInt32
    public let l2State: UInt8
    public let r2State: UInt8
    public let leftX: Int16
    public let leftY: Int16
    public let rightX: Int16
    public let rightY: Int16
    public let activeKeys: Set<String>
    public let branch: AgentBranch
    public let isBlending: Bool
    public let summary: String
}

public final class SafetyArbiter: @unchecked Sendable {
    private var lastBranch: AgentBranch = .onFootCV
    private var transitionStartTime: TimeInterval = 0
    private let blendDurationSeconds: TimeInterval = 0.25

    private var prevLX: Double = 0
    private var prevLY: Double = 0
    private var prevRX: Double = 0
    private var prevRY: Double = 0
    private var prevR2: Double = 0
    private var prevL2: Double = 0

    public init() {}

    public func reset() {
        prevLX = 0; prevLY = 0; prevRX = 0; prevRY = 0; prevR2 = 0; prevL2 = 0
        transitionStartTime = 0
    }

    public func arbitrate(output: BranchOutput, now: TimeInterval = Date().timeIntervalSinceReferenceDate) -> ArbitratedControllerPacket {
        let branch = output.branch
        if branch != lastBranch {
            lastBranch = branch
            transitionStartTime = now
            // Hard-zero triggers immediately when leaving driving/combat so residual R2 NEVER fires a shot on foot!
            if branch != .driving && branch != .wantedEvasion && branch != .combat {
                prevR2 = 0
                prevL2 = 0
            }
        }

        var rawLX = 0.0
        var rawLY = 0.0
        var rawRX = 0.0
        var rawRY = 0.0
        var rawR2 = 0.0
        var rawL2 = 0.0
        var buttons: UInt32 = 0
        var keys = Set<String>()

        switch output {
        case .driving(let d), .wantedEvasion(let d):
            rawLX = clamp(d.steer, -1.0, 1.0)
            rawRX = clamp(d.cameraYaw, -0.60, 0.60)
            rawR2 = clamp(d.throttle, 0.0, 1.0)
            rawL2 = clamp(d.brake, 0.0, 1.0)
            if d.handbrake {
                // GTA 6: Handbrake moved from R1 to Cross (✕) because R1 shoots out the car window!
                buttons |= UInt32(CB_BTN_CROSS)
                keys.insert("cross")
            }
            if rawR2 > 0.02 { keys.insert("r2") }
            if rawL2 > 0.02 { keys.insert("l2") }

        case .onFoot(let f):
            rawLX = clamp(f.moveX, -1.0, 1.0)
            rawLY = clamp(f.moveY, -1.0, 1.0)
            rawRX = clamp(f.cameraYaw, -1.0, 1.0)
            if f.sprint {
                // GTA 6: Run/Sprint uses Cross (✕); L3/○ toggles stealth crouch (only for robbery/hiding from police!)
                buttons |= UInt32(CB_BTN_CROSS)
                keys.insert("cross")
            }
            if let btn = f.interactButton {
                applyNamedButton(btn, buttons: &buttons, keys: &keys)
            }

        case .combat(let c):
            rawRX = clamp(c.aimYaw, -1.0, 1.0)
            rawRY = clamp(c.aimPitch, -1.0, 1.0)
            rawL2 = c.aimL2 ? 1.0 : 0.0
            rawR2 = c.fireR2 ? 1.0 : 0.0
            if c.aimL2 { keys.insert("l2") }
            if c.fireR2 { keys.insert("r2") }
            if c.coverR1 { buttons |= UInt32(CB_BTN_R1); keys.insert("r1") }
            if c.reloadCircle { buttons |= UInt32(CB_BTN_CIRCLE); keys.insert("circle") }

        case .menu(let m):
            if let dpad = m.dpadKey {
                applyNamedButton(dpad, buttons: &buttons, keys: &keys)
            }
            if m.confirm {
                buttons |= UInt32(CB_BTN_CROSS)
                keys.insert("cross")
            }
            if m.cancel {
                buttons |= UInt32(CB_BTN_CIRCLE)
                keys.insert("circle")
            }
            if m.tabShift < 0 {
                buttons |= UInt32(CB_BTN_L1)
                keys.insert("l1")
            } else if m.tabShift > 0 {
                buttons |= UInt32(CB_BTN_R1)
                keys.insert("r1")
            }

        case .cutsceneHold:
            break
        }

        let elapsed = now - transitionStartTime
        let isBlending = transitionStartTime > 0 && elapsed >= 0 && elapsed < blendDurationSeconds
        let alpha: Double = isBlending ? max(0.15, min(1.0, elapsed / blendDurationSeconds)) : 1.0

        let lx = lerp(prevLX, rawLX, alpha)
        let ly = lerp(prevLY, rawLY, alpha)
        let rx = lerp(prevRX, rawRX, alpha)
        let ry = lerp(prevRY, rawRY, alpha)
        // Triggers NEVER blend into non-driving/non-combat branches!
        let triggerAllowed = (branch == .driving || branch == .wantedEvasion || branch == .combat)
        let r2 = triggerAllowed ? lerp(prevR2, rawR2, alpha) : 0.0
        let l2 = triggerAllowed ? lerp(prevL2, rawL2, alpha) : 0.0

        prevLX = lx; prevLY = ly; prevRX = rx; prevRY = ry; prevR2 = r2; prevL2 = l2

        return ArbitratedControllerPacket(
            buttons: buttons,
            l2State: UInt8(clamping: Int((l2 * 255.0).rounded())),
            r2State: UInt8(clamping: Int((r2 * 255.0).rounded())),
            leftX: Int16(max(-32767, min(32767, Int((lx * 32767.0).rounded())))),
            leftY: Int16(max(-32767, min(32767, Int((ly * 32767.0).rounded())))),
            rightX: Int16(max(-32767, min(32767, Int((rx * 32767.0).rounded())))),
            rightY: Int16(max(-32767, min(32767, Int((ry * 32767.0).rounded())))),
            activeKeys: keys,
            branch: branch,
            isBlending: isBlending,
            summary: output.summaryText
        )
    }

    private func clamp(_ v: Double, _ lo: Double, _ hi: Double) -> Double {
        max(lo, min(hi, v))
    }

    private func lerp(_ a: Double, _ b: Double, _ t: Double) -> Double {
        a + (b - a) * t
    }

    private func applyNamedButton(_ name: String, buttons: inout UInt32, keys: inout Set<String>) {
        switch name.lowercased() {
        case "cross": buttons |= UInt32(CB_BTN_CROSS); keys.insert("cross")
        case "circle": buttons |= UInt32(CB_BTN_CIRCLE); keys.insert("circle")
        case "square": buttons |= UInt32(CB_BTN_SQUARE); keys.insert("square")
        case "triangle": buttons |= UInt32(CB_BTN_TRIANGLE); keys.insert("triangle")
        case "l1": buttons |= UInt32(CB_BTN_L1); keys.insert("l1")
        case "r1": buttons |= UInt32(CB_BTN_R1); keys.insert("r1")
        case "dpad_up": buttons |= UInt32(CB_BTN_DPAD_UP); keys.insert("dpad_up")
        case "dpad_down": buttons |= UInt32(CB_BTN_DPAD_DOWN); keys.insert("dpad_down")
        case "dpad_left": buttons |= UInt32(CB_BTN_DPAD_LEFT); keys.insert("dpad_left")
        case "dpad_right": buttons |= UInt32(CB_BTN_DPAD_RIGHT); keys.insert("dpad_right")
        default: break
        }
    }
}
