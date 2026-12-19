import Foundation

// MARK: - Rolling Step Trajectory Record

public struct System2StepRecord: Codable, Sendable, Identifiable, Equatable {
    public let id: UUID
    public let timestamp: String
    public let recordedAt: TimeInterval
    public let situation: String
    public let activeBranch: String
    public let actionSummary: String
    public let motionEnergy: Double
    public let vlmObservation: String
    public let microGoal: String

    public init(
        id: UUID = UUID(),
        timestamp: String,
        recordedAt: TimeInterval = Date().timeIntervalSinceReferenceDate,
        situation: String,
        activeBranch: String,
        actionSummary: String,
        motionEnergy: Double,
        vlmObservation: String,
        microGoal: String
    ) {
        self.id = id
        self.timestamp = timestamp
        self.recordedAt = recordedAt
        self.situation = situation
        self.activeBranch = activeBranch
        self.actionSummary = actionSummary
        self.motionEnergy = motionEnergy
        self.vlmObservation = vlmObservation
        self.microGoal = microGoal
    }

    public var promptLine: String {
        let obs = vlmObservation.isEmpty ? "-" : String(vlmObservation.prefix(64))
        let act = actionSummary.isEmpty ? "-" : String(actionSummary.prefix(48))
        let mg = microGoal.isEmpty ? "-" : String(microGoal.prefix(40))
        return "[\(timestamp)] sit=\(situation) branch=\(activeBranch) motion=\(String(format: "%.3f", motionEnergy)) act=\(act) vlm=\(obs) micro=\(mg)"
    }
}

// MARK: - System 2 Deliberation Output State

public struct System2State: Codable, Sendable, Identifiable, Equatable {
    public let id: UUID
    public let status: String // progressing | slow_progress | stuck_loop | blocked | completed
    public let goalProgressPct: Int // 0...100
    public let distanceAssessment: String
    public let stuckScore: Double // 0...1
    public let stuckDiagnosis: String
    public let microGoal: String
    public let recommendedSkill: String // follow | unstuck_reverse | exit_vehicle | enter_vehicle | menu_nav | combat | evade | stop
    public let nextSteps: [String]
    public let thinkingSource: String // "🏠 本地 System 2" | "☁️ 雲端 System 2"
    public let latencyMs: Int
    public let timestamp: String

    public static let validSkills: Set<String> = [
        // 1. Legacy & Exploration / Movement
        "follow",
        "walk_explore",
        "stop",
        "exit_vehicle",
        // 2. Menu & Map Index (Clothing / Barber / Pay'n'Spray / Fence / Store + #062 Emergency Abort)
        "menu_nav",
        "abort_menu_escape",
        "map_open_index",
        "map_find_clothing",
        "map_find_barber",
        "map_find_spray_chop",
        "map_find_fence",
        "map_find_store",
        "shop_menu_select",
        // 3. Wanted Evasion & GTA 6 Heat Disguise (衣架/人臉/車輛/槍枝/雙人)
        "evade",
        "evade_break_los",
        "hide_flash_stars",
        "leave_red_zone",
        "holster_weapon",
        "quick_shed_disguise",
        "swap_trunk_outfit",
        "change_clothes_shop",
        "change_hair_barber",
        "split_partner",
        // 4. Vehicle, Carjack & Chop Shop Selling
        "scan_car_waink",
        "approach_car_door",
        "enter_vehicle",
        "solve_lockpick",
        "ditch_hot_car",
        "respray_paynspray",
        "sell_car_chopshop",
        // 5. Robbery & Fence Goods
        "park_getaway_ready",
        "enter_building",
        "disable_cctv_alarm",
        "intimidate_clerk",
        "loot_cash_goods",
        "fence_stolen_goods",
        // 6. Combat, QTE & Recovery
        "solve_brawl_qte",
        "combat",
        "cover_heal",
        "unstuck_reverse"
    ]

    public init(
        id: UUID = UUID(),
        status: String,
        goalProgressPct: Int,
        distanceAssessment: String,
        stuckScore: Double,
        stuckDiagnosis: String,
        microGoal: String,
        recommendedSkill: String,
        nextSteps: [String],
        thinkingSource: String,
        latencyMs: Int,
        timestamp: String
    ) {
        self.id = id
        self.status = status
        self.goalProgressPct = max(0, min(100, goalProgressPct))
        self.distanceAssessment = distanceAssessment
        self.stuckScore = max(0.0, min(1.0, stuckScore))
        self.stuckDiagnosis = stuckDiagnosis
        self.microGoal = microGoal
        let cleanSkill = recommendedSkill.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        self.recommendedSkill = Self.validSkills.contains(cleanSkill) ? cleanSkill : "follow"
        self.nextSteps = nextSteps
        self.thinkingSource = thinkingSource
        self.latencyMs = max(0, latencyMs)
        self.timestamp = timestamp
    }

    public static let idle = System2State(
        status: "progressing",
        goalProgressPct: 0,
        distanceAssessment: "待命（啟動 AI 後開始持續評估目標進度與卡住狀態）",
        stuckScore: 0.0,
        stuckDiagnosis: "",
        microGoal: "",
        recommendedSkill: "follow",
        nextSteps: [],
        thinkingSource: "🏠 本地 System 2",
        latencyMs: 0,
        timestamp: "-"
    )

    public var isStuck: Bool {
        status == "stuck_loop" || status == "blocked" || stuckScore >= 0.55
    }

    /// Validated lowercase skill token for direct pure-local execution.
    public var normalizedSkill: String {
        let clean = recommendedSkill.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return Self.validSkills.contains(clean) ? clean : "follow"
    }

    /// Direct execution hint for `NativeChiakiSession`: approach nearby vehicle and press △ to board.
    public var shouldBoardNearbyCar: Bool {
        if normalizedSkill == "enter_vehicle" {
            return true
        }
        guard normalizedSkill != "exit_vehicle",
              normalizedSkill != "combat",
              normalizedSkill != "menu_nav" else {
            return false
        }
        let hintText = (microGoal + " " + (nextSteps.first ?? "")).lowercased()
        let boardKeywords = ["上車", "按△", "按 Δ", "enter_vehicle", "進車", "搭車"]
        return boardKeywords.contains { hintText.contains($0) }
    }

    /// Direct execution hint for `NativeChiakiSession`: execute unstuck reverse / lateral evade turn.
    public var shouldUnstuckTurn: Bool {
        if normalizedSkill == "unstuck_reverse" || normalizedSkill == "evade" {
            return true
        }
        return isStuck
            && !shouldBoardNearbyCar
            && normalizedSkill != "menu_nav"
            && normalizedSkill != "combat"
            && normalizedSkill != "stop"
    }

    public var statusLabelZh: String {
        switch status {
        case "progressing": return "🟢 穩定推進"
        case "slow_progress": return "🟡 進度緩慢"
        case "stuck_loop": return "🟠 卡住循環"
        case "blocked": return "🔴 受阻中斷"
        case "completed": return "✅ 目標達成"
        default: return status
        }
    }
}

// MARK: - Local VLM Menu Navigation Response

public struct VLMMenuNavResponse: Codable, Sendable {
    public let screenType: String
    public let highlighted: String
    public let action: String
    public let reason: String
    public let latencyMs: Int

    enum CodingKeys: String, CodingKey {
        case screenType = "screen_type"
        case highlighted
        case action
        case reason
        case latencyMs = "latency_ms"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.screenType = (try? c.decode(String.self, forKey: .screenType)) ?? "unknown"
        self.highlighted = (try? c.decode(String.self, forKey: .highlighted)) ?? ""
        self.action = ((try? c.decode(String.self, forKey: .action)) ?? "wait").lowercased()
        self.reason = (try? c.decode(String.self, forKey: .reason)) ?? ""
        if let d = try? c.decode(Double.self, forKey: .latencyMs) {
            self.latencyMs = Int(d.rounded())
        } else {
            self.latencyMs = (try? c.decode(Int.self, forKey: .latencyMs)) ?? 0
        }
    }

    public var isGameplay: Bool {
        screenType.lowercased() == "gameplay"
    }

    public static let validDiscreteButtons: Set<String> = [
        "cross", "circle", "square", "triangle",
        "dpad_up", "dpad_down", "dpad_left", "dpad_right",
        "l1", "r1", "options", "touchpad"
    ]

    public var normalizedButton: String? {
        let a = action.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return Self.validDiscreteButtons.contains(a) ? a : nil
    }
}

// MARK: - System 2 Deliberator Actor

public actor System2Deliberator {
    public static let localThinkEndpoint = "http://127.0.0.1:8787/v1/system2_think"
    public static let localMenuNavEndpoint = "http://127.0.0.1:8787/v1/vlm_menu_nav"
    public static let cloudModelID = "gemini-3.8-flash"

    private let maxSteps = 15
    private var steps: [System2StepRecord] = []
    private var lastSceneSignature: String = ""
    private var lastSceneChangeAt: TimeInterval = 0

    private static let timeFormatter: DateFormatter = {
        let df = DateFormatter()
        df.dateFormat = "HH:mm:ss"
        return df
    }()

    public init() {}

    public func reset() {
        steps.removeAll()
        lastSceneSignature = ""
        lastSceneChangeAt = 0
    }

    public func recordStep(_ step: System2StepRecord) {
        steps.append(step)
        if steps.count > maxSteps {
            steps.removeFirst(steps.count - maxSteps)
        }

        let obsNorm = step.vlmObservation
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        let sig = "\(step.activeBranch)|\(obsNorm.prefix(48))"
        if lastSceneChangeAt == 0 || sig != lastSceneSignature {
            lastSceneSignature = sig
            lastSceneChangeAt = step.recordedAt
        }
    }

    public func recentSteps(limit: Int = 15) -> [System2StepRecord] {
        guard limit > 0 else { return [] }
        return Array(steps.suffix(limit))
    }

    /// Multi-signal stuck detector (0.0...1.0):
    /// 1. Physical immobility (motionEnergy < 0.015)
    /// 2. Repeated branch/action oscillation
    /// 3. Zero VLM scene progression for >15s
    public func computeStuckScore(now: TimeInterval = Date().timeIntervalSinceReferenceDate) -> (score: Double, reason: String) {
        guard !steps.isEmpty else {
            return (0.0, "")
        }

        let window = Array(steps.suffix(6))
        var total: Double = 0.0
        var reasons: [String] = []

        // Signal 1: Physical immobility (motionEnergy < 0.015)
        let immobileCount = window.filter { $0.motionEnergy < 0.015 }.count
        let immobileRatio = Double(immobileCount) / Double(max(1, window.count))
        if window.count >= 2 && immobileRatio >= 0.5 {
            let immScore = min(0.45, immobileRatio * 0.45)
            total += immScore
            reasons.append("畫面幾乎靜止(\(immobileCount)/\(window.count)步 motion<0.015)")
        }

        // Signal 2: Repeated branch/action oscillation or identical loop
        if window.count >= 4 {
            let keys = window.map { "\($0.activeBranch)|\($0.actionSummary.prefix(24))" }
            let uniqueCount = Set(keys).count
            let isAlternating = keys.count >= 4
                && keys[keys.count - 1] == keys[keys.count - 3]
                && keys[keys.count - 2] == keys[keys.count - 4]
                && keys[keys.count - 1] != keys[keys.count - 2]
            if uniqueCount == 1 {
                total += 0.35
                reasons.append("重複執行相同動作(\(window.last?.activeBranch ?? ""))")
            } else if isAlternating || uniqueCount <= 2 {
                total += 0.28
                reasons.append("分支/動作來回震盪(\(uniqueCount)種狀態循環)")
            }
        }

        // Signal 3: Zero VLM scene progression for >15s
        if steps.count >= 2 && lastSceneChangeAt > 0 {
            let stagnantSec = now - lastSceneChangeAt
            if stagnantSec > 15.0 {
                let progScore = min(0.40, 0.20 + ((stagnantSec - 15.0) / 25.0) * 0.20)
                total += progScore
                reasons.append("VLM 場景已 \(Int(stagnantSec))s 無推進")
            }
        }

        // Signal 4: Repeated wall/fence/parking-lot obstruction in recent VLM observations
        if window.count >= 3 {
            let obstacleKeywords = ["牆", "圍牆", "圍欄", "柵欄", "欄杆", "停車場", "障礙", "轉角", "wall", "fence", "parking", "barrier", "corner"]
            let obstacleHits = window.filter { step in
                let obs = step.vlmObservation.lowercased()
                return !obs.isEmpty && obstacleKeywords.contains { obs.contains($0) }
            }.count
            if obstacleHits >= 2 {
                total += 0.22
                reasons.append("連續偵測牆面/圍欄/停車場受阻(\(obstacleHits)/\(window.count)步)")
            }
        }

        let clamped = max(0.0, min(1.0, total))
        return (clamped, reasons.joined(separator: "；"))
    }

    // MARK: - Local System 2 (`POST http://127.0.0.1:8787/v1/system2_think`)

    public func deliberateLocal(
        longTermGoal: String,
        shortTermGoal: String,
        currentState: String,
        vlmObservation: String = "",
        yoloHudSummary: String = "",
        stuckScore: Double,
        stuckReason: String,
        modelID: String? = nil
    ) async throws -> System2State {
        guard let url = URL(string: Self.localThinkEndpoint) else {
            throw URLError(.badURL)
        }

        let started = Date().timeIntervalSinceReferenceDate
        let stepLines = recentSteps(limit: 12).map { $0.promptLine }
        var enrichedStateParts: [String] = [currentState]
        let trimmedVLM = vlmObservation.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmedVLM.isEmpty {
            enrichedStateParts.append("VLM=[\(String(trimmedVLM.prefix(120)))]")
        }
        let trimmedYolo = yoloHudSummary.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmedYolo.isEmpty {
            enrichedStateParts.append("YOLO_HUD=[\(String(trimmedYolo.prefix(120)))]")
        }
        let trimmedReason = stuckReason.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmedReason.isEmpty {
            enrichedStateParts.append("STUCK_REASON=[\(trimmedReason)]")
        }

        var payload: [String: Any] = [
            "long_term_goal": longTermGoal,
            "short_term_goal": shortTermGoal,
            "recent_steps": stepLines,
            "current_state": enrichedStateParts.joined(separator: " "),
            "stuck_score": stuckScore
        ]
        if let modelID, !modelID.isEmpty, modelID != "disabled" {
            payload["model_id"] = modelID
        }

        var req = URLRequest(url: url)
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.timeoutInterval = 30.0
        req.httpBody = try JSONSerialization.data(withJSONObject: payload)

        let (data, response) = try await URLSession.shared.data(for: req)
        guard let http = response as? HTTPURLResponse, (200..<300).contains(http.statusCode) else {
            let code = (response as? HTTPURLResponse)?.statusCode ?? -1
            throw NSError(
                domain: "System2Deliberator",
                code: code,
                userInfo: [NSLocalizedDescriptionKey: "Local system2_think HTTP \(code)"]
            )
        }

        let measuredMs = Int(((Date().timeIntervalSinceReferenceDate - started) * 1000.0).rounded())
        return try Self.parseSystem2Payload(
            data: data,
            fallbackStuckScore: stuckScore,
            fallbackStuckReason: stuckReason,
            thinkingSource: "🏠 本地 System 2",
            measuredLatencyMs: measuredMs
        )
    }

    // MARK: - Cloud System 2 (`gemini-3.8-flash`)

    public func deliberateCloud(
        apiKey: String,
        longTermGoal: String,
        shortTermGoal: String,
        currentState: String,
        vlmObservation: String,
        yoloHudSummary: String,
        stuckScore: Double,
        stuckReason: String,
        jpegData: Data? = nil
    ) async throws -> System2State {
        let endpoint = "https://generativelanguage.googleapis.com/v1beta/models/\(Self.cloudModelID):generateContent?key=\(apiKey)"
        guard let url = URL(string: endpoint) else {
            throw URLError(.badURL)
        }

        let started = Date().timeIntervalSinceReferenceDate
        let stepLines = recentSteps(limit: 12).map { $0.promptLine }.joined(separator: "\n")

        let prompt = """
        你是 PS5 遊戲 AI 的高階「System 2 深度策略救援大腦」。請根據玩家目標、近期 12 步軌跡、VLM 觀察、YOLO/HUD 感知與卡住指標，以繁體中文輸出嚴格 JSON（不要 markdown 標記）。

        【長期目標】\(longTermGoal)
        【短期目標】\(shortTermGoal)
        【當前狀態】\(currentState)
        【VLM 最新觀察】\(vlmObservation.isEmpty ? "無" : vlmObservation)
        【YOLO/HUD 感知】\(yoloHudSummary.isEmpty ? "無" : yoloHudSummary)
        【卡住分數】\(String(format: "%.2f", stuckScore))（原因：\(stuckReason.isEmpty ? "無" : stuckReason)）
        【最近 12 步軌跡】
        \(stepLines.isEmpty ? "(尚無歷史步驟)" : stepLines)

        請回傳嚴格 JSON 物件，欄位必須完全符合：
        {
          "status": "progressing|slow_progress|stuck_loop|blocked|completed",
          "goal_progress_pct": 0到100的整數,
          "distance_assessment": "一句話評估距離短期目標還有多遠",
          "stuck_diagnosis": "若卡住請說明具體根因；沒卡住填空字串",
          "micro_goal": "接下來 5~10 秒最具體可執行的微目標（繁體中文，25字內）",
          "recommended_skill": "follow|unstuck_reverse|exit_vehicle|enter_vehicle|menu_nav|combat|evade|stop",
          "next_steps": ["步驟1", "步驟2", "步驟3"]
        }
        """

        var parts: [[String: Any]] = [["text": prompt]]
        if let jpegData, !jpegData.isEmpty {
            parts.append([
                "inline_data": [
                    "mime_type": "image/jpeg",
                    "data": jpegData.base64EncodedString()
                ]
            ])
        }

        let body: [String: Any] = [
            "contents": [["role": "user", "parts": parts]],
            "generationConfig": [
                "temperature": 0.2,
                "maxOutputTokens": 512,
                "responseMimeType": "application/json"
            ]
        ]

        var req = URLRequest(url: url)
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.timeoutInterval = 35.0
        req.httpBody = try JSONSerialization.data(withJSONObject: body)

        let (data, response) = try await URLSession.shared.data(for: req)
        guard let http = response as? HTTPURLResponse, (200..<300).contains(http.statusCode) else {
            let code = (response as? HTTPURLResponse)?.statusCode ?? -1
            let errBody = String(data: data, encoding: .utf8) ?? ""
            throw NSError(
                domain: "System2Deliberator",
                code: code,
                userInfo: [NSLocalizedDescriptionKey: "Cloud Gemini HTTP \(code): \(errBody.prefix(160))"]
            )
        }

        let measuredMs = Int(((Date().timeIntervalSinceReferenceDate - started) * 1000.0).rounded())

        guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              let candidates = root["candidates"] as? [[String: Any]],
              let content = candidates.first?["content"] as? [String: Any],
              let respParts = content["parts"] as? [[String: Any]] else {
            throw NSError(
                domain: "System2Deliberator",
                code: -2,
                userInfo: [NSLocalizedDescriptionKey: "Gemini 回應缺少 candidates/parts"]
            )
        }

        let combinedText = respParts.compactMap { $0["text"] as? String }.joined(separator: "\n")
        let jsonData = Self.extractJSONObjectData(from: combinedText) ?? Data(combinedText.utf8)

        return try Self.parseSystem2Payload(
            data: jsonData,
            fallbackStuckScore: stuckScore,
            fallbackStuckReason: stuckReason,
            thinkingSource: "☁️ 雲端 System 2",
            measuredLatencyMs: measuredMs
        )
    }

    // MARK: - Unified Deliberation (Local First, Escalate to Cloud When Stuck)

    public func deliberate(
        longTermGoal: String,
        shortTermGoal: String,
        currentState: String,
        vlmObservation: String,
        yoloHudSummary: String,
        localModelID: String?,
        apiKey: String?,
        allowsCloud: Bool,
        forceCloud: Bool = false,
        jpegData: Data? = nil
    ) async -> System2State {
        let (stuckScore, stuckReason) = computeStuckScore()
        let trimmedKey = apiKey?.trimmingCharacters(in: .whitespacesAndNewlines)
        let canUseCloud = allowsCloud && (trimmedKey?.isEmpty == false)

        // Direct Cloud path if stuckScore >= 0.68 or explicitly requested
        if canUseCloud, let key = trimmedKey, (stuckScore >= 0.68 || forceCloud) {
            do {
                return try await deliberateCloud(
                    apiKey: key,
                    longTermGoal: longTermGoal,
                    shortTermGoal: shortTermGoal,
                    currentState: currentState,
                    vlmObservation: vlmObservation,
                    yoloHudSummary: yoloHudSummary,
                    stuckScore: stuckScore,
                    stuckReason: stuckReason,
                    jpegData: jpegData
                )
            } catch {
                // Fall through to local System 2 if cloud call fails
            }
        }

        // Local System 2 first
        do {
            let localState = try await deliberateLocal(
                longTermGoal: longTermGoal,
                shortTermGoal: shortTermGoal,
                currentState: currentState,
                vlmObservation: vlmObservation,
                yoloHudSummary: yoloHudSummary,
                stuckScore: stuckScore,
                stuckReason: stuckReason,
                modelID: localModelID
            )
            // Escalate to Cloud if local System 2 diagnoses stuck_loop/blocked and cloud is allowed
            if canUseCloud, let key = trimmedKey,
               (localState.status == "stuck_loop" || localState.status == "blocked") {
                if let cloudState = try? await deliberateCloud(
                    apiKey: key,
                    longTermGoal: longTermGoal,
                    shortTermGoal: shortTermGoal,
                    currentState: currentState,
                    vlmObservation: vlmObservation,
                    yoloHudSummary: yoloHudSummary,
                    stuckScore: max(stuckScore, 0.70),
                    stuckReason: localState.stuckDiagnosis.isEmpty ? stuckReason : localState.stuckDiagnosis,
                    jpegData: jpegData
                ) {
                    return cloudState
                }
            }
            return localState
        } catch {
            // Graceful heuristic fallback so UI & loop remain responsive even while local server warms up
            let nowStr = Self.timeFormatter.string(from: Date())
            let fallbackStatus: String = stuckScore >= 0.55 ? "stuck_loop" : (stuckScore >= 0.35 ? "slow_progress" : "progressing")
            let contextBlob = "\(currentState) \(vlmObservation) \(yoloHudSummary)".lowercased()
            let isDriving = contextBlob.contains("branch=driving") || contextBlob.contains("scene=driving") || contextBlob.contains("cv=driving")
            let nearVehicle = !isDriving && ["car", "truck", "bus", "motorcycle", "汽車", "車輛", "卡車", "停車場", "上車"].contains { contextBlob.contains($0) }
            let fallbackSkill: String
            let fallbackMicroGoal: String
            let fallbackSteps: [String]
            if stuckScore >= 0.55 {
                if isDriving {
                    fallbackSkill = "unstuck_reverse"
                    fallbackMicroGoal = "按L2倒車並轉向脫離卡點"
                    fallbackSteps = ["按 L2 倒車並打方向盤", "重新確認導航方向前進"]
                } else if nearVehicle {
                    fallbackSkill = "enter_vehicle"
                    fallbackMicroGoal = "靠近車輛按△上車"
                    fallbackSteps = ["靠近附近停放車輛按 △ 上車", "上車後按 R2 沿導航線駛離"]
                } else {
                    fallbackSkill = "evade"
                    fallbackMicroGoal = "側向繞開牆面圍欄並重對導航線"
                    fallbackSteps = ["向側後方繞開障礙物", "重新對準小地圖導航方向前進"]
                }
            } else {
                fallbackSkill = "follow"
                fallbackMicroGoal = ""
                fallbackSteps = []
            }
            return System2State(
                status: fallbackStatus,
                goalProgressPct: 0,
                distanceAssessment: "本地 System 2 暫時無法連線，改用多訊號啟發式監測",
                stuckScore: stuckScore,
                stuckDiagnosis: stuckReason.isEmpty ? error.localizedDescription : stuckReason,
                microGoal: fallbackMicroGoal,
                recommendedSkill: fallbackSkill,
                nextSteps: fallbackSteps,
                thinkingSource: "🏠 本地 System 2",
                latencyMs: 0,
                timestamp: nowStr
            )
        }
    }

    // MARK: - Local VLM Menu Navigation (`POST http://127.0.0.1:8787/v1/vlm_menu_nav`)

    public static func requestVLMMenuNav(
        jpegData: Data,
        goal: String,
        modelID: String? = nil
    ) async throws -> VLMMenuNavResponse {
        guard let url = URL(string: localMenuNavEndpoint) else {
            throw URLError(.badURL)
        }

        var payload: [String: Any] = [
            "image_b64": jpegData.base64EncodedString(),
            "goal": goal
        ]
        if let modelID, !modelID.isEmpty, modelID != "disabled" {
            payload["model_id"] = modelID
        }

        var req = URLRequest(url: url)
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.timeoutInterval = 30.0
        req.httpBody = try JSONSerialization.data(withJSONObject: payload)

        let (data, response) = try await URLSession.shared.data(for: req)
        guard let http = response as? HTTPURLResponse, (200..<300).contains(http.statusCode) else {
            let code = (response as? HTTPURLResponse)?.statusCode ?? -1
            throw NSError(
                domain: "System2Deliberator",
                code: code,
                userInfo: [NSLocalizedDescriptionKey: "vlm_menu_nav HTTP \(code)"]
            )
        }

        return try JSONDecoder().decode(VLMMenuNavResponse.self, from: data)
    }

    // MARK: - JSON Parsing Helpers

    private static func extractJSONObjectData(from raw: String) -> Data? {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.hasPrefix("{"), trimmed.hasSuffix("}") {
            return Data(trimmed.utf8)
        }
        guard let start = trimmed.firstIndex(of: "{"),
              let end = trimmed.lastIndex(of: "}"),
              start <= end else {
            return nil
        }
        return Data(trimmed[start...end].utf8)
    }

    private static func parseSystem2Payload(
        data: Data,
        fallbackStuckScore: Double,
        fallbackStuckReason: String,
        thinkingSource: String,
        measuredLatencyMs: Int
    ) throws -> System2State {
        let obj: [String: Any]
        if let parsed = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
            obj = parsed
        } else if let raw = String(data: data, encoding: .utf8),
                  let extracted = extractJSONObjectData(from: raw),
                  let parsed = try? JSONSerialization.jsonObject(with: extracted) as? [String: Any] {
            obj = parsed
        } else {
            throw NSError(
                domain: "System2Deliberator",
                code: -3,
                userInfo: [NSLocalizedDescriptionKey: "System 2 JSON 解析失敗"]
            )
        }

        let validStatuses: Set<String> = ["progressing", "slow_progress", "stuck_loop", "blocked", "completed"]
        let rawStatus = (obj["status"] as? String ?? "progressing").lowercased()
        let status = validStatuses.contains(rawStatus) ? rawStatus : "progressing"

        let progressPct: Int
        if let i = obj["goal_progress_pct"] as? Int {
            progressPct = i
        } else if let d = obj["goal_progress_pct"] as? Double {
            progressPct = Int(d.rounded())
        } else if let i = obj["goalProgressPct"] as? Int {
            progressPct = i
        } else {
            progressPct = 0
        }

        let distanceAssessment = (obj["distance_assessment"] as? String)
            ?? (obj["distanceAssessment"] as? String)
            ?? "持續評估目標距離中"

        let rawParsedStuckScore = (obj["stuck_score"] as? Double)
            ?? (obj["stuckScore"] as? Double)
            ?? fallbackStuckScore
        let parsedStuckScore = (status == "stuck_loop" || status == "blocked")
            ? max(rawParsedStuckScore, 0.55)
            : rawParsedStuckScore

        let stuckDiagnosisRaw = (obj["stuck_diagnosis"] as? String)
            ?? (obj["stuckDiagnosis"] as? String)
            ?? ""
        let stuckDiagnosis = stuckDiagnosisRaw.isEmpty ? fallbackStuckReason : stuckDiagnosisRaw

        let microGoal = ((obj["micro_goal"] as? String) ?? (obj["microGoal"] as? String) ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines)

        let rawSkill = ((obj["recommended_skill"] as? String)
            ?? (obj["recommendedSkill"] as? String)
            ?? "follow")
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        let recommendedSkill = System2State.validSkills.contains(rawSkill)
            ? rawSkill
            : ((status == "stuck_loop" || status == "blocked") ? "evade" : "follow")

        let nextSteps = (obj["next_steps"] as? [String])
            ?? (obj["nextSteps"] as? [String])
            ?? []

        let serverLatency: Int
        if let d = obj["latency_ms"] as? Double, d > 0 {
            serverLatency = Int(d.rounded())
        } else if let i = obj["latency_ms"] as? Int, i > 0 {
            serverLatency = i
        } else {
            serverLatency = measuredLatencyMs
        }

        return System2State(
            status: status,
            goalProgressPct: progressPct,
            distanceAssessment: distanceAssessment,
            stuckScore: parsedStuckScore,
            stuckDiagnosis: stuckDiagnosis,
            microGoal: microGoal,
            recommendedSkill: recommendedSkill,
            nextSteps: nextSteps,
            thinkingSource: thinkingSource,
            latencyMs: serverLatency,
            timestamp: timeFormatter.string(from: Date())
        )
    }
}
