import AVFoundation
import CoreGraphics
import CoreVideo
import Foundation
import ImageIO
import UniformTypeIdentifiers

public enum CurriculumLevel: String, CaseIterable, Codable, Identifiable, Sendable {
    case l0aWalk5Steps = "L0a"
    case l0bWalk10Steps = "L0b"
    case l1aPanFindCar = "L1a"
    case l1bApproachCar = "L1b"
    case l2aEnterCarSeat = "L2a"
    case l2bStayInCar3s = "L2b"
    case l3aDriveForward3s = "L3a"
    case l3bSmoothDrive5s = "L3b"
    case l4FollowGPS8s = "L4"
    case l4Drive60s = "L4_60s"
    case l5OnFootMobility = "L5"

    public var id: String { rawValue }

    public static func resolve(_ raw: String) -> CurriculumLevel {
        if let exact = CurriculumLevel(rawValue: raw) { return exact }
        switch raw {
        case "L0": return .l0aWalk5Steps
        case "L1": return .l1bApproachCar
        case "L2": return .l2aEnterCarSeat
        case "L3": return .l3bSmoothDrive5s
        default: return .l0aWalk5Steps
        }
    }

    public var titleZh: String {
        switch self {
        case .l0aWalk5Steps: return "L0a 純直線走 5 步"
        case .l0bWalk10Steps: return "L0b 走 10 步＋微避障"
        case .l1aPanFindCar: return "L1a 原地轉頭找車"
        case .l1bApproachCar: return "L1b 走到車門旁停下"
        case .l2aEnterCarSeat: return "L2a 車旁按 △ 坐進車內"
        case .l2bStayInCar3s: return "L2b 車內坐穩 3 秒不跳車"
        case .l3aDriveForward3s: return "L3a 車內輕踩油門前進 3 秒"
        case .l3bSmoothDrive5s: return "L3b 平順無碰撞開車 5 秒"
        case .l4FollowGPS8s: return "L4 GPS 導航行駛 8 秒"
        case .l4Drive60s: return "L4_60s 無碰撞連續駕駛 > 60 秒"
        case .l5OnFootMobility: return "L5 步行衝刺避障 10 秒"
        }
    }

    public var allowedControlsZh: String {
        switch self {
        case .l0aWalk5Steps: return "僅開放：左搖桿 L 往前（1 軸）"
        case .l0bWalk10Steps: return "僅開放：左搖桿 L（1 軸微避障）"
        case .l1aPanFindCar: return "僅開放：右搖桿 R 水平掃描（1 軸）"
        case .l1bApproachCar: return "開放：左搖桿 L + 右搖桿 R（2 軸）"
        case .l2aEnterCarSeat: return "開放：L + R + 互動鍵 △"
        case .l2bStayInCar3s: return "鎖定：零按鍵（驗證不誤按 △ 跳車）"
        case .l3aDriveForward3s: return "開放：L 轉向 + R2 油門（禁 △/R1）"
        case .l3bSmoothDrive5s: return "開放：L + R2 油門 + L2 煞車（禁 R1）"
        case .l4FollowGPS8s: return "開放：L + R2 + L2 + 手煞 ✕ + 地圖"
        case .l4Drive60s: return "開放：L 轉向 + R2 油門 + L2 煞車（禁 R1/△，鎖定追尾視角）"
        case .l5OnFootMobility: return "開放：L + R + L3 衝刺 + □ 翻越"
        }
    }

    public var targetSeconds: Double {
        switch self {
        case .l0aWalk5Steps: return 3.5
        case .l0bWalk10Steps: return 6.0
        case .l1aPanFindCar: return 6.0
        case .l1bApproachCar: return 10.0
        case .l2aEnterCarSeat: return 12.0
        case .l2bStayInCar3s: return 4.0
        case .l3aDriveForward3s: return 5.0
        case .l3bSmoothDrive5s: return 8.0
        case .l4FollowGPS8s: return 18.0
        case .l4Drive60s: return 62.0
        case .l5OnFootMobility: return 14.0
        }
    }

    public var defaultTimeoutSeconds: Double {
        switch self {
        case .l0aWalk5Steps: return 10.0
        case .l0bWalk10Steps: return 15.0
        case .l1aPanFindCar: return 15.0
        case .l1bApproachCar: return 22.0
        case .l2aEnterCarSeat: return 28.0
        case .l2bStayInCar3s: return 10.0
        case .l3aDriveForward3s: return 15.0
        case .l3bSmoothDrive5s: return 22.0
        case .l4FollowGPS8s: return 40.0
        case .l4Drive60s: return 95.0
        case .l5OnFootMobility: return 30.0
        }
    }

    public var defaultGoalZh: String {
        switch self {
        case .l0aWalk5Steps: return "[L0a] 僅用左搖桿 L 往前走 5 步，驗證基本位移無卡頓（目標 < 3.5s）。"
        case .l0bWalk10Steps: return "[L0b] 僅用左搖桿 L 往前走 10 步並微調避開側邊障礙（目標 < 6.0s）。"
        case .l1aPanFindCar: return "[L1a] 僅用右搖桿 R 水平慢速掃描，把畫面中一輛車對準中央（目標 < 6.0s）。"
        case .l1bApproachCar: return "[L1b] 用 L+R 雙搖桿鎖定目標車輛並走近停在車門旁（目標 < 10.0s）。"
        case .l2aEnterCarSeat: return "[L2a] 走到車旁按 △ 並真的坐進駕駛座（視覺裁判須確認主角已在車內）。"
        case .l2bStayInCar3s: return "[L2b] 坐進車內後穩定保持 3 秒不誤跳車、安全閘維持載具放行。"
        case .l3aDriveForward3s: return "[L3a] 在車內輕踩 R2 油門平順直線前進 3 秒，背景明顯流動。"
        case .l3bSmoothDrive5s: return "[L3b] 車內無碰撞平順駕駛 5 秒，遇前車自動 L2 減速（禁 R1 開槍）。"
        case .l4FollowGPS8s: return "[L4] 依小地圖綠／青色 GPS 導航線穩定行駛 8 秒。"
        case .l4Drive60s: return "[L4_60s] 車內無碰撞平順連續駕駛超過 60 秒（目標 ≥ 62s），即時 YOLO 避讓前車與 Depth 避障。"
        case .l5OnFootMobility: return "[L5] 步行衝刺（L3）＋繞障翻越（□）連續前進 10 秒。"
        }
    }

    public var defaultFixZh: String {
        switch self {
        case .l0aWalk5Steps: return "單軸 L-Stick 往前全速，排除主角背影誤觸碰撞，錄影後交由本地 VLM 獨立驗證背景位移。"
        case .l0bWalk10Steps: return "單軸 L-Stick 往前＋左右開闊度微調，遇卡牆讓權給看門狗脫困。"
        case .l1aPanFindCar: return "嚴格鎖定僅 R-Stick 慢速掃描（不走路、不繞圈），找到車輛後微調至畫面中央 ±18%。"
        case .l1bApproachCar: return "L+R 視覺伺服鎖定 YOLO 車輛並記憶 1.8s，走近至車寬 ≥ 24% 即停表。"
        case .l2aEnterCarSeat: return "站立主角硬否決防止巴士誤判；走近車輛長按 △ 0.22s，必須無站立主角且確認載具 ≥ 1.5s 並過 VLM 審核。"
        case .l2bStayInCar3s: return "車內靜止／緩行鎖定 3 秒，驗證不會因 VLM 過期文字或偵測抖動誤按 △ 跳車。"
        case .l3aDriveForward3s: return "確認車內無站立主角後平順給 R2 油門 165，以真實前進光流 ≥ 0.014 累計 3 秒並由 VLM 驗證車在動。"
        case .l3bSmoothDrive5s: return "結合 Depth 3D 避障與 R2/L2 平順控車 5 秒，硬攔截 R1 射擊。"
        case .l4FollowGPS8s: return "無導航時先設點，上車後依小地圖綠／青色方向角追蹤行駛 8 秒。"
        case .l4Drive60s: return "CV 無碰撞駕駛控制器：鎖定 rx=0/ry=0 追尾視角，YOLO 即時避讓前車 + Depth 動態調速 + 卡死自動倒車脫困，禁按 R1/△。"
        case .l5OnFootMobility: return "L3 衝刺＋雙搖桿繞障＋看門狗讓權翻越，全程步行鎖定 R2/L2。"
        }
    }

    public var visualPassCriteriaZh: String {
        switch self {
        case .l0aWalk5Steps: return "4 格畫面背景與地面必須明顯往前推進，主角在步行前進且未原地卡死。"
        case .l0bWalk10Steps: return "4 格畫面主角持續往前行走一段距離，背景明顯移動且未卡牆。"
        case .l1aPanFindCar: return "結尾(右下)畫面中必須清楚出現至少一輛可搭乘的汽車／休旅車／貨車在畫面中央附近。"
        case .l1bApproachCar: return "結尾(右下)畫面主角必須已經走到一輛車的旁邊近距離位置。"
        case .l2aEnterCarSeat: return "結尾(右下)畫面主角必須已經坐在車內駕駛視角，畫面中不可再看到主角站在車外！"
        case .l2bStayInCar3s: return "4 格畫面全程維持在車內駕駛視角，結尾主角仍在車內沒有下車。"
        case .l3aDriveForward3s: return "結尾主角在車內且 4 格道路背景有明顯向前行駛移動，不是停在原地或站在車外。"
        case .l3bSmoothDrive5s: return "主角在車內持續向前駕駛 5 秒，道路背景大幅前進且未撞車或下車。"
        case .l4FollowGPS8s: return "主角在車內依導航線持續行駛，背景明顯前進且未下車。"
        case .l4Drive60s: return "全程維持車內追尾駕駛視角，道路背景持續向前移動超過 60 秒且無卡死或主角站在車外。"
        case .l5OnFootMobility: return "主角步行奔跑前進，4 格背景明顯大幅移動且未卡死在牆邊。"
        }
    }
}

public struct AITuningEntry: Codable, Identifiable, Sendable, Equatable {
    public var id: String
    public var timestamp: String
    public var author: String          // "AGY" | "User"
    public var missionGoal: String     // 調適任務目標
    public var observation: String     // 觀察與問題診斷
    public var proposedFix: String     // 建議做法或修正
    public var resultSummary: String   // 改善結果／量化指標
    public var status: String          // "已驗證改善" | "改善中" | "待觀察" | "未改善"
    public var proofVideoFilename: String? // e.g. "proof_20261218_151500.mp4" inside logs/tuning_proofs/
    public var curriculumLevel: String?    // e.g. "L0"..."L5", "L4_60s"
    public var completionTimeSec: Double?  // Measured completion time in seconds
    public var annotatedEvidenceFilename: String? // e.g. "proof_20261218_151500_verified.jpg"
    public var yoloSummary: String?
    public var flowSummary: String?
    public var vlmSummary: String?

    public init(
        id: String = UUID().uuidString,
        timestamp: String,
        author: String,
        missionGoal: String,
        observation: String,
        proposedFix: String,
        resultSummary: String,
        status: String,
        proofVideoFilename: String? = nil,
        curriculumLevel: String? = nil,
        completionTimeSec: Double? = nil,
        annotatedEvidenceFilename: String? = nil,
        yoloSummary: String? = nil,
        flowSummary: String? = nil,
        vlmSummary: String? = nil
    ) {
        self.id = id
        self.timestamp = timestamp
        self.author = author
        self.missionGoal = missionGoal
        self.observation = observation
        self.proposedFix = proposedFix
        self.resultSummary = resultSummary
        self.status = status
        self.proofVideoFilename = proofVideoFilename
        self.curriculumLevel = curriculumLevel
        self.completionTimeSec = completionTimeSec
        self.annotatedEvidenceFilename = annotatedEvidenceFilename
        self.yoloSummary = yoloSummary
        self.flowSummary = flowSummary
        self.vlmSummary = vlmSummary
    }
}

public struct AITuningState: Codable, Sendable, Equatable {
    public var currentAuthor: String
    public var curriculumLevel: String
    public var currentTimeoutSeconds: Double
    public var currentGoal: String
    public var currentObservation: String
    public var currentProposedFix: String
    public var currentExpectedOutcome: String
    public var currentProofVideoFilename: String?
    public var bestTimeByLevel: [String: Double]
    public var passCountByLevel: [String: Int]
    public var attemptCountByLevel: [String: Int]
    public var streakByLevel: [String: Int]
    public var updatedAt: String
    public var history: [AITuningEntry]
    public var lastFailureBundlePath: String?

    public init(
        currentAuthor: String = "AGY",
        curriculumLevel: String = CurriculumLevel.l0aWalk5Steps.rawValue,
        currentTimeoutSeconds: Double = 10.0,
        currentGoal: String = "",
        currentObservation: String = "",
        currentProposedFix: String = "",
        currentExpectedOutcome: String = "",
        currentProofVideoFilename: String? = nil,
        bestTimeByLevel: [String: Double] = [:],
        passCountByLevel: [String: Int] = [:],
        attemptCountByLevel: [String: Int] = [:],
        streakByLevel: [String: Int] = [:],
        updatedAt: String = "",
        history: [AITuningEntry] = [],
        lastFailureBundlePath: String? = nil
    ) {
        self.currentAuthor = currentAuthor
        self.curriculumLevel = curriculumLevel
        self.currentTimeoutSeconds = currentTimeoutSeconds
        self.currentGoal = currentGoal
        self.currentObservation = currentObservation
        self.currentProposedFix = currentProposedFix
        self.currentExpectedOutcome = currentExpectedOutcome
        self.currentProofVideoFilename = currentProofVideoFilename
        self.bestTimeByLevel = bestTimeByLevel
        self.passCountByLevel = passCountByLevel
        self.attemptCountByLevel = attemptCountByLevel
        self.streakByLevel = streakByLevel
        self.updatedAt = updatedAt
        self.history = history
        self.lastFailureBundlePath = lastFailureBundlePath
    }

    public var activeLevel: CurriculumLevel {
        CurriculumLevel.resolve(curriculumLevel)
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.currentAuthor = (try? c.decode(String.self, forKey: .currentAuthor)) ?? "AGY"
        let lvlRaw = (try? c.decode(String.self, forKey: .curriculumLevel)) ?? CurriculumLevel.l0aWalk5Steps.rawValue
        let lvl = CurriculumLevel.resolve(lvlRaw)
        self.curriculumLevel = lvl.rawValue
        self.currentTimeoutSeconds = (try? c.decode(Double.self, forKey: .currentTimeoutSeconds)) ?? lvl.defaultTimeoutSeconds
        self.currentGoal = (try? c.decode(String.self, forKey: .currentGoal)) ?? ""
        self.currentObservation = (try? c.decode(String.self, forKey: .currentObservation)) ?? ""
        self.currentProposedFix = (try? c.decode(String.self, forKey: .currentProposedFix)) ?? ""
        self.currentExpectedOutcome = (try? c.decode(String.self, forKey: .currentExpectedOutcome)) ?? ""
        self.currentProofVideoFilename = try? c.decodeIfPresent(String.self, forKey: .currentProofVideoFilename)
        self.bestTimeByLevel = (try? c.decode([String: Double].self, forKey: .bestTimeByLevel)) ?? [:]
        self.passCountByLevel = (try? c.decodeIfPresent([String: Int].self, forKey: .passCountByLevel)) ?? [:]
        self.attemptCountByLevel = (try? c.decodeIfPresent([String: Int].self, forKey: .attemptCountByLevel)) ?? [:]
        self.streakByLevel = (try? c.decodeIfPresent([String: Int].self, forKey: .streakByLevel)) ?? [:]
        self.updatedAt = (try? c.decode(String.self, forKey: .updatedAt)) ?? ""
        self.history = (try? c.decode([AITuningEntry].self, forKey: .history)) ?? []
        self.lastFailureBundlePath = try? c.decodeIfPresent(String.self, forKey: .lastFailureBundlePath)
    }

    public var missingRequiredFields: [String] {
        var missing: [String] = []
        if currentGoal.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            missing.append("調適任務目標")
        }
        if currentObservation.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            missing.append("目前觀察／問題診斷")
        }
        if currentProposedFix.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            missing.append("建議做法／本次修正")
        }
        return missing
    }

    public var isReadyForAI: Bool {
        missingRequiredFields.isEmpty
    }

    public var passCount: Int {
        history.filter { $0.status == "視覺審核通過" || $0.status == "已驗證改善" || $0.status == "達標成功" }.count
    }

    public var failCount: Int {
        history.filter { $0.status == "視覺審核駁回" || $0.status == "任務失敗" || $0.status == "未改善" }.count
    }

    public func toDictionary() -> [String: Any] {
        let lvl = activeLevel
        return [
            "currentAuthor": currentAuthor,
            "curriculumLevel": lvl.rawValue,
            "curriculumTitle": lvl.titleZh,
            "curriculumControls": lvl.allowedControlsZh,
            "curriculumTargetSec": lvl.targetSeconds,
            "currentTimeoutSeconds": currentTimeoutSeconds,
            "passCount": passCount,
            "failCount": failCount,
            "bestTimeByLevel": bestTimeByLevel,
            "passCountByLevel": passCountByLevel,
            "attemptCountByLevel": attemptCountByLevel,
            "streakByLevel": streakByLevel,
            "currentGoal": currentGoal,
            "currentObservation": currentObservation,
            "currentProposedFix": currentProposedFix,
            "currentExpectedOutcome": currentExpectedOutcome,
            "currentProofVideo": currentProofVideoFilename ?? "",
            "lastFailureBundlePath": lastFailureBundlePath ?? "",
            "updatedAt": updatedAt,
            "isReadyForAI": isReadyForAI,
            "missingRequiredFields": missingRequiredFields,
            "history": history.map { e in
                [
                    "id": e.id,
                    "timestamp": e.timestamp,
                    "author": e.author,
                    "missionGoal": e.missionGoal,
                    "observation": e.observation,
                    "proposedFix": e.proposedFix,
                    "resultSummary": e.resultSummary,
                    "status": e.status,
                    "proofVideo": e.proofVideoFilename ?? "",
                    "curriculumLevel": e.curriculumLevel ?? "",
                    "completionTimeSec": e.completionTimeSec ?? -1.0,
                    "annotatedEvidence": e.annotatedEvidenceFilename ?? "",
                    "annotatedEvidenceFilename": e.annotatedEvidenceFilename ?? "",
                    "yoloSummary": e.yoloSummary ?? "",
                    "flowSummary": e.flowSummary ?? "",
                    "vlmSummary": e.vlmSummary ?? ""
                ] as [String: Any]
            }
        ]
    }
}

public enum AITuningStore {
    private static let formatter: DateFormatter = {
        let f = DateFormatter()
        f.dateFormat = "yyyy-MM-dd HH:mm:ss"
        return f
    }()

    private static let fileTsFormatter: DateFormatter = {
        let f = DateFormatter()
        f.dateFormat = "yyyyMMdd_HHmmss"
        return f
    }()

    public static func nowString() -> String {
        formatter.string(from: Date())
    }

    public static func makeProofFilename() -> String {
        "proof_\(fileTsFormatter.string(from: Date())).mp4"
    }

    public static func fileURL(projectDir: String) -> URL {
        URL(fileURLWithPath: projectDir)
            .appendingPathComponent("logs", isDirectory: true)
            .appendingPathComponent("ai_tuning_state.json")
    }

    public static func proofsDirectoryURL(projectDir: String) -> URL {
        let url = URL(fileURLWithPath: projectDir)
            .appendingPathComponent("logs", isDirectory: true)
            .appendingPathComponent("tuning_proofs", isDirectory: true)
        try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    public static func proofFileURL(projectDir: String, filename: String) -> URL? {
        let safe = URL(fileURLWithPath: filename).lastPathComponent
        guard !safe.isEmpty, safe.hasSuffix(".mp4") else { return nil }
        return proofsDirectoryURL(projectDir: projectDir).appendingPathComponent(safe)
    }

    public static func evidenceFileURL(projectDir: String, filename: String) -> URL? {
        let safe = URL(fileURLWithPath: filename).lastPathComponent
        let lower = safe.lowercased()
        guard !safe.isEmpty,
              lower.hasSuffix(".jpg") || lower.hasSuffix(".jpeg") || lower.hasSuffix(".png") else {
            return nil
        }
        return proofsDirectoryURL(projectDir: projectDir).appendingPathComponent(safe)
    }

    public static func load(projectDir: String) -> AITuningState {
        let url = fileURL(projectDir: projectDir)
        if let data = try? Data(contentsOf: url),
           let decoded = try? JSONDecoder().decode(AITuningState.self, from: data) {
            return decoded
        }
        let seeded = defaultSeededState()
        save(seeded, projectDir: projectDir)
        return seeded
    }

    public static func save(_ state: AITuningState, projectDir: String) {
        let url = fileURL(projectDir: projectDir)
        let dir = url.deletingLastPathComponent()
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        if let data = try? encoder.encode(state) {
            try? data.write(to: url, options: .atomic)
        }
    }

    public static func defaultSeededState() -> AITuningState {
        let now = nowString()
        return AITuningState(
            currentAuthor: "AGY",
            currentGoal: "驗證步行探索與載具切換穩定度：確認 AI 不再卡在閒置電影鏡頭，且步行時安全鎖定 R2/L2、上車後順利放行油門。",
            currentObservation: "先前實測發現角色靜止進入 GTA 閒置電影鏡頭時，平行決策引擎因 OCR=0 誤判為過場動畫（uCutscene=0.82）並歸零搖桿；目前已修正並恢復為「🚶 步行探索」。",
            currentProposedFix: "1. 啟動 AI 觀察 2～3 分鐘：確認自動輕推搖桿喚醒閒置鏡頭是否順暢。\n2. 測試步行靠近路邊車輛上車，確認多訊號安全閘分數由負轉正（≥ +0.45）並放行 R2 油門、攔截 R1 開槍。",
            currentExpectedOutcome: "連續 3 分鐘無誤判過場死鎖、步行誤開槍 = 0 次、上車後 1.5s 內順利加速。",
            updatedAt: now,
            history: [
                AITuningEntry(
                    timestamp: now,
                    author: "AGY",
                    missionGoal: "解決閒置電影鏡頭卡死與精確化多訊號安全閘",
                    observation: "SwiftParallelDecisionEngine 在 ocrTextCount=0 時對所有黑邊給出 uCutscene=0.82 導致歸零卡死；單一條件安全閘容易誤鎖或誤放。",
                    proposedFix: "加入 VLM/物件交叉驗證避免閒置鏡頭誤判過場，新增 0.4s 零按鍵搖桿喚醒；升級 6 來源加權投票＋非對稱遲滯安全閘（並於開車時攔截 R1）。",
                    resultSummary: "實機 /api/status 立即由「過場動畫」恢復「🚶 步行探索」，安全分數清晰可讀（-0.86: 站立主角+S0步行）。",
                    status: "已驗證改善"
                ),
                AITuningEntry(
                    timestamp: "2026-12-18 10:15",
                    author: "AGY",
                    missionGoal: "離線因果世界模型評測與 Swift S0 參數自動優化",
                    observation: "手寫 S0 規則在急彎、步行/開車切換與長遠事件因果推論上準確率偏低（Composite 58.16、模式準確率 45.9%）。",
                    proposedFix: "建立 eval_studio 因果評測與後見之明神諭，針對 6 支實戰與 YouTube GTA 6 影片做座標下降自動調參並熱更新 s0_swift_model.json。",
                    resultSummary: "Composite 58.16 → 70.60 (+12.44)，模式準確率 45.9% → 75.6%，誤煞車 0.0%。",
                    status: "已驗證改善"
                ),
                AITuningEntry(
                    timestamp: "2026-12-18 09:40",
                    author: "AGY",
                    missionGoal: "啟動本地生成式 VLM (S2) 並對齊 GTA 6 操控鍵位",
                    observation: "純本地模式缺少語意戰術摘要，且手煞車／衝刺／綠青色 GPS 路線尚未對應 GTA 6 實機設定。",
                    proposedFix: "在 local_d1 掛載 Qwen2.5-VL-3B-Instruct-6bit（4合1戰術圖），修正手煞車 ✕、衝刺 L3、綠青色導航線 HSV 與小地圖 ROI。",
                    resultSummary: "本地 S2 穩定輸出繁中戰術觀察（~2.2s/次），全本地端不依賴雲端也能描述周遭環境。",
                    status: "已驗證改善"
                )
            ]
        )
    }
}

/// Lightweight hardware H.264 MP4 proof recorder for AI Tuning verification clips.
/// Produces fast-start MP4 files (`shouldOptimizeForNetworkUse = true`) playable in Safari, iOS, Chrome, and QuickTime.
public final class AITuningProofRecorder: @unchecked Sendable {
    private let queue = DispatchQueue(label: "ps5.tuning.proof.recorder", qos: .utility)
    private var writer: AVAssetWriter?
    private var videoInput: AVAssetWriterInput?
    private var adaptor: AVAssetWriterInputPixelBufferAdaptor?
    private var width: Int = 854
    private var height: Int = 480
    private var frameCount: Int = 0
    private var startTime: TimeInterval = 0
    private var lastPTS: CMTime = .invalid
    private var outputURL: URL?

    public init() {}

    public func start(outputURL: URL, width: Int = 1280, height: Int = 720) -> Bool {
        queue.sync {
            if let prevWriter = self.writer {
                if prevWriter.status == .writing {
                    prevWriter.cancelWriting()
                }
                self.writer = nil
                self.videoInput = nil
                self.adaptor = nil
                self.outputURL = nil
                self.frameCount = 0
                self.lastPTS = .invalid
            }
            try? FileManager.default.createDirectory(
                at: outputURL.deletingLastPathComponent(),
                withIntermediateDirectories: true
            )
            try? FileManager.default.removeItem(at: outputURL)
            guard let w = try? AVAssetWriter(outputURL: outputURL, fileType: .mp4) else { return false }
            w.shouldOptimizeForNetworkUse = true
            let bitrate = (width >= 1200) ? 4_200_000 : 2_600_000
            let settings: [String: Any] = [
                AVVideoCodecKey: AVVideoCodecType.h264,
                AVVideoWidthKey: width,
                AVVideoHeightKey: height,
                AVVideoCompressionPropertiesKey: [
                    AVVideoAverageBitRateKey: bitrate,
                    AVVideoProfileLevelKey: AVVideoProfileLevelH264BaselineAutoLevel,
                    AVVideoMaxKeyFrameIntervalKey: 30
                ]
            ]
            let input = AVAssetWriterInput(mediaType: .video, outputSettings: settings)
            input.expectsMediaDataInRealTime = true
            let attrs: [String: Any] = [
                kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
                kCVPixelBufferWidthKey as String: width,
                kCVPixelBufferHeightKey as String: height
            ]
            let adp = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: input, sourcePixelBufferAttributes: attrs)
            guard w.canAdd(input) else { return false }
            w.add(input)
            guard w.startWriting() else { return false }
            w.startSession(atSourceTime: .zero)
            self.writer = w
            self.videoInput = input
            self.adaptor = adp
            self.width = width
            self.height = height
            self.frameCount = 0
            self.startTime = Date().timeIntervalSinceReferenceDate
            self.lastPTS = .invalid
            self.outputURL = outputURL
            return true
        }
    }

    public func append(cgImage: CGImage, overlay: ProofCompositeOverlaySnapshot? = nil) {
        queue.async { [weak self] in
            guard let self,
                  let writer = self.writer,
                  writer.status == .writing,
                  let input = self.videoInput,
                  let adaptor = self.adaptor,
                  let pool = adaptor.pixelBufferPool,
                  input.isReadyForMoreMediaData else { return }

            var pb: CVPixelBuffer?
            guard CVPixelBufferPoolCreatePixelBuffer(nil, pool, &pb) == kCVReturnSuccess,
                  let pixelBuffer = pb else { return }

            CVPixelBufferLockBaseAddress(pixelBuffer, [])
            if let base = CVPixelBufferGetBaseAddress(pixelBuffer) {
                let bpr = CVPixelBufferGetBytesPerRow(pixelBuffer)
                let cs = CGColorSpaceCreateDeviceRGB()
                if let ctx = CGContext(
                    data: base,
                    width: self.width,
                    height: self.height,
                    bitsPerComponent: 8,
                    bytesPerRow: bpr,
                    space: cs,
                    bitmapInfo: CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue
                ) {
                    ProofHUDCompositor.render(
                        into: ctx,
                        width: self.width,
                        height: self.height,
                        gameplay: cgImage,
                        overlay: overlay
                    )
                }
            }
            CVPixelBufferUnlockBaseAddress(pixelBuffer, [])

            let elapsed = max(0.0, Date().timeIntervalSinceReferenceDate - self.startTime)
            var pts = CMTime(seconds: elapsed, preferredTimescale: 600)
            if self.lastPTS.isValid && CMTimeCompare(pts, self.lastPTS) <= 0 {
                pts = CMTimeAdd(self.lastPTS, CMTime(value: 1, timescale: 600))
            }
            if adaptor.append(pixelBuffer, withPresentationTime: pts) {
                self.lastPTS = pts
                self.frameCount += 1
            }
        }
    }

    public func finish(completion: @escaping @Sendable (URL?, Int) -> Void) {
        queue.async { [weak self] in
            guard let self else {
                completion(nil, 0)
                return
            }
            let w = self.writer
            let input = self.videoInput
            let url = self.outputURL
            let count = self.frameCount
            self.writer = nil
            self.videoInput = nil
            self.adaptor = nil
            self.outputURL = nil
            self.frameCount = 0
            self.lastPTS = .invalid

            guard let w, let input else {
                completion(nil, 0)
                return
            }
            input.markAsFinished()
            w.finishWriting {
                if w.status == .completed, count > 0, let url {
                    completion(url, count)
                } else {
                    if let url { try? FileManager.default.removeItem(at: url) }
                    completion(nil, 0)
                }
            }
        }
    }
}

public struct VisualJudgeVerdict: Sendable {
    public let passed: Bool
    public let confidence: Double
    public let observedEndState: String
    public let reasonZh: String
    public let annotatedEvidenceFilename: String?
    public let yoloSummary: String?
    public let flowSummary: String?
    public let vlmSummary: String?

    public init(
        passed: Bool,
        confidence: Double,
        observedEndState: String,
        reasonZh: String,
        annotatedEvidenceFilename: String? = nil,
        yoloSummary: String? = nil,
        flowSummary: String? = nil,
        vlmSummary: String? = nil
    ) {
        self.passed = passed
        self.confidence = confidence
        self.observedEndState = observedEndState
        self.reasonZh = reasonZh
        self.annotatedEvidenceFilename = annotatedEvidenceFilename
        self.yoloSummary = yoloSummary
        self.flowSummary = flowSummary
        self.vlmSummary = vlmSummary
    }
}

/// Independent Stage-2 Visual Video Judge.
/// Uses native Apple AVAssetImageGenerator to extract 4 chronological keyframes (0%, 33%, 66%, 100%)
/// into a 2x2 contact sheet JPEG, then POSTs to local_d1 (/v1/verify_proof) powered by Qwen2.5-VL-3B.
public enum ProofVideoVisualVerifier {
    public static func makeContactSheetJPEG(videoURL: URL) -> Data? {
        let asset = AVURLAsset(url: videoURL)
        let durSec = CMTimeGetSeconds(asset.duration)
        guard durSec.isFinite, durSec > 0.2 else { return nil }

        let gen = AVAssetImageGenerator(asset: asset)
        gen.appliesPreferredTrackTransform = true
        gen.requestedTimeToleranceBefore = .zero
        gen.requestedTimeToleranceAfter = .zero

        let fracs: [Double] = [0.05, 0.35, 0.68, 0.95]
        var frames: [CGImage] = []
        for f in fracs {
            let t = CMTime(seconds: max(0.0, min(durSec - 0.04, durSec * f)), preferredTimescale: 600)
            if let cg = try? gen.copyCGImage(at: t, actualTime: nil) {
                frames.append(cg)
            }
        }
        if frames.isEmpty {
            gen.requestedTimeToleranceBefore = .positiveInfinity
            gen.requestedTimeToleranceAfter = .positiveInfinity
            for f in fracs {
                let t = CMTime(seconds: max(0.0, min(durSec - 0.04, durSec * f)), preferredTimescale: 600)
                if let cg = try? gen.copyCGImage(at: t, actualTime: nil) {
                    frames.append(cg)
                }
            }
        }
        guard !frames.isEmpty else { return nil }
        while frames.count < 4 {
            frames.append(frames.last!)
        }

        let tileW = 427
        let tileH = 240
        let outW = tileW * 2
        let outH = tileH * 2
        let cs = CGColorSpaceCreateDeviceRGB()
        guard let ctx = CGContext(
            data: nil, width: outW, height: outH, bitsPerComponent: 8, bytesPerRow: 0,
            space: cs,
            bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue
        ) else { return nil }

        ctx.setFillColor(CGColor(red: 0.05, green: 0.07, blue: 0.11, alpha: 1.0))
        ctx.fill(CGRect(x: 0, y: 0, width: outW, height: outH))
        ctx.interpolationQuality = .medium
        // CGContext origin is bottom-left: top-left=frame0, top-right=frame1, bottom-left=frame2, bottom-right=frame3
        ctx.draw(frames[0], in: CGRect(x: 0, y: tileH, width: tileW, height: tileH))
        ctx.draw(frames[1], in: CGRect(x: tileW, y: tileH, width: tileW, height: tileH))
        ctx.draw(frames[2], in: CGRect(x: 0, y: 0, width: tileW, height: tileH))
        ctx.draw(frames[3], in: CGRect(x: tileW, y: 0, width: tileW, height: tileH))

        guard let outCG = ctx.makeImage() else { return nil }
        let mutable = NSMutableData()
        guard let dest = CGImageDestinationCreateWithData(mutable, UTType.jpeg.identifier as CFString, 1, nil) else {
            return nil
        }
        let opts: [CFString: Any] = [kCGImageDestinationLossyCompressionQuality: 0.78]
        CGImageDestinationAddImage(dest, outCG, opts as CFDictionary)
        guard CGImageDestinationFinalize(dest) else { return nil }
        return mutable as Data
    }

    private static func stringifySummary(_ raw: Any?) -> String? {
        guard let raw else { return nil }
        if let s = raw as? String {
            let trimmed = s.trimmingCharacters(in: .whitespacesAndNewlines)
            return trimmed.isEmpty ? nil : trimmed
        }
        if JSONSerialization.isValidJSONObject(raw),
           let data = try? JSONSerialization.data(withJSONObject: raw, options: [.sortedKeys]),
           let s = String(data: data, encoding: .utf8), !s.isEmpty {
            return s
        }
        return nil
    }

    private static func runThreeWayVerifierScript(
        videoURL: URL,
        level: CurriculumLevel,
        missionGoal: String,
        endpointBase: String,
        timeoutSec: Double = 35.0
    ) async -> VisualJudgeVerdict? {
        let fm = FileManager.default
        let inferredRoot = videoURL
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        let bundleRoot: URL? = (Bundle.main.infoDictionary?["PS5StudioProjectDir"] as? String).map {
            URL(fileURLWithPath: $0, isDirectory: true)
        }
        let cwdRoot = URL(fileURLWithPath: FileManager.default.currentDirectoryPath, isDirectory: true)
        let projectRoot: URL
        if fm.fileExists(atPath: inferredRoot.appendingPathComponent("scripts/verify_proof_video.py").path) {
            projectRoot = inferredRoot
        } else if let b = bundleRoot, fm.fileExists(atPath: b.appendingPathComponent("scripts/verify_proof_video.py").path) {
            projectRoot = b
        } else if fm.fileExists(atPath: cwdRoot.appendingPathComponent("scripts/verify_proof_video.py").path) {
            projectRoot = cwdRoot
        } else {
            return nil
        }

        let scriptPath = projectRoot.appendingPathComponent("scripts/verify_proof_video.py").path
        let pythonCandidates = [
            projectRoot.appendingPathComponent("policy_studio/.venv/bin/python").path,
            projectRoot.appendingPathComponent("archive/policy_studio/.venv/bin/python").path,
            projectRoot.appendingPathComponent("local_d1/.venv/bin/python").path,
            projectRoot.appendingPathComponent(".venv/bin/python").path,
            "/opt/homebrew/bin/python3",
            "/usr/bin/python3"
        ]
        guard let pythonPath = pythonCandidates.first(where: { fm.isExecutableFile(atPath: $0) }) else {
            return nil
        }

        let goalArg = missionGoal.isEmpty ? level.defaultGoalZh : missionGoal
        let stdoutData: Data? = await withCheckedContinuation { continuation in
            DispatchQueue.global(qos: .userInitiated).async {
                let proc = Process()
                proc.executableURL = URL(fileURLWithPath: pythonPath)
                proc.currentDirectoryURL = projectRoot
                proc.arguments = [
                    scriptPath,
                    videoURL.path,
                    "--level", level.rawValue,
                    "--goal", goalArg,
                    "--criteria", level.visualPassCriteriaZh,
                    "--endpoint", endpointBase
                ]
                let outPipe = Pipe()
                let errPipe = Pipe()
                proc.standardOutput = outPipe
                proc.standardError = errPipe

                do {
                    try proc.run()
                } catch {
                    continuation.resume(returning: nil)
                    return
                }

                let timeoutItem = DispatchWorkItem {
                    if proc.isRunning {
                        proc.terminate()
                    }
                }
                DispatchQueue.global(qos: .utility).asyncAfter(
                    deadline: .now() + timeoutSec,
                    execute: timeoutItem
                )

                let data = outPipe.fileHandleForReading.readDataToEndOfFile()
                proc.waitUntilExit()
                timeoutItem.cancel()

                if proc.terminationStatus == 0, !data.isEmpty {
                    continuation.resume(returning: data)
                } else {
                    continuation.resume(returning: nil)
                }
            }
        }

        guard let stdoutData,
              let rawText = String(data: stdoutData, encoding: .utf8) else {
            return nil
        }

        var jsonObj: [String: Any]? = nil
        if let parsed = try? JSONSerialization.jsonObject(with: stdoutData) as? [String: Any] {
            jsonObj = parsed
        } else {
            // Fallback: scan from bottom for the JSON object line if stdout had stray logs
            for line in rawText.split(whereSeparator: \.isNewline).reversed() {
                let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
                if trimmed.hasPrefix("{"), trimmed.hasSuffix("}"),
                   let lineData = trimmed.data(using: .utf8),
                   let parsed = try? JSONSerialization.jsonObject(with: lineData) as? [String: Any] {
                    jsonObj = parsed
                    break
                }
            }
        }
        guard let json = jsonObj, json["passed"] != nil else { return nil }

        let passed = (json["passed"] as? Bool) ?? false
        let conf = (json["confidence"] as? Double) ?? 0.5
        let obs = (json["observed_end_state"] as? String) ?? ""
        let reason = (json["reason_zh"] as? String) ?? (passed ? "三方視覺審核通過" : "三方視覺審核駁回")
        let rawAnnotated = (json["annotated_image_filename"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines)
        let annotated = (rawAnnotated?.isEmpty == false) ? rawAnnotated : nil
        let yolo = stringifySummary(json["yolo_summary"])
        let flow = stringifySummary(json["flow_summary"])
        let vlm = stringifySummary(json["vlm_summary"])

        return VisualJudgeVerdict(
            passed: passed,
            confidence: conf,
            observedEndState: obs,
            reasonZh: reason,
            annotatedEvidenceFilename: annotated,
            yoloSummary: yolo,
            flowSummary: flow,
            vlmSummary: vlm
        )
    }

    public static func verify(
        videoURL: URL,
        level: CurriculumLevel,
        missionGoal: String,
        endpointBase: String = "http://127.0.0.1:8787"
    ) async -> VisualJudgeVerdict? {
        if let threeWay = await runThreeWayVerifierScript(
            videoURL: videoURL,
            level: level,
            missionGoal: missionGoal,
            endpointBase: endpointBase,
            timeoutSec: 35.0
        ) {
            return threeWay
        }

        guard let jpeg = makeContactSheetJPEG(videoURL: videoURL) else { return nil }
        guard let url = URL(string: "\(endpointBase)/v1/verify_proof") else { return nil }
        var req = URLRequest(url: url)
        req.httpMethod = "POST"
        req.timeoutInterval = 25.0
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        let bodyObj: [String: Any] = [
            "image_b64": jpeg.base64EncodedString(),
            "level": level.rawValue,
            "mission_goal": missionGoal.isEmpty ? level.defaultGoalZh : missionGoal,
            "pass_criteria": level.visualPassCriteriaZh
        ]
        guard let bodyData = try? JSONSerialization.data(withJSONObject: bodyObj) else { return nil }
        req.httpBody = bodyData

        for attempt in 0..<3 {
            if attempt > 0 {
                try? await Task.sleep(nanoseconds: 1_500_000_000)
            }
            if let (data, resp) = try? await URLSession.shared.data(for: req),
               let http = resp as? HTTPURLResponse {
                if (200...299).contains(http.statusCode),
                   let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
                    let passed = (json["passed"] as? Bool) ?? false
                    let conf = (json["confidence"] as? Double) ?? 0.5
                    let obs = (json["observed_end_state"] as? String) ?? ""
                    let reason = (json["reason_zh"] as? String) ?? (passed ? "視覺審核通過" : "視覺審核駁回")
                    return VisualJudgeVerdict(
                        passed: passed,
                        confidence: conf,
                        observedEndState: obs,
                        reasonZh: reason,
                        vlmSummary: reason
                    )
                }
                if http.statusCode == 503 || http.statusCode >= 500 {
                    continue
                }
                return nil
            }
        }
        return nil
    }
}

/// Auto-packages failure diagnostics (2x2 contact sheet JPEG + JSON with last 10s telemetry)
/// into `<baseDir>/logs/failure_bundles/` for S2 Critic root-cause analysis.
public enum FailureBundleGenerator {
    public static func write(
        videoURL: URL?,
        level: String,
        reason: String,
        telemetryLines: [String],
        baseDir: URL
    ) -> (jsonFilename: String, imageFilename: String?)? {
        let bundleDir = baseDir
            .appendingPathComponent("logs", isDirectory: true)
            .appendingPathComponent("failure_bundles", isDirectory: true)
        do {
            try FileManager.default.createDirectory(at: bundleDir, withIntermediateDirectories: true)
        } catch {
            return nil
        }

        let now = Date()
        let fileFormatter = DateFormatter()
        fileFormatter.dateFormat = "yyyyMMdd_HHmmss"
        let tsFile = fileFormatter.string(from: now)

        let isoFormatter = DateFormatter()
        isoFormatter.dateFormat = "yyyy-MM-dd HH:mm:ss"
        let tsString = isoFormatter.string(from: now)

        let cleanedLevel = level.replacingOccurrences(
            of: "[^A-Za-z0-9_-]",
            with: "_",
            options: .regularExpression
        )
        let safeLevel = cleanedLevel.isEmpty ? "unknown" : cleanedLevel
        let stem = "fail_\(tsFile)_\(safeLevel)"

        var imageFilename: String? = nil
        if let videoURL,
           let jpegData = ProofVideoVisualVerifier.makeContactSheetJPEG(videoURL: videoURL) {
            let candidateImg = "\(stem).jpg"
            let imgURL = bundleDir.appendingPathComponent(candidateImg)
            if (try? jpegData.write(to: imgURL, options: .atomic)) != nil {
                imageFilename = candidateImg
            }
        }

        let jsonFilename = "\(stem).json"
        let jsonURL = bundleDir.appendingPathComponent(jsonFilename)
        let payload: [String: Any] = [
            "timestamp": tsString,
            "level": level,
            "reason": reason,
            "video_filename": videoURL?.lastPathComponent ?? "",
            "contact_sheet_filename": imageFilename ?? "",
            "telemetry_last_10s": telemetryLines
        ]

        guard let jsonData = try? JSONSerialization.data(
            withJSONObject: payload,
            options: [.prettyPrinted, .sortedKeys]
        ) else {
            return nil
        }

        do {
            try jsonData.write(to: jsonURL, options: .atomic)
            return (jsonFilename: jsonFilename, imageFilename: imageFilename)
        } catch {
            return nil
        }
    }
}

/// 13 independent per-model & per-decision-node runtime toggles for surgical isolation debugging.
public struct ModuleToggleConfig: Codable, Equatable, Sendable {
    // Perception (4)
    public var enableYOLO: Bool
    public var enableDepthAnything: Bool
    public var enableOCRHudCV: Bool
    public var enableAcousticClassifier: Bool

    // Brain models (4)
    public var enableSwiftS0: Bool
    public var enableLocalS1Jev: Bool
    public var enableLocalS2VLM: Bool
    public var enableCloudS3Auditor: Bool

    // Decision gates (6)
    public var enableP1QTE: Bool
    public var enableWatchdogUnstuck: Bool
    public var enableVehicleSafetyGate: Bool
    public var enableMenuCutsceneGate: Bool
    public var enableAutoBoardVehicle: Bool
    /// Default OFF: ignores noisy BEV feedback in favor of pure Route + Deepest-Depth steering.
    /// When toggled ON in UI/API, BEV (`bevPlan`, `OccupancyGridDriver`, `shortTermGoal`) feeds back into control!
    public var enableBEVFeedback: Bool
    /// Default OFF: optional native 60 FPS CoreML ANE World Model Driving (`Exp D` + `P2-Exp C+`, ~1.3ms).
    /// When ON, CleanSellCar keeps handling car-grab/QTE/map-waypoint/unstuck while WorldModelS0Driver drives on road!
    public var enableWorldModelDriving: Bool

    // Permanent Decision-Tree UI & Per-FSM Branch Toggles (7 — pruned dynamically from Jev choices!)
    public var enableDecisionTreeUI: Bool
    public var enableFSMOnFoot: Bool
    public var enableFSMDriving: Bool
    public var enableFSMInteractQTE: Bool
    public var enableFSMMenuCutscene: Bool
    public var enableFSMCombat: Bool
    public var enableFSMWantedEvasion: Bool

    public init(
        enableYOLO: Bool = true,
        enableDepthAnything: Bool = true,
        enableOCRHudCV: Bool = true,
        enableAcousticClassifier: Bool = false,
        enableSwiftS0: Bool = true,
        enableLocalS1Jev: Bool = false,
        enableLocalS2VLM: Bool = true,
        enableCloudS3Auditor: Bool = false,
        enableP1QTE: Bool = true,
        enableWatchdogUnstuck: Bool = true,
        enableVehicleSafetyGate: Bool = true,
        enableMenuCutsceneGate: Bool = true,
        enableAutoBoardVehicle: Bool = true,
        enableBEVFeedback: Bool = false,
        enableWorldModelDriving: Bool = false,
        enableDecisionTreeUI: Bool = true,
        enableFSMOnFoot: Bool = true,
        enableFSMDriving: Bool = true,
        enableFSMInteractQTE: Bool = true,
        enableFSMMenuCutscene: Bool = true,
        enableFSMCombat: Bool = false,
        enableFSMWantedEvasion: Bool = true
    ) {
        self.enableYOLO = enableYOLO
        self.enableDepthAnything = enableDepthAnything
        self.enableOCRHudCV = enableOCRHudCV
        self.enableAcousticClassifier = enableAcousticClassifier
        self.enableSwiftS0 = enableSwiftS0
        self.enableLocalS1Jev = enableLocalS1Jev
        self.enableLocalS2VLM = enableLocalS2VLM
        self.enableCloudS3Auditor = enableCloudS3Auditor
        self.enableP1QTE = enableP1QTE
        self.enableWatchdogUnstuck = enableWatchdogUnstuck
        self.enableVehicleSafetyGate = enableVehicleSafetyGate
        self.enableMenuCutsceneGate = enableMenuCutsceneGate
        self.enableAutoBoardVehicle = enableAutoBoardVehicle
        self.enableBEVFeedback = enableBEVFeedback
        self.enableWorldModelDriving = enableWorldModelDriving
        self.enableDecisionTreeUI = enableDecisionTreeUI
        self.enableFSMOnFoot = enableFSMOnFoot
        self.enableFSMDriving = enableFSMDriving
        self.enableFSMInteractQTE = enableFSMInteractQTE
        self.enableFSMMenuCutscene = enableFSMMenuCutscene
        self.enableFSMCombat = enableFSMCombat
        self.enableFSMWantedEvasion = enableFSMWantedEvasion
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.enableYOLO = (try? c.decodeIfPresent(Bool.self, forKey: .enableYOLO)) ?? true
        self.enableDepthAnything = (try? c.decodeIfPresent(Bool.self, forKey: .enableDepthAnything)) ?? true
        self.enableOCRHudCV = (try? c.decodeIfPresent(Bool.self, forKey: .enableOCRHudCV)) ?? true
        self.enableAcousticClassifier = (try? c.decodeIfPresent(Bool.self, forKey: .enableAcousticClassifier)) ?? false
        self.enableSwiftS0 = (try? c.decodeIfPresent(Bool.self, forKey: .enableSwiftS0)) ?? true
        self.enableLocalS1Jev = (try? c.decodeIfPresent(Bool.self, forKey: .enableLocalS1Jev)) ?? false
        self.enableLocalS2VLM = (try? c.decodeIfPresent(Bool.self, forKey: .enableLocalS2VLM)) ?? true
        self.enableCloudS3Auditor = (try? c.decodeIfPresent(Bool.self, forKey: .enableCloudS3Auditor)) ?? false
        self.enableP1QTE = (try? c.decodeIfPresent(Bool.self, forKey: .enableP1QTE)) ?? true
        self.enableWatchdogUnstuck = (try? c.decodeIfPresent(Bool.self, forKey: .enableWatchdogUnstuck)) ?? true
        self.enableVehicleSafetyGate = (try? c.decodeIfPresent(Bool.self, forKey: .enableVehicleSafetyGate)) ?? true
        self.enableMenuCutsceneGate = (try? c.decodeIfPresent(Bool.self, forKey: .enableMenuCutsceneGate)) ?? true
        self.enableAutoBoardVehicle = (try? c.decodeIfPresent(Bool.self, forKey: .enableAutoBoardVehicle)) ?? true
        self.enableBEVFeedback = (try? c.decodeIfPresent(Bool.self, forKey: .enableBEVFeedback)) ?? false
        self.enableWorldModelDriving = (try? c.decodeIfPresent(Bool.self, forKey: .enableWorldModelDriving)) ?? false
        self.enableDecisionTreeUI = (try? c.decodeIfPresent(Bool.self, forKey: .enableDecisionTreeUI)) ?? true
        self.enableFSMOnFoot = (try? c.decodeIfPresent(Bool.self, forKey: .enableFSMOnFoot)) ?? true
        self.enableFSMDriving = (try? c.decodeIfPresent(Bool.self, forKey: .enableFSMDriving)) ?? true
        self.enableFSMInteractQTE = (try? c.decodeIfPresent(Bool.self, forKey: .enableFSMInteractQTE)) ?? true
        self.enableFSMMenuCutscene = (try? c.decodeIfPresent(Bool.self, forKey: .enableFSMMenuCutscene)) ?? true
        self.enableFSMCombat = (try? c.decodeIfPresent(Bool.self, forKey: .enableFSMCombat)) ?? false
        self.enableFSMWantedEvasion = (try? c.decodeIfPresent(Bool.self, forKey: .enableFSMWantedEvasion)) ?? true
    }

    public func isFSMEnabled(_ fsm: String) -> Bool {
        switch fsm {
        case "on_foot", "on_foot_cv", "local_general_cv", "gta6_on_foot": return enableFSMOnFoot
        case "driving", "fast_driving_cv", "gta6_driving": return enableFSMDriving
        case "interact_qte", "reflex_interrupt", "qte_reflex", "gta6_qte_lockpick": return enableFSMInteractQTE && enableP1QTE
        case "menu_cutscene", "menu_ocr", "cutscene_dialogue", "gta6_map_menu", "ps5_home_menu": return enableFSMMenuCutscene && enableMenuCutsceneGate
        case "combat", "combat_action", "gta6_combat": return enableFSMCombat
        case "wanted_evasion", "fleeing_pursuit": return enableFSMWantedEvasion
        default: return false
        }
    }

    public var enabledFSMNames: [String] {
        var list: [String] = []
        if enableFSMOnFoot { list.append("on_foot") }
        if enableFSMDriving { list.append("driving") }
        if enableFSMInteractQTE && enableP1QTE { list.append("interact_qte") }
        if enableFSMMenuCutscene && enableMenuCutsceneGate { list.append("menu_cutscene") }
        if enableFSMCombat { list.append("combat") }
        if enableFSMWantedEvasion { list.append("wanted_evasion") }
        return list.isEmpty ? ["on_foot"] : list
    }

    public func toDictionary() -> [String: Bool] {
        [
            "enableYOLO": enableYOLO,
            "enableDepthAnything": enableDepthAnything,
            "enableOCRHudCV": enableOCRHudCV,
            "enableAcousticClassifier": enableAcousticClassifier,
            "enableSwiftS0": enableSwiftS0,
            "enableLocalS1Jev": enableLocalS1Jev,
            "enableLocalS2VLM": enableLocalS2VLM,
            "enableCloudS3Auditor": enableCloudS3Auditor,
            "enableP1QTE": enableP1QTE,
            "enableWatchdogUnstuck": enableWatchdogUnstuck,
            "enableVehicleSafetyGate": enableVehicleSafetyGate,
            "enableMenuCutsceneGate": enableMenuCutsceneGate,
            "enableAutoBoardVehicle": enableAutoBoardVehicle,
            "enableBEVFeedback": enableBEVFeedback,
            "enableWorldModelDriving": enableWorldModelDriving,
            "enableDecisionTreeUI": enableDecisionTreeUI,
            "enableFSMOnFoot": enableFSMOnFoot,
            "enableFSMDriving": enableFSMDriving,
            "enableFSMInteractQTE": enableFSMInteractQTE,
            "enableFSMMenuCutscene": enableFSMMenuCutscene,
            "enableFSMCombat": enableFSMCombat,
            "enableFSMWantedEvasion": enableFSMWantedEvasion
        ]
    }

    public mutating func apply(_ patch: [String: Bool]) {
        if let v = patch["enableYOLO"] { enableYOLO = v }
        if let v = patch["enableDepthAnything"] { enableDepthAnything = v }
        if let v = patch["enableOCRHudCV"] { enableOCRHudCV = v }
        if let v = patch["enableAcousticClassifier"] { enableAcousticClassifier = v }
        if let v = patch["enableSwiftS0"] { enableSwiftS0 = v }
        if let v = patch["enableLocalS1Jev"] { enableLocalS1Jev = v }
        if let v = patch["enableLocalS2VLM"] { enableLocalS2VLM = v }
        if let v = patch["enableCloudS3Auditor"] { enableCloudS3Auditor = v }
        if let v = patch["enableP1QTE"] { enableP1QTE = v }
        if let v = patch["enableWatchdogUnstuck"] { enableWatchdogUnstuck = v }
        if let v = patch["enableVehicleSafetyGate"] { enableVehicleSafetyGate = v }
        if let v = patch["enableMenuCutsceneGate"] { enableMenuCutsceneGate = v }
        if let v = patch["enableAutoBoardVehicle"] { enableAutoBoardVehicle = v }
        if let v = patch["enableBEVFeedback"] { enableBEVFeedback = v }
        if let v = patch["enableWorldModelDriving"] { enableWorldModelDriving = v }
        if let v = patch["enableDecisionTreeUI"] { enableDecisionTreeUI = v }
        if let v = patch["enableFSMOnFoot"] { enableFSMOnFoot = v }
        if let v = patch["enableFSMDriving"] { enableFSMDriving = v }
        if let v = patch["enableFSMInteractQTE"] { enableFSMInteractQTE = v }
        if let v = patch["enableFSMMenuCutscene"] { enableFSMMenuCutscene = v }
        if let v = patch["enableFSMCombat"] { enableFSMCombat = v }
        if let v = patch["enableFSMWantedEvasion"] { enableFSMWantedEvasion = v }
    }

    public static func preset(_ name: String) -> ModuleToggleConfig {
        switch name.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
        case "pure_driving":
            return ModuleToggleConfig(
                enableYOLO: true,
                enableDepthAnything: true,
                enableOCRHudCV: true,
                enableAcousticClassifier: false,
                enableSwiftS0: true,
                enableLocalS1Jev: false,
                enableLocalS2VLM: false,
                enableCloudS3Auditor: false,
                enableP1QTE: true,
                enableWatchdogUnstuck: true,
                enableVehicleSafetyGate: true,
                enableMenuCutsceneGate: false,
                enableAutoBoardVehicle: false
            )
        case "pure_on_foot":
            return ModuleToggleConfig(
                enableYOLO: true,
                enableDepthAnything: true,
                enableOCRHudCV: true,
                enableAcousticClassifier: false,
                enableSwiftS0: true,
                enableLocalS1Jev: false,
                enableLocalS2VLM: false,
                enableCloudS3Auditor: false,
                enableP1QTE: false,
                enableWatchdogUnstuck: true,
                enableVehicleSafetyGate: true,
                enableMenuCutsceneGate: false,
                enableAutoBoardVehicle: false
            )
        case "pure_vlm":
            return ModuleToggleConfig(
                enableYOLO: false,
                enableDepthAnything: false,
                enableOCRHudCV: false,
                enableAcousticClassifier: false,
                enableSwiftS0: false,
                enableLocalS1Jev: false,
                enableLocalS2VLM: true,
                enableCloudS3Auditor: false,
                enableP1QTE: false,
                enableWatchdogUnstuck: false,
                enableVehicleSafetyGate: true,
                enableMenuCutsceneGate: false,
                enableAutoBoardVehicle: false,
                enableDecisionTreeUI: true,
                enableFSMOnFoot: true,
                enableFSMDriving: false,
                enableFSMInteractQTE: false,
                enableFSMMenuCutscene: false,
                enableFSMCombat: false,
                enableFSMWantedEvasion: false
            )
        case "core_4fsm":
            return ModuleToggleConfig(
                enableYOLO: true,
                enableDepthAnything: true,
                enableOCRHudCV: true,
                enableAcousticClassifier: true,
                enableSwiftS0: true,
                enableLocalS1Jev: true,
                enableLocalS2VLM: true,
                enableCloudS3Auditor: false,
                enableP1QTE: true,
                enableWatchdogUnstuck: true,
                enableVehicleSafetyGate: true,
                enableMenuCutsceneGate: true,
                enableAutoBoardVehicle: true,
                enableDecisionTreeUI: true,
                enableFSMOnFoot: true,
                enableFSMDriving: true,
                enableFSMInteractQTE: true,
                enableFSMMenuCutscene: true,
                enableFSMCombat: false,
                enableFSMWantedEvasion: true
            )
        case "pure_cloud":
            return ModuleToggleConfig(
                enableYOLO: true,
                enableDepthAnything: true,
                enableOCRHudCV: true,
                enableAcousticClassifier: true,
                enableSwiftS0: false,
                enableLocalS1Jev: false,
                enableLocalS2VLM: false,
                enableCloudS3Auditor: true,
                enableP1QTE: true,
                enableWatchdogUnstuck: true,
                enableVehicleSafetyGate: true,
                enableMenuCutsceneGate: true,
                enableAutoBoardVehicle: false
            )
        default: // "all_on"
            return ModuleToggleConfig(
                enableFSMCombat: true,
                enableFSMWantedEvasion: true
            )
        }
    }
}

public enum ModuleToggleStore {
    public static func fileURL(projectDir: String) -> URL {
        URL(fileURLWithPath: projectDir)
            .appendingPathComponent("logs", isDirectory: true)
            .appendingPathComponent("module_toggles.json")
    }

    public static func load(projectDir: String) -> ModuleToggleConfig {
        let url = fileURL(projectDir: projectDir)
        if let data = try? Data(contentsOf: url),
           let decoded = try? JSONDecoder().decode(ModuleToggleConfig.self, from: data) {
            return decoded
        }
        return ModuleToggleConfig()
    }

    public static func save(_ config: ModuleToggleConfig, projectDir: String) {
        let url = fileURL(projectDir: projectDir)
        let dir = url.deletingLastPathComponent()
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        if let data = try? encoder.encode(config) {
            try? data.write(to: url, options: .atomic)
        }
    }
}

/// Structured 2–3Hz action chunk emitted by Cloud Flash (Pure Cloud Decision Tree Tier 2)
/// and consumed by the Local 60Hz Arbiter (Tier 4) with EMA smoothing and >1.2s stale fallback.
public struct CloudActionChunk: Codable, Equatable, Sendable {
    public var sceneState: String
    public var promptHint: String
    public var skill: String
    public var steer: Double
    public var throttle: Double
    public var brake: Double
    public var holdButton: String
    public var durationMs: Int
    public var reasonZh: String
    public var receivedAtEpochSec: Double
    /// Direct DualSense output fields generated by Cloud Flash / Gemini Decision 2.
    public var buttons: [String]
    public var leftX: Double
    public var leftY: Double
    public var rightX: Double
    public var rightY: Double
    public var source: String

    public init(
        sceneState: String = "unknown",
        promptHint: String = "none",
        skill: String = "stop",
        steer: Double = 0.0,
        throttle: Double = 0.0,
        brake: Double = 0.0,
        holdButton: String = "none",
        durationMs: Int = 500,
        reasonZh: String = "",
        receivedAtEpochSec: Double = Date().timeIntervalSince1970,
        buttons: [String] = [],
        leftX: Double = 0.0,
        leftY: Double = 0.0,
        rightX: Double = 0.0,
        rightY: Double = 0.0,
        source: String = "flash"
    ) {
        self.sceneState = sceneState
        self.promptHint = promptHint
        self.skill = skill
        self.steer = steer
        self.throttle = throttle
        self.brake = brake
        self.holdButton = holdButton
        self.durationMs = durationMs
        self.reasonZh = reasonZh
        self.receivedAtEpochSec = receivedAtEpochSec
        self.buttons = buttons
        self.leftX = leftX
        self.leftY = leftY
        self.rightX = rightX
        self.rightY = rightY
        self.source = source
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        sceneState = try c.decodeIfPresent(String.self, forKey: .sceneState) ?? "unknown"
        promptHint = try c.decodeIfPresent(String.self, forKey: .promptHint) ?? "none"
        skill = try c.decodeIfPresent(String.self, forKey: .skill) ?? "stop"
        steer = try c.decodeIfPresent(Double.self, forKey: .steer) ?? 0.0
        throttle = try c.decodeIfPresent(Double.self, forKey: .throttle) ?? 0.0
        brake = try c.decodeIfPresent(Double.self, forKey: .brake) ?? 0.0
        holdButton = try c.decodeIfPresent(String.self, forKey: .holdButton) ?? "none"
        durationMs = try c.decodeIfPresent(Int.self, forKey: .durationMs) ?? 500
        reasonZh = try c.decodeIfPresent(String.self, forKey: .reasonZh) ?? ""
        receivedAtEpochSec = try c.decodeIfPresent(Double.self, forKey: .receivedAtEpochSec) ?? Date().timeIntervalSince1970
        buttons = try c.decodeIfPresent([String].self, forKey: .buttons) ?? []
        leftX = try c.decodeIfPresent(Double.self, forKey: .leftX) ?? 0.0
        leftY = try c.decodeIfPresent(Double.self, forKey: .leftY) ?? 0.0
        rightX = try c.decodeIfPresent(Double.self, forKey: .rightX) ?? 0.0
        rightY = try c.decodeIfPresent(Double.self, forKey: .rightY) ?? 0.0
        source = try c.decodeIfPresent(String.self, forKey: .source) ?? "flash"
    }

    public func toDictionary() -> [String: Any] {
        [
            "sceneState": sceneState,
            "promptHint": promptHint,
            "skill": skill,
            "steer": steer,
            "throttle": throttle,
            "brake": brake,
            "holdButton": holdButton,
            "durationMs": durationMs,
            "reasonZh": reasonZh,
            "receivedAtEpochSec": receivedAtEpochSec,
            "buttons": buttons,
            "leftX": leftX,
            "leftY": leftY,
            "rightX": rightX,
            "rightY": rightY,
            "source": source
        ]
    }
}
