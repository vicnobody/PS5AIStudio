import Foundation

public struct GameSkillKnowledge: Codable, Equatable, Sendable {
    public let vehicles: [String]?
    public let weapons: [String]?
    public let lockpickingAndHacking: [String]?
    public let interactions: [String]?
    public let moneyMaking: [String]?
    public let mapGuide: [String]?
    public let safeCodes: [String: String]?

    public var formattedStrategistReference: String {
        var sections: [String] = []
        if let v = vehicles, !v.isEmpty {
            sections.append("【載具操作】\n" + v.map { "- \($0)" }.joined(separator: "\n"))
        }
        if let w = weapons, !w.isEmpty {
            sections.append("【武器與戰鬥】\n" + w.map { "- \($0)" }.joined(separator: "\n"))
        }
        if let l = lockpickingAndHacking, !l.isEmpty {
            sections.append("【撬鎖/破解/保險箱】\n" + l.map { "- \($0)" }.joined(separator: "\n"))
        }
        if let i = interactions, !i.isEmpty {
            sections.append("【遊戲互動與金融】\n" + i.map { "- \($0)" }.joined(separator: "\n"))
        }
        if let m = moneyMaking, !m.isEmpty {
            sections.append("【賺錢攻略】\n" + m.map { "- \($0)" }.joined(separator: "\n"))
        }
        if let map = mapGuide, !map.isEmpty {
            sections.append("【地圖區域】\n" + map.map { "- \($0)" }.joined(separator: "\n"))
        }
        if let codes = safeCodes, !codes.isEmpty {
            let sortedCodes = codes.keys.sorted().map { "\($0): \(codes[$0] ?? "")" }.joined(separator: " | ")
            sections.append("【已知固定保險箱密碼】\n\(sortedCodes)")
        }
        return sections.joined(separator: "\n\n")
    }
}

public struct SkillTopicModule: Codable, Equatable, Sendable {
    public let file: String
    public let keywords: [String]
}

public struct GameSkill: Codable, Equatable, Identifiable, Sendable {
    public let id: String
    public let name: String
    public let gameTitle: String
    public let markdownGuideFile: String?
    public let markdownGuideFiles: [String]?
    public let topicModules: [SkillTopicModule]?
    public let defaultLongTermGoal: String
    public let defaultShortTermGoal: String
    public let buttonDescriptions: [String: String]
    public let tacticalRules: [String]
    public let knowledge: GameSkillKnowledge?

    public var compactRulesSummary: String {
        tacticalRules.joined(separator: " ")
    }

    public var fullStrategistGuide: String {
        strategistGuide(forQuery: "")
    }

    /// Dynamically selects the exact matching skill rules for the current live `scene` + user goals.
    /// - `menu_or_cutscene`: loads `ps5-menu-navigation.md`
    /// - `cracking_minigame`: loads `11_lr_stick_cracking.md`
    /// - `driving` / `on_foot` / `combat`: dynamically matches the 10-pack topic modules by scene + goals!
    public func dynamicSkillPrompt(scene: String, query: String, maxChars: Int = 1800) -> String {
        let skillsDir = URL(fileURLWithPath: FileManager.default.currentDirectoryPath + "/config/skills")
        var sections: [String] = []

        if scene == "menu_or_cutscene" {
            let menuURL = skillsDir.appendingPathComponent("ps5-menu-navigation.md")
            if let text = try? String(contentsOf: menuURL, encoding: .utf8), !text.isEmpty {
                sections.append(text)
            }
        } else if scene == "cracking_minigame" {
            let crackURL = skillsDir.appendingPathComponent("gta6_10pack/11_lr_stick_cracking.md")
            if let text = try? String(contentsOf: crackURL, encoding: .utf8), !text.isEmpty {
                sections.append(text)
            }
        } else {
            // Augment query with scene-specific keywords so the right 10-pack modules always activate
            let sceneBoost: String
            switch scene {
            case "driving": sceneBoost = " 車 載具 導航 地圖 警察 逃跑 drive vehicle map wanted"
            case "combat": sceneBoost = " 槍 武器 戰鬥 掩體 警察 weapon combat cover wanted"
            default: sceneBoost = " 探索 搶劫 錢 互動 保險箱 潛行 money rob safe stealth"
            }
            let boostedQuery = (query + sceneBoost).lowercased()

            if let modules = topicModules, !modules.isEmpty {
                let scored = modules.map { mod -> (SkillTopicModule, Int) in
                    let hits = mod.keywords.reduce(0) { c, kw in
                        c + (boostedQuery.contains(kw.lowercased()) ? 1 : 0)
                    }
                    return (mod, hits)
                }
                let matched = scored.filter { $0.1 > 0 }.sorted { $0.1 > $1.1 }.prefix(2).map(\.0)
                for mod in matched {
                    let url = skillsDir.appendingPathComponent(mod.file)
                    if let text = try? String(contentsOf: url, encoding: .utf8), !text.isEmpty {
                        sections.append(text)
                    }
                }
            }
        }

        if sections.isEmpty {
            sections.append(compactRulesSummary)
        }

        let joined = sections.joined(separator: "\n\n")
        if joined.count <= maxChars {
            return joined
        }
        return String(joined.prefix(maxChars)) + "..."
    }

    /// Loads core skill markdown files plus the top 2 most relevant topic modules matching the current goals
    /// to keep Token usage low while giving full access to the entire 10-pack encyclopedia.
    public func strategistGuide(forQuery query: String, maxModules: Int = 2) -> String {
        var parts = [compactRulesSummary]
        let skillsDir = URL(fileURLWithPath: FileManager.default.currentDirectoryPath + "/config/skills")

        var coreFiles: [String] = []
        if let single = markdownGuideFile { coreFiles.append(single) }
        if let multiple = markdownGuideFiles { coreFiles.append(contentsOf: multiple) }

        for mdFile in coreFiles {
            let mdURL = skillsDir.appendingPathComponent(mdFile)
            if let mdText = try? String(contentsOf: mdURL, encoding: .utf8), !mdText.isEmpty {
                parts.append(mdText)
            }
        }

        if let modules = topicModules, !modules.isEmpty {
            let loweredQuery = query.lowercased()
            let scored: [(SkillTopicModule, Int)] = modules.map { mod in
                let hits = mod.keywords.reduce(0) { count, kw in
                    count + (loweredQuery.contains(kw.lowercased()) ? 1 : 0)
                }
                return (mod, hits)
            }
            let matched = scored
                .filter { $0.1 > 0 }
                .sorted { $0.1 > $1.1 }
                .prefix(maxModules)
                .map(\.0)

            let chosen = matched.isEmpty ? Array(modules.prefix(1)) : Array(matched)
            for mod in chosen {
                let mdURL = skillsDir.appendingPathComponent(mod.file)
                if let mdText = try? String(contentsOf: mdURL, encoding: .utf8), !mdText.isEmpty {
                    parts.append(mdText)
                }
            }
        }

        if let ref = knowledge?.formattedStrategistReference, !ref.isEmpty {
            parts.append(ref)
        }
        return parts.joined(separator: "\n\n")
    }

    public static let gta6Fallback = GameSkill(
        id: "gta6",
        name: "GTA VI (Vice City)",
        gameTitle: "Grand Theft Auto VI",
        markdownGuideFile: nil,
        markdownGuideFiles: ["gta6-general-gameplay.md"],
        topicModules: nil,
        defaultLongTermGoal: "賺錢",
        defaultShortTermGoal: "開車閑晃，找目標，不要被警察抓到",
        buttonDescriptions: [
            "move_forward": "Walk forward / menu up",
            "move_back": "Walk back / menu down",
            "move_left": "Walk or steer left",
            "move_right": "Walk or steer right",
            "l_rotate_cw": "Rotate Left Stick clockwise (lockpicking/cracking)",
            "l_rotate_ccw": "Rotate Left Stick counter-clockwise (lockpicking/cracking)",
            "r_up": "Right Stick Up (camera/aim/borescope)",
            "r_down": "Right Stick Down (camera/aim/borescope)",
            "r_left": "Right Stick Left (camera/aim/borescope)",
            "r_right": "Right Stick Right (camera/aim/borescope)",
            "r_rotate_cw": "Rotate Right Stick clockwise (hacking/lockpicking)",
            "r_rotate_ccw": "Rotate Right Stick counter-clockwise (hacking/lockpicking)",
            "r2": "Accelerate in car / Shoot on foot",
            "l2": "Brake/reverse in car / Aim on foot",
            "cross": "Jump/climb / Handbrake / Confirm menu",
            "circle": "Crouch / Back menu",
            "square": "Melee attack",
            "triangle": "Enter or exit vehicle / Interact",
            "l1": "Weapon wheel",
            "r1": "Take cover",
            "l3": "Sprint on foot",
            "r3": "Look behind / ADS zoom",
            "touchpad": "Open Map",
            "options": "Pause Menu"
        ],
        tacticalRules: [
            "Driving: hold r2 for gas, steer left/right, l2 to brake, triangle to enter/exit car.",
            "On foot: move_forward/left/right, l3 sprint, cross jump, triangle interact.",
            "Lockpicking/cracking: rotate L/R sticks with l_rotate_cw/ccw and r_rotate_cw/ccw.",
            "Never buy items, delete saves, or change PS5 settings."
        ],
        knowledge: nil
    )

    public static let generalFallback = GameSkill(
        id: "general_ps5",
        name: "通用 PS5 遊戲",
        gameTitle: "PlayStation 5",
        markdownGuideFile: nil,
        markdownGuideFiles: nil,
        topicModules: nil,
        defaultLongTermGoal: "探索遊戲世界並推進主線進度",
        defaultShortTermGoal: "移動角色並與前方目標互動",
        buttonDescriptions: [
            "move_forward": "Up/Forward",
            "move_back": "Down/Back",
            "move_left": "Left",
            "move_right": "Right",
            "r2": "R2",
            "l2": "L2",
            "cross": "Confirm/Jump (X)",
            "circle": "Back/Dodge (O)",
            "square": "Attack/Use",
            "triangle": "Interact/Switch",
            "l1": "L1",
            "r1": "R1",
            "l3": "L3 Sprint",
            "touchpad": "Map",
            "options": "Menu"
        ],
        tacticalRules: [
            "Never make purchases, delete saves, or change console settings."
        ],
        knowledge: nil
    )

    public static func loadAll(
        directory: String = FileManager.default.currentDirectoryPath + "/config/skills"
    ) -> [GameSkill] {
        let dirURL = URL(fileURLWithPath: directory)
        guard let files = try? FileManager.default.contentsOfDirectory(
            at: dirURL,
            includingPropertiesForKeys: nil
        ) else {
            return [.gta6Fallback, .generalFallback]
        }

        let loaded: [GameSkill] = files
            .filter { $0.pathExtension.lowercased() == "json" }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
            .compactMap { url in
                guard let data = try? Data(contentsOf: url) else { return nil }
                return try? JSONDecoder().decode(GameSkill.self, from: data)
            }

        if loaded.isEmpty {
            return [.gta6Fallback, .generalFallback]
        }
        return loaded.sorted { lhs, rhs in
            if lhs.id == "gta6" { return true }
            if rhs.id == "gta6" { return false }
            return lhs.name < rhs.name
        }
    }
}
