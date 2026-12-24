import Foundation

/// Active AI Engine Mode for PS5 AI Studio V3.
/// Preserves rawValue `"local-world-model-v2"` for backwards config compatibility.
public enum StudioEnginePreset: String, CaseIterable, Codable, Identifiable, Sendable {
    case localWorldModelV2 = "local-world-model-v2"

    public var id: String { rawValue }

    public var displayNameZh: String {
        "🧠 V3 世界模型 (ANE + Minimal Core v0.1)"
    }

    public var shortTag: String {
        "V3 世界模型"
    }

    public var allowsCloud: Bool { false }
    public var usesLocalJev: Bool { false }
}
