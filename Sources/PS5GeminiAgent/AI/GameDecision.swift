import Foundation

public struct GameDecision: Codable, Equatable, Sendable {
    public let observation: String
    public let reasoning: String
    public let keys: [String]
    public let duration: Double

    public init(
        observation: String,
        reasoning: String,
        keys: [String],
        duration: Double
    ) {
        self.observation = observation
        self.reasoning = reasoning
        self.keys = keys
        self.duration = duration
    }
}

public struct StepRecord: Codable, Equatable, Sendable {
    public let step: Int
    public let observation: String
    public let keys: [String]
    public let duration: Double

    public init(
        step: Int,
        observation: String,
        keys: [String],
        duration: Double
    ) {
        self.step = step
        self.observation = observation
        self.keys = keys
        self.duration = duration
    }
}
