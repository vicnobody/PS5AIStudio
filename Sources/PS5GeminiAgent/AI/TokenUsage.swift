import Foundation

public struct TokenUsage: Codable, Equatable, Sendable {
    public let promptTokens: Int
    public let outputTokens: Int
    public let thoughtTokens: Int
    public let totalTokens: Int

    public static let zero = TokenUsage(
        promptTokens: 0,
        outputTokens: 0,
        thoughtTokens: 0,
        totalTokens: 0
    )

    public init(
        promptTokens: Int,
        outputTokens: Int,
        thoughtTokens: Int = 0,
        totalTokens: Int? = nil
    ) {
        self.promptTokens = max(0, promptTokens)
        self.outputTokens = max(0, outputTokens)
        self.thoughtTokens = max(0, thoughtTokens)
        self.totalTokens = max(0, totalTokens ?? (self.promptTokens + self.outputTokens + self.thoughtTokens))
    }

    public var billableOutputTokens: Int {
        outputTokens + thoughtTokens
    }
}

public struct ModelPricing: Equatable, Sendable {
    public let inputPerMillionUSD: Double
    public let outputPerMillionUSD: Double

    public init(inputPerMillionUSD: Double, outputPerMillionUSD: Double) {
        self.inputPerMillionUSD = inputPerMillionUSD
        self.outputPerMillionUSD = outputPerMillionUSD
    }

    public static func forModel(_ model: String) -> ModelPricing {
        let lower = model.lowercased()
        if lower.hasPrefix("local-") || lower.contains("d1-omni") {
            return ModelPricing(inputPerMillionUSD: 0.00, outputPerMillionUSD: 0.00)
        }
        if lower.contains("decision") {
            return ModelPricing(inputPerMillionUSD: 0.20, outputPerMillionUSD: 0.00)
        }
        if lower.contains("3.5-flash-lite") {
            return ModelPricing(inputPerMillionUSD: 0.30, outputPerMillionUSD: 2.50)
        }
        if lower.contains("2.5-flash-lite") {
            return ModelPricing(inputPerMillionUSD: 0.10, outputPerMillionUSD: 0.40)
        }
        if lower.contains("flash") {
            return ModelPricing(inputPerMillionUSD: 0.30, outputPerMillionUSD: 2.50)
        }
        if lower.contains("pro") {
            return ModelPricing(inputPerMillionUSD: 1.25, outputPerMillionUSD: 10.00)
        }
        return ModelPricing(inputPerMillionUSD: 0.30, outputPerMillionUSD: 2.50)
    }

    public func costUSD(for usage: TokenUsage) -> Double {
        let inputCost = (Double(usage.promptTokens) / 1_000_000.0) * inputPerMillionUSD
        let outputCost = (Double(usage.billableOutputTokens) / 1_000_000.0) * outputPerMillionUSD
        return inputCost + outputCost
    }
}

public struct TokenStatsSnapshot: Codable, Equatable, Sendable {
    public let requests: Int
    public let promptTokens: Int
    public let outputTokens: Int
    public let thoughtTokens: Int
    public let totalTokens: Int
    public let estimatedCostUSD: Double
    public let lastLatencyMs: Int
    public let inputRatePerMillion: Double
    public let outputRatePerMillion: Double
}

public final class TokenTracker: @unchecked Sendable {
    private let lock = NSLock()
    private var requests = 0
    private var promptTokens = 0
    private var outputTokens = 0
    private var thoughtTokens = 0
    private var totalTokens = 0
    private var estimatedCostUSD = 0.0
    private var lastLatencyMs = 0
    private var lastPricing = ModelPricing.forModel("gemini-3.5-flash-lite")

    public init() {}

    public func record(usage: TokenUsage, model: String, latencyMs: Int) -> TokenStatsSnapshot {
        let pricing = ModelPricing.forModel(model)
        let deltaCost = pricing.costUSD(for: usage)

        return lock.withLock {
            requests += 1
            promptTokens += usage.promptTokens
            outputTokens += usage.outputTokens
            thoughtTokens += usage.thoughtTokens
            totalTokens += usage.totalTokens
            estimatedCostUSD += deltaCost
            lastLatencyMs = latencyMs
            lastPricing = pricing
            return unlockedSnapshot()
        }
    }

    public func reset() -> TokenStatsSnapshot {
        lock.withLock {
            requests = 0
            promptTokens = 0
            outputTokens = 0
            thoughtTokens = 0
            totalTokens = 0
            estimatedCostUSD = 0.0
            lastLatencyMs = 0
            return unlockedSnapshot()
        }
    }

    public func snapshot() -> TokenStatsSnapshot {
        lock.withLock { unlockedSnapshot() }
    }

    private func unlockedSnapshot() -> TokenStatsSnapshot {
        TokenStatsSnapshot(
            requests: requests,
            promptTokens: promptTokens,
            outputTokens: outputTokens,
            thoughtTokens: thoughtTokens,
            totalTokens: totalTokens,
            estimatedCostUSD: estimatedCostUSD,
            lastLatencyMs: lastLatencyMs,
            inputRatePerMillion: lastPricing.inputPerMillionUSD,
            outputRatePerMillion: lastPricing.outputPerMillionUSD
        )
    }
}

public struct DecisionWithUsage: Equatable, Sendable {
    public let decision: GameDecision
    public let usage: TokenUsage
    public let latencyMs: Int
}
