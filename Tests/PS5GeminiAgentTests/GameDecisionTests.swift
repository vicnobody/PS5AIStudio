import Foundation
import Testing
@testable import PS5GeminiAgent

@Suite("GameDecision Tests")
struct GameDecisionTests {
    @Test("Round-trips GameDecision JSON with compound keys")
    func roundTripsGameDecision() throws {
        let decision = GameDecision(
            observation: "角色正前方有一個平台缺口",
            reasoning: "邊跑邊跳跨過缺口",
            keys: ["move_forward", "cross"],
            duration: 0.45
        )
        let encoded = try JSONEncoder().encode(decision)
        let decoded = try JSONDecoder().decode(GameDecision.self, from: encoded)
        #expect(decoded == decision)
    }

    @Test("Decodes wait decision with empty keys array")
    func decodesWaitDecision() throws {
        let json = """
        {
          "observation": "畫面正在載入中",
          "reasoning": "等待載入完成",
          "keys": [],
          "duration": 0.5
        }
        """
        let decoded = try JSONDecoder().decode(GameDecision.self, from: Data(json.utf8))
        #expect(decoded.keys.isEmpty)
        #expect(decoded.duration == 0.5)
    }
}
