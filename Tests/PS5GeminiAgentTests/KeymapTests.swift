import CoreGraphics
import Foundation
import Testing
@testable import PS5GeminiAgent

@Suite("Keymap Tests")
struct KeymapTests {
    @Test("Default keymap contains expected PS5 actions")
    func defaultKeymapHasExpectedKeys() {
        let keymap = Keymap.default
        #expect(keymap.windowOwnerKeyword == "chiaki")
        #expect(keymap.keys["move_forward"] == 13)
        #expect(keymap.keys["cross"] == 40)
        #expect(keymap.keys["options"] == 36)
        #expect(keymap.keys.count == 12)
    }

    @Test("Decodes valid JSON keymap and resolves mixed valid/unknown/duplicate keys")
    func decodesAndResolvesKeys() throws {
        let json = """
        {
          "windowOwnerKeyword": "chiaki-ng",
          "keys": {
            "move_forward": 13,
            "cross": 40
          }
        }
        """
        let keymap = try Keymap.decode(from: Data(json.utf8))
        #expect(keymap.windowOwnerKeyword == "chiaki-ng")

        let resolution = keymap.resolve(keyNames: ["move_forward", "cross", "move_forward", "unknown_btn", "  "])
        #expect(resolution.validKeyNames == ["move_forward", "cross"])
        #expect(resolution.keyCodes == [CGKeyCode(13), CGKeyCode(40)])
        #expect(resolution.unknownKeyNames == ["unknown_btn"])
    }

    @Test("Rejects empty keys dictionary")
    func rejectsEmptyKeys() {
        let json = """
        {
          "windowOwnerKeyword": "chiaki",
          "keys": {}
        }
        """
        #expect(throws: KeymapError.emptyKeys) {
            _ = try Keymap.decode(from: Data(json.utf8))
        }
    }

    @Test("Rejects empty windowOwnerKeyword")
    func rejectsEmptyWindowOwnerKeyword() {
        let json = """
        {
          "windowOwnerKeyword": "   ",
          "keys": { "cross": 40 }
        }
        """
        #expect(throws: KeymapError.emptyWindowOwnerKeyword) {
            _ = try Keymap.decode(from: Data(json.utf8))
        }
    }

    @Test("Throws fileNotFound when loading non-existent keymap path")
    func throwsFileNotFound() {
        #expect(throws: KeymapError.fileNotFound(path: "/nonexistent/keymap.json")) {
            _ = try Keymap.load(fromPath: "/nonexistent/keymap.json")
        }
    }
}
