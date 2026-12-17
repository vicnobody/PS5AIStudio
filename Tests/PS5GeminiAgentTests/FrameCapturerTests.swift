import CoreGraphics
import Testing
@testable import PS5GeminiAgent

@Suite("FrameCapturer Tests")
struct FrameCapturerTests {
    @Test("Scaled size preserves dimensions smaller than maxDimension")
    func scaledSizePreservesSmallerDimensions() {
        let size = FrameCapturer.scaledSize(for: CGSize(width: 800, height: 600), maxDimension: 1280)
        #expect(size == CGSize(width: 800, height: 600))
    }

    @Test("Scaled size downscales 1080p landscape to 720p")
    func scaledSizeDownscalesLandscapeTo1280() {
        let size = FrameCapturer.scaledSize(for: CGSize(width: 1920, height: 1080), maxDimension: 1280)
        #expect(size == CGSize(width: 1280, height: 720))
    }

    @Test("encodeJPEG produces valid JPEG bytes in memory")
    func encodeJPEGProducesValidJPEGData() throws {
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        let ctx = try #require(
            CGContext(
                data: nil,
                width: 1920,
                height: 1080,
                bitsPerComponent: 8,
                bytesPerRow: 0,
                space: colorSpace,
                bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue
            )
        )
        let cgImage = try #require(ctx.makeImage())

        let jpegData = try FrameCapturer.encodeJPEG(image: cgImage, maxDimension: 1280, quality: 0.75)
        #expect(jpegData.count > 100)
        // JPEG SOI marker: FF D8
        #expect(jpegData[0] == 0xFF)
        #expect(jpegData[1] == 0xD8)
    }
}
