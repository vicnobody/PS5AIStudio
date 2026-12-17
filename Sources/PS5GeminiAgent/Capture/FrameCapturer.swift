import CoreGraphics
import Foundation
import ImageIO
import ScreenCaptureKit
import UniformTypeIdentifiers

public protocol FrameCapturing: Sendable {
    func captureJPEG(from window: LocatedWindow) async throws -> Data
}

public struct FrameCapturer: FrameCapturing {
    public let maxDimension: CGFloat
    public let jpegQuality: CGFloat

    public init(maxDimension: CGFloat = 1280, jpegQuality: CGFloat = 0.75) {
        self.maxDimension = maxDimension
        self.jpegQuality = jpegQuality
    }

    public func captureJPEG(from window: LocatedWindow) async throws -> Data {
        let config = SCStreamConfiguration()
        config.showsCursor = false
        config.scalesToFit = true
        config.capturesAudio = false
        config.pixelFormat = kCVPixelFormatType_32BGRA

        let targetSize = Self.scaledSize(
            for: window.info.frame.size,
            maxDimension: maxDimension
        )
        // VideoToolbox/ScreenCaptureKit surfaces require even dimensions >= 2.
        config.width = max(2, Int(targetSize.width.rounded()) & ~1)
        config.height = max(2, Int(targetSize.height.rounded()) & ~1)

        let image: CGImage
        do {
            let filter = SCContentFilter(desktopIndependentWindow: window.scWindow)
            image = try await SCScreenshotManager.captureImage(
                contentFilter: filter,
                configuration: config
            )
        } catch let firstError {
            if WindowLocator.isPermissionError(firstError) {
                throw CaptureError.screenRecordingPermissionDenied(underlying: firstError)
            }
            // Fallback: capture via display filter including only the target window
            // (works reliably for fullscreen/Metal SDL windows like chiaki-ng).
            do {
                let content = try await SCShareableContent.excludingDesktopWindows(
                    false,
                    onScreenWindowsOnly: false
                )
                guard let display = content.displays.first(where: { $0.frame.intersects(window.info.frame) })
                        ?? content.displays.first else {
                    throw CaptureError.captureFailed(underlying: firstError)
                }
                let displayFilter = SCContentFilter(display: display, including: [window.scWindow])
                let displayConfig = SCStreamConfiguration()
                displayConfig.showsCursor = false
                displayConfig.capturesAudio = false
                displayConfig.pixelFormat = kCVPixelFormatType_32BGRA
                let dispSize = Self.scaledSize(
                    for: CGSize(width: display.width, height: display.height),
                    maxDimension: maxDimension
                )
                displayConfig.width = max(2, Int(dispSize.width.rounded()) & ~1)
                displayConfig.height = max(2, Int(dispSize.height.rounded()) & ~1)

                image = try await SCScreenshotManager.captureImage(
                    contentFilter: displayFilter,
                    configuration: displayConfig
                )
            } catch let fallbackError {
                if WindowLocator.isPermissionError(fallbackError) {
                    throw CaptureError.screenRecordingPermissionDenied(underlying: fallbackError)
                }
                if !window.scWindow.isOnScreen {
                    throw CaptureError.windowOffScreenOrFullscreen(ownerName: window.info.ownerName)
                }
                throw CaptureError.captureFailed(underlying: firstError)
            }
        }

        return try Self.encodeJPEG(
            image: image,
            maxDimension: maxDimension,
            quality: jpegQuality
        )
    }

    public static func scaledSize(for size: CGSize, maxDimension: CGFloat) -> CGSize {
        guard size.width > 0, size.height > 0, maxDimension > 0 else {
            return CGSize(width: 1, height: 1)
        }
        let longestSide = max(size.width, size.height)
        if longestSide <= maxDimension {
            return size
        }
        let scale = maxDimension / longestSide
        return CGSize(
            width: max(1, (size.width * scale).rounded()),
            height: max(1, (size.height * scale).rounded())
        )
    }

    public static func encodeJPEG(
        image: CGImage,
        maxDimension: CGFloat = 1280,
        quality: CGFloat = 0.75
    ) throws -> Data {
        let resizedImage = try resizeIfNeeded(image: image, maxDimension: maxDimension)
        let mutableData = NSMutableData()

        guard let destination = CGImageDestinationCreateWithData(
            mutableData as CFMutableData,
            UTType.jpeg.identifier as CFString,
            1,
            nil
        ) else {
            throw CaptureError.jpegEncodingFailed
        }

        let clampedQuality = min(max(quality, 0.1), 1.0)
        let options: [CFString: Any] = [
            kCGImageDestinationLossyCompressionQuality: clampedQuality
        ]

        CGImageDestinationAddImage(destination, resizedImage, options as CFDictionary)
        guard CGImageDestinationFinalize(destination) else {
            throw CaptureError.jpegEncodingFailed
        }

        return mutableData as Data
    }

    private static func resizeIfNeeded(image: CGImage, maxDimension: CGFloat) throws -> CGImage {
        let originalSize = CGSize(width: image.width, height: image.height)
        let targetSize = scaledSize(for: originalSize, maxDimension: maxDimension)

        let targetWidth = Int(targetSize.width.rounded())
        let targetHeight = Int(targetSize.height.rounded())

        if targetWidth == image.width && targetHeight == image.height {
            return image
        }

        let colorSpace = image.colorSpace ?? CGColorSpaceCreateDeviceRGB()
        let bitmapInfo = CGImageAlphaInfo.noneSkipLast.rawValue

        guard let context = CGContext(
            data: nil,
            width: targetWidth,
            height: targetHeight,
            bitsPerComponent: 8,
            bytesPerRow: 0,
            space: colorSpace,
            bitmapInfo: bitmapInfo
        ) else {
            throw CaptureError.resizeFailed
        }

        context.interpolationQuality = .high
        context.draw(image, in: CGRect(x: 0, y: 0, width: targetWidth, height: targetHeight))

        guard let output = context.makeImage() else {
            throw CaptureError.resizeFailed
        }
        return output
    }
}
