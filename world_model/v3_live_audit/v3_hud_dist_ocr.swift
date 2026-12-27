import Foundation
import CoreGraphics
import ImageIO
import Vision

/// Lightweight hardware-accelerated (GPU/ANE) ROI text recognizer for Scoreboard V2
/// HUD compass distance (`0.40 英里`, `154 英尺`, `1.2 公里`).
/// Compiled once on demand by `epoch_scoreboard_runner.py` into `.cache/libv3_hud_dist_ocr.dylib`
/// and invoked via `ctypes` directly on `/api/frame.jpg` bytes (~40-50ms every 2s -> 0% :8766 overhead).
@_cdecl("ps5_vision_ocr_roi")
public func ps5_vision_ocr_roi(
    _ dataPtr: UnsafePointer<UInt8>?,
    _ dataLen: Int32,
    _ x0: Double,
    _ y0: Double,
    _ x1: Double,
    _ y1: Double,
    _ accurate: Int32,
    _ outBuf: UnsafeMutablePointer<CChar>?,
    _ outCap: Int32
) -> Int32 {
    guard let dataPtr, dataLen > 16, let outBuf, outCap > 2 else { return -1 }
    outBuf[0] = 0
    return autoreleasepool {
        let cfData = Data(bytes: dataPtr, count: Int(dataLen)) as CFData
        guard let src = CGImageSourceCreateWithData(cfData, nil),
              let fullImg = CGImageSourceCreateImageAtIndex(src, 0, nil) else { return -2 }
        let fw = Double(fullImg.width)
        let fh = Double(fullImg.height)
        guard fw >= 32, fh >= 32 else { return -3 }

        let cx0 = max(0.0, min(1.0, x0))
        let cy0 = max(0.0, min(1.0, y0))
        let cx1 = max(cx0 + 0.02, min(1.0, x1))
        let cy1 = max(cy0 + 0.02, min(1.0, y1))
        let rect = CGRect(
            x: floor(cx0 * fw),
            y: floor(cy0 * fh),
            width: max(4.0, ceil((cx1 - cx0) * fw)),
            height: max(4.0, ceil((cy1 - cy0) * fh))
        )
        guard let cropped = fullImg.cropping(to: rect) else { return -4 }

        // Upscale low-res /api/frame.jpg (e.g. 426x240) so compact CJK HUD text (`0.40 英里`) reads reliably
        var ocrImg: CGImage = cropped
        let scale: Int = fullImg.width < 600 ? 3 : (fullImg.width < 1000 ? 2 : 1)
        if scale > 1 {
            let sw = cropped.width * scale
            let sh = cropped.height * scale
            if let ctx = CGContext(
                data: nil,
                width: sw,
                height: sh,
                bitsPerComponent: 8,
                bytesPerRow: sw * 4,
                space: CGColorSpaceCreateDeviceRGB(),
                bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
            ) {
                ctx.interpolationQuality = .high
                ctx.draw(cropped, in: CGRect(x: 0, y: 0, width: sw, height: sh))
                if let up = ctx.makeImage() {
                    ocrImg = up
                }
            }
        }

        let req = VNRecognizeTextRequest()
        req.recognitionLevel = (accurate != 0) ? .accurate : .fast
        req.recognitionLanguages = ["zh-Hant", "en-US"]
        req.usesLanguageCorrection = false
        req.minimumTextHeight = 0.04
        let handler = VNImageRequestHandler(cgImage: ocrImg, options: [:])
        do {
            try handler.perform([req])
        } catch {
            return -5
        }
        let obs = req.results ?? []
        let joined = obs.compactMap { $0.topCandidates(1).first?.string }.joined(separator: "\n")
        let utf8 = Array(joined.utf8)
        let nCopy = min(utf8.count, Int(outCap) - 1)
        if nCopy > 0 {
            utf8.withUnsafeBufferPointer { bp in
                _ = memcpy(outBuf, bp.baseAddress!, nCopy)
            }
        }
        outBuf[nCopy] = 0
        return Int32(nCopy)
    }
}
