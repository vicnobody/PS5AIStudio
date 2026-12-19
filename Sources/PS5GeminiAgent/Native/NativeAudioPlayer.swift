import AVFoundation
import Foundation

public struct AcousticAlertSnapshot: Equatable, Sendable {
    public let gunshotDetected: Bool
    public let direction: String      // Gunshot stereo direction: "left" | "center" | "right" | "none"
    public let peakLevel: Double      // 0.0 ... 1.0
    public let lastGunshotTime: TimeInterval

    // Police siren & pedestrian/human voice environmental audio cues
    public let sirenDetected: Bool
    public let sirenDirection: String // "left" | "center" | "right" | "none"
    public let sirenLevel: Double     // 0.0 ... 1.0
    public let voiceDetected: Bool
    public let voiceDirection: String // "left" | "center" | "right" | "none"
    public let voiceLevel: Double     // 0.0 ... 1.0

    public init(
        gunshotDetected: Bool,
        direction: String,
        peakLevel: Double,
        lastGunshotTime: TimeInterval,
        sirenDetected: Bool = false,
        sirenDirection: String = "none",
        sirenLevel: Double = 0.0,
        voiceDetected: Bool = false,
        voiceDirection: String = "none",
        voiceLevel: Double = 0.0
    ) {
        self.gunshotDetected = gunshotDetected
        self.direction = direction
        self.peakLevel = peakLevel
        self.lastGunshotTime = lastGunshotTime
        self.sirenDetected = sirenDetected
        self.sirenDirection = sirenDirection
        self.sirenLevel = sirenLevel
        self.voiceDetected = voiceDetected
        self.voiceDirection = voiceDirection
        self.voiceLevel = voiceLevel
    }

    public var summaryZh: String {
        var parts: [String] = []
        if gunshotDetected { parts.append("🔫槍聲(\(direction))") }
        if sirenDetected { parts.append("🚨警笛(\(sirenDirection))") }
        if voiceDetected { parts.append("🗣️路人聲(\(voiceDirection))") }
        return parts.isEmpty ? "安靜" : parts.joined(separator: " • ")
    }

    public var promptSummary: String {
        var parts: [String] = []
        if gunshotDetected { parts.append("GUNSHOT(\(direction))") }
        if sirenDetected { parts.append("POLICE_SIREN(\(sirenDirection))") }
        if voiceDetected { parts.append("PEDESTRIAN_VOICE(\(voiceDirection))") }
        return parts.isEmpty ? "QUIET" : parts.joined(separator: ",")
    }

    public static let quiet = AcousticAlertSnapshot(
        gunshotDetected: false, direction: "none", peakLevel: 0.0, lastGunshotTime: 0
    )
}

/// Low-latency macOS native PCM audio player for libchiaki Opus-decoded PS5 Remote Play audio (48kHz stereo Int16).
///
/// Threading model:
/// - All `AVAudioEngine` / `AVAudioPlayerNode` mutations (`attach`, `connect`, `detach`, `start`,
///   `stop`, `play`, `volume`, `scheduleBuffer`, teardown) execute strictly serially on `audioQueue`.
/// - `stateLock` protects ONLY lightweight scalar state (`isEnabledFlag`, `isStoppedFlag`,
///   `pendingBuffers`, `generation`, `cachedInputFormat`) and is NEVER held across any
///   `AVAudioEngine` / `AVAudioPlayerNode` call or `audioQueue` dispatch. This guarantees zero
///   deadlocks when `playerNode.stop()` synchronously invokes pending `scheduleBuffer` completion
///   handlers, and zero `_engine != nil` races between mute/stop and incoming PCM callbacks.
public final class NativeAudioPlayer: @unchecked Sendable {
    private let audioQueue = DispatchQueue(
        label: "com.ps5aistudio.native-audio-player",
        qos: .userInteractive
    )
    private let stateLock = NSLock()

    // Protected exclusively by `stateLock`
    private var isEnabledFlag: Bool
    private var isAcousticAnalysisEnabled: Bool = false
    private var isStoppedFlag: Bool = false
    private var pendingBuffers: Int = 0
    private var generation: UInt64 = 0
    private var cachedInputFormat: AVAudioFormat?
    private var emaRMS: Double = 0.04
    private var lastGunshotTime: TimeInterval = 0
    private var lastGunshotDirection: String = "none"
    private var lastPeakLevel: Double = 0.0
    private var sirenConsecutiveHits: Int = 0
    private var lastSirenTime: TimeInterval = 0
    private var lastSirenDirection: String = "none"
    private var lastSirenLevel: Double = 0.0
    private var voiceConsecutiveHits: Int = 0
    private var prevVoiceEnergy: Double = 0.0
    private var lastVoiceTime: TimeInterval = 0
    private var lastVoiceDirection: String = "none"
    private var lastVoiceLevel: Double = 0.0

    // Accessed exclusively on `audioQueue` (and `deinit`)
    private var engine: AVAudioEngine?
    private var playerNode: AVAudioPlayerNode?
    private var activeFormat: AVAudioFormat?

    private let maxBufferedPackets: Int = 12

    public init(enabled: Bool = true) {
        self.isEnabledFlag = enabled
    }

    public func setAcousticAnalysisEnabled(_ enabled: Bool) {
        stateLock.withLock { isAcousticAnalysisEnabled = enabled }
    }

    deinit {
        playerNode?.stop()
        engine?.stop()
    }

    public var isEnabled: Bool {
        stateLock.withLock { isEnabledFlag }
    }

    public func setEnabled(_ enabled: Bool) {
        stateLock.withLock {
            isEnabledFlag = enabled
            isStoppedFlag = false
            generation &+= 1
            pendingBuffers = 0
        }

        audioQueue.async { [weak self] in
            guard let self else { return }
            let shouldEnable = self.stateLock.withLock { self.isEnabledFlag && !self.isStoppedFlag }
            if !shouldEnable {
                self.playerNode?.volume = 0.0
                self.playerNode?.stop()
            } else if let eng = self.engine, let node = self.playerNode, node.engine === eng {
                node.volume = 1.0
                if !eng.isRunning {
                    try? eng.start()
                }
                if eng.isRunning && !node.isPlaying {
                    node.play()
                }
            }
        }
    }

    public func stop() {
        stateLock.withLock {
            isStoppedFlag = true
            generation &+= 1
            pendingBuffers = 0
        }

        audioQueue.async { [weak self] in
            self?.teardownEngineOnAudioQueue()
        }
    }

    public func latestAcousticAlert(now: TimeInterval = Date().timeIntervalSinceReferenceDate) -> AcousticAlertSnapshot {
        stateLock.withLock {
            let gunActive = (lastGunshotTime > 0) && ((now - lastGunshotTime) < 1.6)
            let sirenActive = (lastSirenTime > 0) && ((now - lastSirenTime) < 2.2)
            let voiceActive = (lastVoiceTime > 0) && ((now - lastVoiceTime) < 1.8)
            return AcousticAlertSnapshot(
                gunshotDetected: gunActive,
                direction: gunActive ? lastGunshotDirection : "none",
                peakLevel: lastPeakLevel,
                lastGunshotTime: lastGunshotTime,
                sirenDetected: sirenActive,
                sirenDirection: sirenActive ? lastSirenDirection : "none",
                sirenLevel: sirenActive ? lastSirenLevel : 0.0,
                voiceDetected: voiceActive,
                voiceDirection: voiceActive ? lastVoiceDirection : "none",
                voiceLevel: voiceActive ? lastVoiceLevel : 0.0
            )
        }
    }

    /// Enqueues one interleaved Int16 PCM frame from libchiaki's Opus decoder thread.
    /// Copies PCM synchronously (the C pointer is only valid for the duration of this call)
    /// and schedules playback strictly serially on `audioQueue`.
    public func enqueueInterleavedInt16(
        pcm: UnsafePointer<Int16>,
        samplesPerChannel: Int,
        channels: UInt32,
        sampleRate: UInt32
    ) {
        guard samplesPerChannel > 0, channels > 0, sampleRate > 0 else { return }

        // Analyze stereo PCM for gunshots, police sirens & pedestrian voices ONLY when AI is active
        let runAcoustic = stateLock.withLock { isAcousticAnalysisEnabled }
        if runAcoustic {
            analyzeStereoEnvironment(
                pcm: pcm,
                samplesPerChannel: samplesPerChannel,
                channels: Int(channels),
                sampleRate: Double(sampleRate)
            )
        }

        let reservation: (token: UInt64, cachedFormat: AVAudioFormat?)? = stateLock.withLock {
            guard isEnabledFlag, !isStoppedFlag else { return nil }
            if pendingBuffers >= maxBufferedPackets {
                // Drop overflow packet to keep audio strictly real-time without drift
                return nil
            }
            pendingBuffers += 1
            let matchedFormat: AVAudioFormat?
            if let existing = cachedInputFormat,
               UInt32(existing.channelCount) == channels,
               UInt32(existing.sampleRate) == sampleRate {
                matchedFormat = existing
            } else {
                matchedFormat = nil
            }
            return (generation, matchedFormat)
        }

        guard let (token, cachedFormat) = reservation else { return }

        let format: AVAudioFormat
        if let cachedFormat {
            format = cachedFormat
        } else {
            guard let created = AVAudioFormat(
                commonFormat: .pcmFormatFloat32,
                sampleRate: Double(sampleRate),
                channels: AVAudioChannelCount(channels),
                interleaved: false
            ) else {
                decrementPending(for: token)
                return
            }
            stateLock.withLock {
                cachedInputFormat = created
            }
            format = created
        }

        guard let buffer = AVAudioPCMBuffer(
            pcmFormat: format,
            frameCapacity: AVAudioFrameCount(samplesPerChannel)
        ) else {
            decrementPending(for: token)
            return
        }
        buffer.frameLength = AVAudioFrameCount(samplesPerChannel)

        let chCount = Int(channels)
        let dstChCount = min(chCount, Int(format.channelCount))
        let scale: Float = 1.0 / 32768.0
        if let floatChannels = buffer.floatChannelData {
            for ch in 0..<dstChCount {
                let dst = floatChannels[ch]
                for i in 0..<samplesPerChannel {
                    dst[i] = Float(pcm[i * chCount + ch]) * scale
                }
            }
        }

        audioQueue.async { [weak self] in
            self?.scheduleBufferOnAudioQueue(
                buffer,
                channels: channels,
                sampleRate: sampleRate,
                token: token
            )
        }
    }

    private func decrementPending(for token: UInt64) {
        stateLock.withLock {
            if generation == token {
                pendingBuffers = max(0, pendingBuffers - 1)
            }
        }
    }

    private func scheduleBufferOnAudioQueue(
        _ buffer: AVAudioPCMBuffer,
        channels: UInt32,
        sampleRate: UInt32,
        token: UInt64
    ) {
        let shouldPlay = stateLock.withLock {
            isEnabledFlag && !isStoppedFlag && generation == token
        }
        guard shouldPlay else {
            decrementPending(for: token)
            return
        }

        guard ensureEngineOnAudioQueue(channels: channels, sampleRate: sampleRate),
              let eng = engine,
              let node = playerNode,
              eng.isRunning,
              node.engine === eng else {
            decrementPending(for: token)
            return
        }

        node.volume = 1.0
        if !node.isPlaying {
            node.play()
        }

        node.scheduleBuffer(buffer) { [weak self] in
            self?.decrementPending(for: token)
        }
    }

    private func ensureEngineOnAudioQueue(channels: UInt32, sampleRate: UInt32) -> Bool {
        if let eng = engine,
           let node = playerNode,
           let fmt = activeFormat,
           node.engine === eng,
           UInt32(fmt.channelCount) == channels,
           UInt32(fmt.sampleRate) == sampleRate {
            if !eng.isRunning {
                do {
                    try eng.start()
                } catch {
                    return false
                }
            }
            return eng.isRunning
        }

        teardownEngineOnAudioQueue()

        guard let format = AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: Double(sampleRate),
            channels: AVAudioChannelCount(channels),
            interleaved: false
        ) else {
            return false
        }

        let eng = AVAudioEngine()
        let node = AVAudioPlayerNode()
        eng.attach(node)
        eng.connect(node, to: eng.mainMixerNode, format: format)
        node.volume = isEnabled ? 1.0 : 0.0

        do {
            try eng.start()
        } catch {
            eng.detach(node)
            eng.stop()
            return false
        }

        node.play()
        self.engine = eng
        self.playerNode = node
        self.activeFormat = format
        return eng.isRunning
    }

    private func teardownEngineOnAudioQueue() {
        if let node = playerNode {
            node.volume = 0.0
            node.stop()
            if let eng = engine, node.engine === eng {
                eng.detach(node)
            }
        }
        engine?.stop()
        engine = nil
        playerNode = nil
        activeFormat = nil
    }

    /// Ultra-light (<0.05ms) stereo environmental audio analyzer:
    /// 1. Gunshot: high peak + high crest factor + wideband ZCR
    /// 2. Police Siren: narrowband tonal energy across 700–1600 Hz sweep bins (Goertzel DFT) sustained over multiple frames
    /// 3. Pedestrian / Human Voice: speech formant bands (320/520/2100 Hz) with syllable envelope modulation
    private func analyzeStereoEnvironment(pcm: UnsafePointer<Int16>, samplesPerChannel: Int, channels: Int, sampleRate: Double) {
        let targetN = min(256, samplesPerChannel)
        let step = max(1, samplesPerChannel / targetN)
        let effSR = sampleRate / Double(step)

        // Goertzel coefficients for key environmental frequency bins
        @inline(__always) func goertzelCoeff(_ freq: Double) -> Double {
            2.0 * cos(2.0 * Double.pi * freq / max(1000.0, effSR))
        }
        let c180 = goertzelCoeff(180.0)   // Low rumble / car engine
        let c320 = goertzelCoeff(320.0)   // Voice fundamental
        let c520 = goertzelCoeff(520.0)   // Voice vowel F1
        let c750 = goertzelCoeff(750.0)   // Police siren low sweep
        let c1050 = goertzelCoeff(1050.0) // Police siren mid sweep
        let c1400 = goertzelCoeff(1400.0) // Police siren high sweep
        let c2100 = goertzelCoeff(2100.0) // Voice consonant / presence
        let c4000 = goertzelCoeff(4000.0) // High wind / tire hiss

        var s180_1 = 0.0, s180_2 = 0.0
        var s320_1 = 0.0, s320_2 = 0.0
        var s520_1 = 0.0, s520_2 = 0.0
        var s750_1 = 0.0, s750_2 = 0.0
        var s1050_1 = 0.0, s1050_2 = 0.0
        var s1400_1 = 0.0, s1400_2 = 0.0
        var s2100_1 = 0.0, s2100_2 = 0.0
        var s4000_1 = 0.0, s4000_2 = 0.0

        var sumSqL = 0.0, sumSqR = 0.0
        var peak = 0.0
        var zcr = 0
        var prevSample = 0.0
        var count = 0

        let scale = 1.0 / 32768.0
        var i = 0
        while i < samplesPerChannel {
            let l = Double(pcm[i * channels]) * scale
            let r = channels > 1 ? Double(pcm[i * channels + 1]) * scale : l
            let mono = 0.5 * (l + r)
            sumSqL += l * l
            sumSqR += r * r
            let a = max(abs(l), abs(r))
            if a > peak { peak = a }
            if (mono >= 0 && prevSample < 0) || (mono < 0 && prevSample >= 0) { zcr += 1 }
            prevSample = mono

            let t180 = mono + c180 * s180_1 - s180_2; s180_2 = s180_1; s180_1 = t180
            let t320 = mono + c320 * s320_1 - s320_2; s320_2 = s320_1; s320_1 = t320
            let t520 = mono + c520 * s520_1 - s520_2; s520_2 = s520_1; s520_1 = t520
            let t750 = mono + c750 * s750_1 - s750_2; s750_2 = s750_1; s750_1 = t750
            let t1050 = mono + c1050 * s1050_1 - s1050_2; s1050_2 = s1050_1; s1050_1 = t1050
            let t1400 = mono + c1400 * s1400_1 - s1400_2; s1400_2 = s1400_1; s1400_1 = t1400
            let t2100 = mono + c2100 * s2100_1 - s2100_2; s2100_2 = s2100_1; s2100_1 = t2100
            let t4000 = mono + c4000 * s4000_1 - s4000_2; s4000_2 = s4000_1; s4000_1 = t4000

            count += 1
            i += step
        }
        guard count > 8 else { return }

        @inline(__always) func binMag(_ s1: Double, _ s2: Double, _ c: Double) -> Double {
            let p = max(0.0, s1 * s1 + s2 * s2 - c * s1 * s2)
            return sqrt(p) / Double(count)
        }
        let m180 = binMag(s180_1, s180_2, c180)
        let m320 = binMag(s320_1, s320_2, c320)
        let m520 = binMag(s520_1, s520_2, c520)
        let m750 = binMag(s750_1, s750_2, c750)
        let m1050 = binMag(s1050_1, s1050_2, c1050)
        let m1400 = binMag(s1400_1, s1400_2, c1400)
        let m2100 = binMag(s2100_1, s2100_2, c2100)
        let m4000 = binMag(s4000_1, s4000_2, c4000)

        let rmsL = sqrt(sumSqL / Double(count))
        let rmsR = sqrt(sumSqR / Double(count))
        let rms = 0.5 * (rmsL + rmsR)
        let zcrRatio = Double(zcr) / Double(count)

        let dir: String
        if rmsL > rmsR * 1.18 {
            dir = "left"
        } else if rmsR > rmsL * 1.18 {
            dir = "right"
        } else {
            dir = "center"
        }

        let sirenPeak = max(m750, max(m1050, m1400))
        let sirenRatio = sirenPeak / max(0.004, m180 + m4000 + 0.004)
        let sirenTonality = sirenPeak / max(0.008, rms)

        let voiceCore = (m320 + m520) * 0.5 + m2100 * 0.65
        let voiceRatio = voiceCore / max(0.004, m180 * 0.85 + m4000 + 0.004)

        let now = Date().timeIntervalSinceReferenceDate
        stateLock.withLock {
            let crest = peak / max(0.025, emaRMS)
            emaRMS = emaRMS * 0.92 + rms * 0.08
            lastPeakLevel = peak

            // 1. Gunshot: sudden wideband high-crest impulse
            let isGunshotNow = (peak >= 0.42 && crest >= 4.2 && zcrRatio >= 0.14)
            if isGunshotNow {
                lastGunshotTime = now
                lastGunshotDirection = dir
            }

            // 2. Police Siren: strong sustained narrowband tone in 700-1600 Hz
            let isSirenFrame = !isGunshotNow && rms >= 0.028 && sirenPeak >= 0.014 && sirenRatio >= 1.45 && sirenTonality >= 0.28
            if isSirenFrame {
                sirenConsecutiveHits = min(20, sirenConsecutiveHits + 1)
                if sirenConsecutiveHits >= 5 {
                    lastSirenTime = now
                    lastSirenDirection = dir
                    lastSirenLevel = min(1.0, sirenPeak * 8.0)
                }
            } else {
                sirenConsecutiveHits = max(0, sirenConsecutiveHits - 1)
            }

            // 3. Pedestrian / Human Voice: speech formant band energy with syllable envelope modulation
            let voiceDelta = abs(voiceCore - prevVoiceEnergy)
            prevVoiceEnergy = voiceCore
            let isVoiceFrame = !isGunshotNow && !isSirenFrame
                && rms >= 0.024 && rms <= 0.42
                && crest < 3.8
                && voiceCore >= 0.012
                && voiceRatio >= 1.15
                && (voiceDelta >= 0.0018 || voiceConsecutiveHits > 0)
            if isVoiceFrame {
                voiceConsecutiveHits = min(16, voiceConsecutiveHits + 1)
                if voiceConsecutiveHits >= 4 {
                    lastVoiceTime = now
                    lastVoiceDirection = dir
                    lastVoiceLevel = min(1.0, voiceCore * 7.0)
                }
            } else {
                voiceConsecutiveHits = max(0, voiceConsecutiveHits - 1)
            }
        }
    }
}
