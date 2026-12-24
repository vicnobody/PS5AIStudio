import Foundation
import CoreML
import CoreVideo
import CoreImage
import Accelerate

/// Native 60 FPS CoreML ANE World Model Driving Controller (`Exp D` 0.597ms + `P2-Exp C+` 0.807ms = ~1.3ms total).
///
/// Designed as a strictly optional toggle (`ModuleToggleConfig.enableWorldModelDriving`):
/// - When OFF (default): zero runtime overhead, existing `CleanSellCarController` driving logic runs untouched.
/// - When ON: `CleanSellCarController` continues handling on-foot car acquisition, 2-stage QTE lockpick/hotwire,
///   map waypoint marking, menu escape, and reverse unstuck; once in `.driveToShop` forward driving,
///   `WorldModelS0Driver` seamlessly takes over steering (`lx`), throttle (`r2`), brake (`l2`), and
///   0.5s pre-collision negative-feedback safety braking on M4 ANE!
public final class WorldModelS0Driver: @unchecked Sendable {

    /// Optional unified control-signal guard shared with `CleanSellCarController`:
    /// brings 15-bin vehicle-width corridor safety, over-damped steering LPF/slew limiting,
    /// predictive corner slowdown, and anti-L2-spike protection into `WorldModelS0Driver`!
    public struct ControlSignalGuard: Sendable {
        public let corridorBins15: [Double]
        public let corridorAimNorm: Double
        public let bestOpenDepth: Double
        public let frontCenterCorridor: Double
        public let turnSideOpen: Double
        public let approachingCorner: Bool
        public let fastIntoSharpCorner: Bool
        public let dt: Double

        public init(
            corridorBins15: [Double] = [],
            corridorAimNorm: Double = 0.0,
            bestOpenDepth: Double = 0.85,
            frontCenterCorridor: Double = 0.85,
            turnSideOpen: Double = 0.85,
            approachingCorner: Bool = false,
            fastIntoSharpCorner: Bool = false,
            dt: Double = 0.033
        ) {
            self.corridorBins15 = corridorBins15
            self.corridorAimNorm = corridorAimNorm
            self.bestOpenDepth = bestOpenDepth
            self.frontCenterCorridor = frontCenterCorridor
            self.turnSideOpen = turnSideOpen
            self.approachingCorner = approachingCorner
            self.fastIntoSharpCorner = fastIntoSharpCorner
            self.dt = dt
        }
    }

    public struct Output: Sendable {
        public let valid: Bool
        public let lx: Int16
        public let r2: UInt8
        public let l2: UInt8
        public let rawSteer: Double
        public let rawThrottle: Double
        public let rawBrake: Double
        public let risk05s: Double
        public let pDone: Double
        public let safetyBrakeActive: Bool
        public let intentKey: String
        public let inferenceMs: Double
        public let validFrames: Int
        public let motionEma: Double
        public let explanationZh: String

        public static let empty = Output(
            valid: false, lx: 0, r2: 0, l2: 0,
            rawSteer: 0, rawThrottle: 0, rawBrake: 0,
            risk05s: 0, pDone: 0, safetyBrakeActive: false,
            intentKey: "drive_straight", inferenceMs: 0,
            validFrames: 0, motionEma: 0, explanationZh: ""
        )
    }

    private struct RingEntry {
        let ts: TimeInterval
        let z: [Float16]       // 48 * 9 * 16 = 6912
        let act10: [Float]     // 10-D gamepad state
    }

    private let lock = NSLock()
    private var encoderModel: MLModel? = nil
    private var policyModel: MLModel? = nil
    private var intentBank: [String: [Float16]] = [:]
    private var isLoading: Bool = false
    private var loadError: String? = nil
    private var loadedProjectDir: String = ""

    // Preallocated image resize & CoreML input buffers
    private let ciContext = CIContext(options: [.useSoftwareRenderer: false])
    private var bgraScratch = [UInt8](repeating: 0, count: 256 * 144 * 4)
    private var prevCenterGray = [Float](repeating: 0, count: 64 * 36)
    private var hasPrevGray: Bool = false
    private var motionEma: Double = 0.0

    // 8-frame drop-tolerant history ring
    private var ring: [RingEntry] = []
    private var lastAct10: [Float] = [Float](repeating: 0, count: 10)
    private var lastPredictTs: TimeInterval = 0
    private var lastOutput: Output = .empty
    // Over-damped control-signal state (zero steering overshoot + zero single-frame L2 brake spikes!)
    private var smoothedSteer: Double = 0.0
    private var smoothedThrottle: Double = 0.0
    private var smoothedBrake: Double = 0.0
    private var highRiskStreak: Int = 0
    private var lastFilterTs: TimeInterval = 0

    public var isLoaded: Bool {
        lock.withLock { encoderModel != nil && policyModel != nil }
    }

    public var statusSummary: String {
        lock.withLock {
            if encoderModel != nil && policyModel != nil {
                return "ready (\(intentBank.count) intents)"
            }
            if isLoading { return "loading..." }
            if let err = loadError { return "error: \(err)" }
            return "idle"
        }
    }

    public var latestOutput: Output {
        lock.withLock { lastOutput }
    }

    public init() {}

    /// Trigger asynchronous background loading of both compiled `.mlmodelc` bundles + CLIP intent bank.
    public func ensureLoadedAsync(projectDir: String) {
        let shouldStart: Bool = lock.withLock {
            if (encoderModel != nil && policyModel != nil && loadedProjectDir == projectDir) || isLoading {
                return false
            }
            isLoading = true
            loadError = nil
            loadedProjectDir = projectDir
            return true
        }
        guard shouldStart else { return }

        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            guard let self else { return }
            let projURL = URL(fileURLWithPath: projectDir)
            let preferredBase = projURL.appendingPathComponent("world_model/phase2/coreml_p2", isDirectory: true)
            let legacyBase = projURL.appendingPathComponent("world_model_v1/phase2/coreml_p2", isDirectory: true)
            let base = FileManager.default.fileExists(atPath: preferredBase.path) ? preferredBase : legacyBase
            let encURL = base.appendingPathComponent("phase15_exp_d_encoder.mlmodelc", isDirectory: true)
            let polURL = base.appendingPathComponent("phase2_world_model_cplus.mlmodelc", isDirectory: true)
            let bankURL = base.appendingPathComponent("intent_bank_clip512.json", isDirectory: false)

            do {
                let cfg = MLModelConfiguration()
                cfg.computeUnits = .all
                let enc = try MLModel(contentsOf: encURL, configuration: cfg)
                let pol = try MLModel(contentsOf: polURL, configuration: cfg)

                var parsedBank: [String: [Float16]] = [:]
                if let data = try? Data(contentsOf: bankURL),
                   let raw = try? JSONSerialization.jsonObject(with: data) as? [String: [Double]] {
                    for (k, vec) in raw where vec.count == 512 {
                        parsedBank[k] = vec.map { Float16($0) }
                    }
                }
                if parsedBank.isEmpty {
                    parsedBank["drive_straight"] = [Float16](repeating: 0, count: 512)
                }

                self.lock.withLock {
                    self.encoderModel = enc
                    self.policyModel = pol
                    self.intentBank = parsedBank
                    self.isLoading = false
                    self.loadError = nil
                }
                print("[WorldModelS0Driver] ✅ Loaded Exp D + P2-Exp C+ ANE models (\(parsedBank.count) intents)")
            } catch {
                self.lock.withLock {
                    self.isLoading = false
                    self.loadError = error.localizedDescription
                }
                print("[WorldModelS0Driver] ❌ Failed to load CoreML models: \(error.localizedDescription)")
            }
        }
    }

    /// Reset 8-frame history when leaving driving mode so stale on-foot frames never leak into driving.
    public func resetHistory() {
        lock.withLock {
            ring.removeAll(keepingCapacity: true)
            lastAct10 = [Float](repeating: 0, count: 10)
            hasPrevGray = false
            motionEma = 0.0
            smoothedSteer = 0.0
            smoothedThrottle = 0.0
            smoothedBrake = 0.0
            highRiskStreak = 0
            lastFilterTs = 0
            lastOutput = .empty
        }
    }

    /// Run end-to-end Exp D Encoder + P2-Exp C+ 8-frame World Model inference on the latest PS5 video frame.
    /// Throttled safely to <=30Hz (33ms) by default while returning the cached output between ticks so 60Hz loop stays buttery smooth.
    public func step(
        pixelBuffer: CVPixelBuffer,
        nowTs: TimeInterval,
        navHint: Double,
        obstacleClose: Bool,
        projectDir: String,
        signalGuard: ControlSignalGuard? = nil
    ) -> Output {
        ensureLoadedAsync(projectDir: projectDir)

        // Reuse cached output if called faster than 30Hz (every 33ms)
        let cachedCheck: (MLModel?, MLModel?, Output?) = lock.withLock {
            if lastOutput.valid && (nowTs - lastPredictTs) < 0.032 {
                return (nil, nil, lastOutput)
            }
            return (encoderModel, policyModel, nil)
        }
        if let cached = cachedCheck.2 {
            return cached
        }
        guard let enc = cachedCheck.0, let pol = cachedCheck.1 else {
            return .empty
        }

        let t0 = CFAbsoluteTimeGetCurrent()

        // 1. Resize CVPixelBuffer -> 256x144 BGRA8 via GPU CIContext
        let ciImg = CIImage(cvPixelBuffer: pixelBuffer)
        let ext = ciImg.extent
        guard ext.width > 1, ext.height > 1 else { return .empty }
        let sx = 256.0 / ext.width
        let sy = 144.0 / ext.height
        let scaled = ciImg.transformed(by: CGAffineTransform(scaleX: sx, y: sy))
        let colorSpace = CGColorSpaceCreateDeviceRGB()

        let (imgArray, isDup, curMotEma): (MLMultiArray?, Bool, Double) = lock.withLock {
            bgraScratch.withUnsafeMutableBytes { rawBuf in
                guard let basePtr = rawBuf.baseAddress else { return }
                ciContext.render(
                    scaled,
                    toBitmap: basePtr,
                    rowBytes: 256 * 4,
                    bounds: CGRect(x: 0, y: 0, width: 256, height: 144),
                    format: .BGRA8,
                    colorSpace: colorSpace
                )
            }

            // Compute fast 64x36 center-crop grayscale motion difference (for Remote Play dup-frame absorption)
            var diffSum: Float = 0
            var idx = 0
            for gy in 0..<36 {
                let y = 24 + gy * 2
                let rowOff = y * 256 * 4
                for gx in 0..<64 {
                    let x = 28 + gx * 3
                    let off = rowOff + x * 4
                    let b = Float(bgraScratch[off])
                    let g = Float(bgraScratch[off + 1])
                    let r = Float(bgraScratch[off + 2])
                    let lum = 0.299 * r + 0.587 * g + 0.114 * b
                    if hasPrevGray {
                        diffSum += abs(lum - prevCenterGray[idx])
                    }
                    prevCenterGray[idx] = lum
                    idx += 1
                }
            }
            let meanDiff = Double(diffSum) / Double(64 * 36)
            let dup = hasPrevGray && (meanDiff < 0.28)
            if hasPrevGray && !dup {
                motionEma = 0.55 * motionEma + 0.45 * meanDiff
            }
            hasPrevGray = true

            // Fill [1, 3, 144, 256] FP16 NCHW RGB normalized to [0, 1]
            guard let arr = try? MLMultiArray(shape: [1, 3, 144, 256], dataType: .float16) else {
                return (nil, dup, motionEma)
            }
            let dst = arr.dataPointer.bindMemory(to: Float16.self, capacity: 3 * 144 * 256)
            let planeSize = 144 * 256
            let inv255: Float = 1.0 / 255.0
            for p in 0..<planeSize {
                let off = p * 4
                dst[p] = Float16(Float(bgraScratch[off + 2]) * inv255)                 // R
                dst[planeSize + p] = Float16(Float(bgraScratch[off + 1]) * inv255)     // G
                dst[2 * planeSize + p] = Float16(Float(bgraScratch[off]) * inv255)     // B
            }
            return (arr, dup, motionEma)
        }

        guard let imgArray else { return .empty }

        // 2. Run Exp D Encoder -> z [1, 48, 9, 16]
        guard let encIn = try? MLDictionaryFeatureProvider(dictionary: ["image": MLFeatureValue(multiArray: imgArray)]),
              let encOut = try? enc.prediction(from: encIn),
              let zArr = encOut.featureValue(for: "z")?.multiArrayValue else {
            return .empty
        }

        let zCount = 48 * 9 * 16
        var zVec = [Float16](repeating: 0, count: zCount)
        let zSrc = zArr.dataPointer.bindMemory(to: Float16.self, capacity: zCount)
        zVec.withUnsafeMutableBufferPointer { dst in
            dst.baseAddress?.update(from: zSrc, count: zCount)
        }

        // 3. Choose semantic intent from GPS navHint + forward obstacle clearance
        let clampedNav = max(-1.0, min(1.0, navHint))
        let intentKey: String
        if obstacleClose {
            intentKey = "overtake_avoid"
        } else if clampedNav < -0.24 {
            intentKey = "turn_left"
        } else if clampedNav > 0.24 {
            intentKey = "turn_right"
        } else {
            intentKey = "drive_straight"
        }

        // 4. Push non-duplicate frame into 8-frame drop-tolerant ring & build P2-Exp C+ inputs
        let (p2Inputs, validCount): ([String: MLFeatureValue]?, Int) = lock.withLock {
            if !isDup || ring.isEmpty {
                ring.append(RingEntry(ts: nowTs, z: zVec, act10: lastAct10))
                if ring.count > 8 {
                    ring.removeFirst(ring.count - 8)
                }
            }

            let nValid = ring.count
            let padN = 8 - nValid
            var items: [RingEntry] = []
            items.reserveCapacity(8)
            if padN > 0, let first = ring.first {
                for _ in 0..<padN { items.append(first) }
            }
            items.append(contentsOf: ring)

            guard let zSeq = try? MLMultiArray(shape: [1, 8, 48, 9, 16], dataType: .float16),
                  let aHist = try? MLMultiArray(shape: [1, 8, 10], dataType: .float16),
                  let dtSeq = try? MLMultiArray(shape: [1, 8], dataType: .float16),
                  let vmArr = try? MLMultiArray(shape: [1, 8], dataType: .float16),
                  let ivArr = try? MLMultiArray(shape: [1, 512], dataType: .float16),
                  let nhArr = try? MLMultiArray(shape: [1, 1], dataType: .float16),
                  let dnArr = try? MLMultiArray(shape: [1, 1], dataType: .float16) else {
                return (nil, nValid)
            }

            let zPtr = zSeq.dataPointer.bindMemory(to: Float16.self, capacity: 8 * zCount)
            let aPtr = aHist.dataPointer.bindMemory(to: Float16.self, capacity: 80)
            let dtPtr = dtSeq.dataPointer.bindMemory(to: Float16.self, capacity: 8)
            let vmPtr = vmArr.dataPointer.bindMemory(to: Float16.self, capacity: 8)
            let ivPtr = ivArr.dataPointer.bindMemory(to: Float16.self, capacity: 512)
            let nhPtr = nhArr.dataPointer.bindMemory(to: Float16.self, capacity: 1)
            let dnPtr = dnArr.dataPointer.bindMemory(to: Float16.self, capacity: 1)

            let tNewest = items[7].ts
            for t in 0..<8 {
                let entry = items[t]
                let isValidSlot = (t >= padN)
                let vmVal: Float = isValidSlot ? 1.0 : 0.0
                vmPtr[t] = Float16(vmVal)
                let dtVal = min(2.0, max(0.0, tNewest - entry.ts))
                dtPtr[t] = Float16(dtVal)
                entry.z.withUnsafeBufferPointer { src in
                    if let base = src.baseAddress {
                        (zPtr + t * zCount).update(from: base, count: zCount)
                    }
                }
                for k in 0..<10 {
                    aPtr[t * 10 + k] = Float16(entry.act10[k] * vmVal)
                }
            }

            let emb = intentBank[intentKey] ?? intentBank["drive_straight"] ?? [Float16](repeating: 0, count: 512)
            emb.withUnsafeBufferPointer { src in
                if let base = src.baseAddress {
                    ivPtr.update(from: base, count: min(512, src.count))
                }
            }
            nhPtr[0] = Float16(clampedNav)
            dnPtr[0] = Float16(0.0667)

            return ([
                "z_seq": MLFeatureValue(multiArray: zSeq),
                "a_hist": MLFeatureValue(multiArray: aHist),
                "dt_seq": MLFeatureValue(multiArray: dtSeq),
                "valid_mask": MLFeatureValue(multiArray: vmArr),
                "intent_vec": MLFeatureValue(multiArray: ivArr),
                "nav_hint": MLFeatureValue(multiArray: nhArr),
                "dt_next": MLFeatureValue(multiArray: dnArr)
            ], nValid)
        }

        guard let p2Inputs,
              let p2Prov = try? MLDictionaryFeatureProvider(dictionary: p2Inputs),
              let p2Out = try? pol.prediction(from: p2Prov),
              let actArr = p2Out.featureValue(for: "act_cont")?.multiArrayValue else {
            return .empty
        }

        // 5. Decode act_cont [lx, ly, rx, ry, r2, l2], risk_05s_logit (var_441), p_done_logit (var_452)
        let actPtr = actArr.dataPointer.bindMemory(to: Float16.self, capacity: 6)
        let rawLx = max(-1.0, min(1.0, Double(actPtr[0])))
        let rawR2 = max(0.0, min(1.0, Double(actPtr[4])))
        let rawL2 = max(0.0, min(1.0, Double(actPtr[5])))

        let riskLogit: Double = {
            if let rArr = p2Out.featureValue(for: "var_441")?.multiArrayValue {
                return Double(rArr.dataPointer.bindMemory(to: Float16.self, capacity: 1)[0])
            }
            return -6.0
        }()
        let pDoneLogit: Double = {
            if let dArr = p2Out.featureValue(for: "var_452")?.multiArrayValue {
                return Double(dArr.dataPointer.bindMemory(to: Float16.self, capacity: 1)[0])
            }
            return -6.0
        }()
        let risk05s = 1.0 / (1.0 + exp(-max(-20.0, min(20.0, riskLogit))))
        let pDone = 1.0 / (1.0 + exp(-max(-20.0, min(20.0, pDoneLogit))))

        // 6. Unified Over-Damped Control-Signal Shaping + 15-Bin Vehicle-Width Corridor Guard + Anti-L2-Spike Gate
        //    Combines World Model visual intent with our live-verified car-width safety corridor & critically-damped filtering!
        let dtStep = lock.withLock { () -> Double in
            let d = (lastFilterTs > 0) ? max(0.012, min(0.12, nowTs - lastFilterTs)) : (signalGuard?.dt ?? 0.033)
            lastFilterTs = nowTs
            return d
        }

        // 6a. Vehicle-width 15-bin corridor guardrail on raw neural steering
        var targetSteer = max(-0.84, min(0.84, rawLx * 1.05))
        var corridorIntervened = false
        if let g = signalGuard, g.corridorBins15.count == 15 {
            let aimIdx = max(0, min(14, Int(((targetSteer + 0.88) / 1.76 * 14.0).rounded())))
            let aimOpen = g.corridorBins15[aimIdx]
            if aimOpen < 0.32 || g.frontCenterCorridor < 0.36 {
                // Model aimed into a car-width hard-blocked slot (<32%, e.g. pillar/bumper/wall): smoothly guide into widest safe corridor!
                let wSafe = (aimOpen < 0.32) ? 0.72 : 0.52
                targetSteer = max(-0.84, min(0.84, targetSteer * (1.0 - wSafe) + g.corridorAimNorm * wSafe))
                corridorIntervened = true
            } else if (g.approachingCorner || g.fastIntoSharpCorner) && g.turnSideOpen < 0.48 && abs(targetSteer) > 0.35 {
                // Turning side is still roadside building wall before the cross-street opens: prevent early wall turn-in!
                targetSteer = max(-0.84, min(0.84, targetSteer * 0.45 + g.corridorAimNorm * 0.55))
                corridorIntervened = true
            } else {
                // Gentle route + corridor alignment blend so neural policy stays anchored in the widest lane corridor
                targetSteer = max(-0.84, min(0.84, targetSteer * 0.80 + g.corridorAimNorm * 0.20))
            }
        }

        // 6b. Single-stage critically-damped steering filter: LPF (tau=0.16s) + strict slew cap (2.6/s; 3.4/s on close obstacle)
        let steerOut: Double = lock.withLock {
            let alphaS = 1.0 - exp(-dtStep / 0.16)
            let lpfS = smoothedSteer + (targetSteer - smoothedSteer) * alphaS
            let slewCap = (corridorIntervened || obstacleClose ? 3.4 : 2.6) * dtStep
            smoothedSteer += max(-slewCap, min(slewCap, lpfS - smoothedSteer))
            return smoothedSteer
        }

        // 6c. Predictive corner slowdown + anti-L2-spike safety brake (sustained >=3 frames high risk before engaging L2!)
        let (sustainedDanger, throttleOut, brakeOut): (Bool, Double, Double) = lock.withLock {
            if risk05s >= 0.60 && curMotEma > 3.6 {
                highRiskStreak = min(12, highRiskStreak + 1)
            } else if risk05s < 0.48 {
                highRiskStreak = 0
            } else {
                highRiskStreak = max(0, highRiskStreak - 1)
            }

            let hardBrakeNow = (highRiskStreak >= 3) || (risk05s >= 0.76 && curMotEma > 4.2)
            let softRiskCoast = (risk05s >= 0.48 && curMotEma > 2.5)
            var tgtR2: Double
            var tgtL2: Double = 0.0

            if hardBrakeNow {
                let sev = min(1.0, max(0.0, (risk05s - 0.58) / 0.24))
                tgtR2 = 0.0
                tgtL2 = min(0.88, 0.52 + 0.36 * sev)
            } else if softRiskCoast {
                // Engine-brake coast instead of single-frame L2 spike (zero GTA 6 reverse-gear shift!)
                tgtR2 = 0.28
                tgtL2 = 0.0
            } else {
                let baseR2 = (curMotEma < 2.8)
                    ? max(0.56, min(0.76, rawR2 * 1.08))
                    : max(0.45, min(0.84, rawR2 * 1.08))
                // Apply unified corner-entry & vehicle-width corridor speed cap!
                var capR2 = 0.84
                if let g = signalGuard {
                    if g.fastIntoSharpCorner {
                        capR2 = (curMotEma >= 6.0) ? 0.35 : 0.58
                    } else if g.frontCenterCorridor < 0.36 || g.bestOpenDepth < 0.40 {
                        capR2 = 0.56
                    } else if g.approachingCorner || g.bestOpenDepth < 0.58 || abs(steerOut) >= 0.34 {
                        capR2 = 0.69
                    }
                }
                tgtR2 = min(baseR2, capR2)
                tgtL2 = 0.0
            }

            // Smooth throttle & ramp brake (eliminates step spikes on R2/L2!)
            let alphaT = 1.0 - exp(-dtStep / 0.10)
            smoothedThrottle += (tgtR2 - smoothedThrottle) * alphaT
            let maxBrakeStep = (tgtL2 > smoothedBrake ? 4.5 : 8.0) * dtStep
            smoothedBrake += max(-maxBrakeStep, min(maxBrakeStep, tgtL2 - smoothedBrake))
            if smoothedBrake < 0.05 { smoothedBrake = 0.0 }
            if smoothedBrake > 0.0 { smoothedThrottle = 0.0 }
            return (hardBrakeNow, smoothedThrottle, smoothedBrake)
        }
        let safetyActive = sustainedDanger

        let lxInt = Int16(max(-32767.0, min(32767.0, (steerOut * 32767.0).rounded())))
        let r2Byte = UInt8(max(0.0, min(255.0, (throttleOut * 255.0).rounded())))
        let l2Byte = UInt8(max(0.0, min(255.0, (brakeOut * 255.0).rounded())))
        let inferMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0

        let guardTag = corridorIntervened ? "+車寬護欄" : "+過阻尼"
        let tag = safetyActive ? "🛑 WorldModelS0[0.5s安全煞停]" : "🧠 WorldModelS0[\(intentKey)\(guardTag)]"
        let explain = String(
            format: "%@ %.1fms (%d/8F) | Risk=%.0f%% Mot=%.1f → LX=%+d%% R2=%d%% L2=%d%%",
            tag, inferMs, validCount, risk05s * 100.0, curMotEma,
            Int((steerOut * 100.0).rounded()),
            Int((throttleOut * 100.0).rounded()),
            Int((brakeOut * 100.0).rounded())
        )

        let out = Output(
            valid: true,
            lx: lxInt,
            r2: r2Byte,
            l2: l2Byte,
            rawSteer: steerOut,
            rawThrottle: throttleOut,
            rawBrake: brakeOut,
            risk05s: risk05s,
            pDone: pDone,
            safetyBrakeActive: safetyActive,
            intentKey: intentKey,
            inferenceMs: inferMs,
            validFrames: validCount,
            motionEma: curMotEma,
            explanationZh: explain
        )

        lock.withLock {
            lastAct10 = [Float(steerOut), 0, 0, 0, Float(throttleOut), Float(brakeOut), 0, 0, 0, 0]
            lastPredictTs = nowTs
            lastOutput = out
        }
        return out
    }
}
