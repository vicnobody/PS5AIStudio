import AVFoundation
import CoreImage
import CoreVideo
import Foundation

/// Headless frame-by-frame replay of the production perception → S0 → FSM → Router pipeline on an .mp4.
/// Validation tool only: it never touches the PS5 / desktop app, and does not alter production behavior.
public enum ReplayAudit {
    public struct Options {
        public var emitEvery: Int = 3
        public var heavyHz: Double = 10
        public var start: Double? = nil
        public var end: Double? = nil
        public var datasetsDir: String = TrainingDatasetRecorder.defaultDatasetsPath
        public init() {}
    }

    static func printErr(_ s: String) {
        if let d = (s + "\n").data(using: .utf8) { FileHandle.standardError.write(d) }
    }

    @inline(__always) static func rd(_ v: Double) -> Double {
        guard v.isFinite else { return 0 }
        return (v * 10000).rounded() / 10000
    }
    @inline(__always) static func rd(_ v: Float) -> Double { rd(Double(v)) }

    // MARK: CLI entry points

    /// `--replay-video <mp4> --out <jsonl> [...]`
    public static func runCLI(args: [String]) -> Int32 {
        var video: String?
        var out: String?
        var listFile: String?
        var outDir: String?
        var o = Options()
        var i = 0
        while i < args.count {
            let a = args[i]
            func next() -> String? { i + 1 < args.count ? args[i + 1] : nil }
            switch a {
            case "--replay-video": video = next(); i += 1
            case "--out": out = next(); i += 1
            case "--replay-list": listFile = next(); i += 1
            case "--outdir": outDir = next(); i += 1
            case "--emit-every": o.emitEvery = max(1, Int(next() ?? "") ?? 3); i += 1
            case "--heavy-hz": o.heavyHz = max(0.1, Double(next() ?? "") ?? 10); i += 1
            case "--start": o.start = Double(next() ?? ""); i += 1
            case "--end": o.end = Double(next() ?? ""); i += 1
            case "--datasets": if let n = next() { o.datasetsDir = n }; i += 1
            default: break
            }
            i += 1
        }
        let perceptor = ANEPerceptor(loadDepthModelAsync: false)
        print("⏳ 載入 Depth 模型…")
        perceptor.loadDepthModelSync()
        print("✅ Depth Model Loaded: \(perceptor.hasDepthModel)")
        let sharedCIContext = CIContext(options: [.useSoftwareRenderer: false, .cacheIntermediates: false])

        if let listFile {
            guard let outDir else { printErr("--replay-list 需要 --outdir"); return 0 }
            guard let text = try? String(contentsOfFile: listFile, encoding: .utf8) else {
                printErr("無法讀取清單：\(listFile)"); return 0
            }
            try? FileManager.default.createDirectory(atPath: outDir, withIntermediateDirectories: true)
            let paths = text.split(whereSeparator: \.isNewline).map { String($0).trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty && !$0.hasPrefix("#") }
            for (n, p) in paths.enumerated() {
                let clip = clipName(for: p)
                let dest = (outDir as NSString).appendingPathComponent("\(clip).jsonl")
                print("[\(n + 1)/\(paths.count)] \(p)")
                autoreleasepool {
                    _ = replay(videoPath: p, outPath: dest, options: o, perceptor: perceptor, ciContext: sharedCIContext)
                }
                sharedCIContext.clearCaches()
            }
            return 0
        }
        guard let video, let out else {
            printErr("用法：--replay-video <mp4> --out <jsonl> [--emit-every N] [--heavy-hz H] [--start s] [--end s]")
            return 0
        }
        autoreleasepool {
            _ = replay(videoPath: video, outPath: out, options: o, perceptor: perceptor, ciContext: sharedCIContext)
        }
        return 0
    }

    // MARK: Core replay

    static func clipName(for videoPath: String) -> String {
        let url = URL(fileURLWithPath: videoPath)
        let stem = url.deletingPathExtension().lastPathComponent
        if stem == "frames" {
            let parent = url.deletingLastPathComponent().lastPathComponent
            if !parent.isEmpty && parent != "/" { return "\(parent)_frames" }
        }
        return stem
    }

    @discardableResult
    public static func replay(
        videoPath: String,
        outPath: String,
        options o: Options,
        perceptor: ANEPerceptor,
        ciContext: CIContext = CIContext(options: [.useSoftwareRenderer: false, .cacheIntermediates: false])
    ) -> Bool {
        let url = URL(fileURLWithPath: videoPath)
        let clip = clipName(for: videoPath)
        guard FileManager.default.fileExists(atPath: videoPath) else {
            printErr("找不到檔案：\(videoPath)"); return false
        }
        let asset = AVURLAsset(url: url)
        guard let track = asset.tracks(withMediaType: .video).first else {
            printErr("無法讀取影片軌（檔案可能損毀，如 moov atom not found）：\(videoPath)"); return false
        }
        let reader: AVAssetReader
        do { reader = try AVAssetReader(asset: asset) } catch {
            printErr("AVAssetReader 建立失敗：\(error.localizedDescription)（\(videoPath)）"); return false
        }
        if o.start != nil || o.end != nil {
            let s = o.start ?? 0
            let e = o.end ?? CMTimeGetSeconds(asset.duration)
            reader.timeRange = CMTimeRange(start: CMTime(seconds: s, preferredTimescale: 600),
                                           end: CMTime(seconds: max(e, s), preferredTimescale: 600))
        }
        let trackOut = AVAssetReaderTrackOutput(track: track, outputSettings: [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA
        ])
        trackOut.alwaysCopiesSampleData = false
        guard reader.canAdd(trackOut) else { printErr("無法加入 reader output：\(videoPath)"); return false }
        reader.add(trackOut)
        guard reader.startReading() else {
            printErr("startReading 失敗：\(reader.error?.localizedDescription ?? "unknown")（\(videoPath)）"); return false
        }

        FileManager.default.createFile(atPath: outPath, contents: nil)
        guard let fh = FileHandle(forWritingAtPath: outPath) else { printErr("無法寫入：\(outPath)"); return false }
        defer { try? fh.close() }

        // --- Stateful production nodes (fresh per clip) ---
        let s0Hint = SwiftSystem0Engine()
        let s0NoHint = SwiftSystem0Engine()
        let s0URL = URL(fileURLWithPath: o.datasetsDir).appendingPathComponent("s0_swift_model.json")
        let artifactOK = s0Hint.loadArtifact(from: s0URL) && s0NoHint.loadArtifact(from: s0URL)
        let hudDetector = HUDStatusDetector()
        let roadAnalyzer = DrivableRoadAndMinimapAnalyzer()
        var minimapPID = MinimapHSVPIDController()
        var watchdog = StuckWatchdog()
        let fsm = SwiftParallelDecisionEngine()
        fsm.reset()
        let router = BranchModeRouter()
        let directCVScanner = H264HardwareDecoder()   // production DirectCV scanner (HP/stars/edge/redGlow/pink), fresh history per clip

        var unavailable: [String] = [
            "audio:無音訊重播(gunshotDetected=false)",
            "S1_Jev_VLM:headless 缺席(jevActivity/localMetaObservation=\"\",cachedVisionScene=unknown,lastJev=nil)",
            "Track2:無 Jev 動作輸出(track2*=0,age=999)",
            "human_takeover/isQTEActive 以 ane.qteType 近似;isHumanTakingOver=false",
            "ANE OCR/YOLO-TTC 內部以 wall-clock 節流,重播速度會影響 OCR 命中率"
        ]
        if !artifactOK { unavailable.append("S0:s0_swift_model.json 未載入(\(s0URL.path)),使用預設 genome") }
        let fsmMissing = ["localMetaObservation", "jevActivity", "cachedVisionScene", "gunshotDetected(audio)",
                          "track2 LX/LY/RX/R2/L2(Jev)", "isHumanTakingOver", "isQTEActive(以 ane.qteType 近似)"]

        let wallBase = Date().timeIntervalSinceReferenceDate
        let fsmBase = CFAbsoluteTimeGetCurrent()
        var pts0: Double? = nil
        var prevPts: Double? = nil
        var lastANE = ANEPerceptionResult.empty
        var lastHeavyT = -Double.infinity
        var lastDrivingLatched = false
        var lastConfirmedDrivingTime: TimeInterval = 0
        var lastSituation = ParallelSituation.onFoot
        var pendingTransition: [String: String]? = nil
        let fps = track.nominalFrameRate > 0 ? Double(track.nominalFrameRate) : 30.0
        let startIdx = Int(((o.start ?? 0) * fps).rounded())
        var idx = startIdx
        var emitted = 0
        var total = 0
        let wallStart = Date()
        var line = Data()

        while true {
            var shouldStop = false
            autoreleasepool {
                guard let sb = trackOut.copyNextSampleBuffer() else {
                    shouldStop = true
                    return
                }
                defer { idx += 1 }
                guard let pb = CMSampleBufferGetImageBuffer(sb) else { return }
                let t = CMTimeGetSeconds(CMSampleBufferGetPresentationTimeStamp(sb))
                if let e = o.end, t > e {
                    shouldStop = true
                    return
                }
                total += 1
                let base0 = pts0 ?? t
                if pts0 == nil { pts0 = t }
                let dt = prevPts.map { max(1.0 / 120.0, min(0.5, t - $0)) } ?? (1.0 / 30.0)
                prevPts = t
                let nowTs = wallBase + (t - base0)

                // Heavy perception @ heavyHz, reuse between ticks (zero-copy CVPixelBuffer, matching production).
                var aneFresh = false
                if t - lastHeavyT >= 1.0 / o.heavyHz - 1e-9 {
                    lastANE = perceptor.analyze(pixelBuffer: pb, runOCR: true, runDepth: true, runYOLO: true)
                    lastHeavyT = t
                    aneFresh = true
                }
                let ane = lastANE

                // Light per-frame CV (stateful).
                let directCV = directCVScanner.scanPixelBufferZeroCopy(pb)
                let hud = hudDetector.analyze(pixelBuffer: pb)
                let road = roadAnalyzer.analyze(pixelBuffer: pb)
                let gps = minimapPID.step(cv: directCV, dt: dt)

                // S0 (hint = production-style; nohint = independent instance).
                let hasProtagonist = ane.characterDetected && ane.characterBoxH >= 0.24
                let (st, so) = s0Hint.step(pixelBuffer: pb, dt: Float(dt), cvModeHint: ane.cvMode, hasProtagonistHint: hasProtagonist)
                let (_, sn) = s0NoHint.step(pixelBuffer: pb, dt: Float(dt), cvModeHint: "unknown", hasProtagonistHint: false)

                // Watchdog
                let commanding = so.throttle > 0 || abs(Double(so.leftY)) * 32767.0 > 5000
                let cmd = watchdog.update(dt: dt, pixelDiff: Double(st.motionEnergy), isCommandingMovement: commanding)
                let wdActive = cmd != nil
                let qteActive = ane.qteType != "none"

                // FSM (evidence built exactly like NativeChiakiSession L2465-2488)
                let hasPlayerCarNow = ane.detectedObjects.contains { obj in
                    let cx = obj.x + obj.w * 0.5
                    return obj.isVehicle && obj.w >= 0.22 && cx >= 0.26 && cx <= 0.74 && obj.y2 >= 0.56
                }
                let minTTC = ane.lightweightCV.approach.minTTCSeconds ?? 99.0
                let ev = SituationEvidence(
                    s0State: st, s0Output: so, aneCVMode: ane.cvMode, hasPlayerVehicle: hasPlayerCarNow,
                    characterDetected: ane.characterDetected, characterBoxH: ane.characterBoxH,
                    ocrTextCount: ane.ocrTextCount, frontCollisionRisk: ane.frontCollisionRisk,
                    minTTCSeconds: minTTC, hpPct: directCV.topLeftHealthPct, wantedStars: directCV.topRightWantedStars,
                    edgeThreat: directCV.edgeThreatDirection, gunshotDetected: false, cachedVisionScene: "unknown",
                    jevActivity: "", localMetaObservation: "", isWatchdogActive: wdActive, lockedBranchID: "auto")
                let arb = fsm.arbitrate(
                    evidence: ev, isHumanTakingOver: false, isQTEActive: qteActive, isSwiftS0Primary: true,
                    track2LX: 0, track2LY: 0, track2RX: 0, track2R2: 0, track2L2: 0,
                    track2AgeSeconds: 999, track2HasDiscreteButtons: false,
                    now: fsmBase + (t - base0))
                if arb.didTransition, let tr = fsm.transitions().first {
                    pendingTransition = ["from": tr.from.rawValue, "to": tr.to.rawValue, "reason": tr.reason]
                }
                lastSituation = arb.snapshot.situation

                // Vehicle safety gate (same per-tick order as production L2508 / L2594-2611)
                if !hasPlayerCarNow && ane.cvMode == "on_foot" { lastConfirmedDrivingTime = 0 }
                let hasDirectVehicleNow = ane.cvMode == "driving" || hasPlayerCarNow
                if hasDirectVehicleNow { lastConfirmedDrivingTime = nowTs }
                var gi = VehicleGateInputs()
                gi.nowTs = nowTs
                gi.redGlowRatio = directCV.redGlowRatio
                gi.squarePinkRatio = directCV.squarePinkRatio
                gi.isQTEActive = qteActive
                gi.lastANE = ane
                gi.swiftS0Mode = so.mode
                gi.swiftS0ModeConf = Double(so.modeConfidence)
                gi.lastDrivingLatched = lastDrivingLatched
                gi.lastConfirmedDrivingTime = lastConfirmedDrivingTime
                gi.latestSwiftS0MotionEnergy = Double(st.motionEnergy)
                let gate = VehicleSafetyGate.evaluate(gi)
                lastDrivingLatched = gate.confirmedDriving
                if gate.confirmedDriving { lastConfirmedDrivingTime = nowTs }

                // Router
                let fastCV = FastCVTelemetry(gpsOffset: gps.nearOffset, gpsConfidence: gps.gpsDetected ? 0.9 : 0.0,
                                             policeAlert: gps.policeAlert, redGlowRatio: directCV.redGlowRatio,
                                             pixelDiff: Double(st.motionEnergy))
                let routed = router.route(BranchRoutingInput(
                    ane: ane, gps: gps, fastCV: fastCV, cachedVisionScene: "unknown", visionSceneIsFresh: false,
                    isConfirmedDriving: gate.confirmedDriving, isHumanTakingOver: false,
                    isReflexActive: wdActive || ane.qteType != "none", isCloudEscalating: false, lockedBranch: nil))

                guard (idx % o.emitEvery) == 0 else { return }
                emitted += 1
                let transition: Any = pendingTransition ?? NSNull()
                pendingTransition = nil

                func ctl(_ o: SwiftS0Output) -> [String: Any] {
                    ["mode": o.mode, "conf": rd(o.modeConfidence), "lx": rd(o.steer), "ly": rd(o.leftY),
                     "rx": rd(o.rightX), "r2": rd(o.throttle), "l2": rd(o.brake)]
                }
                let objs: [[String: Any]] = ane.detectedObjects.map {
                    ["l": $0.label, "c": rd($0.confidence), "b": [rd($0.x), rd($0.y), rd($0.w), rd($0.h)]]
                }
                var scores: [String: Any] = [:]
                for (k, v) in arb.snapshot.utilityScores { scores[k] = rd(v) }
                let row: [String: Any] = [
                    "clip": clip, "t": rd(t), "idx": idx,
                    "ane": [
                        "cvMode": ane.cvMode, "cvModeConf": rd(ane.cvModeConfidence), "cvModeReason": ane.cvModeReason,
                        "charDet": ane.characterDetected,
                        "charBox": [rd(ane.characterBoxX), rd(ane.characterBoxY), rd(ane.characterBoxW), rd(ane.characterBoxH)],
                        "humanCount": ane.humanCount, "promptDet": ane.promptDetected, "promptText": ane.promptText,
                        "promptBtn": ane.promptSuggestedButton, "ocrCount": ane.ocrTextCount, "qte": ane.qteType,
                        "depth": [rd(ane.depthLeftOpen), rd(ane.depthCenterOpen), rd(ane.depthRightOpen)],
                        "depthOK": ane.depthAvailable, "steerBias": rd(ane.depthSteerBias),
                        "collisionRisk": ane.frontCollisionRisk, "objects": objs, "horizonDeg": rd(ane.horizonAngleDeg),
                        "fresh": aneFresh, "ocrTexts": ane.allOCRTexts, "minTTC": rd(minTTC)
                    ] as [String: Any],
                    "hud": [
                        "hp": hud.healthPct, "armor": hud.armorPct, "stars": hud.wantedStars,
                        "damage": hud.takingDamage, "wheel": hud.weaponWheelOpen,
                        "cvHp": directCV.topLeftHealthPct, "cvStars": directCV.topRightWantedStars,
                        "edge": directCV.edgeThreatDirection, "redGlow": rd(directCV.redGlowRatio),
                        "squarePink": rd(directCV.squarePinkRatio)
                    ] as [String: Any],
                    "map": [
                        "gps": gps.gpsDetected, "near": rd(gps.nearOffset), "far": rd(gps.farOffset),
                        "curv": rd(gps.curvature), "pidSteer": rd(gps.pidSteer), "police": gps.policeAlert,
                        "destHas": st.hasDestination, "destBearing": rd(st.destBearingDeg),
                        "destDist": rd(st.destDistanceNorm), "destColor": st.destColorType,
                        "roadOffset": rd(road.asphaltLaneOffset), "roadCov": rd(road.asphaltCoverage),
                        "sidewalkRisk": road.onSidewalkRisk
                    ] as [String: Any],
                    "s0": [
                        "feat": st.toFeatureVector().map { rd($0) }, "stuckSec": rd(st.stuckSeconds),
                        "motion": rd(st.motionEnergy), "hint": ctl(so), "nohint": ctl(sn)
                    ] as [String: Any],
                    "wd": ["active": wdActive, "lowDiffSec": rd(watchdog.lowDiffSeconds)] as [String: Any],
                    "gate": ["score": rd(gate.score), "confirmed": gate.confirmedDriving, "summary": gate.summary,
                             "config": "perception_only"] as [String: Any],
                    "fsm": [
                        "situation": arb.snapshot.situation.rawValue, "scores": scores, "winner": arb.snapshot.winnerTrack,
                        "emergencyBrake": arb.snapshot.emergencyBrakeActive,
                        "out": ["lx": rd(arb.lx), "ly": rd(arb.ly), "rx": rd(arb.rx), "r2": rd(arb.r2), "l2": rd(arb.l2)],
                        "transition": transition, "missing": fsmMissing
                    ] as [String: Any],
                    "router": routed.rawValue,
                    "unavailable": unavailable
                ]
                if let d = try? JSONSerialization.data(withJSONObject: row, options: [.withoutEscapingSlashes]) {
                    line.removeAll(keepingCapacity: true)
                    line.append(d); line.append(0x0A)
                    fh.write(line)
                }
            }
            if shouldStop { break }
        }
        _ = ciContext
        _ = lastSituation
        if reader.status == .failed {
            printErr("讀取中途失敗：\(reader.error?.localizedDescription ?? "unknown")（\(videoPath)），已輸出 \(emitted) 行")
        }
        let el = Date().timeIntervalSince(wallStart)
        print(String(format: "✅ %@: %d frames, %d lines, %.1fs, %.1f fps → %@", clip, total, emitted, el, Double(total) / max(el, 1e-6), outPath))
        return true
    }
}
