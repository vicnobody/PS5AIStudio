// FlashOccM4Sidecar.swift — BEV V3.8a Async Pure-ANE 4.0 m Range-Handoff Sidecar
// ================================================================================
// Runs trained `StreamingFlashOccM4_512x288_grid_sample.mlmodelc` (`11.51 MB` FP16) strictly on
// Apple Neural Engine (`MLComputeUnits.cpuAndNeuralEngine`, 0% Metal GPU!) on a dedicated low-priority
// async serial queue (~8–10 Hz), never blocking the 60 Hz Metal BEV thread!
//
// Verified Architecture (`#2344`, `#2345` `handoff_4m_ego`):
//   - Exact `+4.50 m` camera-to-ego metric alignment (`z_cam = fwd_v37 + 4.50 m`, `0.00 m` error!)
//   - Strict 3D argmax + 1-cell ridge-thinned painted white parking stripes `enc == 49` across `0..18 m`
//     (flat drivable road, `49 < 50`, ZERO obstacle false positives!)
//   - Strict 3D argmax parked cars (`enc == 76`) & thin poles (`enc == 88`) strictly at `fwd in [4.0..22.0 m]`
//     (sensor handoff: BEV V3.7.2 owns `0..4.0 m` close safety; FlashOcc rescues open-lot cars/poles >= 4.0 m!)
//   - Strictly non-destructive (`compact[idx] < 48` & `parallaxMask[idx] < 90`):
//     NEVER touches `walkedFlat == 48`, static `>= 50`, dynamic `100..149`, water, curb, overhead, L5, or parallax!
//   - Graceful CI fallback: if `.mlmodelc` is absent on disk, sidecar stays cleanly inactive with 0 errors.

import CoreML
import Foundation

// MARK: - Immutable Sidecar Overlay Output

public struct FlashOccOverlayCell: Sendable, Equatable {
    public let row37: UInt8
    public let col37: UInt8
    public let fwdM: Float    // Ego-frame forward meters at inference time (`t_fo`)
    public let latM: Float    // Ego-frame lateral meters at inference time (`t_fo`)
    public let code: UInt8    // 49 = painted white parking stripe, 76 = parked car, 88 = thin pole
    public let zMask: UInt8   // 0x00 for stripe, 0x0E..0x1E for car, 0x06..0x3E for pole (never sets 0xC0!)

    public init(row37: UInt8, col37: UInt8, fwdM: Float, latM: Float, code: UInt8, zMask: UInt8) {
        self.row37 = row37
        self.col37 = col37
        self.fwdM = fwdM
        self.latM = latM
        self.code = code
        self.zMask = zMask
    }
}

public struct FlashOccOverlayFrame: Sendable {
    public let cells: [FlashOccOverlayCell]   // Priority-ordered: Cars (76), then Poles (88), then Stripes (49)
    public let dense112x64: [UInt8]           // 7,168-byte overlay grid at `t_fo` (`0`, `49`, `76`, `88`)
    public let denseZMask112x64: [UInt8]      // 7,168-byte Z-mask at `t_fo`
    public let timestampSec: Double
    public let egoWorldX: Double
    public let egoWorldY: Double
    public let egoHeadingRad: Double
    public let aneMs: Double
    public let stripeCount: Int
    public let carCount: Int
    public let poleCount: Int
    public let allOutputsFinite: Bool

    public init(
        cells: [FlashOccOverlayCell],
        dense112x64: [UInt8],
        denseZMask112x64: [UInt8],
        timestampSec: Double,
        egoWorldX: Double,
        egoWorldY: Double,
        egoHeadingRad: Double,
        aneMs: Double,
        stripeCount: Int,
        carCount: Int,
        poleCount: Int,
        allOutputsFinite: Bool
    ) {
        self.cells = cells
        self.dense112x64 = dense112x64
        self.denseZMask112x64 = denseZMask112x64
        self.timestampSec = timestampSec
        self.egoWorldX = egoWorldX
        self.egoWorldY = egoWorldY
        self.egoHeadingRad = egoHeadingRad
        self.aneMs = aneMs
        self.stripeCount = stripeCount
        self.carCount = carCount
        self.poleCount = poleCount
        self.allOutputsFinite = allOutputsFinite
    }
}

public struct FlashOccOverlayApplyStats: Sendable, Equatable {
    public let applied: Bool
    public let stripeCells: Int
    public let carCells: Int
    public let poleCells: Int
    public let aneMs: Double
    public let ceilingSuppressedCells: Int

    public init(
        applied: Bool,
        stripeCells: Int,
        carCells: Int,
        poleCells: Int,
        aneMs: Double,
        ceilingSuppressedCells: Int = 0
    ) {
        self.applied = applied
        self.stripeCells = stripeCells
        self.carCells = carCells
        self.poleCells = poleCells
        self.aneMs = aneMs
        self.ceilingSuppressedCells = ceilingSuppressedCells
    }

    public static let inactive = FlashOccOverlayApplyStats(
        applied: false,
        stripeCells: 0,
        carCells: 0,
        poleCells: 0,
        aneMs: 0.0,
        ceilingSuppressedCells: 0
    )
}

// MARK: - FlashOcc-M4 v3 Async Pure-ANE Sidecar

public final class FlashOccM4Sidecar: @unchecked Sendable {
    public static let modelFileName = "StreamingFlashOccM4_512x288_grid_sample.mlmodelc"
    public static let sidecarVersionTag = "3.8a-flashocc-ane"

    // Exact StreamingFlashOccM4 tensor dimensions
    public static let imgH: Int = 288
    public static let imgW: Int = 512
    public static let imgPlaneSize: Int = 288 * 512 // 147,456
    public static let imgElemCount: Int = 3 * 288 * 512 // 442,368
    public static let foH: Int = 112
    public static let foW: Int = 64
    public static let foCells: Int = 112 * 64 // 7,168
    public static let foCh: Int = 64
    public static let foZ: Int = 8
    public static let foK: Int = 10

    // Exact `#2344` / `#2345` `handoff_4m_ego` physical geometry & BEV V3.8e On-Foot vs In-Vehicle pull-back offsets
    public static let camBehindEgoM: Float = 4.50
    public static let camBehindOnFootM: Float = V3MetalBEVOccupancySensor.camBehindOnFootM // 2.38 m
    public static let camBehindVehicleM: Float = V3MetalBEVOccupancySensor.camBehindEgoM   // 5.05 m
    public static let minObsFwdM: Float = 4.0
    public static let maxObsFwdM: Float = 22.0
    public static let minStripeFwdM: Float = 0.0
    public static let maxStripeFwdM: Float = 18.0
    public static let thrCar: Float = 0.40
    public static let thrPole: Float = 0.30
    public static let thrStripe: Float = 0.32
    public static let minCarZSlices: Float = 1.0
    public static let minPoleZSlices: Float = 2.0
    public static let maxEmptyBodyForCar: Float = 0.55
    public static let minEmptyBodyForStripe: Float = 0.55

    // Compact encoding codes (exact parity with `V3MetalBEVOccupancySensor` & `eval_bev_v38_hybrid_fusion.py`)
    public static let codePaintStripe: UInt8 = 49 // < 50 -> strictly flat drivable road!
    public static let codeParkedCar: UInt8 = 76   // 50..99 static_3d
    public static let codeThinPole: UInt8 = 88    // 50..99 static_3d

    // Precomputed `BEV V3.7` <- `FlashOcc-M4` exact metric remap entry (with `+4.50 m` camera-to-ego shift)
    private struct RemapEntry {
        let outOfRange: Bool
        let fwd37: Float
        let lat37: Float
        let nearIdx: Int32
        let i00: Int32
        let i01: Int32
        let i10: Int32
        let i11: Int32
        let w00: Float
        let w01: Float
        let w10: Float
        let w11: Float
    }

    private struct WarpTap {
        var inBounds: Bool = false
        var i00: Int32 = 0
        var i01: Int32 = 0
        var i10: Int32 = 0
        var i11: Int32 = 0
        var w00: Float = 0.0
        var w01: Float = 0.0
        var w10: Float = 0.0
        var w11: Float = 0.0
    }

    // Exact FlashOcc-M4 internal grid cell centers (`models_flashocc_m4.py:165-189`)
    private static let foRowFwdM: [Float] = {
        var rows = [Float](repeating: 0, count: foH)
        for r in 0..<24 {
            rows[r] = 32.0 - (Float(r) + 0.5) * 0.50
        }
        for r in 24..<88 {
            rows[r] = 20.0 - (Float(r - 24) + 0.5) * 0.3125
        }
        for r in 88..<112 {
            rows[r] = 0.0 - (Float(r - 88) + 0.5) * 0.50
        }
        return rows
    }()

    private static let foColLatM: [Float] = {
        var cols = [Float](repeating: 0, count: foW)
        for c in 0..<foW {
            cols[c] = -12.0 + (Float(c) + 0.5) * 0.375
        }
        return cols
    }()

    // Exact `_build_polar_to_cart_tables` FOV active mask (`fov_soft > 0.15`, `models_flashocc_m4.py:345-363`)
    public static let foFovActiveMask: [Float] = {
        var out = [Float](repeating: 0.0, count: foCells)
        let halfFovTan = Float(tan(68.0 * Double.pi / 360.0))
        for r in 0..<foH {
            let yy = foRowFwdM[r]
            let rowBase = r * foW
            for c in 0..<foW {
                let xx = foColLatM[c]
                let rng = sqrtf(max(xx * xx + yy * yy, 1e-4))
                let uNorm = (yy > 0.25) ? (xx / (max(yy, 0.25) * halfFovTan)) : 10.0
                let inFov = (yy > 0.35) && (abs(uNorm) <= 1.02) && (rng >= 0.60) && (rng <= 34.0)
                if inFov {
                    let edgeU = max(0.0, min(1.0, (1.05 - abs(uNorm)) / 0.12))
                    let edgeY = max(0.0, min(1.0, (yy - 0.25) / 0.80))
                    let edgeR = max(0.0, min(1.0, (34.0 - rng) / 2.50))
                    let fovSoft = edgeU * edgeY * edgeR
                    out[rowBase + c] = (fovSoft > 0.15) ? 1.0 : 0.0
                }
            }
        }
        return out
    }()

    // Exact `BEV V3.7/V3.8e` <- `FlashOcc` metric remap LUT builder (parameterized by camera-to-ego Z pull-back!)
    private static func makeRemapTable(camBehindM: Float) -> [RemapEntry] {
        var table: [RemapEntry] = []
        table.reserveCapacity(foCells)
        for r37 in 0..<V3MetalBEVOccupancySensor.gridH {
            let fwd37 = Float(V3MetalBEVOccupancySensor.rowToFwdM(r37))
            let zCam = fwd37 + camBehindM
            let rowValid = (zCam <= 32.0 && zCam >= -12.0)
            let foR = rowValid ? (fwdMToFlashOccRowFloat(zCam) - 0.5) : -10.0
            for c37 in 0..<V3MetalBEVOccupancySensor.gridW {
                let lat37 = Float(V3MetalBEVOccupancySensor.colToLatM(c37))
                if !rowValid {
                    table.append(RemapEntry(
                        outOfRange: true, fwd37: fwd37, lat37: lat37, nearIdx: -1,
                        i00: -1, i01: -1, i10: -1, i11: -1, w00: 0, w01: 0, w10: 0, w11: 0
                    ))
                    continue
                }
                let foC = latMToFlashOccColFloat(lat37) - 0.5
                let nr = Int(floorf(foR + 0.5))
                let nc = Int(floorf(foC + 0.5))
                let nearIdx: Int32 = (nr >= 0 && nr < foH && nc >= 0 && nc < foW) ? Int32(nr * foW + nc) : -1

                let r0 = Int(floorf(foR))
                let c0 = Int(floorf(foC))
                let r1 = r0 + 1
                let c1 = c0 + 1
                let wr1 = foR - Float(r0)
                let wr0 = 1.0 - wr1
                let wc1 = foC - Float(c0)
                let wc0 = 1.0 - wc1

                @inline(__always)
                func tapIdx(_ rr: Int, _ cc: Int) -> Int32 {
                    (rr >= 0 && rr < foH && cc >= 0 && cc < foW) ? Int32(rr * foW + cc) : -1
                }

                table.append(RemapEntry(
                    outOfRange: false,
                    fwd37: fwd37,
                    lat37: lat37,
                    nearIdx: nearIdx,
                    i00: tapIdx(r0, c0),
                    i01: tapIdx(r0, c1),
                    i10: tapIdx(r1, c0),
                    i11: tapIdx(r1, c1),
                    w00: wr0 * wc0,
                    w01: wr0 * wc1,
                    w10: wr1 * wc0,
                    w11: wr1 * wc1
                ))
            }
        }
        return table
    }

    private static let remapTable: [RemapEntry] = makeRemapTable(camBehindM: camBehindEgoM)
    private static let remapTableOnFoot: [RemapEntry] = makeRemapTable(camBehindM: camBehindOnFootM)
    private static let remapTableVehicle: [RemapEntry] = makeRemapTable(camBehindM: camBehindVehicleM)

    @inline(__always)
    public static func fwdMToFlashOccRowFloat(_ fwdM: Float) -> Float {
        if fwdM >= 20.0 {
            return (32.0 - fwdM) / 0.50
        } else if fwdM >= 0.0 {
            return 24.0 + (20.0 - fwdM) / 0.3125
        } else {
            return 88.0 + (0.0 - fwdM) / 0.50
        }
    }

    @inline(__always)
    public static func latMToFlashOccColFloat(_ latM: Float) -> Float {
        return (latM + 12.0) / 0.375
    }

    // MARK: - Model Discovery (Bundle Resources -> Repo Asset -> Graceful CI Fallback)

    public static func resolveModelURL(projectDir: String? = nil, explicitURL: URL? = nil) -> URL? {
        let fm = FileManager.default
        var candidates: [URL] = []
        if let explicitURL {
            candidates.append(explicitURL)
        }
        if let resURL = Bundle.main.resourceURL {
            candidates.append(
                resURL
                    .appendingPathComponent("Models", isDirectory: true)
                    .appendingPathComponent(modelFileName, isDirectory: true)
            )
            candidates.append(resURL.appendingPathComponent(modelFileName, isDirectory: true))
        }
        if let projectDir, !projectDir.isEmpty {
            let projURL = URL(fileURLWithPath: projectDir, isDirectory: true)
            candidates.append(
                projURL
                    .appendingPathComponent("world_model/v32_geobev/coreml_flashocc_m4/\(modelFileName)", isDirectory: true)
            )
            candidates.append(
                projURL
                    .appendingPathComponent("models/\(modelFileName)", isDirectory: true)
            )
        }
        if let bundleProj = Bundle.main.object(forInfoDictionaryKey: "PS5StudioProjectDir") as? String,
           !bundleProj.isEmpty {
            let projURL = URL(fileURLWithPath: bundleProj, isDirectory: true)
            candidates.append(
                projURL
                    .appendingPathComponent("world_model/v32_geobev/coreml_flashocc_m4/\(modelFileName)", isDirectory: true)
            )
        }
        for url in candidates {
            if fm.fileExists(atPath: url.appendingPathComponent("coremldata.bin").path)
                || fm.fileExists(atPath: url.appendingPathComponent("model.mil").path) {
                return url
            }
        }
        return nil
    }

    // MARK: - Instance State

    private let stateLock = NSLock()
    private let inferenceQueue = DispatchQueue(label: "com.ps5aistudio.bev.flashocc.m4.ane", qos: .utility)
    private let arbiter: ANESidecarArbiter?

    /// Minimum interval between async Pure-ANE submissions (`0.125 s` = `8 Hz`, ~2.8% ANE duty cycle, 0% GPU!).
    public let minIntervalSec: Double

    // Protected by `stateLock`
    private var model: MLModel?
    private var loadedURL: URL?
    private var isLoadingFlag: Bool = false
    private var inFlightFlag: Bool = false
    private var perceptionAllowedFlag: Bool = true
    private var lastSubmitTs: Double = -1e9
    private var latestOverlayFrame: FlashOccOverlayFrame?
    private var generation: UInt64 = 0
    private var lastLoadError: String?

    // Exclusively owned by caller during copy while `inFlightFlag == false`, then by `inferenceQueue` while `inFlightFlag == true`
    private var rgbStagingArr: MLMultiArray?

    // Exclusively accessed on `inferenceQueue` — native contiguous `[64, 7168]` FP16 CHW (zero transpose overhead!)
    private var bevMemPrevArr: MLMultiArray?
    private var validMaskArr: MLMultiArray?
    private var bevMemCHW: [Float16] = [Float16](repeating: Float16(0.0), count: foCh * foCells)
    private var warpTaps: [WarpTap] = [WarpTap](repeating: WarpTap(), count: foCells)
    private var seenMask: [Float] = [Float](repeating: 0.0, count: foCells)
    private var seenScratch: [Float] = [Float](repeating: 0.0, count: foCells)
    private var hasPrevPose: Bool = false
    private var prevCumYawDeg: Double = 0.0
    private var prevSpeedMps: Double = 0.0
    private var prevTs: Double = 0.0
    private var lastHandledGeneration: UInt64 = 0

    // Reusable post-processing scratch buffers (exclusively on `inferenceQueue`, zero per-frame allocations!)
    private var pEmptyBodyFo: [Float] = [Float](repeating: 0.0, count: foCells)
    private var pCarFo: [Float] = [Float](repeating: 0.0, count: foCells)
    private var carCntFo: [Float] = [Float](repeating: 0.0, count: foCells)
    private var carZMaskFo: [UInt8] = [UInt8](repeating: 0, count: foCells)
    private var pPoleFo: [Float] = [Float](repeating: 0.0, count: foCells)
    private var poleCntFo: [Float] = [Float](repeating: 0.0, count: foCells)
    private var poleZMaskFo: [UInt8] = [UInt8](repeating: 0, count: foCells)
    private var pStripeFo: [Float] = [Float](repeating: 0.0, count: foCells)
    private var pStripeThinFo: [Float] = [Float](repeating: 0.0, count: foCells)
    private var arg0Fo: [UInt8] = [UInt8](repeating: 0, count: foCells)
    private var needEmptyBodySoft: [UInt8] = [UInt8](repeating: 0, count: foCells)

    public init(minIntervalSec: Double = 0.125, arbiter: ANESidecarArbiter? = nil) {
        self.minIntervalSec = max(0.05, min(1.0, minIntervalSec))
        self.arbiter = arbiter
        self.rgbStagingArr = try? MLMultiArray(shape: [1, 3, NSNumber(value: Self.imgH), NSNumber(value: Self.imgW)], dataType: .float16)
        self.bevMemPrevArr = try? MLMultiArray(shape: [1, NSNumber(value: Self.foCh), NSNumber(value: Self.foH), NSNumber(value: Self.foW)], dataType: .float16)
        self.validMaskArr = try? MLMultiArray(shape: [1, 1, NSNumber(value: Self.foH), NSNumber(value: Self.foW)], dataType: .float16)
    }

    /// Strictly gates Pure-ANE submissions on `perceptionRunning` (`false` -> 0 submissions / 0% ANE!).
    public func setPerceptionAllowed(_ allowed: Bool) {
        stateLock.withLock {
            perceptionAllowedFlag = allowed
        }
    }

    public var isPerceptionAllowed: Bool {
        stateLock.withLock { perceptionAllowedFlag }
    }

    public var isLoaded: Bool {
        stateLock.withLock { model != nil }
    }

    public var loadedModelPath: String? {
        stateLock.withLock { loadedURL?.path }
    }

    public var loadErrorDescription: String? {
        stateLock.withLock { lastLoadError }
    }

    public var latestOverlay: FlashOccOverlayFrame? {
        stateLock.withLock { latestOverlayFrame }
    }

    /// Synchronously loads `StreamingFlashOccM4_512x288_grid_sample.mlmodelc` on Pure-ANE (`.cpuAndNeuralEngine`, 0% GPU).
    /// Returns `true` if loaded cleanly, `false` on graceful fallback (absent in CI or load error).
    @discardableResult
    public func loadSyncIfAvailable(projectDir: String? = nil, explicitURL: URL? = nil) -> Bool {
        let already: Bool = stateLock.withLock {
            if model != nil {
                if let explicitURL, loadedURL != explicitURL { return false }
                return true
            }
            return false
        }
        if already { return true }

        guard let url = Self.resolveModelURL(projectDir: projectDir, explicitURL: explicitURL) else {
            stateLock.withLock {
                model = nil
                loadedURL = nil
                isLoadingFlag = false
                lastLoadError = nil
            }
            return false
        }

        let cfg = MLModelConfiguration()
        cfg.computeUnits = .cpuAndNeuralEngine // Strictly 0% Metal GPU!
        do {
            let loaded = try MLModel(contentsOf: url, configuration: cfg)
            stateLock.withLock {
                self.model = loaded
                self.loadedURL = url
                self.isLoadingFlag = false
                self.lastLoadError = nil
                self.generation &+= 1
                self.latestOverlayFrame = nil
                self.lastSubmitTs = -1e9
            }
            print("[FlashOccM4Sidecar] ✅ Loaded \(url.lastPathComponent) (CPU_AND_NE, 0% GPU, ~\(Int((1.0 / minIntervalSec).rounded()))Hz async 4.0m handoff)")
            return true
        } catch {
            stateLock.withLock {
                self.model = nil
                self.loadedURL = nil
                self.isLoadingFlag = false
                self.lastLoadError = error.localizedDescription
            }
            print("[FlashOccM4Sidecar] ⚠️ Graceful fallback (failed to load \(url.lastPathComponent)): \(error.localizedDescription)")
            return false
        }
    }

    /// Non-blocking async loader invoked by `WorldModelV3Pipeline` at startup.
    public func loadAsyncIfAvailable(projectDir: String? = nil, explicitURL: URL? = nil) {
        let shouldStart: Bool = stateLock.withLock {
            if model != nil || isLoadingFlag { return false }
            isLoadingFlag = true
            return true
        }
        guard shouldStart else { return }
        inferenceQueue.async { [weak self] in
            guard let self else { return }
            _ = self.loadSyncIfAvailable(projectDir: projectDir, explicitURL: explicitURL)
        }
    }

    /// Atomically clears streaming temporal BEV memory and discards any pending/cached overlay.
    public func reset() {
        stateLock.withLock {
            generation &+= 1
            latestOverlayFrame = nil
            lastSubmitTs = -1e9
        }
    }

    /// Non-blocking ~10 Hz submission hook called from the 60 Hz perception loop.
    /// Copies the `[1, 3, 288, 512]` FP16 RGB tensor into the private staging buffer (~0.03 ms) and
    /// dispatches Pure-ANE inference asynchronously on `.utility` QoS — NEVER blocks the caller!
    @discardableResult
    public func submitIfDue(
        rgbArray512x288: MLMultiArray,
        cumulativeYawDeg: Double,
        egoSpeedMps: Double,
        egoWorldX: Double,
        egoWorldY: Double,
        nowTs: Double,
        isOnFoot: Bool? = nil
    ) -> Bool {
        // Fast pre-check under stateLock WITHOUT holding stateLock across arbiter acquisition (zero lock inversion!)
        let eligible: Bool = stateLock.withLock {
            guard perceptionAllowedFlag, model != nil, !inFlightFlag else { return false }
            return (nowTs - lastSubmitTs >= minIntervalSec || nowTs < lastSubmitTs)
        }
        guard eligible else { return false }

        if let arbiter {
            guard arbiter.tryAcquire(owner: Self.sidecarVersionTag, nowTs: nowTs) else { return false }
        }

        let dispatchJob: (MLModel, UInt64)? = stateLock.withLock {
            guard perceptionAllowedFlag, let m = model, !inFlightFlag else { return nil }
            if nowTs - lastSubmitTs < minIntervalSec && nowTs >= lastSubmitTs {
                return nil
            }
            inFlightFlag = true
            lastSubmitTs = nowTs
            return (m, generation)
        }
        guard let (activeModel, gen) = dispatchJob else {
            arbiter?.cancelAcquire(owner: Self.sidecarVersionTag)
            return false
        }

        guard let dstRGB = rgbStagingArr, Self.copyRGBMultiArray(from: rgbArray512x288, toFP16: dstRGB) else {
            stateLock.withLock { inFlightFlag = false }
            arbiter?.cancelAcquire(owner: Self.sidecarVersionTag)
            return false
        }

        let sharedArbiter = self.arbiter
        let submitWall = CFAbsoluteTimeGetCurrent()
        inferenceQueue.async { [weak self] in
            defer {
                let elapsedSec = max(0.0, CFAbsoluteTimeGetCurrent() - submitWall)
                self?.stateLock.withLock { self?.inFlightFlag = false }
                sharedArbiter?.release(owner: Self.sidecarVersionTag, nowTs: nowTs + elapsedSec)
            }
            guard let self else { return }
            let overlay = self.runInferenceOnQueue(
                model: activeModel,
                rgbFP16: dstRGB,
                cumulativeYawDeg: cumulativeYawDeg,
                egoSpeedMps: egoSpeedMps,
                egoWorldX: egoWorldX,
                egoWorldY: egoWorldY,
                nowTs: nowTs,
                generation: gen,
                isOnFoot: isOnFoot
            )
            guard let overlay else { return }
            self.stateLock.withLock {
                if self.generation == gen && self.perceptionAllowedFlag {
                    self.latestOverlayFrame = overlay
                }
            }
        }
        return true
    }

    /// Synchronous Pure-ANE step for deterministic unit tests and offline benchmarks.
    public func inferSync(
        rgbArray512x288: MLMultiArray,
        cumulativeYawDeg: Double = 0.0,
        egoSpeedMps: Double = 0.0,
        egoWorldX: Double = 0.0,
        egoWorldY: Double = 0.0,
        nowTs: Double = 0.0,
        forceColdStart: Bool = false,
        isOnFoot: Bool? = nil
    ) -> FlashOccOverlayFrame? {
        let activeJob: (MLModel, UInt64)? = stateLock.withLock {
            guard let m = model else { return nil }
            if forceColdStart {
                generation &+= 1
            }
            return (m, generation)
        }
        guard let (m, g) = activeJob else { return nil }
        return inferenceQueue.sync {
            guard let dstRGB = rgbStagingArr, Self.copyRGBMultiArray(from: rgbArray512x288, toFP16: dstRGB) else {
                return nil
            }
            let overlay = runInferenceOnQueue(
                model: m,
                rgbFP16: dstRGB,
                cumulativeYawDeg: cumulativeYawDeg,
                egoSpeedMps: egoSpeedMps,
                egoWorldX: egoWorldX,
                egoWorldY: egoWorldY,
                nowTs: nowTs,
                generation: g,
                isOnFoot: isOnFoot
            )
            if let overlay {
                stateLock.withLock {
                    if self.generation == g {
                        self.latestOverlayFrame = overlay
                    }
                }
            }
            return overlay
        }
    }

    /// Waits for any in-flight async inference to finish (for deterministic async tests only).
    public func waitUntilIdle() {
        inferenceQueue.sync {}
    }

    /// Diagnostic cold-start invariance test helper: runs two inferences with `valid_mask == 0` and
    /// wildly different `bev_mem_prev` inputs, returning the max absolute difference in `bev_mem_next`.
    public func measureColdStartInvarianceMaxErr(rgbArray512x288: MLMultiArray) -> Double? {
        let activeModel: MLModel? = stateLock.withLock { model }
        guard let m = activeModel else { return nil }
        return inferenceQueue.sync {
            guard let rgb = rgbStagingArr,
                  let memA = try? MLMultiArray(shape: [1, NSNumber(value: Self.foCh), NSNumber(value: Self.foH), NSNumber(value: Self.foW)], dataType: .float16),
                  let memB = try? MLMultiArray(shape: [1, NSNumber(value: Self.foCh), NSNumber(value: Self.foH), NSNumber(value: Self.foW)], dataType: .float16),
                  let vmZero = try? MLMultiArray(shape: [1, 1, NSNumber(value: Self.foH), NSNumber(value: Self.foW)], dataType: .float16),
                  Self.copyRGBMultiArray(from: rgbArray512x288, toFP16: rgb) else {
                return nil
            }
            let nMem = Self.foCh * Self.foCells
            let pA = memA.dataPointer.bindMemory(to: Float16.self, capacity: nMem)
            let pB = memB.dataPointer.bindMemory(to: Float16.self, capacity: nMem)
            for i in 0..<nMem {
                pA[i] = Float16(0.25 * sinf(Float(i & 255)))
                pB[i] = Float16(-2.0 + 4.0 * cosf(Float((i * 3) & 255)))
            }
            memset(vmZero.dataPointer, 0, Self.foCells * MemoryLayout<Float16>.stride)

            guard let provA = try? MLDictionaryFeatureProvider(dictionary: [
                    "rgb_curr": MLFeatureValue(multiArray: rgb),
                    "bev_mem_prev": MLFeatureValue(multiArray: memA),
                    "valid_mask": MLFeatureValue(multiArray: vmZero)
                  ]),
                  let provB = try? MLDictionaryFeatureProvider(dictionary: [
                    "rgb_curr": MLFeatureValue(multiArray: rgb),
                    "bev_mem_prev": MLFeatureValue(multiArray: memB),
                    "valid_mask": MLFeatureValue(multiArray: vmZero)
                  ]),
                  let outA = try? m.prediction(from: provA),
                  let outB = try? m.prediction(from: provB),
                  let nextA = outA.featureValue(for: "bev_mem_next")?.multiArrayValue,
                  let nextB = outB.featureValue(for: "bev_mem_next")?.multiArrayValue else {
                return nil
            }
            let sC = nextA.strides[1].intValue
            let sH = nextA.strides[2].intValue
            let sW = nextA.strides[3].intValue
            let sCB = nextB.strides[1].intValue
            let sHB = nextB.strides[2].intValue
            let sWB = nextB.strides[3].intValue
            let ptrA = nextA.dataPointer.assumingMemoryBound(to: Float16.self)
            let ptrB = nextB.dataPointer.assumingMemoryBound(to: Float16.self)
            var maxDiff: Double = 0.0
            if sW == 1 && sH == Self.foW && sC == Self.foCells
                && sWB == 1 && sHB == Self.foW && sCB == Self.foCells {
                for i in 0..<nMem {
                    let a = Double(ptrA[i])
                    let b = Double(ptrB[i])
                    if !a.isFinite || !b.isFinite { return .infinity }
                    let d = abs(a - b)
                    if d > maxDiff { maxDiff = d }
                }
                return maxDiff
            }
            for c in 0..<Self.foCh {
                let cOffA = c * sC
                let cOffB = c * sCB
                for r in 0..<Self.foH {
                    let rOffA = cOffA + r * sH
                    let rOffB = cOffB + r * sHB
                    for col in 0..<Self.foW {
                        let a = Double(ptrA[rOffA + col * sW])
                        let b = Double(ptrB[rOffB + col * sWB])
                        if !a.isFinite || !b.isFinite { return .infinity }
                        let d = abs(a - b)
                        if d > maxDiff { maxDiff = d }
                    }
                }
            }
            return maxDiff
        }
    }

    // MARK: - Core Pure-ANE Inference Pipeline (Exclusively on `inferenceQueue`)

    private func runInferenceOnQueue(
        model: MLModel,
        rgbFP16: MLMultiArray,
        cumulativeYawDeg: Double,
        egoSpeedMps: Double,
        egoWorldX: Double,
        egoWorldY: Double,
        nowTs: Double,
        generation gen: UInt64,
        isOnFoot: Bool? = nil
    ) -> FlashOccOverlayFrame? {
        guard let bevPrevArr = bevMemPrevArr, let validArr = validMaskArr else { return nil }

        // Handle session reset cleanly
        if gen != lastHandledGeneration {
            hasPrevPose = false
            bevMemCHW.withUnsafeMutableBytes { raw in
                if let base = raw.baseAddress { memset(base, 0, raw.count) }
            }
            seenMask.withUnsafeMutableBytes { raw in
                if let base = raw.baseAddress { memset(base, 0, raw.count) }
            }
            lastHandledGeneration = gen
        }

        let cleanYawDeg = cumulativeYawDeg.isFinite ? cumulativeYawDeg : 0.0
        let cleanSpeed = egoSpeedMps.isFinite ? max(0.0, min(40.0, abs(egoSpeedMps))) : 0.0
        let cleanX = egoWorldX.isFinite ? egoWorldX : 0.0
        let cleanY = egoWorldY.isFinite ? egoWorldY : 0.0

        // Detect cold start or discontinuous jump (teleport / long pause)
        let dtRaw = hasPrevPose ? (nowTs - prevTs) : 0.0
        let dYawDegRaw = hasPrevPose ? (cleanYawDeg - prevCumYawDeg) : 0.0
        let needColdStart = (!hasPrevPose) || (dtRaw < -0.05) || (dtRaw > 1.50) || (abs(dYawDegRaw) > 95.0)

        if needColdStart {
            populateColdStartInputs(bevPrevArr: bevPrevArr, validArr: validArr)
            seenMask = Self.foFovActiveMask
        } else {
            let dt = max(0.0, min(1.0, dtRaw))
            let dYawRad = Float(dYawDegRaw * Double.pi / 180.0)
            let dzFwdM = Float(0.5 * (cleanSpeed + prevSpeedMps) * dt)
            warpMemoryAndSeen(
                dxLatM: 0.0,
                dzFwdM: dzFwdM,
                dYawRad: dYawRad,
                bevPrevOut: bevPrevArr,
                validOut: validArr
            )
        }

        guard let provider = try? MLDictionaryFeatureProvider(dictionary: [
            "rgb_curr": MLFeatureValue(multiArray: rgbFP16),
            "bev_mem_prev": MLFeatureValue(multiArray: bevPrevArr),
            "valid_mask": MLFeatureValue(multiArray: validArr)
        ]) else { return nil }

        let t0 = CFAbsoluteTimeGetCurrent()
        guard let output = try? model.prediction(from: provider) else { return nil }
        let aneMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0

        guard let occArr = output.featureValue(for: "occ_logits")?.multiArrayValue,
              let memNextArr = output.featureValue(for: "bev_mem_next")?.multiArrayValue else {
            return nil
        }

        // Store updated temporal BEV memory (`[1, 64, 112, 64]` contiguous FP16 memcpy), rejecting NaN!
        guard storeBevMemNext(memNextArr) else {
            hasPrevPose = false
            return nil
        }

        hasPrevPose = true
        prevCumYawDeg = cleanYawDeg
        prevSpeedMps = cleanSpeed
        prevTs = nowTs

        // Exact `#2344` + BEV V3.8e On-Foot/Vehicle pull-back remap + `4.0 m` handoff!
        return decodeOccLogitsIntoOverlay(
            occLogitsArr: occArr,
            seenMaskFo: seenMask,
            timestampSec: nowTs,
            egoWorldX: cleanX,
            egoWorldY: cleanY,
            egoHeadingRad: cleanYawDeg * Double.pi / 180.0,
            aneMs: aneMs,
            isOnFoot: isOnFoot
        )
    }

    private func populateColdStartInputs(bevPrevArr: MLMultiArray, validArr: MLMultiArray) {
        let mPtr = bevPrevArr.dataPointer.assumingMemoryBound(to: Float16.self)
        let sC = bevPrevArr.strides[1].intValue
        let sH = bevPrevArr.strides[2].intValue
        let sW = bevPrevArr.strides[3].intValue
        if sW == 1 && sH == Self.foW && sC == Self.foCells {
            memset(mPtr, 0, Self.foCh * Self.foCells * MemoryLayout<Float16>.stride)
        } else {
            let zero16 = Float16(0.0)
            for c in 0..<Self.foCh {
                let cOff = c * sC
                for r in 0..<Self.foH {
                    let rOff = cOff + r * sH
                    for col in 0..<Self.foW {
                        mPtr[rOff + col * sW] = zero16
                    }
                }
            }
        }
        let vPtr = validArr.dataPointer.assumingMemoryBound(to: Float16.self)
        let vSH = validArr.strides[2].intValue
        let vSW = validArr.strides[3].intValue
        if vSW == 1 && vSH == Self.foW {
            memset(vPtr, 0, Self.foCells * MemoryLayout<Float16>.stride)
        } else {
            let zero16 = Float16(0.0)
            for r in 0..<Self.foH {
                let rOff = r * vSH
                for col in 0..<Self.foW {
                    vPtr[rOff + col * vSW] = zero16
                }
            }
        }
    }

    /// Exact parity with `warp_bev_memory_ego_motion` (`models_flashocc_m4.py:217-276`):
    /// Contiguous CHW bilinear warp (`padding_mode="zeros"`, `align_corners=True`) of `bevMemCHW` + nearest warp of `seenMask`.
    private func warpMemoryAndSeen(
        dxLatM: Float,
        dzFwdM: Float,
        dYawRad: Float,
        bevPrevOut: MLMultiArray,
        validOut: MLMultiArray
    ) {
        let mPtr = bevPrevOut.dataPointer.assumingMemoryBound(to: Float16.self)
        let sC = bevPrevOut.strides[1].intValue
        let sH = bevPrevOut.strides[2].intValue
        let sW = bevPrevOut.strides[3].intValue
        let vPtr = validOut.dataPointer.assumingMemoryBound(to: Float16.self)
        let vSH = validOut.strides[2].intValue
        let vSW = validOut.strides[3].intValue
        let isContigM = (sW == 1 && sH == Self.foW && sC == Self.foCells)
        let isContigV = (vSW == 1 && vSH == Self.foW)
        let one16 = Float16(1.0)
        let zero16 = Float16(0.0)

        // Exact zero-motion fast path (`|dYaw| < 1e-5 && |dz| < 1e-4 && |dx| < 1e-4`): single contiguous memcpy!
        if abs(dYawRad) < 1e-5 && abs(dzFwdM) < 1e-4 && abs(dxLatM) < 1e-4 {
            if isContigV {
                for p in 0..<Self.foCells { vPtr[p] = one16 }
            } else {
                for r in 0..<Self.foH {
                    let vRow = r * vSH
                    for col in 0..<Self.foW { vPtr[vRow + col * vSW] = one16 }
                }
            }
            seenMask.withUnsafeMutableBufferPointer { sBuf in
                Self.foFovActiveMask.withUnsafeBufferPointer { fBuf in
                    guard let s = sBuf.baseAddress, let f = fBuf.baseAddress else { return }
                    for p in 0..<Self.foCells {
                        if f[p] > s[p] { s[p] = f[p] }
                    }
                }
            }
            if isContigM {
                bevMemCHW.withUnsafeBytes { raw in
                    if let base = raw.baseAddress {
                        memcpy(mPtr, base, Self.foCh * Self.foCells * MemoryLayout<Float16>.stride)
                    }
                }
            } else {
                bevMemCHW.withUnsafeBufferPointer { srcBuf in
                    guard let src = srcBuf.baseAddress else { return }
                    for ch in 0..<Self.foCh {
                        let cSrc = ch * Self.foCells
                        let cDst = ch * sC
                        for r in 0..<Self.foH {
                            let rSrc = cSrc + r * Self.foW
                            let rDst = cDst + r * sH
                            for col in 0..<Self.foW {
                                mPtr[rDst + col * sW] = src[rSrc + col]
                            }
                        }
                    }
                }
            }
            return
        }

        // Precompute the 7,168 bilinear warp taps ONCE, then stream sequentially across all 64 contiguous CHW planes!
        let cosY = cosf(dYawRad)
        let sinY = sinf(dYawRad)
        let foH = Self.foH
        let foW = Self.foW
        let foCells = Self.foCells

        warpTaps.withUnsafeMutableBufferPointer { tapBuf in
            seenMask.withUnsafeBufferPointer { sOldBuf in
                seenScratch.withUnsafeMutableBufferPointer { sNewBuf in
                    Self.foFovActiveMask.withUnsafeBufferPointer { fovBuf in
                        Self.foRowFwdM.withUnsafeBufferPointer { rowBuf in
                            Self.foColLatM.withUnsafeBufferPointer { colBuf in
                                guard let taps = tapBuf.baseAddress,
                                      let sOld = sOldBuf.baseAddress,
                                      let sNew = sNewBuf.baseAddress,
                                      let fov = fovBuf.baseAddress,
                                      let rows = rowBuf.baseAddress,
                                      let cols = colBuf.baseAddress else { return }
                                for r in 0..<foH {
                                    let yy = rows[r]
                                    let vRow = r * vSH
                                    let rowBase = r * foW
                                    for col in 0..<foW {
                                        let xx = cols[col]
                                        let p = rowBase + col
                                        let xPrev = cosY * xx + sinY * yy + dxLatM
                                        let yPrev = -sinY * xx + cosY * yy + dzFwdM

                                        let rowIdx = Self.fwdMToFlashOccRowFloat(yPrev) - 0.5
                                        let colIdx = Self.latMToFlashOccColFloat(xPrev) - 0.5

                                        let inBounds = (rowIdx >= -0.5 && rowIdx <= Float(foH - 1) + 0.5
                                            && colIdx >= -0.5 && colIdx <= Float(foW - 1) + 0.5)
                                        if isContigV {
                                            vPtr[p] = inBounds ? one16 : zero16
                                        } else {
                                            vPtr[vRow + col * vSW] = inBounds ? one16 : zero16
                                        }

                                        let nr = Int(floorf(rowIdx + 0.5))
                                        let nc = Int(floorf(colIdx + 0.5))
                                        let wSeen: Float = (nr >= 0 && nr < foH && nc >= 0 && nc < foW) ? sOld[nr * foW + nc] : 0.0
                                        sNew[p] = max(wSeen, fov[p])

                                        if !inBounds {
                                            taps[p] = WarpTap()
                                            continue
                                        }
                                        let r0 = Int(floorf(rowIdx))
                                        let c0 = Int(floorf(colIdx))
                                        let r1 = r0 + 1
                                        let c1 = c0 + 1
                                        let wy1 = rowIdx - Float(r0)
                                        let wy0 = 1.0 - wy1
                                        let wx1 = colIdx - Float(c0)
                                        let wx0 = 1.0 - wx1

                                        let ok00 = (r0 >= 0 && r0 < foH && c0 >= 0 && c0 < foW)
                                        let ok01 = (r0 >= 0 && r0 < foH && c1 >= 0 && c1 < foW)
                                        let ok10 = (r1 >= 0 && r1 < foH && c0 >= 0 && c0 < foW)
                                        let ok11 = (r1 >= 0 && r1 < foH && c1 >= 0 && c1 < foW)

                                        taps[p] = WarpTap(
                                            inBounds: true,
                                            i00: ok00 ? Int32(r0 * foW + c0) : 0,
                                            i01: ok01 ? Int32(r0 * foW + c1) : 0,
                                            i10: ok10 ? Int32(r1 * foW + c0) : 0,
                                            i11: ok11 ? Int32(r1 * foW + c1) : 0,
                                            w00: ok00 ? (wy0 * wx0) : 0.0,
                                            w01: ok01 ? (wy0 * wx1) : 0.0,
                                            w10: ok10 ? (wy1 * wx0) : 0.0,
                                            w11: ok11 ? (wy1 * wx1) : 0.0
                                        )
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        swap(&seenMask, &seenScratch)

        bevMemCHW.withUnsafeBufferPointer { srcBuf in
            warpTaps.withUnsafeBufferPointer { tapBuf in
                guard let srcAll = srcBuf.baseAddress, let taps = tapBuf.baseAddress else { return }
                if isContigM {
                    for ch in 0..<Self.foCh {
                        let chOff = ch * foCells
                        let src = srcAll + chOff
                        let dst = mPtr + chOff
                        for p in 0..<foCells {
                            let t = taps[p]
                            if !t.inBounds {
                                dst[p] = zero16
                            } else {
                                let acc = t.w00 * Float(src[Int(t.i00)])
                                    + t.w01 * Float(src[Int(t.i01)])
                                    + t.w10 * Float(src[Int(t.i10)])
                                    + t.w11 * Float(src[Int(t.i11)])
                                dst[p] = Float16(acc)
                            }
                        }
                    }
                } else {
                    for ch in 0..<Self.foCh {
                        let src = srcAll + ch * foCells
                        let cDst = ch * sC
                        for r in 0..<foH {
                            let rDst = cDst + r * sH
                            let rowBase = r * foW
                            for col in 0..<foW {
                                let t = taps[rowBase + col]
                                if !t.inBounds {
                                    mPtr[rDst + col * sW] = zero16
                                } else {
                                    let acc = t.w00 * Float(src[Int(t.i00)])
                                        + t.w01 * Float(src[Int(t.i01)])
                                        + t.w10 * Float(src[Int(t.i10)])
                                        + t.w11 * Float(src[Int(t.i11)])
                                    mPtr[rDst + col * sW] = Float16(acc)
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    private func storeBevMemNext(_ arr: MLMultiArray) -> Bool {
        guard arr.shape.count >= 4,
              arr.shape[1].intValue == Self.foCh,
              arr.shape[2].intValue == Self.foH,
              arr.shape[3].intValue == Self.foW else { return false }
        let sC = arr.strides[1].intValue
        let sH = arr.strides[2].intValue
        let sW = arr.strides[3].intValue
        let isF16 = (arr.dataType == .float16)
        let total = Self.foCh * Self.foCells

        if isF16 && sW == 1 && sH == Self.foW && sC == Self.foCells {
            // Fast contiguous FP16 memcpy + raw IEEE-754 half exponent finite check (`(bits & 0x7C00) == 0x7C00`)!
            let srcU16 = arr.dataPointer.assumingMemoryBound(to: UInt16.self)
            for i in 0..<total {
                if (srcU16[i] & 0x7C00) == 0x7C00 {
                    return false
                }
            }
            bevMemCHW.withUnsafeMutableBytes { dstRaw in
                if let dst = dstRaw.baseAddress {
                    memcpy(dst, arr.dataPointer, total * MemoryLayout<Float16>.stride)
                }
            }
            return true
        }

        let f16Ptr = isF16 ? arr.dataPointer.assumingMemoryBound(to: Float16.self) : nil
        let f32Ptr = !isF16 ? arr.dataPointer.assumingMemoryBound(to: Float.self) : nil
        var allFinite = true
        bevMemCHW.withUnsafeMutableBufferPointer { dstBuf in
            guard let dst = dstBuf.baseAddress else { return }
            for ch in 0..<Self.foCh {
                let cSrc = ch * sC
                let cDst = ch * Self.foCells
                for r in 0..<Self.foH {
                    let rSrc = cSrc + r * sH
                    let rDst = cDst + r * Self.foW
                    for col in 0..<Self.foW {
                        let v: Float = isF16 ? Float(f16Ptr![rSrc + col * sW]) : f32Ptr![rSrc + col * sW]
                        if !v.isFinite {
                            allFinite = false
                            dst[rDst + col] = Float16(0.0)
                        } else {
                            dst[rDst + col] = Float16(v)
                        }
                    }
                }
            }
        }
        return allFinite
    }

    /// Exact bit-identical 2-pass strict 3D argmax + lazy softmax decoder (~30× fewer `expf` calls than dense softmax!):
    /// Pass 1: Fast argmax + finite check over `z in 0..6` (only `seen` cells and 1-cell border) -> identifies `arg0 == 2`, `carCnt >= 1`, `poleCnt >= 2`.
    /// Pass 2: Computes exact softmax ONLY on candidate cells (and 8-neighbors of `carCnt >= 1` cells for exact bilinear `pEmptyBody`)!
    private func decodeOccLogitsIntoOverlay(
        occLogitsArr: MLMultiArray,
        seenMaskFo: [Float],
        timestampSec: Double,
        egoWorldX: Double,
        egoWorldY: Double,
        egoHeadingRad: Double,
        aneMs: Double,
        isOnFoot: Bool? = nil
    ) -> FlashOccOverlayFrame? {
        guard occLogitsArr.shape.count >= 5,
              occLogitsArr.shape[1].intValue == Self.foZ,
              occLogitsArr.shape[2].intValue == Self.foK,
              occLogitsArr.shape[3].intValue == Self.foH,
              occLogitsArr.shape[4].intValue == Self.foW else { return nil }

        let sZ = occLogitsArr.strides[1].intValue
        let sK = occLogitsArr.strides[2].intValue
        let sH = occLogitsArr.strides[3].intValue
        let sW = occLogitsArr.strides[4].intValue
        let isF16 = (occLogitsArr.dataType == .float16)
        let f16Ptr = isF16 ? occLogitsArr.dataPointer.assumingMemoryBound(to: Float16.self) : nil
        let f32Ptr = !isF16 ? occLogitsArr.dataPointer.assumingMemoryBound(to: Float.self) : nil

        @inline(__always)
        func readLogit(_ offset: Int) -> Float {
            isF16 ? Float(f16Ptr![offset]) : f32Ptr![offset]
        }

        @inline(__always)
        func softmaxSlice(_ zBase: Int) -> (p0: Float, p2: Float, p34: Float, p6: Float) {
            let l0 = readLogit(zBase)
            let l1 = readLogit(zBase + sK)
            let l2 = readLogit(zBase + 2 * sK)
            let l3 = readLogit(zBase + 3 * sK)
            let l4 = readLogit(zBase + 4 * sK)
            let l5 = readLogit(zBase + 5 * sK)
            let l6 = readLogit(zBase + 6 * sK)
            let l7 = readLogit(zBase + 7 * sK)
            let l8 = readLogit(zBase + 8 * sK)
            let l9 = readLogit(zBase + 9 * sK)
            let maxL = max(max(max(l0, l1), max(l2, l3)), max(max(max(l4, l5), max(l6, l7)), max(l8, l9)))
            let e0 = expf(l0 - maxL)
            let e1 = expf(l1 - maxL)
            let e2 = expf(l2 - maxL)
            let e3 = expf(l3 - maxL)
            let e4 = expf(l4 - maxL)
            let e5 = expf(l5 - maxL)
            let e6 = expf(l6 - maxL)
            let e7 = expf(l7 - maxL)
            let e8 = expf(l8 - maxL)
            let e9 = expf(l9 - maxL)
            let inv = 1.0 / max(e0 + e1 + e2 + e3 + e4 + e5 + e6 + e7 + e8 + e9, 1e-8)
            return (e0 * inv, e2 * inv, (e3 + e4) * inv, e6 * inv)
        }

        // Fast global finite check on contiguous FP16 occ_logits (`~0.03 ms`!)
        var allFinite = true
        if isF16 && sW == 1 && sH == Self.foW && sK == Self.foCells && sZ == Self.foK * Self.foCells {
            let u16 = occLogitsArr.dataPointer.assumingMemoryBound(to: UInt16.self)
            let nOcc = Self.foZ * Self.foK * Self.foCells
            for i in 0..<nOcc {
                if (u16[i] & 0x7C00) == 0x7C00 {
                    allFinite = false
                    break
                }
            }
        }

        let foH = Self.foH
        let foW = Self.foW

        // Zero scratch flags & probability maps cleanly
        pEmptyBodyFo.withUnsafeMutableBytes { if let b = $0.baseAddress { memset(b, 0, $0.count) } }
        pCarFo.withUnsafeMutableBytes { if let b = $0.baseAddress { memset(b, 0, $0.count) } }
        carCntFo.withUnsafeMutableBytes { if let b = $0.baseAddress { memset(b, 0, $0.count) } }
        pPoleFo.withUnsafeMutableBytes { if let b = $0.baseAddress { memset(b, 0, $0.count) } }
        poleCntFo.withUnsafeMutableBytes { if let b = $0.baseAddress { memset(b, 0, $0.count) } }
        pStripeFo.withUnsafeMutableBytes { if let b = $0.baseAddress { memset(b, 0, $0.count) } }
        needEmptyBodySoft.withUnsafeMutableBytes { if let b = $0.baseAddress { memset(b, 0, $0.count) } }

        // Pass 1: Fast argmax scan over z=0..6 (ZERO expf!)
        seenMaskFo.withUnsafeBufferPointer { seenBuf in
            carCntFo.withUnsafeMutableBufferPointer { carCntBuf in
                carZMaskFo.withUnsafeMutableBufferPointer { carZBuf in
                    poleCntFo.withUnsafeMutableBufferPointer { poleCntBuf in
                        poleZMaskFo.withUnsafeMutableBufferPointer { poleZBuf in
                            arg0Fo.withUnsafeMutableBufferPointer { arg0Buf in
                                needEmptyBodySoft.withUnsafeMutableBufferPointer { needBuf in
                                    guard let seen = seenBuf.baseAddress,
                                          let cCntArr = carCntBuf.baseAddress,
                                          let cZArr = carZBuf.baseAddress,
                                          let pCntArr = poleCntBuf.baseAddress,
                                          let pZArr = poleZBuf.baseAddress,
                                          let a0Arr = arg0Buf.baseAddress,
                                          let need = needBuf.baseAddress else { return }

                                    for r in 0..<foH {
                                        let rOff = r * sH
                                        let rowBase = r * foW
                                        for col in 0..<foW {
                                            let p = rowBase + col
                                            // Check if this cell or any 8-neighbor is seen (exact 2x2 bilinear remap corner safety!)
                                            var nearSeen = seen[p] >= 0.5
                                            if !nearSeen {
                                                let rLo = r > 0 ? r - 1 : 0
                                                let rHi = r + 1 < foH ? r + 1 : foH - 1
                                                let cLo = col > 0 ? col - 1 : 0
                                                let cHi = col + 1 < foW ? col + 1 : foW - 1
                                                outerSeen: for nr in rLo...rHi {
                                                    let nb = nr * foW
                                                    for nc in cLo...cHi {
                                                        if seen[nb + nc] >= 0.5 { nearSeen = true; break outerSeen }
                                                    }
                                                }
                                            }
                                            if !nearSeen {
                                                a0Arr[p] = 0
                                                cZArr[p] = 0x0E
                                                pZArr[p] = 0x3E
                                                continue
                                            }
                                            let cellBase = rOff + col * sW
                                            var carCnt = 0
                                            var carZ: UInt8 = 0
                                            var poleCnt = 0
                                            var poleZ: UInt8 = 0
                                            var arg0: UInt8 = 0

                                            for z in 0...6 {
                                                let zBase = cellBase + z * sZ
                                                var bestK = 0
                                                var bestV = readLogit(zBase)
                                                if !bestV.isFinite { allFinite = false; bestV = -1e9 }
                                                for k in 1..<10 {
                                                    let v = readLogit(zBase + k * sK)
                                                    if !v.isFinite {
                                                        allFinite = false
                                                    } else if v > bestV {
                                                        bestV = v
                                                        bestK = k
                                                    }
                                                }
                                                if z == 0 {
                                                    arg0 = UInt8(bestK)
                                                } else {
                                                    if z <= 3 && (bestK == 3 || bestK == 4) {
                                                        carCnt &+= 1
                                                        carZ |= UInt8(1 << z)
                                                    }
                                                    if bestK == 6 {
                                                        poleCnt &+= 1
                                                        if z <= 5 { poleZ |= UInt8(1 << z) }
                                                    }
                                                }
                                            }

                                            a0Arr[p] = arg0
                                            cCntArr[p] = Float(carCnt)
                                            cZArr[p] = (carZ != 0) ? carZ : 0x0E
                                            pCntArr[p] = Float(poleCnt)
                                            pZArr[p] = (poleZ != 0) ? poleZ : 0x3E

                                            // Mark cells needing exact softmax (`arg0==2`, `carCnt>=1` + 8-neighbors, `poleCnt>=2` + 8-neighbors!)
                                            if arg0 == 2 {
                                                need[p] |= 1
                                            }
                                            if carCnt >= 1 {
                                                need[p] |= 2
                                                let rLo = max(0, r - 1), rHi = min(foH - 1, r + 1)
                                                let cLo = max(0, col - 1), cHi = min(foW - 1, col + 1)
                                                for nr in rLo...rHi {
                                                    let nb = nr * foW
                                                    for nc in cLo...cHi { need[nb + nc] |= 2 }
                                                }
                                            }
                                            if poleCnt >= 2 {
                                                need[p] |= 4
                                                let rLo = max(0, r - 1), rHi = min(foH - 1, r + 1)
                                                let cLo = max(0, col - 1), cHi = min(foW - 1, col + 1)
                                                for nr in rLo...rHi {
                                                    let nb = nr * foW
                                                    for nc in cLo...cHi { need[nb + nc] |= 4 }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Pass 2: Exact softmax ONLY on flagged cells (`bit0=stripe`, `bit1=car/emptyBody`, `bit2=pole`) -> 100% bit-exact, ~30x faster!
        needEmptyBodySoft.withUnsafeBufferPointer { needBuf in
            pEmptyBodyFo.withUnsafeMutableBufferPointer { emptyBuf in
                pCarFo.withUnsafeMutableBufferPointer { carBuf in
                    pPoleFo.withUnsafeMutableBufferPointer { poleBuf in
                        pStripeFo.withUnsafeMutableBufferPointer { stripeBuf in
                            guard let need = needBuf.baseAddress,
                                  let pEmp = emptyBuf.baseAddress,
                                  let pCar = carBuf.baseAddress,
                                  let pPol = poleBuf.baseAddress,
                                  let pStr = stripeBuf.baseAddress else { return }

                            for r in 0..<foH {
                                let rOff = r * sH
                                let rowBase = r * foW
                                for col in 0..<foW {
                                    let p = rowBase + col
                                    let flags = need[p]
                                    if flags == 0 { continue }
                                    let cellBase = rOff + col * sW

                                    let needBody = (flags & 3) != 0 // stripe (bit 0) or car (bit 1)
                                    let needPole = (flags & 4) != 0

                                    var poleTop1: Float = 0.0
                                    var poleTop2: Float = 0.0

                                    if needBody || needPole {
                                        let s1 = softmaxSlice(cellBase + sZ)
                                        let s2 = softmaxSlice(cellBase + 2 * sZ)
                                        let s3 = softmaxSlice(cellBase + 3 * sZ)

                                        if needBody {
                                            let emptyBody = (s1.p0 + s2.p0 + s3.p0) * (1.0 / 3.0)
                                            pEmp[p] = emptyBody
                                            if (flags & 2) != 0 {
                                                pCar[p] = 0.5 * (s1.p34 + s2.p34 + s3.p34 - min(s1.p34, min(s2.p34, s3.p34)))
                                            }
                                            if (flags & 1) != 0 && emptyBody >= Self.minEmptyBodyForStripe {
                                                pStr[p] = softmaxSlice(cellBase).p2
                                            }
                                        }
                                        if needPole {
                                            if s1.p6 >= poleTop1 { poleTop2 = poleTop1; poleTop1 = s1.p6 } else if s1.p6 > poleTop2 { poleTop2 = s1.p6 }
                                            if s2.p6 >= poleTop1 { poleTop2 = poleTop1; poleTop1 = s2.p6 } else if s2.p6 > poleTop2 { poleTop2 = s2.p6 }
                                            if s3.p6 >= poleTop1 { poleTop2 = poleTop1; poleTop1 = s3.p6 } else if s3.p6 > poleTop2 { poleTop2 = s3.p6 }
                                            for z in 4...6 {
                                                let pp = softmaxSlice(cellBase + z * sZ).p6
                                                if pp >= poleTop1 { poleTop2 = poleTop1; poleTop1 = pp }
                                                else if pp > poleTop2 { poleTop2 = pp }
                                            }
                                            pPol[p] = 0.5 * (poleTop1 + poleTop2)
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Exact 1-cell ridge thinning for crisp painted white parking stripes (`eval_bev_v38_hybrid_fusion.py:203-206`)
        pStripeFo.withUnsafeBufferPointer { srcBuf in
            pStripeThinFo.withUnsafeMutableBufferPointer { dstBuf in
                guard let src = srcBuf.baseAddress, let dst = dstBuf.baseAddress else { return }
                for r in 0..<foH {
                    let rowBase = r * foW
                    for col in 0..<foW {
                        let p = rowBase + col
                        let v = src[p]
                        if v <= 0.0 {
                            dst[p] = 0.0
                            continue
                        }
                        let lVal = col > 0 ? src[p - 1] : 0.0
                        let rVal = col + 1 < foW ? src[p + 1] : 0.0
                        let uVal = r > 0 ? src[p - foW] : 0.0
                        let dVal = r + 1 < foH ? src[p + foW] : 0.0
                        let dilRow = max(lVal, max(v, rVal))
                        let dilCol = max(uVal, max(v, dVal))
                        dst[p] = (v >= 0.90 * dilRow || v >= 0.90 * dilCol) ? v : 0.0
                    }
                }
            }
        }

        return Self.buildRemappedOverlay(
            pCarFo: pCarFo,
            carCntFo: carCntFo,
            carZMaskFo: carZMaskFo,
            pPoleFo: pPoleFo,
            poleCntFo: poleCntFo,
            poleZMaskFo: poleZMaskFo,
            pStripeThinFo: pStripeThinFo,
            pEmptyBodyFo: pEmptyBodyFo,
            seenMaskFo: seenMaskFo,
            timestampSec: timestampSec,
            egoWorldX: egoWorldX,
            egoWorldY: egoWorldY,
            egoHeadingRad: egoHeadingRad,
            aneMs: aneMs,
            allOutputsFinite: allFinite,
            isOnFoot: isOnFoot
        )
    }

    /// Pure deterministic helper converting FlashOcc-grid probability/count maps -> exact camera-to-ego
    /// metric-remapped `BEV V3.7/V3.8e` `112x64` `handoff_4m_ego` overlay (used both live and in unit tests!).
    public static func buildRemappedOverlay(
        pCarFo: [Float],
        carCntFo: [Float],
        carZMaskFo: [UInt8],
        pPoleFo: [Float],
        poleCntFo: [Float],
        poleZMaskFo: [UInt8],
        pStripeThinFo: [Float],
        pEmptyBodyFo: [Float],
        seenMaskFo: [Float],
        timestampSec: Double,
        egoWorldX: Double,
        egoWorldY: Double,
        egoHeadingRad: Double,
        aneMs: Double,
        allOutputsFinite: Bool,
        isOnFoot: Bool? = nil
    ) -> FlashOccOverlayFrame {
        var dense = [UInt8](repeating: 0, count: foCells)
        var denseZ = [UInt8](repeating: 0, count: foCells)
        var carCells: [FlashOccOverlayCell] = []
        var poleCells: [FlashOccOverlayCell] = []
        var stripeCells: [FlashOccOverlayCell] = []
        carCells.reserveCapacity(256)
        poleCells.reserveCapacity(128)
        stripeCells.reserveCapacity(512)

        @inline(__always)
        func sampleBilinear(_ buf: UnsafePointer<Float>, _ e: RemapEntry) -> Float {
            var acc: Float = 0.0
            if e.i00 >= 0 { acc += e.w00 * buf[Int(e.i00)] }
            if e.i01 >= 0 { acc += e.w01 * buf[Int(e.i01)] }
            if e.i10 >= 0 { acc += e.w10 * buf[Int(e.i10)] }
            if e.i11 >= 0 { acc += e.w11 * buf[Int(e.i11)] }
            return acc
        }

        let activeRemapTable: [RemapEntry] = {
            guard let onFoot = isOnFoot else { return remapTable }
            return onFoot ? remapTableOnFoot : remapTableVehicle
        }()
        activeRemapTable.withUnsafeBufferPointer { rmBuf in
            seenMaskFo.withUnsafeBufferPointer { seenBuf in
                pCarFo.withUnsafeBufferPointer { pCarBuf in
                    carCntFo.withUnsafeBufferPointer { cCntBuf in
                        carZMaskFo.withUnsafeBufferPointer { cZBuf in
                            pPoleFo.withUnsafeBufferPointer { pPolBuf in
                                poleCntFo.withUnsafeBufferPointer { pCntBuf in
                                    poleZMaskFo.withUnsafeBufferPointer { pZBuf in
                                        pStripeThinFo.withUnsafeBufferPointer { pStrBuf in
                                            pEmptyBodyFo.withUnsafeBufferPointer { pEmpBuf in
                                                guard let rm = rmBuf.baseAddress,
                                                      let seen = seenBuf.baseAddress,
                                                      let pCarArr = pCarBuf.baseAddress,
                                                      let cCntArr = cCntBuf.baseAddress,
                                                      let cZArr = cZBuf.baseAddress,
                                                      let pPolArr = pPolBuf.baseAddress,
                                                      let pCntArr = pCntBuf.baseAddress,
                                                      let pZArr = pZBuf.baseAddress,
                                                      let pStrArr = pStrBuf.baseAddress,
                                                      let pEmpArr = pEmpBuf.baseAddress else { return }

                                                for r37 in 0..<V3MetalBEVOccupancySensor.gridH {
                                                    let rowBase = r37 * V3MetalBEVOccupancySensor.gridW
                                                    for c37 in 0..<V3MetalBEVOccupancySensor.gridW {
                                                        let idx = rowBase + c37
                                                        let e = rm[idx]
                                                        if e.outOfRange || e.nearIdx < 0 { continue }
                                                        let nIdx = Int(e.nearIdx)
                                                        if seen[nIdx] < 0.5 { continue }

                                                        let inObsRange = (e.fwd37 >= minObsFwdM && e.fwd37 <= maxObsFwdM)
                                                        let inStripeRange = (e.fwd37 >= minStripeFwdM && e.fwd37 <= maxStripeFwdM)
                                                        if !inObsRange && !inStripeRange { continue }

                                                        if inObsRange {
                                                            let cCnt = cCntArr[nIdx]
                                                            if cCnt >= minCarZSlices {
                                                                let pEmpty = sampleBilinear(pEmpArr, e)
                                                                if pEmpty < maxEmptyBodyForCar {
                                                                    let pCar = sampleBilinear(pCarArr, e)
                                                                    if pCar >= thrCar {
                                                                        let zm = cZArr[nIdx] & 0x3E
                                                                        dense[idx] = codeParkedCar
                                                                        denseZ[idx] = zm
                                                                        carCells.append(FlashOccOverlayCell(
                                                                            row37: UInt8(r37), col37: UInt8(c37),
                                                                            fwdM: e.fwd37, latM: e.lat37,
                                                                            code: codeParkedCar, zMask: zm
                                                                        ))
                                                                        continue
                                                                    }
                                                                }
                                                            }
                                                            let poCnt = pCntArr[nIdx]
                                                            if poCnt >= minPoleZSlices {
                                                                let pPole = sampleBilinear(pPolArr, e)
                                                                if pPole >= thrPole {
                                                                    let zm = pZArr[nIdx] & 0x3E
                                                                    dense[idx] = codeThinPole
                                                                    denseZ[idx] = zm
                                                                    poleCells.append(FlashOccOverlayCell(
                                                                        row37: UInt8(r37), col37: UInt8(c37),
                                                                        fwdM: e.fwd37, latM: e.lat37,
                                                                        code: codeThinPole, zMask: zm
                                                                    ))
                                                                    continue
                                                                }
                                                            }
                                                        }
                                                        if inStripeRange {
                                                            let pStripe = sampleBilinear(pStrArr, e)
                                                            if pStripe >= thrStripe {
                                                                dense[idx] = codePaintStripe
                                                                denseZ[idx] = 0
                                                                stripeCells.append(FlashOccOverlayCell(
                                                                    row37: UInt8(r37), col37: UInt8(c37),
                                                                    fwdM: e.fwd37, latM: e.lat37,
                                                                    code: codePaintStripe, zMask: 0
                                                                ))
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Priority-ordered sparse cells: Cars (76) -> Poles (88) -> Stripes (49)
        var allCells: [FlashOccOverlayCell] = []
        allCells.reserveCapacity(carCells.count + poleCells.count + stripeCells.count)
        allCells.append(contentsOf: carCells)
        allCells.append(contentsOf: poleCells)
        allCells.append(contentsOf: stripeCells)

        return FlashOccOverlayFrame(
            cells: allCells,
            dense112x64: dense,
            denseZMask112x64: denseZ,
            timestampSec: timestampSec,
            egoWorldX: egoWorldX,
            egoWorldY: egoWorldY,
            egoHeadingRad: egoHeadingRad,
            aneMs: aneMs.isFinite ? max(0.0, aneMs) : 0.0,
            stripeCount: stripeCells.count,
            carCount: carCells.count,
            poleCount: poleCells.count,
            allOutputsFinite: allOutputsFinite
        )
    }

    /// Pure deterministic test/diagnostic decoder from a raw `[1, 8, 10, 112, 64]` `occ_logits` MLMultiArray.
    public static func decodeOccLogitsToOverlay(
        occLogitsArr: MLMultiArray,
        seenMaskFo: [Float]? = nil,
        timestampSec: Double = 0.0,
        egoWorldX: Double = 0.0,
        egoWorldY: Double = 0.0,
        egoHeadingRad: Double = 0.0,
        aneMs: Double = 0.0
    ) -> FlashOccOverlayFrame? {
        let helper = FlashOccM4Sidecar()
        let seen = seenMaskFo ?? [Float](repeating: 1.0, count: foCells)
        return helper.decodeOccLogitsIntoOverlay(
            occLogitsArr: occLogitsArr,
            seenMaskFo: seen,
            timestampSec: timestampSec,
            egoWorldX: egoWorldX,
            egoWorldY: egoWorldY,
            egoHeadingRad: egoHeadingRad,
            aneMs: aneMs
        )
    }

    // MARK: - Pose-Compensated Non-Destructive Fusion onto `BEV V3.7.2` Grid (`< 0.015 ms` CPU, 0% GPU!)

    /// Applies the latest async Pure-ANE `FlashOccOverlayFrame` onto `BEV V3.7.2`'s `112x64` compact grid
    /// with rigid ego-motion pose compensation and strict safety invariants:
    ///   - NEVER touches `walkedFlat == 48`, static `>= 50`, dynamic `100..149`, water, curb, overhead, L5, or parallax (`pm >= 90`)!
    ///   - NEVER writes any car (`76`) or pole (`88`) at `fwd < 4.0 m` or `fwd > 22.0 m` (re-enforced after motion compensation!)
    ///   - Writes painted white parking stripes (`49 < 50`, flat drivable ground!) strictly in `[0.0 .. 18.0 m]`!
    public static func applyOverlay(
        _ overlay: FlashOccOverlayFrame,
        toCompactGrid compact: inout [UInt8],
        zMask: inout [UInt8],
        parallaxMask: [UInt8],
        nowTs: Double,
        egoWorldX: Double,
        egoWorldY: Double,
        egoHeadingRad: Double,
        maxAgeSec: Double = 0.45,
        maxYawDeltaDeg: Double = 25.0,
        suppressObstaclesOnConfirmedRoad: Bool = false,
        topDownOrSteepPitch: Bool = false,
        isOnFoot: Bool = false,
        sharpDepth: SharpDepthM4V2Snapshot? = nil,
        pitchRad: Double = 0.0,
        vHorPx: Double = 144.0 * 0.41,
        sharpCamHeightM: Double? = nil
    ) -> FlashOccOverlayApplyStats {
        guard overlay.allOutputsFinite,
              compact.count == V3MetalBEVOccupancySensor.gridCells,
              zMask.count == V3MetalBEVOccupancySensor.gridCells else {
            return .inactive
        }
        let age = nowTs - overlay.timestampSec
        if age < -0.10 || age > maxAgeSec {
            return .inactive
        }
        var dYaw = egoHeadingRad - overlay.egoHeadingRad
        while dYaw > Double.pi { dYaw -= 2.0 * Double.pi }
        while dYaw < -Double.pi { dYaw += 2.0 * Double.pi }
        if abs(dYaw) > maxYawDeltaDeg * Double.pi / 180.0 {
            return .inactive
        }
        let dX = egoWorldX - overlay.egoWorldX
        let dY = egoWorldY - overlay.egoWorldY
        let disp = hypot(dX, dY)
        if !disp.isFinite || disp > 10.0 {
            return .inactive
        }

        let hasPar = (parallaxMask.count == V3MetalBEVOccupancySensor.gridCells)
        let stationaryFast = (abs(dYaw) < 0.004 && disp < 0.08)
        // BEV V3.8h (#2606/#2607): Snapshot pre-FlashOcc Metal BEV grid (`7 KB`, ~0.0004ms) so FlashOcc obstacles
        // (`enc=76/88`) NEVER overwrite confirmed live `SEM_ROAD` (`compact >= 26`) or hallucinate behind closer Metal pillars/walls!
        let baseCompact: [UInt8] = suppressObstaclesOnConfirmedRoad ? compact : []
        let camBackM: Double = isOnFoot ? Double(camBehindOnFootM) : Double(camBehindVehicleM)

        @inline(__always)
        func isOccludedBehindMetalObstacle(fwdM: Double, latM: Double) -> Bool {
            guard suppressObstaclesOnConfirmedRoad, fwdM > 1.25, !baseCompact.isEmpty else { return false }
            let zTotal = fwdM + camBackM
            guard zTotal > 0.5 else { return false }
            // BEV V3.8h (#2619 P1 #2): Zero-allocation 0.25m (1-cell) camera ray-march so even a single 25cm
            // thin Metal pillar at any distance (`0.75m .. fwdM - 0.45m`) can NEVER be jumped over!
            let fEnd = fwdM - 0.45
            var fC = 0.75
            while fC < fEnd {
                let t = (fC + camBackM) / zTotal
                let lC = t * latM
                if abs(lC) <= V3MetalBEVOccupancySensor.latHalfM {
                    let rC = Int(floor(V3MetalBEVOccupancySensor.fwdToRowF(fC) + 0.5))
                    let cC = Int(floor(V3MetalBEVOccupancySensor.latToColF(lC) + 0.5))
                    if rC >= 0 && rC < V3MetalBEVOccupancySensor.gridH && cC >= 0 && cC < V3MetalBEVOccupancySensor.gridW {
                        let enc = baseCompact[rC * V3MetalBEVOccupancySensor.gridW + cC]
                        if (enc >= 50 && enc <= 149) || enc >= 245 {
                            return true
                        }
                    }
                }
                fC += 0.25
            }
            return false
        }

        var appliedStripes = 0
        var appliedCars = 0
        var appliedPoles = 0
        var ceilingSuppressed = 0

        if stationaryFast {
            for cell in overlay.cells {
                let r = Int(cell.row37)
                let c = Int(cell.col37)
                if r >= V3MetalBEVOccupancySensor.gridH || c >= V3MetalBEVOccupancySensor.gridW { continue }
                let cellFwd = V3MetalBEVOccupancySensor.rowToFwdM(r)
                if cell.code >= 50 {
                    if topDownOrSteepPitch { continue }
                    if cellFwd < Double(minObsFwdM) || cellFwd > Double(maxObsFwdM) { continue }
                } else {
                    if cellFwd < Double(minStripeFwdM) || cellFwd > Double(maxStripeFwdM) { continue }
                }
                let idx = r * V3MetalBEVOccupancySensor.gridW + c
                if compact[idx] >= 48 { continue }
                if hasPar && parallaxMask[idx] >= 90 { continue }
                let cellLat = V3MetalBEVOccupancySensor.colToLatM(c)
                if cell.code >= 50 && suppressObstaclesOnConfirmedRoad {
                    // Never stamp neural car/pole ghosts over confirmed live `SEM_ROAD` (`rf >= 0.55` -> `compact >= 26`)
                    // or into occluded unknown shadow behind a closer pillar/wall!
                    if baseCompact[idx] >= 26 { continue }
                    if isOccludedBehindMetalObstacle(fwdM: cellFwd, latM: cellLat) { continue }
                }
                if cell.code >= 50, let sd = sharpDepth {
                    // SharpDepthM4_V2 Indoor-Garage Ceiling Ghost Suppression (`z_up > 2.10m` or confirmed open corridor below 2.00m!)
                    if SharpDepthM4V2Sidecar.shouldSuppressFlashOccCell(
                        fwdM: cellFwd,
                        latM: cellLat,
                        zMask: cell.zMask,
                        snapshot: sd,
                        pitchRad: pitchRad,
                        vHorPx: vHorPx,
                        isOnFoot: isOnFoot,
                        camHeightM: sharpCamHeightM
                    ) {
                        ceilingSuppressed &+= 1
                        continue
                    }
                }

                compact[idx] = cell.code
                if cell.code >= 50 {
                    zMask[idx] = cell.zMask & 0x3E
                    if cell.code == codeParkedCar { appliedCars &+= 1 }
                    else { appliedPoles &+= 1 }
                } else {
                    appliedStripes &+= 1
                }
            }
        } else {
            let sinFo = sin(overlay.egoHeadingRad)
            let cosFo = cos(overlay.egoHeadingRad)
            let sinNow = sin(egoHeadingRad)
            let cosNow = cos(egoHeadingRad)

            for cell in overlay.cells {
                let f0 = Double(cell.fwdM)
                let l0 = Double(cell.latM)
                let wx = overlay.egoWorldX + f0 * sinFo + l0 * cosFo
                let wy = overlay.egoWorldY + f0 * cosFo - l0 * sinFo
                let rx = wx - egoWorldX
                let ry = wy - egoWorldY
                let fwdNow = rx * sinNow + ry * cosNow
                let latNow = rx * cosNow - ry * sinNow
                if abs(latNow) > V3MetalBEVOccupancySensor.latHalfM { continue }

                if cell.code >= 50 {
                    if topDownOrSteepPitch { continue }
                    if fwdNow < Double(minObsFwdM) || fwdNow > Double(maxObsFwdM) { continue }
                } else {
                    if fwdNow < Double(minStripeFwdM) || fwdNow > Double(maxStripeFwdM) { continue }
                }

                let r = Int(floor(V3MetalBEVOccupancySensor.fwdToRowF(fwdNow) + 0.5))
                let c = Int(floor(V3MetalBEVOccupancySensor.latToColF(latNow) + 0.5))
                if r < 0 || r >= V3MetalBEVOccupancySensor.gridH || c < 0 || c >= V3MetalBEVOccupancySensor.gridW { continue }

                // Re-enforce exact cell-center range handoff so quantized cell centers NEVER slip below 4.0 m!
                let cellFwd = V3MetalBEVOccupancySensor.rowToFwdM(r)
                if cell.code >= 50 {
                    if cellFwd < Double(minObsFwdM) || cellFwd > Double(maxObsFwdM) { continue }
                } else {
                    if cellFwd < Double(minStripeFwdM) || cellFwd > Double(maxStripeFwdM) { continue }
                }

                let idx = r * V3MetalBEVOccupancySensor.gridW + c
                if compact[idx] >= 48 { continue }
                if hasPar && parallaxMask[idx] >= 90 { continue }
                let cellLat = V3MetalBEVOccupancySensor.colToLatM(c)
                if cell.code >= 50 && suppressObstaclesOnConfirmedRoad {
                    if baseCompact[idx] >= 26 { continue }
                    if isOccludedBehindMetalObstacle(fwdM: cellFwd, latM: cellLat) { continue }
                }
                if cell.code >= 50, let sd = sharpDepth {
                    if SharpDepthM4V2Sidecar.shouldSuppressFlashOccCell(
                        fwdM: cellFwd,
                        latM: cellLat,
                        zMask: cell.zMask,
                        snapshot: sd,
                        pitchRad: pitchRad,
                        vHorPx: vHorPx,
                        isOnFoot: isOnFoot,
                        camHeightM: sharpCamHeightM
                    ) {
                        ceilingSuppressed &+= 1
                        continue
                    }
                }

                compact[idx] = cell.code
                if cell.code >= 50 {
                    zMask[idx] = cell.zMask & 0x3E
                    if cell.code == codeParkedCar { appliedCars &+= 1 }
                    else { appliedPoles &+= 1 }
                } else {
                    appliedStripes &+= 1
                }
            }
        }

        return FlashOccOverlayApplyStats(
            applied: true,
            stripeCells: appliedStripes,
            carCells: appliedCars,
            poleCells: appliedPoles,
            aneMs: overlay.aneMs,
            ceilingSuppressedCells: ceilingSuppressed
        )
    }

    // MARK: - Fast Strided-Safe RGB Tensor Copy (`[1, 3, 288, 512]` -> Private FP16 Staging)

    private static func copyRGBMultiArray(from src: MLMultiArray, toFP16 dst: MLMultiArray) -> Bool {
        guard src.shape.count >= 4,
              src.shape[1].intValue == 3,
              src.shape[2].intValue == imgH,
              src.shape[3].intValue == imgW,
              dst.shape.count >= 4,
              dst.dataType == .float16 else { return false }

        let sC = src.strides[1].intValue
        let sH = src.strides[2].intValue
        let sW = src.strides[3].intValue
        let dC = dst.strides[1].intValue
        let dH = dst.strides[2].intValue
        let dW = dst.strides[3].intValue

        // Fast contiguous FP16 memcpy (~0.03 ms on Apple M4 unified memory!)
        if src.dataType == .float16
            && sW == 1 && sH == imgW && sC == imgPlaneSize
            && dW == 1 && dH == imgW && dC == imgPlaneSize {
            memcpy(dst.dataPointer, src.dataPointer, imgElemCount * MemoryLayout<Float16>.stride)
            return true
        }

        let dstPtr = dst.dataPointer.assumingMemoryBound(to: Float16.self)
        if src.dataType == .float16 {
            let srcPtr = src.dataPointer.assumingMemoryBound(to: Float16.self)
            for c in 0..<3 {
                let scOff = c * sC
                let dcOff = c * dC
                for r in 0..<imgH {
                    let srOff = scOff + r * sH
                    let drOff = dcOff + r * dH
                    for col in 0..<imgW {
                        dstPtr[drOff + col * dW] = srcPtr[srOff + col * sW]
                    }
                }
            }
            return true
        } else if src.dataType == .float32 {
            let srcPtr = src.dataPointer.assumingMemoryBound(to: Float.self)
            for c in 0..<3 {
                let scOff = c * sC
                let dcOff = c * dC
                for r in 0..<imgH {
                    let srOff = scOff + r * sH
                    let drOff = dcOff + r * dH
                    for col in 0..<imgW {
                        dstPtr[drOff + col * dW] = Float16(srcPtr[srOff + col * sW])
                    }
                }
            }
            return true
        }
        return false
    }
}
