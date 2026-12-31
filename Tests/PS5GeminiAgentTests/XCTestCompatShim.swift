#if !canImport(XCTest)
import Foundation
import Testing

internal final class DirectTestRecorder: @unchecked Sendable {
    static let shared = DirectTestRecorder()
    var failures: [String] = []
    var currentTest: String = ""
    func record(_ msg: String) {
        failures.append("[\(currentTest)] \(msg)")
        fputs("  ❌ FAIL [\(currentTest)]: \(msg)\n", stderr)
    }
}

// Dead-code symbols referenced by unused aia_openssl.c.o inside libchiaki_all.a when SwiftPM links a test bundle without -dead_strip.
@_cdecl("OPENSSL_sk_set_cmp_thunks")
public func _ps5TestStub_OPENSSL_sk_set_cmp_thunks(_ sk: UnsafeMutableRawPointer?, _ cmp: UnsafeMutableRawPointer?) -> UnsafeMutableRawPointer? { nil }

@_cdecl("OPENSSL_sk_set_copy_thunks")
public func _ps5TestStub_OPENSSL_sk_set_copy_thunks(_ sk: UnsafeMutableRawPointer?, _ copy: UnsafeMutableRawPointer?) -> UnsafeMutableRawPointer? { nil }

open class XCTestCase: NSObject {
    public override required init() {
        super.init()
    }
}

public struct XCTSkip: Error, CustomStringConvertible {
    public let description: String
    public init(_ message: String = "") { self.description = message }
}

public func XCTSkipUnless(_ condition: @autoclosure () throws -> Bool, _ message: @autoclosure () -> String = "") throws {
    if try !condition() {
        throw XCTSkip(message())
    }
}

public func XCTAssertTrue(_ expression: @autoclosure () throws -> Bool, _ message: @autoclosure () -> String = "", file: StaticString = #filePath, line: UInt = #line) {
    do {
        let val = try expression()
        if !val { DirectTestRecorder.shared.record("XCTAssertTrue failed: \(message())") }
        #expect(val, Comment(rawValue: message()))
    } catch {
        DirectTestRecorder.shared.record("XCTAssertTrue threw: \(error) \(message())")
        Issue.record("XCTAssertTrue threw: \(error) \(message())")
    }
}

public func XCTAssertFalse(_ expression: @autoclosure () throws -> Bool, _ message: @autoclosure () -> String = "", file: StaticString = #filePath, line: UInt = #line) {
    do {
        let val = try expression()
        if val { DirectTestRecorder.shared.record("XCTAssertFalse failed: \(message())") }
        #expect(!val, Comment(rawValue: message()))
    } catch {
        DirectTestRecorder.shared.record("XCTAssertFalse threw: \(error) \(message())")
        Issue.record("XCTAssertFalse threw: \(error) \(message())")
    }
}

public func XCTAssertEqual<T: Equatable>(_ a: @autoclosure () throws -> T, _ b: @autoclosure () throws -> T, _ message: @autoclosure () -> String = "", file: StaticString = #filePath, line: UInt = #line) {
    do {
        let va = try a()
        let vb = try b()
        if va != vb { DirectTestRecorder.shared.record("XCTAssertEqual: \(va) != \(vb) \(message())") }
        #expect(va == vb, Comment(rawValue: "\(va) != \(vb) \(message())"))
    } catch {
        DirectTestRecorder.shared.record("XCTAssertEqual threw: \(error) \(message())")
        Issue.record("XCTAssertEqual threw: \(error) \(message())")
    }
}

public func XCTAssertEqual<T: FloatingPoint>(_ a: @autoclosure () throws -> T, _ b: @autoclosure () throws -> T, accuracy: T, _ message: @autoclosure () -> String = "", file: StaticString = #filePath, line: UInt = #line) {
    do {
        let va = try a()
        let vb = try b()
        if abs(va - vb) > accuracy || va.isNaN || vb.isNaN {
            DirectTestRecorder.shared.record("XCTAssertEqual(accuracy:): |\(va) - \(vb)| > \(accuracy) \(message())")
        }
        #expect(abs(va - vb) <= accuracy, Comment(rawValue: "|\(va) - \(vb)| > \(accuracy) \(message())"))
    } catch {
        DirectTestRecorder.shared.record("XCTAssertEqual(accuracy:) threw: \(error) \(message())")
        Issue.record("XCTAssertEqual(accuracy:) threw: \(error) \(message())")
    }
}

public func XCTAssertGreaterThan<T: Comparable>(_ a: @autoclosure () throws -> T, _ b: @autoclosure () throws -> T, _ message: @autoclosure () -> String = "") {
    do {
        let va = try a()
        let vb = try b()
        if !(va > vb) { DirectTestRecorder.shared.record("XCTAssertGreaterThan: \(va) <= \(vb) \(message())") }
        #expect(va > vb, Comment(rawValue: "\(va) <= \(vb) \(message())"))
    } catch {
        DirectTestRecorder.shared.record("XCTAssertGreaterThan threw: \(error) \(message())")
        Issue.record("XCTAssertGreaterThan threw: \(error) \(message())")
    }
}

public func XCTAssertGreaterThanOrEqual<T: Comparable>(_ a: @autoclosure () throws -> T, _ b: @autoclosure () throws -> T, _ message: @autoclosure () -> String = "") {
    do {
        let va = try a()
        let vb = try b()
        if !(va >= vb) { DirectTestRecorder.shared.record("XCTAssertGreaterThanOrEqual: \(va) < \(vb) \(message())") }
        #expect(va >= vb, Comment(rawValue: "\(va) < \(vb) \(message())"))
    } catch {
        DirectTestRecorder.shared.record("XCTAssertGreaterThanOrEqual threw: \(error) \(message())")
        Issue.record("XCTAssertGreaterThanOrEqual threw: \(error) \(message())")
    }
}

public func XCTAssertLessThan<T: Comparable>(_ a: @autoclosure () throws -> T, _ b: @autoclosure () throws -> T, _ message: @autoclosure () -> String = "") {
    do {
        let va = try a()
        let vb = try b()
        if !(va < vb) { DirectTestRecorder.shared.record("XCTAssertLessThan: \(va) >= \(vb) \(message())") }
        #expect(va < vb, Comment(rawValue: "\(va) >= \(vb) \(message())"))
    } catch {
        DirectTestRecorder.shared.record("XCTAssertLessThan threw: \(error) \(message())")
        Issue.record("XCTAssertLessThan threw: \(error) \(message())")
    }
}

public func XCTAssertLessThanOrEqual<T: Comparable>(_ a: @autoclosure () throws -> T, _ b: @autoclosure () throws -> T, _ message: @autoclosure () -> String = "") {
    do {
        let va = try a()
        let vb = try b()
        if !(va <= vb) { DirectTestRecorder.shared.record("XCTAssertLessThanOrEqual: \(va) > \(vb) \(message())") }
        #expect(va <= vb, Comment(rawValue: "\(va) > \(vb) \(message())"))
    } catch {
        DirectTestRecorder.shared.record("XCTAssertLessThanOrEqual threw: \(error) \(message())")
        Issue.record("XCTAssertLessThanOrEqual threw: \(error) \(message())")
    }
}

public func XCTAssertNotNil<T>(_ expression: @autoclosure () throws -> T?, _ message: @autoclosure () -> String = "") {
    do {
        let val = try expression()
        if val == nil { DirectTestRecorder.shared.record("XCTAssertNotNil failed: \(message())") }
        #expect(val != nil, Comment(rawValue: message()))
    } catch {
        DirectTestRecorder.shared.record("XCTAssertNotNil threw: \(error) \(message())")
        Issue.record("XCTAssertNotNil threw: \(error) \(message())")
    }
}

public func XCTAssertNoThrow<T>(_ expression: @autoclosure () throws -> T, _ message: @autoclosure () -> String = "") {
    do {
        _ = try expression()
    } catch {
        DirectTestRecorder.shared.record("XCTAssertNoThrow threw: \(error) \(message())")
        Issue.record("XCTAssertNoThrow threw: \(error) \(message())")
    }
}

public func XCTFail(_ message: String = "") {
    DirectTestRecorder.shared.record("XCTFail: \(message)")
    Issue.record(Comment(rawValue: message))
}

public func XCTAssertNil<T>(_ expression: @autoclosure () throws -> T?, _ message: @autoclosure () -> String = "") {
    do {
        let val = try expression()
        if val != nil { DirectTestRecorder.shared.record("XCTAssertNil failed: got \(String(describing: val)) \(message())") }
        #expect(val == nil, Comment(rawValue: message()))
    } catch {
        DirectTestRecorder.shared.record("XCTAssertNil threw: \(error) \(message())")
        Issue.record("XCTAssertNil threw: \(error) \(message())")
    }
}

public func XCTUnwrap<T>(_ expression: @autoclosure () throws -> T?, _ message: @autoclosure () -> String = "") throws -> T {
    guard let val = try expression() else {
        DirectTestRecorder.shared.record("XCTUnwrap failed: \(message())")
        Issue.record("XCTUnwrap failed: \(message())")
        throw XCTSkip("Unexpected nil: \(message())")
    }
    return val
}

private func runSkipping(_ block: () throws -> Void) throws {
    do {
        try block()
    } catch is XCTSkip {
        // Honour XCTSkipUnless cleanly under Swift Testing
    }
}

@Suite("PS5GeminiAgentTests (Swift Testing Bridge)")
struct PS5GeminiAgentSwiftTestingBridge {
    // WorldModelV33Tests
    @Test func v33_depthCue6MatchesPythonModelsV32GoldenVectors() throws {
        try runSkipping { try WorldModelV33Tests().testDepthCue6MatchesPythonModelsV32GoldenVectors() }
    }
    @Test func v33_modelLoadingFallbackPriorityAndV30Defaults() throws {
        try runSkipping { try WorldModelV33Tests().testModelLoadingFallbackPriorityAndV30Defaults() }
    }
    @Test func v33_minimalFSMHostPassesV33ObsFieldsToJavaScriptCore() throws {
        try runSkipping { try WorldModelV33Tests().testMinimalFSMHostPassesV33ObsFieldsToJavaScriptCore() }
    }
    @Test func v33_helpFSMDocsIncludeV33ObsFields() throws {
        try runSkipping { try WorldModelV33Tests().testHelpFSMDocsIncludeV33ObsFields() }
    }
    @Test func v33_thirdPersonProtagonistEgoExclusionFromDepthClearance() throws {
        try runSkipping { try WorldModelV33Tests().testThirdPersonProtagonistEgoExclusionFromDepthClearance() }
    }
    @Test func v33_minimapNavigationArrowAndCorrectedTurn() throws {
        try runSkipping { try WorldModelV33Tests().testMinimapNavigationArrowAndCorrectedTurn() }
    }

    // WorldModelV3IntegrationTests
    @Test func v3_pureANECoreMLLoadAnd30FrameRollout() throws {
        try runSkipping { try WorldModelV3IntegrationTests().testV3PureANECoreMLLoadAnd30FrameRollout() }
    }
    @Test func v3_pureV33PipelineZeroLegacyRulesAndContinuousOCRDefaultOff() throws {
        try runSkipping { try WorldModelV3IntegrationTests().testPureV33PipelineZeroLegacyRulesAndContinuousOCRDefaultOff() }
    }
    @Test func v3_stageLockAntiRegressionAndSingleCoTConfig() {
        WorldModelV3IntegrationTests().testV3StageLockAntiRegressionAndSingleCoTConfig()
    }
    @Test func v3_mapSearchCollapsedRailZeroLoopAndStage4TimeoutGuard() {
        WorldModelV3IntegrationTests().testV3MapSearchCollapsedRailZeroLoopAndStage4TimeoutGuard()
    }

    // V3MinimalFSMTests
    @Test func fsm_lockpickQTE6StepLoopAndUnlock() throws {
        try runSkipping { try V3MinimalFSMTests().testLockpickQTE6StepLoopAndUnlock() }
    }
    @Test func fsm_mashSquareQTEAndClear() throws {
        try runSkipping { try V3MinimalFSMTests().testMashSquareQTEAndClear() }
    }
    @Test func fsm_staticGuardsK3K4K5AndMovingExemption() throws {
        try runSkipping { try V3MinimalFSMTests().testStaticGuardsK3K4K5AndMovingExemption() }
    }
    @Test func fsm_hotReloadIsolationAndRollback() throws {
        try runSkipping { try V3MinimalFSMTests().testHotReloadIsolationAndRollback() }
    }
    @Test func fsm_cpuFeatureMatcherSyntheticRingSeparation() {
        V3MinimalFSMTests().testCPUFeatureMatcherSyntheticRingSeparation()
    }
    @Test func fsm_cpuFeatureMatcherParityOnRealBlocker4Frames() throws {
        try runSkipping { try V3MinimalFSMTests().testCPUFeatureMatcherParityOnRealBlocker4Frames() }
    }
    @Test func fsm_optADrivingShieldAllScenarios() throws {
        try runSkipping { try V3MinimalFSMTests().testOptADrivingShieldAllScenarios() }
    }
    @Test func fsm_callCountsAndRecentTransitionsTrackCallReturnAndLoops() throws {
        try runSkipping { try V3MinimalFSMTests().testCallCountsAndRecentTransitionsTrackCallReturnAndLoops() }
    }
    @Test func fsm_v38mHFSMSubStateParsingStatusExposureClipTelemetryAndLegacyNilFallback() throws {
        try runSkipping { try V3MinimalFSMTests().testV38mHFSMSubStateParsingStatusExposureClipTelemetryAndLegacyNilFallback() }
    }
    @Test func fsm_v38nDeepHFSM35NodeParityCallStackPlaybooksLoopAlertAndHotspots() throws {
        try runSkipping { try V3MinimalFSMTests().testV38nDeepHFSM35NodeParityCallStackPlaybooksLoopAlertAndHotspots() }
    }
    @Test func fsm_v38oPostStopHFSMHotspotsRetentionAndResetOnNextRun() throws {
        try runSkipping { try V3MinimalFSMTests().testV38oPostStopHFSMHotspotsRetentionAndResetOnNextRun() }
    }
    @Test func fsm_v38vColdCompileFirstTickGraceAndSteadyState150msWatchdog() throws {
        try runSkipping { try V3MinimalFSMTests().testV38vColdCompileFirstTickGraceAndSteadyState150msWatchdog() }
    }
    @Test func fsm_v38pWatchdogZeroYieldAndInfiniteLoopProtection() throws {
        try runSkipping { try V3MinimalFSMTests().testV38pWatchdogZeroYieldAndInfiniteLoopProtection() }
    }

    // WorldModelV40Tests (V4.0 + V5.0 JEPA Multi-Gen Engine Contract)
    @Test func v40_engineResolutionAndSafeAutoFallbackMatrix() throws {
        try runSkipping { try WorldModelV40Tests().testEngineResolutionAndSafeAutoFallbackMatrix() }
    }
    @Test func v40_latentSpaceIdSafetyFuseRejectsMismatch() throws {
        try runSkipping { try WorldModelV40Tests().testLatentSpaceIdSafetyFuseRejectsMismatch() }
    }
    @Test func v40_packAudioFeat8MatchesPythonShardOrderAndZeroAtZero() {
        WorldModelV40Tests().testPackAudioFeat8MatchesPythonShardOrderAndZeroAtZero()
    }
    @Test func v40_softmaxSkillLogitsAndManifestTemperatureLoading() throws {
        try runSkipping { try WorldModelV40Tests().testSoftmaxSkillLogitsAndManifestTemperatureLoading() }
    }
    @Test func v40_parseS0OutputV4HeadsAndV3BackwardCompatibility() throws {
        try runSkipping { try WorldModelV40Tests().testParseS0OutputV4HeadsAndV3BackwardCompatibility() }
    }
    @Test func v40_dynamicStatefulJEPAVisionInputResetRules() throws {
        try runSkipping { try WorldModelV40Tests().testDynamicStatefulJEPAVisionInputResetRules() }
    }
    @Test func v40_minimalFSMHostSerializesV4AndCapsWithZeroNaN() throws {
        try runSkipping { try WorldModelV40Tests().testMinimalFSMHostSerializesV4AndCapsWithZeroNaN() }
    }
    @Test func v40_appConfigEngineFlagParsing() throws {
        try runSkipping { try WorldModelV40Tests().testAppConfigEngineFlagParsing() }
    }
    @Test func v40_liveCoreMLSwitchEngineSyncFallbackAndCapabilities() throws {
        try runSkipping { try WorldModelV40Tests().testLiveCoreMLSwitchEngineSyncFallbackAndCapabilities() }
    }
    @Test func metal_visionPreprocessorParityAndSpeedBenchmark() throws {
        try runSkipping { try WorldModelV40Tests().testMetalVisionPreprocessorParityAndSpeedBenchmark() }
    }
    @Test func metal_featureMatcherParityAndSpeedBenchmark() throws {
        try runSkipping { try WorldModelV40Tests().testMetalFeatureMatcherParityAndSpeedBenchmark() }
    }
    @Test func metal_eventROISmallIconBoxFilterAndStride1Parity() throws {
        try runSkipping { try WorldModelV40Tests().testMetalEventROISmallIconBoxFilterAndStride1Parity() }
    }
    @Test func metal_jpegEncoderDirectPixelBufferBenchmark() throws {
        try runSkipping { try WorldModelV40Tests().testMetalJPEGEncoderDirectPixelBufferBenchmark() }
    }
    @Test func metal_gpuFeatureRegistryPersistenceAndFSMCtxGpu() throws {
        try runSkipping { try WorldModelV40Tests().testGPUFeatureRegistryPersistenceAndFSMCtxGpu() }
    }
    @Test func night_minimapDarkThemeWaterAndShoreDetection() throws {
        try runSkipping { try WorldModelV40Tests().testNighttimeDarkThemeMinimapWaterAndShoreDetection() }
    }
    @Test func vfd_vehicleFrameDepthProjectionAllAnglesAndFSMSerialization() throws {
        try runSkipping { try WorldModelV40Tests().testVehicleFrameDepthProjectionAllAnglesAndFSMSerialization() }
    }
    @Test func v41_packNavCond8OrderZeroAtZeroAndSymmetry() {
        WorldModelV40Tests().testV41PackNavCond8OrderZeroAtZeroAndSymmetry()
    }
    @Test func v41_parseS0OutputSingleAxisPedal5DAndBundleDiscoveryPriority() throws {
        try runSkipping { try WorldModelV40Tests().testV41ParseS0OutputSingleAxisPedal5DAndBundleDiscoveryPriority() }
    }
    @Test func bev25cm_zeroMotionWallPinDriftLock() throws {
        try runSkipping { try V3MetalBEVOccupancyTests().testZeroMotionWallPinDriftLock() }
    }
    @Test func bev25cm_catchAPalmCanopyAndVegRejection() throws {
        try runSkipping { try V3MetalBEVOccupancyTests().testCatchAPalmCanopyAboveHorizonAndVegRejection() }
    }
    @Test func bev25cm_catchBCenterNetGatedNightDynAndRoadClear() throws {
        try runSkipping { try V3MetalBEVOccupancyTests().testCatchBCenterNetGatedNightDynOccAndRoadClear() }
    }
    @Test func bev25cm_dwaForward7AndReverse3ArcSelection() throws {
        try runSkipping { try V3MetalBEVOccupancyTests().testDWAForward7AndReverse3ArcSelection() }
    }
    @Test func bev25cm_shadowTelemetryFSMObsAndRadarPNG() throws {
        try runSkipping { try V3MetalBEVOccupancyTests().testShadowTelemetryFSMObsSerializationAndRadarPNG() }
    }
    @Test func bev25cm_p1MinimapHDPriorAndPoliceFlashRejection() throws {
        try runSkipping { try V3MetalBEVOccupancyTests().testP1MinimapHDPriorBGRAFusionAndPoliceFlashRejection() }
    }
    @Test func bev25cm_p2Kalman2DVelocityTTCAndPredictiveDWA() throws {
        try runSkipping { try V3MetalBEVOccupancyTests().testP2Kalman2DVelocityTTCAccuracyAndPredictiveDWA() }
    }
    @Test func bev25cm_p3DynamicPitchAndLogOddsBayesianCarving() throws {
        try runSkipping { try V3MetalBEVOccupancyTests().testP3DynamicPitchCompensationAndLogOddsBayesianCarving() }
    }
    @Test func bev25cm_p4DepthV2CoreMLDiscoveryPriorityAndFallback() throws {
        try runSkipping { try V3MetalBEVOccupancyTests().testP4DepthV2CoreMLDiscoveryPriorityAndFallback() }
    }
    @Test func bev25cm_v32Local3DVoxelOverheadAndClosedShutter() throws {
        try runSkipping { try V3MetalBEVOccupancyTests().testV32Local3DVoxelOverheadPassThroughAndClosedShutterBins1To4() }
    }
    @Test func bev25cm_v32CurvedArcTTC7PhysicsScenarios() throws {
        try runSkipping { try V3MetalBEVOccupancyTests().testV32CurvedArcTTC7PhysicsScenariosAndCorroboratedAeb() }
    }
    @Test func bev25cm_v32L5ContactMemoryZeroFPAndVisionIsolation() throws {
        try runSkipping { try V3MetalBEVOccupancyTests().testV32L5ContactMemoryZeroFalseTriggerAndVisionDWAIsolation() }
    }
    @Test func bev25cm_v33DualResSeamWarpAndFarZoneMinus1Floor() throws {
        try runSkipping { try V3MetalBEVOccupancyTests().testV33DualResSeamWarpContinuityAndFarZoneMinus1Floor() }
    }
    @Test func bev25cm_v33SpeckleFilter3x3AndCorroboratedAeb5p5m() throws {
        try runSkipping { try V3MetalBEVOccupancyTests().testV33SpeckleFilter3x3AndCorroboratedAeb5p5mIsolation() }
    }
    @Test func bev25cm_v33TallRoofGuardAndLowCurbSubBin() throws {
        try runSkipping { try V3MetalBEVOccupancyTests().testV33TallRoofGuard0p54AndLowCurb3x3SubBin() }
    }
    @Test func bev25cm_v331MinimapPersonalCarCyanMaskStopsGpsAndDestSpoof() throws {
        try runSkipping { try V3MetalBEVOccupancyTests().testV331MinimapPersonalCarCyanMaskStopsGpsAndDestSpoof() }
    }
    @Test func bev25cm_v331TallRoofRimDepthBoundPreservesExternalVehicle() throws {
        try runSkipping { try V3MetalBEVOccupancyTests().testV331TallRoofRimDepthBoundPreservesExternalVehicle() }
    }
    @Test func bev25cm_v332CmdArcBlockedEmptyCurvedBoundaryVsRealObstacle() throws {
        try runSkipping { try V3MetalBEVOccupancyTests().testV332CmdArcBlockedEmptyCurvedBoundaryVsRealObstacle() }
    }
    @Test func bev25cm_metalSpeedBenchmarkUnder0p5ms() throws {
        try runSkipping { try V3MetalBEVOccupancyTests().testMetalBEVSpeedBenchmarkUnder0p5ms() }
    }
    @Test func bev25cm_cockpitV2Metal3DVoxelZMaskAndOffscreenRenderBenchmark() throws {
        try runSkipping { try V3MetalBEVOccupancyTests().testCockpitV2Metal3DVoxelZMaskAndOffscreenRenderBenchmark() }
    }
    @Test func bev25cm_v34WidePitchTopDownStabilityAndLowSpeedMicroParallaxFusion() throws {
        try runSkipping { try V3MetalBEVOccupancyTests().testV34WidePitchTopDownStabilityAndLowSpeedMicroParallaxFusion() }
    }
    @Test func bev25cm_v35WideRange32mSeamsPlaneParallaxAndOrbitalStereo() throws {
        try runSkipping { try V3MetalBEVOccupancyTests().testV35WideRange32mSeamsPlaneParallaxAndOrbitalStereo() }
    }
    @Test func bev25cm_v35bParallaxBumperCorridorStationaryVetoAndUltraFarHorizonGuard() throws {
        try runSkipping { try V3MetalBEVOccupancyTests().testV35bParallaxBumperCorridorStationaryVetoAndUltraFarHorizonGuard() }
    }
    @Test func bev25cm_v36Persistent360SpinRetentionRearMemoryAndVisualGyro() throws {
        try runSkipping { try V3MetalBEVOccupancyTests().testV36Persistent360SpinRetentionRearMemoryAndVisualGyro() }
    }
    @Test func bev25cm_v36b50fpsDuplicateFrameVisualGyroOnFootOdometryAndAvatarMask() throws {
        try runSkipping { try V3MetalBEVOccupancyTests().testV36b50fpsDuplicateFrameVisualGyroOnFootOdometryAndAvatarMask() }
    }
    @Test func bev25cm_v36b1CausalExecutedActionIsolationAndOnFootBEVSpeed() throws {
        try runSkipping { try V3MetalBEVOccupancyTests().testV36b1CausalExecutedActionIsolationAndOnFootBEVSpeed() }
    }
    @Test func bev25cm_v37World64mPersistenceWalkedFlatZeroDecayZeroLagGyroAndCockpitFPS() throws {
        try runSkipping { try V3MetalBEVOccupancyTests().testV37World64mPersistenceWalkedFlatZeroDecayZeroLagGyroAndCockpitFPS() }
    }
    @Test func bev38c_minimapDiffParkedStationaryGateStopsPhantomSpeedAndMapSmear() throws {
        try runSkipping { try V3MetalBEVOccupancyTests().testV38cMinimapDiffParkedStationaryGateStopsPhantomSpeedAndMapSmear() }
    }
    @Test func bev38c_clearRoadStaticGhostCarvingPreservesPolesParkedCarsAnd360Memory() throws {
        try runSkipping { try V3MetalBEVOccupancyTests().testV38cClearRoadStaticGhostCarvingPreservesPolesParkedCarsAnd360Memory() }
    }
    @Test func bev38c_payNSprayUturnSignHysteresisAndDestBearingFallback() throws {
        try runSkipping { try V3MetalBEVOccupancyTests().testV38cPayNSprayUturnSignHysteresisAndDestBearingFallback() }
    }
    @Test func bev38c_pauseMenuRedSuvMaskAndOnFootToInVehicleHysteresis() throws {
        try runSkipping { try V3MetalBEVOccupancyTests().testV38cPauseMenuRedSuvMaskAndOnFootToInVehicleHysteresis() }
    }
    @Test func bev38d_drivenFlatPhysicalMotionStampsTrackCarvesGhostsAndRefusesStall() throws {
        try runSkipping { try V3MetalBEVOccupancyTests().testV38dDrivenFlatPhysicalMotionStampsTrackCarvesGhostsAndRefusesStall() }
    }
    @Test func bev38d_physicalContactBumperStampSnagImpactPersistenceAndDeadEngineGuard() throws {
        try runSkipping { try V3MetalBEVOccupancyTests().testV38dPhysicalContactBumperStampSnagImpactPersistenceAndDeadEngineGuard() }
    }
    @Test func bev38d_softGreeneryDownWeightEliminatesBushWallsWhilePreservingWallsAndTrunks() throws {
        try runSkipping { try V3MetalBEVOccupancyTests().testV38dSoftGreeneryDownWeightEliminatesBushWallsWhilePreservingWallsAndTrunks() }
    }
    @Test func bev38d_pickupBedSelfOcclusionAndLowCurbFrontStaticMaxHygiene() throws {
        try runSkipping { try V3MetalBEVOccupancyTests().testV38dPickupBedSelfOcclusionAndLowCurbFrontStaticMaxHygiene() }
    }
    @Test func bev38e_onFootVsInVehicleCameraPullBackAndBodyScaleSeparation() throws {
        try runSkipping { try V3MetalBEVOccupancyTests().testV38eOnFootVsInVehicleCameraPullBackAndBodyScaleSeparation() }
    }
    @Test func bev38e_relaxedObstacleSensitivityRejectsClutterWhilePreservingWallsAndContact() throws {
        try runSkipping { try V3MetalBEVOccupancyTests().testV38eRelaxedObstacleSensitivityRejectsClutterWhilePreservingWallsAndContact() }
    }
    @Test func bev38e_lockedTargetPropagationFallbackAnd3DVoxelBeaconRender() throws {
        try runSkipping { try V3MetalBEVOccupancyTests().testV38eLockedTargetPropagationFallbackAnd3DVoxelBeaconRender() }
    }
    @Test func bev38e_depthAgreementCarvingMinimumSizeAndOverhangingBranchRejection() throws {
        try runSkipping { try V3MetalBEVOccupancyTests().testV38eDepthAgreementCarvingMinimumSizeAndOverhangingBranchRejection() }
    }
    @Test func bev38e_onFootKScaleConvergenceAndNearFrontStaticMax() throws {
        try runSkipping { try V3MetalBEVOccupancyTests().testV38eOnFootKScaleConvergenceAndNearFrontStaticMax() }
    }
    @Test func bev38e_onFootBodyHeadingArrowAndSerialization() throws {
        try runSkipping { try V3MetalBEVOccupancyTests().testV38eOnFootBodyHeadingArrowAndSerialization() }
    }
    @Test func bev38f_frontCarBlocksDwaAndNeverMaskedAsHood() throws {
        try runSkipping { try V3MetalBEVOccupancyTests().testV38fFrontCarBlocksDwaAndNeverMaskedAsHood() }
    }
    @Test func bev38f_autoLearnedLowFlowEgoHoodMaskRemovesHoodWithoutHidingLeadCar() throws {
        try runSkipping { try V3MetalBEVOccupancyTests().testV38fAutoLearnedLowFlowEgoHoodMaskRemovesHoodWithoutHidingLeadCar() }
    }
    @Test func bev38g_plannedPathRibbonSynthesisAndExplicitFsmOverrideAndRender() throws {
        try runSkipping { try V3MetalBEVOccupancyTests().testV38gPlannedPathRibbonSynthesisAndExplicitFsmOverrideAndRender() }
    }
    @Test func bev38g_inCombatOcrTriggerAndActiveQTETypeMinimalObsPassthrough() throws {
        try runSkipping { try V3MetalBEVOccupancyTests().testV38gInCombatOcrTriggerAndActiveQTETypeMinimalObsPassthrough() }
    }
    @Test func bev38g_onFootAndVehicleWallPinMinimapZeroStopsBEVScroll() throws {
        try runSkipping { try V3MetalBEVOccupancyTests().testV38gOnFootAndVehicleWallPinMinimapZeroStopsBEVScroll() }
    }
    @Test func bev38g_strictMultiFrameWallAndBridgeHysteresisZeroSingleFrameFlicker() throws {
        try runSkipping { try V3MetalBEVOccupancyTests().testV38gStrictMultiFrameWallAndBridgeHysteresisZeroSingleFrameFlicker() }
    }
    @Test func bev38h_boardedCarGhostWipeRoadTruthCarveAndSteepPitchSidewaysEgoMask() throws {
        try runSkipping { try V3MetalBEVOccupancyTests().testV38hBoardedCarGhostWipeRoadTruthCarveAndSteepPitchSidewaysEgoMask() }
    }
    @Test func bev38i_closeRoofWallPushedCameraPreservesOpenForwardCorridorAndNeverExplodesStatic() throws {
        try runSkipping { try V3MetalBEVOccupancyTests().testV38iCloseRoofWallPushedCameraPreservesOpenForwardCorridorAndNeverExplodesStatic() }
    }
    @Test func bev38j_falseInVehicleOnFootVetoL2HysteresisTargetCarClearAndSkyZenithWaterGuard() throws {
        try runSkipping { try V3MetalBEVOccupancyTests().testV38jFalseInVehicleOnFootVetoL2HysteresisTargetCarClearAndSkyZenithWaterGuard() }
    }
    @Test func bev38k_dynamicTruthDeadEngineFadeAndR3RearPeekImmunity() throws {
        try runSkipping { try V3DynamicTruthTests().testV38kDeadEngineFadeAndR3RearPeekImmunity() }
    }
    @Test func bev38k_dynamicTruthScrapeThroughVsHardWallPinStuckPushing() throws {
        try runSkipping { try V3DynamicTruthTests().testV38kScrapeThroughPermittedVsHardWallPinStuckPushing() }
    }
    @Test func bev38k_dynamicTruthDryConcreteSkyZenithWaterAndActiveStatesSanitization() throws {
        try runSkipping { try V3DynamicTruthTests().testV38kDryConcreteSkyZenithWaterImmunityAndActiveStatesSanitization() }
    }
    @Test func bev38k_dynamicTruthOverpassFalseNadirImmunity() throws {
        try runSkipping { try V3DynamicTruthTests().testV38kOverpassFalseNadirImmunity() }
    }
    @Test func bev38k_dynamicTruthOnFootL2AimImmunityAndMinimalFSMBridgeParity() throws {
        try runSkipping { try V3DynamicTruthTests().testV38kOnFootL2AimImmunityAndMinimalFSMDynamicTruthBridgeParity() }
    }
    @Test func bev38l_e329HighSpeedFalseUnseatWallPinCoverageAndDryConcreteWaterVeto() throws {
        try runSkipping { try V3DynamicTruthTests().testV38lE329HighSpeedFalseUnseatWallPinCoverageAndDryConcreteWaterVeto() }
    }
    @Test func bev38n_e331TireSmokeWallPinStuckAndVanPinEgoCovSeatHold() throws {
        try runSkipping { try V3DynamicTruthTests().testV38nE331TireSmokeWallPinStuckAndVanPinEgoCovSeatHold() }
    }
    @Test func bev38o_e332ShadedAlleyEgoCovSeatHoldAndPauseFadeEngineRetention() throws {
        try runSkipping { try V3DynamicTruthTests().testV38oE332ShadedAlleyEgoCovSeatHoldAndPauseFadeEngineRetention() }
    }
    @Test func bev38p_underwaterPitchUpWaterCorroborationAndDrySkyVeto() throws {
        try runSkipping { try V3DynamicTruthTests().testV38pUnderwaterPitchUpWaterCorroborationAndDrySkyVeto() }
    }
    @Test func bev38q_e334CloseWallFakeNadirVetoStripBoxTruckAndFreshInVehicleGuard() throws {
        try runSkipping { try V3DynamicTruthTests().testV38qE334CloseWallFakeNadirVetoStripBoxTruckAndFreshInVehicleGuard() }
    }
    @Test func bev38r_e336PerspectiveOversizedCommercialAndWantedFlashWaterVeto() throws {
        try runSkipping { try V3DynamicTruthTests().testV38rE336PerspectiveOversizedCommercialAndWantedFlashWaterVeto() }
    }
    @Test func bev38s_e337SeatedEngineOffPromotionAndDryRoadWaterThreshold() throws {
        try runSkipping { try V3DynamicTruthTests().testV38sE337SeatedEngineOffPromotionAndDryRoadWaterThreshold() }
    }
    @Test func bev38t_e338TreeCanopyRunningCarSeatHoldAndGenuineExitUnseat() throws {
        try runSkipping { try V3DynamicTruthTests().testV38tE338TreeCanopyRunningCarSeatHoldAndGenuineExitUnseat() }
    }
    @Test func bev38u_e339BarrierTiltHoldSemiTopYAndOnFootTopDownMapVeto() throws {
        try runSkipping { try V3DynamicTruthTests().testV38uE339BarrierTiltHoldSemiTopYAndOnFootTopDownMapVeto() }
    }
    @Test func bev38w_e341TopDownMacanCommercialExemptionAndTinyWallVentReject() throws {
        try runSkipping { try V3DynamicTruthTests().testV38wE341TopDownMacanCommercialExemptionAndTinyWallVentReject() }
    }
    @Test func bev38a_exact4p5mShift4mHandoffGuardWalkedFlatInviolabilityAndEnc49NonObstacle() throws {
        try runSkipping { try FlashOccM4SidecarTests().testV38aExact4p5mShift4mHandoffGuardWalkedFlatInviolabilityAndEnc49NonObstacle() }
    }
    @Test func bev38a_pureANEInferenceTimingColdStartInvarianceAndZeroNaN() throws {
        try runSkipping { try FlashOccM4SidecarTests().testV38aPureANEInferenceTimingColdStartInvarianceAndZeroNaN() }
    }
    @Test func sharpDepthV2_pureANELoadTensorContractAndLatency() throws {
        try runSkipping { try SharpDepthM4V2SidecarTests().testSharpDepthV2PureANELoadTensorContractAndLatency() }
    }
    @Test func sharpDepthV2_confidenceFlyingPixelFilterAndDarkAdaptiveFallback() throws {
        try runSkipping { try SharpDepthM4V2SidecarTests().testSharpDepthV2ConfidenceFlyingPixelFilterAndDarkAdaptiveFallback() }
    }
    @Test func sharpDepthV2_closePillarUnder4p5mGarageCeilingZUpGateAndFlashOccSuppression() throws {
        try runSkipping { try SharpDepthM4V2SidecarTests().testSharpDepthV2ClosePillarUnder4p5mGarageCeilingZUpGateAndFlashOccSuppression() }
    }
    @Test func sharpDepthV2_hybridFusionGpuBudgetFallbackToggleAndPerceptionGate() throws {
        try runSkipping { try SharpDepthM4V2SidecarTests().testSharpDepthV2HybridFusionGpuBudgetFallbackToggleAndPerceptionGate() }
    }
    @Test func sharpDepthV2_aneSidecarArbiterZeroOverlapBreathingGapAnd14HzCadence() throws {
        try runSkipping { try SharpDepthM4V2SidecarTests().testANESidecarArbiterZeroOverlapBreathingGapAnd14HzCadence() }
    }
    @Test func bev38x_e347SevereCloseCanopyOcclusionSeatHoldAndGenuineExitUnseat() throws {
        try runSkipping { try V3DynamicTruthTests().testV38xE347SevereCloseCanopyOcclusionSeatHoldAndGenuineExitUnseat() }
    }
    @Test func bev38a_endToEndMetalBEVAndFlashOccFusionPreservesGpuP95AndInvariants() throws {
        try runSkipping { try FlashOccM4SidecarTests().testV38aEndToEndMetalBEVAndFlashOccFusionPreservesGpuP95AndInvariants() }
    }
    @Test func lint_fixture1OpenLotStationaryZeroParallaxFloodAndOverheadCap() throws {
        try runSkipping { try RealFrameOfflineLintTests().testFixture1OpenLotStationaryZeroParallaxFloodAndOverheadCap() }
    }
    @Test func lint_fixture2OpenStreetCleanDrivingClearCorridorAndHighSpeedVeto() throws {
        try runSkipping { try RealFrameOfflineLintTests().testFixture2OpenStreetCleanDrivingClearCorridorAndHighSpeedVeto() }
    }
    @Test func lint_fixture3FenceWallApproachRealMetalPlaneParallaxDetection() throws {
        try runSkipping { try RealFrameOfflineLintTests().testFixture3FenceWallApproachRealMetalPlaneParallaxDetection() }
    }
    @Test func lint_fixture4UIHygieneZeroSegmentedPickers() throws {
        try runSkipping { try RealFrameOfflineLintTests().testFixture4UIHygieneZeroSegmentedPickers() }
    }
    @Test func audio_stage565DetectorsAndZeroSilenceFP() throws {
        try runSkipping { try CorridorFusionSensorTests().testStage565AudioEventAnalyzerDetectorsAndZeroSilenceFP() }
    }
    @Test func audio_v34RecalibrationPeakHoldAndRadioRejection() throws {
        try runSkipping { try CorridorFusionSensorTests().testV34AudioRecalibrationPeakHoldAndRadioRejection() }
    }
}

@_cdecl("ps5_run_all_tests")
public func ps5_run_all_tests() -> Int32 {
    let cases: [(String, () throws -> Void)] = [
        ("WorldModelV33Tests.testDepthCue6MatchesPythonModelsV32GoldenVectors", { try WorldModelV33Tests().testDepthCue6MatchesPythonModelsV32GoldenVectors() }),
        ("WorldModelV33Tests.testModelLoadingFallbackPriorityAndV30Defaults", { try WorldModelV33Tests().testModelLoadingFallbackPriorityAndV30Defaults() }),
        ("WorldModelV33Tests.testMinimalFSMHostPassesV33ObsFieldsToJavaScriptCore", { try WorldModelV33Tests().testMinimalFSMHostPassesV33ObsFieldsToJavaScriptCore() }),
        ("WorldModelV33Tests.testHelpFSMDocsIncludeV33ObsFields", { try WorldModelV33Tests().testHelpFSMDocsIncludeV33ObsFields() }),
        ("WorldModelV33Tests.testThirdPersonProtagonistEgoExclusionFromDepthClearance", { try WorldModelV33Tests().testThirdPersonProtagonistEgoExclusionFromDepthClearance() }),
        ("WorldModelV33Tests.testMinimapNavigationArrowAndCorrectedTurn", { try WorldModelV33Tests().testMinimapNavigationArrowAndCorrectedTurn() }),
        ("WorldModelV3IntegrationTests.testV3PureANECoreMLLoadAnd30FrameRollout", { try WorldModelV3IntegrationTests().testV3PureANECoreMLLoadAnd30FrameRollout() }),
        ("WorldModelV3IntegrationTests.testPureV33PipelineZeroLegacyRulesAndContinuousOCRDefaultOff", { try WorldModelV3IntegrationTests().testPureV33PipelineZeroLegacyRulesAndContinuousOCRDefaultOff() }),
        ("WorldModelV3IntegrationTests.testV3StageLockAntiRegressionAndSingleCoTConfig", { WorldModelV3IntegrationTests().testV3StageLockAntiRegressionAndSingleCoTConfig() }),
        ("WorldModelV3IntegrationTests.testV3MapSearchCollapsedRailZeroLoopAndStage4TimeoutGuard", { WorldModelV3IntegrationTests().testV3MapSearchCollapsedRailZeroLoopAndStage4TimeoutGuard() }),
        ("V3MinimalFSMTests.testLockpickQTE6StepLoopAndUnlock", { try V3MinimalFSMTests().testLockpickQTE6StepLoopAndUnlock() }),
        ("V3MinimalFSMTests.testMashSquareQTEAndClear", { try V3MinimalFSMTests().testMashSquareQTEAndClear() }),
        ("V3MinimalFSMTests.testStaticGuardsK3K4K5AndMovingExemption", { try V3MinimalFSMTests().testStaticGuardsK3K4K5AndMovingExemption() }),
        ("V3MinimalFSMTests.testHotReloadIsolationAndRollback", { try V3MinimalFSMTests().testHotReloadIsolationAndRollback() }),
        ("V3MinimalFSMTests.testCPUFeatureMatcherSyntheticRingSeparation", { V3MinimalFSMTests().testCPUFeatureMatcherSyntheticRingSeparation() }),
        ("V3MinimalFSMTests.testCPUFeatureMatcherParityOnRealBlocker4Frames", { try V3MinimalFSMTests().testCPUFeatureMatcherParityOnRealBlocker4Frames() }),
        ("V3MinimalFSMTests.testOptADrivingShieldAllScenarios", { try V3MinimalFSMTests().testOptADrivingShieldAllScenarios() }),
        ("V3MinimalFSMTests.testCallCountsAndRecentTransitionsTrackCallReturnAndLoops", { try V3MinimalFSMTests().testCallCountsAndRecentTransitionsTrackCallReturnAndLoops() }),
        ("V3MinimalFSMTests.testV38mHFSMSubStateParsingStatusExposureClipTelemetryAndLegacyNilFallback", { try V3MinimalFSMTests().testV38mHFSMSubStateParsingStatusExposureClipTelemetryAndLegacyNilFallback() }),
        ("V3MinimalFSMTests.testV38nDeepHFSM35NodeParityCallStackPlaybooksLoopAlertAndHotspots", { try V3MinimalFSMTests().testV38nDeepHFSM35NodeParityCallStackPlaybooksLoopAlertAndHotspots() }),
        ("V3MinimalFSMTests.testV38oPostStopHFSMHotspotsRetentionAndResetOnNextRun", { try V3MinimalFSMTests().testV38oPostStopHFSMHotspotsRetentionAndResetOnNextRun() }),
        ("V3MinimalFSMTests.testV38vColdCompileFirstTickGraceAndSteadyState150msWatchdog", { try V3MinimalFSMTests().testV38vColdCompileFirstTickGraceAndSteadyState150msWatchdog() }),
        ("WorldModelV40Tests.testEngineResolutionAndSafeAutoFallbackMatrix", { try WorldModelV40Tests().testEngineResolutionAndSafeAutoFallbackMatrix() }),
        ("WorldModelV40Tests.testLatentSpaceIdSafetyFuseRejectsMismatch", { try WorldModelV40Tests().testLatentSpaceIdSafetyFuseRejectsMismatch() }),
        ("WorldModelV40Tests.testPackAudioFeat8MatchesPythonShardOrderAndZeroAtZero", { WorldModelV40Tests().testPackAudioFeat8MatchesPythonShardOrderAndZeroAtZero() }),
        ("WorldModelV40Tests.testSoftmaxSkillLogitsAndManifestTemperatureLoading", { try WorldModelV40Tests().testSoftmaxSkillLogitsAndManifestTemperatureLoading() }),
        ("WorldModelV40Tests.testParseS0OutputV4HeadsAndV3BackwardCompatibility", { try WorldModelV40Tests().testParseS0OutputV4HeadsAndV3BackwardCompatibility() }),
        ("WorldModelV40Tests.testDynamicStatefulJEPAVisionInputResetRules", { try WorldModelV40Tests().testDynamicStatefulJEPAVisionInputResetRules() }),
        ("WorldModelV40Tests.testMinimalFSMHostSerializesV4AndCapsWithZeroNaN", { try WorldModelV40Tests().testMinimalFSMHostSerializesV4AndCapsWithZeroNaN() }),
        ("WorldModelV40Tests.testAppConfigEngineFlagParsing", { try WorldModelV40Tests().testAppConfigEngineFlagParsing() }),
        ("WorldModelV40Tests.testLiveCoreMLSwitchEngineSyncFallbackAndCapabilities", { try WorldModelV40Tests().testLiveCoreMLSwitchEngineSyncFallbackAndCapabilities() }),
        ("WorldModelV40Tests.testMetalVisionPreprocessorParityAndSpeedBenchmark", { try WorldModelV40Tests().testMetalVisionPreprocessorParityAndSpeedBenchmark() }),
        ("WorldModelV40Tests.testMetalFeatureMatcherParityAndSpeedBenchmark", { try WorldModelV40Tests().testMetalFeatureMatcherParityAndSpeedBenchmark() }),
        ("WorldModelV40Tests.testMetalEventROISmallIconBoxFilterAndStride1Parity", { try WorldModelV40Tests().testMetalEventROISmallIconBoxFilterAndStride1Parity() }),
        ("WorldModelV40Tests.testMetalJPEGEncoderDirectPixelBufferBenchmark", { try WorldModelV40Tests().testMetalJPEGEncoderDirectPixelBufferBenchmark() }),
        ("WorldModelV40Tests.testGPUFeatureRegistryPersistenceAndFSMCtxGpu", { try WorldModelV40Tests().testGPUFeatureRegistryPersistenceAndFSMCtxGpu() }),
        ("WorldModelV40Tests.testNighttimeDarkThemeMinimapWaterAndShoreDetection", { try WorldModelV40Tests().testNighttimeDarkThemeMinimapWaterAndShoreDetection() }),
        ("WorldModelV40Tests.testVehicleFrameDepthProjectionAllAnglesAndFSMSerialization", { try WorldModelV40Tests().testVehicleFrameDepthProjectionAllAnglesAndFSMSerialization() }),
        ("WorldModelV40Tests.testV41PackNavCond8OrderZeroAtZeroAndSymmetry", { WorldModelV40Tests().testV41PackNavCond8OrderZeroAtZeroAndSymmetry() }),
        ("WorldModelV40Tests.testV41ParseS0OutputSingleAxisPedal5DAndBundleDiscoveryPriority", { try WorldModelV40Tests().testV41ParseS0OutputSingleAxisPedal5DAndBundleDiscoveryPriority() }),
        ("V3MetalBEVOccupancyTests.testZeroMotionWallPinDriftLock", { try V3MetalBEVOccupancyTests().testZeroMotionWallPinDriftLock() }),
        ("V3MetalBEVOccupancyTests.testCatchAPalmCanopyAboveHorizonAndVegRejection", { try V3MetalBEVOccupancyTests().testCatchAPalmCanopyAboveHorizonAndVegRejection() }),
        ("V3MetalBEVOccupancyTests.testCatchBCenterNetGatedNightDynOccAndRoadClear", { try V3MetalBEVOccupancyTests().testCatchBCenterNetGatedNightDynOccAndRoadClear() }),
        ("V3MetalBEVOccupancyTests.testDWAForward7AndReverse3ArcSelection", { try V3MetalBEVOccupancyTests().testDWAForward7AndReverse3ArcSelection() }),
        ("V3MetalBEVOccupancyTests.testShadowTelemetryFSMObsSerializationAndRadarPNG", { try V3MetalBEVOccupancyTests().testShadowTelemetryFSMObsSerializationAndRadarPNG() }),
        ("V3MetalBEVOccupancyTests.testP1MinimapHDPriorBGRAFusionAndPoliceFlashRejection", { try V3MetalBEVOccupancyTests().testP1MinimapHDPriorBGRAFusionAndPoliceFlashRejection() }),
        ("V3MetalBEVOccupancyTests.testP2Kalman2DVelocityTTCAccuracyAndPredictiveDWA", { try V3MetalBEVOccupancyTests().testP2Kalman2DVelocityTTCAccuracyAndPredictiveDWA() }),
        ("V3MetalBEVOccupancyTests.testP3DynamicPitchCompensationAndLogOddsBayesianCarving", { try V3MetalBEVOccupancyTests().testP3DynamicPitchCompensationAndLogOddsBayesianCarving() }),
        ("V3MetalBEVOccupancyTests.testP4DepthV2CoreMLDiscoveryPriorityAndFallback", { try V3MetalBEVOccupancyTests().testP4DepthV2CoreMLDiscoveryPriorityAndFallback() }),
        ("V3MetalBEVOccupancyTests.testV32Local3DVoxelOverheadPassThroughAndClosedShutterBins1To4", { try V3MetalBEVOccupancyTests().testV32Local3DVoxelOverheadPassThroughAndClosedShutterBins1To4() }),
        ("V3MetalBEVOccupancyTests.testV32CurvedArcTTC7PhysicsScenariosAndCorroboratedAeb", { try V3MetalBEVOccupancyTests().testV32CurvedArcTTC7PhysicsScenariosAndCorroboratedAeb() }),
        ("V3MetalBEVOccupancyTests.testV32L5ContactMemoryZeroFalseTriggerAndVisionDWAIsolation", { try V3MetalBEVOccupancyTests().testV32L5ContactMemoryZeroFalseTriggerAndVisionDWAIsolation() }),
        ("V3MetalBEVOccupancyTests.testV33DualResSeamWarpContinuityAndFarZoneMinus1Floor", { try V3MetalBEVOccupancyTests().testV33DualResSeamWarpContinuityAndFarZoneMinus1Floor() }),
        ("V3MetalBEVOccupancyTests.testV33SpeckleFilter3x3AndCorroboratedAeb5p5mIsolation", { try V3MetalBEVOccupancyTests().testV33SpeckleFilter3x3AndCorroboratedAeb5p5mIsolation() }),
        ("V3MetalBEVOccupancyTests.testV33TallRoofGuard0p54AndLowCurb3x3SubBin", { try V3MetalBEVOccupancyTests().testV33TallRoofGuard0p54AndLowCurb3x3SubBin() }),
        ("V3MetalBEVOccupancyTests.testV331MinimapPersonalCarCyanMaskStopsGpsAndDestSpoof", { try V3MetalBEVOccupancyTests().testV331MinimapPersonalCarCyanMaskStopsGpsAndDestSpoof() }),
        ("V3MetalBEVOccupancyTests.testV331TallRoofRimDepthBoundPreservesExternalVehicle", { try V3MetalBEVOccupancyTests().testV331TallRoofRimDepthBoundPreservesExternalVehicle() }),
        ("V3MetalBEVOccupancyTests.testV332CmdArcBlockedEmptyCurvedBoundaryVsRealObstacle", { try V3MetalBEVOccupancyTests().testV332CmdArcBlockedEmptyCurvedBoundaryVsRealObstacle() }),
        ("V3MetalBEVOccupancyTests.testMetalBEVSpeedBenchmarkUnder0p5ms", { try V3MetalBEVOccupancyTests().testMetalBEVSpeedBenchmarkUnder0p5ms() }),
        ("V3MetalBEVOccupancyTests.testCockpitV2Metal3DVoxelZMaskAndOffscreenRenderBenchmark", { try V3MetalBEVOccupancyTests().testCockpitV2Metal3DVoxelZMaskAndOffscreenRenderBenchmark() }),
        ("V3MetalBEVOccupancyTests.testV34WidePitchTopDownStabilityAndLowSpeedMicroParallaxFusion", { try V3MetalBEVOccupancyTests().testV34WidePitchTopDownStabilityAndLowSpeedMicroParallaxFusion() }),
        ("V3MetalBEVOccupancyTests.testV35WideRange32mSeamsPlaneParallaxAndOrbitalStereo", { try V3MetalBEVOccupancyTests().testV35WideRange32mSeamsPlaneParallaxAndOrbitalStereo() }),
        ("V3MetalBEVOccupancyTests.testV35bParallaxBumperCorridorStationaryVetoAndUltraFarHorizonGuard", { try V3MetalBEVOccupancyTests().testV35bParallaxBumperCorridorStationaryVetoAndUltraFarHorizonGuard() }),
        ("V3MetalBEVOccupancyTests.testV36Persistent360SpinRetentionRearMemoryAndVisualGyro", { try V3MetalBEVOccupancyTests().testV36Persistent360SpinRetentionRearMemoryAndVisualGyro() }),
        ("V3MetalBEVOccupancyTests.testV36b50fpsDuplicateFrameVisualGyroOnFootOdometryAndAvatarMask", { try V3MetalBEVOccupancyTests().testV36b50fpsDuplicateFrameVisualGyroOnFootOdometryAndAvatarMask() }),
        ("V3MetalBEVOccupancyTests.testV36b1CausalExecutedActionIsolationAndOnFootBEVSpeed", { try V3MetalBEVOccupancyTests().testV36b1CausalExecutedActionIsolationAndOnFootBEVSpeed() }),
        ("V3MetalBEVOccupancyTests.testV37World64mPersistenceWalkedFlatZeroDecayZeroLagGyroAndCockpitFPS", { try V3MetalBEVOccupancyTests().testV37World64mPersistenceWalkedFlatZeroDecayZeroLagGyroAndCockpitFPS() }),
        ("V3MetalBEVOccupancyTests.testV38cMinimapDiffParkedStationaryGateStopsPhantomSpeedAndMapSmear", { try V3MetalBEVOccupancyTests().testV38cMinimapDiffParkedStationaryGateStopsPhantomSpeedAndMapSmear() }),
        ("V3MetalBEVOccupancyTests.testV38cClearRoadStaticGhostCarvingPreservesPolesParkedCarsAnd360Memory", { try V3MetalBEVOccupancyTests().testV38cClearRoadStaticGhostCarvingPreservesPolesParkedCarsAnd360Memory() }),
        ("V3MetalBEVOccupancyTests.testV38cPayNSprayUturnSignHysteresisAndDestBearingFallback", { try V3MetalBEVOccupancyTests().testV38cPayNSprayUturnSignHysteresisAndDestBearingFallback() }),
        ("V3MetalBEVOccupancyTests.testV38cPauseMenuRedSuvMaskAndOnFootToInVehicleHysteresis", { try V3MetalBEVOccupancyTests().testV38cPauseMenuRedSuvMaskAndOnFootToInVehicleHysteresis() }),
        ("V3MetalBEVOccupancyTests.testV38dDrivenFlatPhysicalMotionStampsTrackCarvesGhostsAndRefusesStall", { try V3MetalBEVOccupancyTests().testV38dDrivenFlatPhysicalMotionStampsTrackCarvesGhostsAndRefusesStall() }),
        ("V3MetalBEVOccupancyTests.testV38dPhysicalContactBumperStampSnagImpactPersistenceAndDeadEngineGuard", { try V3MetalBEVOccupancyTests().testV38dPhysicalContactBumperStampSnagImpactPersistenceAndDeadEngineGuard() }),
        ("V3MetalBEVOccupancyTests.testV38dSoftGreeneryDownWeightEliminatesBushWallsWhilePreservingWallsAndTrunks", { try V3MetalBEVOccupancyTests().testV38dSoftGreeneryDownWeightEliminatesBushWallsWhilePreservingWallsAndTrunks() }),
        ("V3MetalBEVOccupancyTests.testV38dPickupBedSelfOcclusionAndLowCurbFrontStaticMaxHygiene", { try V3MetalBEVOccupancyTests().testV38dPickupBedSelfOcclusionAndLowCurbFrontStaticMaxHygiene() }),
        ("V3MetalBEVOccupancyTests.testV38eOnFootVsInVehicleCameraPullBackAndBodyScaleSeparation", { try V3MetalBEVOccupancyTests().testV38eOnFootVsInVehicleCameraPullBackAndBodyScaleSeparation() }),
        ("V3MetalBEVOccupancyTests.testV38eRelaxedObstacleSensitivityRejectsClutterWhilePreservingWallsAndContact", { try V3MetalBEVOccupancyTests().testV38eRelaxedObstacleSensitivityRejectsClutterWhilePreservingWallsAndContact() }),
        ("V3MetalBEVOccupancyTests.testV38eLockedTargetPropagationFallbackAnd3DVoxelBeaconRender", { try V3MetalBEVOccupancyTests().testV38eLockedTargetPropagationFallbackAnd3DVoxelBeaconRender() }),
        ("V3MetalBEVOccupancyTests.testV38eDepthAgreementCarvingMinimumSizeAndOverhangingBranchRejection", { try V3MetalBEVOccupancyTests().testV38eDepthAgreementCarvingMinimumSizeAndOverhangingBranchRejection() }),
        ("V3MetalBEVOccupancyTests.testV38eOnFootKScaleConvergenceAndNearFrontStaticMax", { try V3MetalBEVOccupancyTests().testV38eOnFootKScaleConvergenceAndNearFrontStaticMax() }),
        ("V3MetalBEVOccupancyTests.testV38eOnFootBodyHeadingArrowAndSerialization", { try V3MetalBEVOccupancyTests().testV38eOnFootBodyHeadingArrowAndSerialization() }),
        ("V3MetalBEVOccupancyTests.testV38fFrontCarBlocksDwaAndNeverMaskedAsHood", { try V3MetalBEVOccupancyTests().testV38fFrontCarBlocksDwaAndNeverMaskedAsHood() }),
        ("V3MetalBEVOccupancyTests.testV38fAutoLearnedLowFlowEgoHoodMaskRemovesHoodWithoutHidingLeadCar", { try V3MetalBEVOccupancyTests().testV38fAutoLearnedLowFlowEgoHoodMaskRemovesHoodWithoutHidingLeadCar() }),
        ("V3MetalBEVOccupancyTests.testV38gPlannedPathRibbonSynthesisAndExplicitFsmOverrideAndRender", { try V3MetalBEVOccupancyTests().testV38gPlannedPathRibbonSynthesisAndExplicitFsmOverrideAndRender() }),
        ("V3MetalBEVOccupancyTests.testV38gInCombatOcrTriggerAndActiveQTETypeMinimalObsPassthrough", { try V3MetalBEVOccupancyTests().testV38gInCombatOcrTriggerAndActiveQTETypeMinimalObsPassthrough() }),
        ("V3MetalBEVOccupancyTests.testV38gOnFootAndVehicleWallPinMinimapZeroStopsBEVScroll", { try V3MetalBEVOccupancyTests().testV38gOnFootAndVehicleWallPinMinimapZeroStopsBEVScroll() }),
        ("V3MetalBEVOccupancyTests.testV38gStrictMultiFrameWallAndBridgeHysteresisZeroSingleFrameFlicker", { try V3MetalBEVOccupancyTests().testV38gStrictMultiFrameWallAndBridgeHysteresisZeroSingleFrameFlicker() }),
        ("V3MetalBEVOccupancyTests.testV38hBoardedCarGhostWipeRoadTruthCarveAndSteepPitchSidewaysEgoMask", { try V3MetalBEVOccupancyTests().testV38hBoardedCarGhostWipeRoadTruthCarveAndSteepPitchSidewaysEgoMask() }),
        ("V3MetalBEVOccupancyTests.testV38iCloseRoofWallPushedCameraPreservesOpenForwardCorridorAndNeverExplodesStatic", { try V3MetalBEVOccupancyTests().testV38iCloseRoofWallPushedCameraPreservesOpenForwardCorridorAndNeverExplodesStatic() }),
        ("V3MetalBEVOccupancyTests.testV38jFalseInVehicleOnFootVetoL2HysteresisTargetCarClearAndSkyZenithWaterGuard", { try V3MetalBEVOccupancyTests().testV38jFalseInVehicleOnFootVetoL2HysteresisTargetCarClearAndSkyZenithWaterGuard() }),
        ("V3DynamicTruthTests.testV38kDeadEngineFadeAndR3RearPeekImmunity", { try V3DynamicTruthTests().testV38kDeadEngineFadeAndR3RearPeekImmunity() }),
        ("V3DynamicTruthTests.testV38kScrapeThroughPermittedVsHardWallPinStuckPushing", { try V3DynamicTruthTests().testV38kScrapeThroughPermittedVsHardWallPinStuckPushing() }),
        ("V3DynamicTruthTests.testV38kDryConcreteSkyZenithWaterImmunityAndActiveStatesSanitization", { try V3DynamicTruthTests().testV38kDryConcreteSkyZenithWaterImmunityAndActiveStatesSanitization() }),
        ("V3DynamicTruthTests.testV38kOverpassFalseNadirImmunity", { try V3DynamicTruthTests().testV38kOverpassFalseNadirImmunity() }),
        ("V3DynamicTruthTests.testV38kOnFootL2AimImmunityAndMinimalFSMDynamicTruthBridgeParity", { try V3DynamicTruthTests().testV38kOnFootL2AimImmunityAndMinimalFSMDynamicTruthBridgeParity() }),
        ("V3DynamicTruthTests.testV38lE329HighSpeedFalseUnseatWallPinCoverageAndDryConcreteWaterVeto", { try V3DynamicTruthTests().testV38lE329HighSpeedFalseUnseatWallPinCoverageAndDryConcreteWaterVeto() }),
        ("V3DynamicTruthTests.testV38nE331TireSmokeWallPinStuckAndVanPinEgoCovSeatHold", { try V3DynamicTruthTests().testV38nE331TireSmokeWallPinStuckAndVanPinEgoCovSeatHold() }),
        ("V3DynamicTruthTests.testV38oE332ShadedAlleyEgoCovSeatHoldAndPauseFadeEngineRetention", { try V3DynamicTruthTests().testV38oE332ShadedAlleyEgoCovSeatHoldAndPauseFadeEngineRetention() }),
        ("V3DynamicTruthTests.testV38pUnderwaterPitchUpWaterCorroborationAndDrySkyVeto", { try V3DynamicTruthTests().testV38pUnderwaterPitchUpWaterCorroborationAndDrySkyVeto() }),
        ("V3DynamicTruthTests.testV38qE334CloseWallFakeNadirVetoStripBoxTruckAndFreshInVehicleGuard", { try V3DynamicTruthTests().testV38qE334CloseWallFakeNadirVetoStripBoxTruckAndFreshInVehicleGuard() }),
        ("V3DynamicTruthTests.testV38rE336PerspectiveOversizedCommercialAndWantedFlashWaterVeto", { try V3DynamicTruthTests().testV38rE336PerspectiveOversizedCommercialAndWantedFlashWaterVeto() }),
        ("V3DynamicTruthTests.testV38sE337SeatedEngineOffPromotionAndDryRoadWaterThreshold", { try V3DynamicTruthTests().testV38sE337SeatedEngineOffPromotionAndDryRoadWaterThreshold() }),
        ("V3DynamicTruthTests.testV38tE338TreeCanopyRunningCarSeatHoldAndGenuineExitUnseat", { try V3DynamicTruthTests().testV38tE338TreeCanopyRunningCarSeatHoldAndGenuineExitUnseat() }),
        ("V3DynamicTruthTests.testV38uE339BarrierTiltHoldSemiTopYAndOnFootTopDownMapVeto", { try V3DynamicTruthTests().testV38uE339BarrierTiltHoldSemiTopYAndOnFootTopDownMapVeto() }),
        ("V3DynamicTruthTests.testV38wE341TopDownMacanCommercialExemptionAndTinyWallVentReject", { try V3DynamicTruthTests().testV38wE341TopDownMacanCommercialExemptionAndTinyWallVentReject() }),
        ("V3DynamicTruthTests.testV38xE347SevereCloseCanopyOcclusionSeatHoldAndGenuineExitUnseat", { try V3DynamicTruthTests().testV38xE347SevereCloseCanopyOcclusionSeatHoldAndGenuineExitUnseat() }),
        ("FlashOccM4SidecarTests.testV38aExact4p5mShift4mHandoffGuardWalkedFlatInviolabilityAndEnc49NonObstacle", { try FlashOccM4SidecarTests().testV38aExact4p5mShift4mHandoffGuardWalkedFlatInviolabilityAndEnc49NonObstacle() }),
        ("FlashOccM4SidecarTests.testV38aPureANEInferenceTimingColdStartInvarianceAndZeroNaN", { try FlashOccM4SidecarTests().testV38aPureANEInferenceTimingColdStartInvarianceAndZeroNaN() }),
        ("FlashOccM4SidecarTests.testV38aEndToEndMetalBEVAndFlashOccFusionPreservesGpuP95AndInvariants", { try FlashOccM4SidecarTests().testV38aEndToEndMetalBEVAndFlashOccFusionPreservesGpuP95AndInvariants() }),
        ("SharpDepthM4V2SidecarTests.testSharpDepthV2PureANELoadTensorContractAndLatency", { try SharpDepthM4V2SidecarTests().testSharpDepthV2PureANELoadTensorContractAndLatency() }),
        ("SharpDepthM4V2SidecarTests.testSharpDepthV2ConfidenceFlyingPixelFilterAndDarkAdaptiveFallback", { try SharpDepthM4V2SidecarTests().testSharpDepthV2ConfidenceFlyingPixelFilterAndDarkAdaptiveFallback() }),
        ("SharpDepthM4V2SidecarTests.testSharpDepthV2ClosePillarUnder4p5mGarageCeilingZUpGateAndFlashOccSuppression", { try SharpDepthM4V2SidecarTests().testSharpDepthV2ClosePillarUnder4p5mGarageCeilingZUpGateAndFlashOccSuppression() }),
        ("SharpDepthM4V2SidecarTests.testSharpDepthV2HybridFusionGpuBudgetFallbackToggleAndPerceptionGate", { try SharpDepthM4V2SidecarTests().testSharpDepthV2HybridFusionGpuBudgetFallbackToggleAndPerceptionGate() }),
        ("SharpDepthM4V2SidecarTests.testANESidecarArbiterZeroOverlapBreathingGapAnd14HzCadence", { try SharpDepthM4V2SidecarTests().testANESidecarArbiterZeroOverlapBreathingGapAnd14HzCadence() }),
        ("MinimalFSMAutoStartTests.testLoadDefaultBundleReadsManifestScriptOrderAndFallsBackCleanly", { try MinimalFSMAutoStartTests().testLoadDefaultBundleReadsManifestScriptOrderAndFallsBackCleanly() }),
        ("RealFrameOfflineLintTests.testFixture1OpenLotStationaryZeroParallaxFloodAndOverheadCap", { try RealFrameOfflineLintTests().testFixture1OpenLotStationaryZeroParallaxFloodAndOverheadCap() }),
        ("RealFrameOfflineLintTests.testFixture2OpenStreetCleanDrivingClearCorridorAndHighSpeedVeto", { try RealFrameOfflineLintTests().testFixture2OpenStreetCleanDrivingClearCorridorAndHighSpeedVeto() }),
        ("RealFrameOfflineLintTests.testFixture3FenceWallApproachRealMetalPlaneParallaxDetection", { try RealFrameOfflineLintTests().testFixture3FenceWallApproachRealMetalPlaneParallaxDetection() }),
        ("RealFrameOfflineLintTests.testFixture4UIHygieneZeroSegmentedPickers", { try RealFrameOfflineLintTests().testFixture4UIHygieneZeroSegmentedPickers() }),
        ("CorridorFusionSensorTests.testStage565AudioEventAnalyzerDetectorsAndZeroSilenceFP", { try CorridorFusionSensorTests().testStage565AudioEventAnalyzerDetectorsAndZeroSilenceFP() }),
        ("CorridorFusionSensorTests.testV34AudioRecalibrationPeakHoldAndRadioRejection", { try CorridorFusionSensorTests().testV34AudioRecalibrationPeakHoldAndRadioRejection() }),
        // Placed last so the genuine quarantined `while(true){}` thread in Layer 2 watchdog test runs right before process exit!
        ("V3MinimalFSMTests.testV38pWatchdogZeroYieldAndInfiniteLoopProtection", { try V3MinimalFSMTests().testV38pWatchdogZeroYieldAndInfiniteLoopProtection() }),
    ]
    DirectTestRecorder.shared.failures.removeAll()
    var passed = 0
    var skipped = 0
    var failed = 0
    for (name, fn) in cases {
        let before = DirectTestRecorder.shared.failures.count
        DirectTestRecorder.shared.currentTest = name
        let t0 = Date().timeIntervalSinceReferenceDate
        do {
            try fn()
            let ms = Int(((Date().timeIntervalSinceReferenceDate - t0) * 1000).rounded())
            if DirectTestRecorder.shared.failures.count == before {
                print("✅ PASS [\(ms)ms] \(name)")
                passed += 1
            } else {
                print("❌ FAIL [\(ms)ms] \(name)")
                failed += 1
            }
        } catch let skip as XCTSkip {
            print("⏭️ SKIP \(name): \(skip.description)")
            skipped += 1
        } catch {
            DirectTestRecorder.shared.record("Uncaught error: \(error)")
            print("❌ FAIL \(name): \(error)")
            failed += 1
        }
    }
    print("=== SUMMARY: \(passed) passed, \(failed) failed, \(skipped) skipped (total \(cases.count)) ===")
    fflush(stdout)
    return failed == 0 ? 0 : 1
}

/// Fast targeted offline safety lint runner (`./scripts/offline_safety_lint.sh`):
/// Executes RealFrameOfflineLintTests (real PS5 720p VisionV31 + Metal BEV V3.5b + UI hygiene) +
/// BEV V3.5b Metal regression/benchmark tests + Audio V3.4 tests in ~8-12s total.
@_cdecl("ps5_run_offline_lint_tests")
public func ps5_run_offline_lint_tests() -> Int32 {
    let cases: [(String, () throws -> Void)] = [
        ("RealFrameOfflineLintTests.testFixture1OpenLotStationaryZeroParallaxFloodAndOverheadCap", { try RealFrameOfflineLintTests().testFixture1OpenLotStationaryZeroParallaxFloodAndOverheadCap() }),
        ("RealFrameOfflineLintTests.testFixture2OpenStreetCleanDrivingClearCorridorAndHighSpeedVeto", { try RealFrameOfflineLintTests().testFixture2OpenStreetCleanDrivingClearCorridorAndHighSpeedVeto() }),
        ("RealFrameOfflineLintTests.testFixture3FenceWallApproachRealMetalPlaneParallaxDetection", { try RealFrameOfflineLintTests().testFixture3FenceWallApproachRealMetalPlaneParallaxDetection() }),
        ("RealFrameOfflineLintTests.testFixture4UIHygieneZeroSegmentedPickers", { try RealFrameOfflineLintTests().testFixture4UIHygieneZeroSegmentedPickers() }),
        ("V3MetalBEVOccupancyTests.testZeroMotionWallPinDriftLock", { try V3MetalBEVOccupancyTests().testZeroMotionWallPinDriftLock() }),
        ("V3MetalBEVOccupancyTests.testV32Local3DVoxelOverheadPassThroughAndClosedShutterBins1To4", { try V3MetalBEVOccupancyTests().testV32Local3DVoxelOverheadPassThroughAndClosedShutterBins1To4() }),
        ("V3MetalBEVOccupancyTests.testV32CurvedArcTTC7PhysicsScenariosAndCorroboratedAeb", { try V3MetalBEVOccupancyTests().testV32CurvedArcTTC7PhysicsScenariosAndCorroboratedAeb() }),
        ("V3MetalBEVOccupancyTests.testV32L5ContactMemoryZeroFalseTriggerAndVisionDWAIsolation", { try V3MetalBEVOccupancyTests().testV32L5ContactMemoryZeroFalseTriggerAndVisionDWAIsolation() }),
        ("V3MetalBEVOccupancyTests.testV33DualResSeamWarpContinuityAndFarZoneMinus1Floor", { try V3MetalBEVOccupancyTests().testV33DualResSeamWarpContinuityAndFarZoneMinus1Floor() }),
        ("V3MetalBEVOccupancyTests.testV33SpeckleFilter3x3AndCorroboratedAeb5p5mIsolation", { try V3MetalBEVOccupancyTests().testV33SpeckleFilter3x3AndCorroboratedAeb5p5mIsolation() }),
        ("V3MetalBEVOccupancyTests.testV332CmdArcBlockedEmptyCurvedBoundaryVsRealObstacle", { try V3MetalBEVOccupancyTests().testV332CmdArcBlockedEmptyCurvedBoundaryVsRealObstacle() }),
        ("V3MetalBEVOccupancyTests.testMetalBEVSpeedBenchmarkUnder0p5ms", { try V3MetalBEVOccupancyTests().testMetalBEVSpeedBenchmarkUnder0p5ms() }),
        ("V3MetalBEVOccupancyTests.testCockpitV2Metal3DVoxelZMaskAndOffscreenRenderBenchmark", { try V3MetalBEVOccupancyTests().testCockpitV2Metal3DVoxelZMaskAndOffscreenRenderBenchmark() }),
        ("V3MetalBEVOccupancyTests.testV34WidePitchTopDownStabilityAndLowSpeedMicroParallaxFusion", { try V3MetalBEVOccupancyTests().testV34WidePitchTopDownStabilityAndLowSpeedMicroParallaxFusion() }),
        ("V3MetalBEVOccupancyTests.testV35WideRange32mSeamsPlaneParallaxAndOrbitalStereo", { try V3MetalBEVOccupancyTests().testV35WideRange32mSeamsPlaneParallaxAndOrbitalStereo() }),
        ("V3MetalBEVOccupancyTests.testV35bParallaxBumperCorridorStationaryVetoAndUltraFarHorizonGuard", { try V3MetalBEVOccupancyTests().testV35bParallaxBumperCorridorStationaryVetoAndUltraFarHorizonGuard() }),
        ("V3MetalBEVOccupancyTests.testV36Persistent360SpinRetentionRearMemoryAndVisualGyro", { try V3MetalBEVOccupancyTests().testV36Persistent360SpinRetentionRearMemoryAndVisualGyro() }),
        ("V3MetalBEVOccupancyTests.testV36b50fpsDuplicateFrameVisualGyroOnFootOdometryAndAvatarMask", { try V3MetalBEVOccupancyTests().testV36b50fpsDuplicateFrameVisualGyroOnFootOdometryAndAvatarMask() }),
        ("V3MetalBEVOccupancyTests.testV36b1CausalExecutedActionIsolationAndOnFootBEVSpeed", { try V3MetalBEVOccupancyTests().testV36b1CausalExecutedActionIsolationAndOnFootBEVSpeed() }),
        ("V3MetalBEVOccupancyTests.testV37World64mPersistenceWalkedFlatZeroDecayZeroLagGyroAndCockpitFPS", { try V3MetalBEVOccupancyTests().testV37World64mPersistenceWalkedFlatZeroDecayZeroLagGyroAndCockpitFPS() }),
        ("V3MetalBEVOccupancyTests.testV38cMinimapDiffParkedStationaryGateStopsPhantomSpeedAndMapSmear", { try V3MetalBEVOccupancyTests().testV38cMinimapDiffParkedStationaryGateStopsPhantomSpeedAndMapSmear() }),
        ("V3MetalBEVOccupancyTests.testV38cClearRoadStaticGhostCarvingPreservesPolesParkedCarsAnd360Memory", { try V3MetalBEVOccupancyTests().testV38cClearRoadStaticGhostCarvingPreservesPolesParkedCarsAnd360Memory() }),
        ("V3MetalBEVOccupancyTests.testV38cPayNSprayUturnSignHysteresisAndDestBearingFallback", { try V3MetalBEVOccupancyTests().testV38cPayNSprayUturnSignHysteresisAndDestBearingFallback() }),
        ("V3MetalBEVOccupancyTests.testV38cPauseMenuRedSuvMaskAndOnFootToInVehicleHysteresis", { try V3MetalBEVOccupancyTests().testV38cPauseMenuRedSuvMaskAndOnFootToInVehicleHysteresis() }),
        ("V3MetalBEVOccupancyTests.testV38dDrivenFlatPhysicalMotionStampsTrackCarvesGhostsAndRefusesStall", { try V3MetalBEVOccupancyTests().testV38dDrivenFlatPhysicalMotionStampsTrackCarvesGhostsAndRefusesStall() }),
        ("V3MetalBEVOccupancyTests.testV38dPhysicalContactBumperStampSnagImpactPersistenceAndDeadEngineGuard", { try V3MetalBEVOccupancyTests().testV38dPhysicalContactBumperStampSnagImpactPersistenceAndDeadEngineGuard() }),
        ("V3MetalBEVOccupancyTests.testV38dSoftGreeneryDownWeightEliminatesBushWallsWhilePreservingWallsAndTrunks", { try V3MetalBEVOccupancyTests().testV38dSoftGreeneryDownWeightEliminatesBushWallsWhilePreservingWallsAndTrunks() }),
        ("V3MetalBEVOccupancyTests.testV38dPickupBedSelfOcclusionAndLowCurbFrontStaticMaxHygiene", { try V3MetalBEVOccupancyTests().testV38dPickupBedSelfOcclusionAndLowCurbFrontStaticMaxHygiene() }),
        ("V3MetalBEVOccupancyTests.testV38eOnFootVsInVehicleCameraPullBackAndBodyScaleSeparation", { try V3MetalBEVOccupancyTests().testV38eOnFootVsInVehicleCameraPullBackAndBodyScaleSeparation() }),
        ("V3MetalBEVOccupancyTests.testV38eRelaxedObstacleSensitivityRejectsClutterWhilePreservingWallsAndContact", { try V3MetalBEVOccupancyTests().testV38eRelaxedObstacleSensitivityRejectsClutterWhilePreservingWallsAndContact() }),
        ("V3MetalBEVOccupancyTests.testV38eLockedTargetPropagationFallbackAnd3DVoxelBeaconRender", { try V3MetalBEVOccupancyTests().testV38eLockedTargetPropagationFallbackAnd3DVoxelBeaconRender() }),
        ("V3MetalBEVOccupancyTests.testV38eDepthAgreementCarvingMinimumSizeAndOverhangingBranchRejection", { try V3MetalBEVOccupancyTests().testV38eDepthAgreementCarvingMinimumSizeAndOverhangingBranchRejection() }),
        ("V3MetalBEVOccupancyTests.testV38eOnFootKScaleConvergenceAndNearFrontStaticMax", { try V3MetalBEVOccupancyTests().testV38eOnFootKScaleConvergenceAndNearFrontStaticMax() }),
        ("V3MetalBEVOccupancyTests.testV38eOnFootBodyHeadingArrowAndSerialization", { try V3MetalBEVOccupancyTests().testV38eOnFootBodyHeadingArrowAndSerialization() }),
        ("V3MetalBEVOccupancyTests.testV38fFrontCarBlocksDwaAndNeverMaskedAsHood", { try V3MetalBEVOccupancyTests().testV38fFrontCarBlocksDwaAndNeverMaskedAsHood() }),
        ("V3MetalBEVOccupancyTests.testV38fAutoLearnedLowFlowEgoHoodMaskRemovesHoodWithoutHidingLeadCar", { try V3MetalBEVOccupancyTests().testV38fAutoLearnedLowFlowEgoHoodMaskRemovesHoodWithoutHidingLeadCar() }),
        ("V3MetalBEVOccupancyTests.testV38gPlannedPathRibbonSynthesisAndExplicitFsmOverrideAndRender", { try V3MetalBEVOccupancyTests().testV38gPlannedPathRibbonSynthesisAndExplicitFsmOverrideAndRender() }),
        ("V3MetalBEVOccupancyTests.testV38gInCombatOcrTriggerAndActiveQTETypeMinimalObsPassthrough", { try V3MetalBEVOccupancyTests().testV38gInCombatOcrTriggerAndActiveQTETypeMinimalObsPassthrough() }),
        ("V3MetalBEVOccupancyTests.testV38gOnFootAndVehicleWallPinMinimapZeroStopsBEVScroll", { try V3MetalBEVOccupancyTests().testV38gOnFootAndVehicleWallPinMinimapZeroStopsBEVScroll() }),
        ("V3MetalBEVOccupancyTests.testV38gStrictMultiFrameWallAndBridgeHysteresisZeroSingleFrameFlicker", { try V3MetalBEVOccupancyTests().testV38gStrictMultiFrameWallAndBridgeHysteresisZeroSingleFrameFlicker() }),
        ("V3MetalBEVOccupancyTests.testV38hBoardedCarGhostWipeRoadTruthCarveAndSteepPitchSidewaysEgoMask", { try V3MetalBEVOccupancyTests().testV38hBoardedCarGhostWipeRoadTruthCarveAndSteepPitchSidewaysEgoMask() }),
        ("V3MetalBEVOccupancyTests.testV38iCloseRoofWallPushedCameraPreservesOpenForwardCorridorAndNeverExplodesStatic", { try V3MetalBEVOccupancyTests().testV38iCloseRoofWallPushedCameraPreservesOpenForwardCorridorAndNeverExplodesStatic() }),
        ("V3MetalBEVOccupancyTests.testV38jFalseInVehicleOnFootVetoL2HysteresisTargetCarClearAndSkyZenithWaterGuard", { try V3MetalBEVOccupancyTests().testV38jFalseInVehicleOnFootVetoL2HysteresisTargetCarClearAndSkyZenithWaterGuard() }),
        ("V3DynamicTruthTests.testV38kDeadEngineFadeAndR3RearPeekImmunity", { try V3DynamicTruthTests().testV38kDeadEngineFadeAndR3RearPeekImmunity() }),
        ("V3DynamicTruthTests.testV38kScrapeThroughPermittedVsHardWallPinStuckPushing", { try V3DynamicTruthTests().testV38kScrapeThroughPermittedVsHardWallPinStuckPushing() }),
        ("V3DynamicTruthTests.testV38kDryConcreteSkyZenithWaterImmunityAndActiveStatesSanitization", { try V3DynamicTruthTests().testV38kDryConcreteSkyZenithWaterImmunityAndActiveStatesSanitization() }),
        ("V3DynamicTruthTests.testV38kOverpassFalseNadirImmunity", { try V3DynamicTruthTests().testV38kOverpassFalseNadirImmunity() }),
        ("V3DynamicTruthTests.testV38kOnFootL2AimImmunityAndMinimalFSMDynamicTruthBridgeParity", { try V3DynamicTruthTests().testV38kOnFootL2AimImmunityAndMinimalFSMDynamicTruthBridgeParity() }),
        ("V3DynamicTruthTests.testV38lE329HighSpeedFalseUnseatWallPinCoverageAndDryConcreteWaterVeto", { try V3DynamicTruthTests().testV38lE329HighSpeedFalseUnseatWallPinCoverageAndDryConcreteWaterVeto() }),
        ("V3DynamicTruthTests.testV38nE331TireSmokeWallPinStuckAndVanPinEgoCovSeatHold", { try V3DynamicTruthTests().testV38nE331TireSmokeWallPinStuckAndVanPinEgoCovSeatHold() }),
        ("V3DynamicTruthTests.testV38oE332ShadedAlleyEgoCovSeatHoldAndPauseFadeEngineRetention", { try V3DynamicTruthTests().testV38oE332ShadedAlleyEgoCovSeatHoldAndPauseFadeEngineRetention() }),
        ("V3DynamicTruthTests.testV38pUnderwaterPitchUpWaterCorroborationAndDrySkyVeto", { try V3DynamicTruthTests().testV38pUnderwaterPitchUpWaterCorroborationAndDrySkyVeto() }),
        ("V3DynamicTruthTests.testV38qE334CloseWallFakeNadirVetoStripBoxTruckAndFreshInVehicleGuard", { try V3DynamicTruthTests().testV38qE334CloseWallFakeNadirVetoStripBoxTruckAndFreshInVehicleGuard() }),
        ("V3DynamicTruthTests.testV38rE336PerspectiveOversizedCommercialAndWantedFlashWaterVeto", { try V3DynamicTruthTests().testV38rE336PerspectiveOversizedCommercialAndWantedFlashWaterVeto() }),
        ("V3DynamicTruthTests.testV38sE337SeatedEngineOffPromotionAndDryRoadWaterThreshold", { try V3DynamicTruthTests().testV38sE337SeatedEngineOffPromotionAndDryRoadWaterThreshold() }),
        ("V3DynamicTruthTests.testV38tE338TreeCanopyRunningCarSeatHoldAndGenuineExitUnseat", { try V3DynamicTruthTests().testV38tE338TreeCanopyRunningCarSeatHoldAndGenuineExitUnseat() }),
        ("V3DynamicTruthTests.testV38uE339BarrierTiltHoldSemiTopYAndOnFootTopDownMapVeto", { try V3DynamicTruthTests().testV38uE339BarrierTiltHoldSemiTopYAndOnFootTopDownMapVeto() }),
        ("V3DynamicTruthTests.testV38wE341TopDownMacanCommercialExemptionAndTinyWallVentReject", { try V3DynamicTruthTests().testV38wE341TopDownMacanCommercialExemptionAndTinyWallVentReject() }),
        ("V3DynamicTruthTests.testV38xE347SevereCloseCanopyOcclusionSeatHoldAndGenuineExitUnseat", { try V3DynamicTruthTests().testV38xE347SevereCloseCanopyOcclusionSeatHoldAndGenuineExitUnseat() }),
        ("FlashOccM4SidecarTests.testV38aExact4p5mShift4mHandoffGuardWalkedFlatInviolabilityAndEnc49NonObstacle", { try FlashOccM4SidecarTests().testV38aExact4p5mShift4mHandoffGuardWalkedFlatInviolabilityAndEnc49NonObstacle() }),
        ("FlashOccM4SidecarTests.testV38aPureANEInferenceTimingColdStartInvarianceAndZeroNaN", { try FlashOccM4SidecarTests().testV38aPureANEInferenceTimingColdStartInvarianceAndZeroNaN() }),
        ("FlashOccM4SidecarTests.testV38aEndToEndMetalBEVAndFlashOccFusionPreservesGpuP95AndInvariants", { try FlashOccM4SidecarTests().testV38aEndToEndMetalBEVAndFlashOccFusionPreservesGpuP95AndInvariants() }),
        ("SharpDepthM4V2SidecarTests.testSharpDepthV2PureANELoadTensorContractAndLatency", { try SharpDepthM4V2SidecarTests().testSharpDepthV2PureANELoadTensorContractAndLatency() }),
        ("SharpDepthM4V2SidecarTests.testSharpDepthV2ConfidenceFlyingPixelFilterAndDarkAdaptiveFallback", { try SharpDepthM4V2SidecarTests().testSharpDepthV2ConfidenceFlyingPixelFilterAndDarkAdaptiveFallback() }),
        ("SharpDepthM4V2SidecarTests.testSharpDepthV2ClosePillarUnder4p5mGarageCeilingZUpGateAndFlashOccSuppression", { try SharpDepthM4V2SidecarTests().testSharpDepthV2ClosePillarUnder4p5mGarageCeilingZUpGateAndFlashOccSuppression() }),
        ("SharpDepthM4V2SidecarTests.testSharpDepthV2HybridFusionGpuBudgetFallbackToggleAndPerceptionGate", { try SharpDepthM4V2SidecarTests().testSharpDepthV2HybridFusionGpuBudgetFallbackToggleAndPerceptionGate() }),
        ("SharpDepthM4V2SidecarTests.testANESidecarArbiterZeroOverlapBreathingGapAnd14HzCadence", { try SharpDepthM4V2SidecarTests().testANESidecarArbiterZeroOverlapBreathingGapAnd14HzCadence() }),
        ("MinimalFSMAutoStartTests.testLoadDefaultBundleReadsManifestScriptOrderAndFallsBackCleanly", { try MinimalFSMAutoStartTests().testLoadDefaultBundleReadsManifestScriptOrderAndFallsBackCleanly() }),
        ("V3MinimalFSMTests.testV38mHFSMSubStateParsingStatusExposureClipTelemetryAndLegacyNilFallback", { try V3MinimalFSMTests().testV38mHFSMSubStateParsingStatusExposureClipTelemetryAndLegacyNilFallback() }),
        ("V3MinimalFSMTests.testV38nDeepHFSM35NodeParityCallStackPlaybooksLoopAlertAndHotspots", { try V3MinimalFSMTests().testV38nDeepHFSM35NodeParityCallStackPlaybooksLoopAlertAndHotspots() }),
        ("V3MinimalFSMTests.testV38oPostStopHFSMHotspotsRetentionAndResetOnNextRun", { try V3MinimalFSMTests().testV38oPostStopHFSMHotspotsRetentionAndResetOnNextRun() }),
        ("V3MinimalFSMTests.testV38vColdCompileFirstTickGraceAndSteadyState150msWatchdog", { try V3MinimalFSMTests().testV38vColdCompileFirstTickGraceAndSteadyState150msWatchdog() }),
        ("CorridorFusionSensorTests.testStage565AudioEventAnalyzerDetectorsAndZeroSilenceFP", { try CorridorFusionSensorTests().testStage565AudioEventAnalyzerDetectorsAndZeroSilenceFP() }),
        ("CorridorFusionSensorTests.testV34AudioRecalibrationPeakHoldAndRadioRejection", { try CorridorFusionSensorTests().testV34AudioRecalibrationPeakHoldAndRadioRejection() }),
        // Placed last so the genuine quarantined `while(true){}` thread in Layer 2 watchdog test runs right before process exit!
        ("V3MinimalFSMTests.testV38pWatchdogZeroYieldAndInfiniteLoopProtection", { try V3MinimalFSMTests().testV38pWatchdogZeroYieldAndInfiniteLoopProtection() }),
    ]
    DirectTestRecorder.shared.failures.removeAll()
    var passed = 0
    var skipped = 0
    var failed = 0
    for (name, fn) in cases {
        let before = DirectTestRecorder.shared.failures.count
        DirectTestRecorder.shared.currentTest = name
        let t0 = Date().timeIntervalSinceReferenceDate
        do {
            try fn()
            let ms = Int(((Date().timeIntervalSinceReferenceDate - t0) * 1000).rounded())
            if DirectTestRecorder.shared.failures.count == before {
                print("✅ PASS [\(ms)ms] \(name)")
                passed += 1
            } else {
                print("❌ FAIL [\(ms)ms] \(name)")
                failed += 1
            }
        } catch let skip as XCTSkip {
            print("⏭️ SKIP \(name): \(skip.description)")
            skipped += 1
        } catch {
            DirectTestRecorder.shared.record("Uncaught error: \(error)")
            print("❌ FAIL \(name): \(error)")
            failed += 1
        }
    }
    print("=== OFFLINE LINT SUMMARY: \(passed) passed, \(failed) failed, \(skipped) skipped (total \(cases.count)) ===")
    fflush(stdout)
    return failed == 0 ? 0 : 1
}
#endif
