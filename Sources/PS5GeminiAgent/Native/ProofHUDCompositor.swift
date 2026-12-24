import CoreGraphics
import CoreText
import Foundation

/// Lightweight, Sendable snapshot of live AI perception, intent, and DualSense output
/// passed into `AITuningProofRecorder` so every saved `proof_*.mp4` composites
/// Gameplay + FSD Lane/Obstacle Boxes + DepthAnythingV2 Heatmap + 2D BEV Radar + Intent/Decision Telemetry
/// onto ONE unified 1280×720 screen (matching `lane_aim_depth_obstacles_proof.mp4`!).
public struct ProofCompositeOverlaySnapshot: @unchecked Sendable {
    public let depthHeatmap: CGImage?
    public let fsd: FSDPerceptionSnapshot
    public let detectedObjects: [DetectedSceneObject]
    public let depthAvailable: Bool
    public let depthOpenL: Double
    public let depthOpenC: Double
    public let depthOpenR: Double
    public let depthLatencyMs: Int
    public let depthFPS: Double
    public let yoloLatencyMs: Int
    public let videoFPS: Int
    public let purePursuitDetected: Bool
    public let purePursuitHeadingDeg: Double
    public let purePursuitArrowDeg: Double
    public let purePursuitCTE: Double
    public let gpsDistanceMeters: Double?
    public let wantedStars: Int
    public let cashCurrentUSD: Int
    public let cashStartUSD: Int
    public let cashTargetUSD: Int
    public let domainTag: String
    public let intentTag: String
    public let cleanPhase: String
    public let decisionSource: String
    public let vlmSummary: String
    public let lxNorm: Double
    public let lyNorm: Double
    public let rxNorm: Double
    public let r2: Int
    public let l2: Int
    public let activeButtonsText: String
    public let elapsedSec: Double
    public let waterPct: Double
    public let waterAheadHazard: Bool
    public let isInWater: Bool
    public let ladderDetected: Bool
    public let squareQTEActive: Bool
    public let squarePinkRatio: Double
    public let enableBEVFeedback: Bool
    public let depthBins15: [Double]

    public init(
        depthHeatmap: CGImage? = nil,
        fsd: FSDPerceptionSnapshot = .empty,
        detectedObjects: [DetectedSceneObject] = [],
        depthAvailable: Bool = false,
        depthOpenL: Double = 1.0,
        depthOpenC: Double = 1.0,
        depthOpenR: Double = 1.0,
        depthLatencyMs: Int = 0,
        depthFPS: Double = 0,
        yoloLatencyMs: Int = 0,
        videoFPS: Int = 0,
        purePursuitDetected: Bool = false,
        purePursuitHeadingDeg: Double = 0,
        purePursuitArrowDeg: Double = 0,
        purePursuitCTE: Double = 0,
        gpsDistanceMeters: Double? = nil,
        wantedStars: Int = 0,
        cashCurrentUSD: Int = -1,
        cashStartUSD: Int = -1,
        cashTargetUSD: Int = 1000,
        domainTag: String = "",
        intentTag: String = "",
        cleanPhase: String = "",
        decisionSource: String = "",
        vlmSummary: String = "",
        lxNorm: Double = 0,
        lyNorm: Double = 0,
        rxNorm: Double = 0,
        r2: Int = 0,
        l2: Int = 0,
        activeButtonsText: String = "",
        elapsedSec: Double = 0,
        waterPct: Double = 0,
        waterAheadHazard: Bool = false,
        isInWater: Bool = false,
        ladderDetected: Bool = false,
        squareQTEActive: Bool = false,
        squarePinkRatio: Double = 0,
        enableBEVFeedback: Bool = false,
        depthBins15: [Double] = []
    ) {
        self.depthHeatmap = depthHeatmap
        self.fsd = fsd
        self.detectedObjects = detectedObjects
        self.depthAvailable = depthAvailable
        self.depthOpenL = depthOpenL
        self.depthOpenC = depthOpenC
        self.depthOpenR = depthOpenR
        self.depthLatencyMs = depthLatencyMs
        self.depthFPS = depthFPS
        self.yoloLatencyMs = yoloLatencyMs
        self.videoFPS = videoFPS
        self.purePursuitDetected = purePursuitDetected
        self.purePursuitHeadingDeg = purePursuitHeadingDeg
        self.purePursuitArrowDeg = purePursuitArrowDeg
        self.purePursuitCTE = purePursuitCTE
        self.gpsDistanceMeters = gpsDistanceMeters
        self.wantedStars = wantedStars
        self.cashCurrentUSD = cashCurrentUSD
        self.cashStartUSD = cashStartUSD
        self.cashTargetUSD = cashTargetUSD
        self.domainTag = domainTag
        self.intentTag = intentTag
        self.cleanPhase = cleanPhase
        self.decisionSource = decisionSource
        self.vlmSummary = vlmSummary
        self.lxNorm = lxNorm
        self.lyNorm = lyNorm
        self.rxNorm = rxNorm
        self.r2 = r2
        self.l2 = l2
        self.activeButtonsText = activeButtonsText
        self.elapsedSec = elapsedSec
        self.waterPct = waterPct
        self.waterAheadHazard = waterAheadHazard
        self.isInWater = isInWater
        self.ladderDetected = ladderDetected
        self.squareQTEActive = squareQTEActive
        self.squarePinkRatio = squarePinkRatio
        self.enableBEVFeedback = enableBEVFeedback
        self.depthBins15 = depthBins15
    }
}

/// Renders the unified 1280×720 4-pane diagnostic composite directly into a CoreGraphics `CGContext`
/// (backed by an `AVAssetWriter` `CVPixelBuffer` at 30 FPS with <2ms CPU overhead).
public enum ProofHUDCompositor {
    public static let defaultWidth: Int = 1280
    public static let defaultHeight: Int = 720

    public static func render(
        into ctx: CGContext,
        width: Int,
        height: Int,
        gameplay: CGImage,
        overlay: ProofCompositeOverlaySnapshot?
    ) {
        let W = CGFloat(width)
        let H = CGFloat(height)

        guard let ov = overlay, width >= 960, height >= 540 else {
            ctx.interpolationQuality = .medium
            ctx.draw(gameplay, in: CGRect(x: 0, y: 0, width: W, height: H))
            return
        }

        // Flip to intuitive top-left origin (0,0) -> (W,H) so shapes & AppKit text match UI coordinates.
        ctx.saveGState()
        ctx.translateBy(x: 0, y: H)
        ctx.scaleBy(x: 1, y: -1)

        // 0. Dark slate canvas background
        ctx.setFillColor(rgba(0.067, 0.075, 0.094, 1.0))
        ctx.fill(CGRect(x: 0, y: 0, width: W, height: H))

        // Layout regions (proportional to 1280×720 exact `lane_aim_depth_obstacles_proof.mp4` grid)
        let sx = W / 1280.0
        let sy = H / 720.0
        let gameRect = CGRect(x: 0, y: 0, width: 920 * sx, height: 518 * sy)
        let depthTitleRect = CGRect(x: 924 * sx, y: 0, width: 356 * sx, height: 22 * sy)
        let depthRect = CGRect(x: 924 * sx, y: 22 * sy, width: 352 * sx, height: 198 * sy)
        let bevTitleRect = CGRect(x: 924 * sx, y: 224 * sy, width: 356 * sx, height: 22 * sy)
        let bevRect = CGRect(x: 924 * sx, y: 246 * sy, width: 352 * sx, height: 470 * sy)
        let teleRect = CGRect(x: 0, y: 520 * sy, width: 920 * sx, height: 200 * sy)

        // 1. Draw Main Gameplay Video (un-flip locally so CGImage is upright)
        drawImageUpright(gameplay, in: gameRect, ctx: ctx)

        // 2 & 3. Draw legacy FSD lane/obstacle boxes ONLY when BEV feedback is explicitly enabled!
        if ov.domainTag != "D1_MENU_MAP" && ov.enableBEVFeedback {
            drawLaneCorridor(ov.fsd, in: gameRect, ctx: ctx)
            drawObstaclesOnGameplay(ov, in: gameRect, ctx: ctx)
        }

        // 4. Top-Left Status Pill + Top-Right Cash/Stars/FPS Pill
        drawGameplayTopPills(ov, in: gameRect, ctx: ctx)

        // 5. Right-Top Pane: DepthAnythingV2 (ANE) + Residual Live Heatmap
        drawDepthHeatmapPane(ov, titleRect: depthTitleRect, mapRect: depthRect, ctx: ctx)

        // 6. Right-Bottom Pane: When BEV is OFF (default), render 15-Bin Vehicle-Width Depth Corridor + GPS Aim;
        //    only fall back to Legacy BEV Radar if BEV feedback is explicitly enabled!
        if ov.enableBEVFeedback {
            drawBEVRadarPane(ov, titleRect: bevTitleRect, radarRect: bevRect, ctx: ctx)
        } else {
            drawPureCorridorPane(ov, titleRect: bevTitleRect, paneRect: bevRect, ctx: ctx)
        }

        // 7. Bottom-Left Pane: Live Intent Chain, Decision Reason, S0 Controls & DualSense Gauges
        drawTelemetryPanel(ov, in: teleRect, ctx: ctx)

        // Subtle panel dividers
        ctx.setStrokeColor(rgba(0.24, 0.28, 0.35, 0.85))
        ctx.setLineWidth(1.5)
        ctx.move(to: CGPoint(x: 922 * sx, y: 0))
        ctx.addLine(to: CGPoint(x: 922 * sx, y: H))
        ctx.move(to: CGPoint(x: 0, y: 519 * sy))
        ctx.addLine(to: CGPoint(x: 922 * sx, y: 519 * sy))
        ctx.strokePath()

        ctx.restoreGState()
    }

    // MARK: - Pane 1 Overlays (Lane + Obstacles + Pills)

    private static func drawLaneCorridor(_ fsd: FSDPerceptionSnapshot, in rect: CGRect, ctx: CGContext) {
        let lane = fsd.lane
        guard lane.ysNorm.count >= 2,
              lane.leftX.count == lane.ysNorm.count,
              lane.rightX.count == lane.ysNorm.count else { return }

        let n = lane.ysNorm.count
        let ptsL: [CGPoint] = (0..<n).map { i in
            CGPoint(x: rect.minX + CGFloat(lane.leftX[i]) * rect.width,
                    y: rect.minY + CGFloat(lane.ysNorm[i]) * rect.height)
        }
        let ptsR: [CGPoint] = (0..<n).map { i in
            CGPoint(x: rect.minX + CGFloat(lane.rightX[i]) * rect.width,
                    y: rect.minY + CGFloat(lane.ysNorm[i]) * rect.height)
        }

        // Translucent green/cyan drivable lane fill
        ctx.saveGState()
        ctx.beginPath()
        ctx.move(to: ptsL[0])
        for p in ptsL.dropFirst() { ctx.addLine(to: p) }
        for p in ptsR.reversed() { ctx.addLine(to: p) }
        ctx.closePath()
        let isBlocked = fsd.s0.frontBlockScore >= 0.65 || fsd.s0.minCorridorDistM < 6.0
        ctx.setFillColor(isBlocked ? rgba(0.95, 0.25, 0.20, 0.16) : rgba(0.15, 0.90, 0.55, 0.16))
        ctx.fillPath()

        // Left & right lane boundary rails
        ctx.setLineWidth(2.6)
        ctx.setStrokeColor(laneEdgeColor(lane.leftType))
        ctx.beginPath()
        ctx.move(to: ptsL[0])
        for p in ptsL.dropFirst() { ctx.addLine(to: p) }
        ctx.strokePath()

        ctx.setStrokeColor(laneEdgeColor(lane.rightType))
        ctx.beginPath()
        ctx.move(to: ptsR[0])
        for p in ptsR.dropFirst() { ctx.addLine(to: p) }
        ctx.strokePath()

        // Safe obstacle-avoiding center trajectory
        if lane.safePathX.count == n {
            ctx.setStrokeColor(rgba(1.0, 0.92, 0.22, 0.92))
            ctx.setLineWidth(2.4)
            ctx.beginPath()
            for i in 0..<n {
                let p = CGPoint(x: rect.minX + CGFloat(lane.safePathX[i]) * rect.width,
                                y: rect.minY + CGFloat(lane.ysNorm[i]) * rect.height)
                if i == 0 { ctx.move(to: p) } else { ctx.addLine(to: p) }
            }
            ctx.strokePath()
        }

        // Lookahead AIM marker dot & text
        let aimPt = CGPoint(x: rect.minX + CGFloat(lane.laneAimX) * rect.width,
                            y: rect.minY + 0.56 * rect.height)
        ctx.setFillColor(rgba(0.25, 1.0, 0.35, 0.95))
        ctx.fillEllipse(in: CGRect(x: aimPt.x - 5, y: aimPt.y - 5, width: 10, height: 10))
        drawText(String(format: "AIM %+.2f", lane.laneAimOffset),
                 at: CGPoint(x: aimPt.x + 8, y: aimPt.y - 8),
                 size: 11, bold: true, color: rgba(0.45, 1.0, 0.45, 1.0),
                 bgColor: rgba(0, 0, 0, 0.55), ctx: ctx)
        ctx.restoreGState()
    }

    private static func drawObstaclesOnGameplay(_ ov: ProofCompositeOverlaySnapshot, in rect: CGRect, ctx: CGContext) {
        let obstacles = ov.fsd.obstacles
        if !obstacles.isEmpty {
            for obs in obstacles.prefix(8) {
                let col = threatColor(obs.threat)
                let box = CGRect(
                    x: rect.minX + CGFloat(obs.x1) * rect.width,
                    y: rect.minY + CGFloat(obs.y1) * rect.height,
                    width: max(4, CGFloat(obs.w) * rect.width),
                    height: max(4, CGFloat(obs.h) * rect.height)
                )
                let upperLabel = obs.label.uppercased()
                let isPerson = upperLabel.contains("PERSON") || upperLabel.contains("PEDESTRIAN") || upperLabel.contains("HUMAN")
                let isVehicle = !isPerson && (obs.source == "YOLO+DEPTH"
                    || ["CAR", "TRUCK", "BUS", "MOTORCYCLE", "VEHICLE", "VEHICLE/OBS"].contains(upperLabel))
                ctx.saveGState()
                if isPerson {
                    // Pedestrians / Cops: distinct amber/magenta box so they are NEVER mislabeled as [CAR BOX]!
                    let pedCol = obs.threat == "RED" ? rgba(1.0, 0.25, 0.55, 0.96) : rgba(1.0, 0.78, 0.20, 0.94)
                    ctx.setFillColor(pedCol.copy(alpha: 0.14) ?? pedCol)
                    ctx.fill(box)
                    ctx.setStrokeColor(pedCol)
                    ctx.setLineWidth(2.2)
                    ctx.stroke(box)
                } else if isVehicle {
                    // Vehicles: crisp solid-bordered bounding box + corner brackets!
                    let vehCol = obs.threat == "RED" ? col : rgba(0.20, 0.92, 0.96, 0.95)
                    ctx.setFillColor(vehCol.copy(alpha: 0.14) ?? vehCol)
                    ctx.fill(box)
                    ctx.setStrokeColor(vehCol)
                    ctx.setLineWidth(2.4)
                    ctx.stroke(box)
                    // Corner tick accents so vehicles stand out visually as rectangular boxes
                    let corner: CGFloat = min(10, min(box.width, box.height) * 0.28)
                    ctx.setStrokeColor(rgba(1, 1, 1, 0.92))
                    ctx.setLineWidth(2.0)
                    ctx.move(to: CGPoint(x: box.minX, y: box.minY + corner))
                    ctx.addLine(to: CGPoint(x: box.minX, y: box.minY))
                    ctx.addLine(to: CGPoint(x: box.minX + corner, y: box.minY))
                    ctx.move(to: CGPoint(x: box.maxX - corner, y: box.minY))
                    ctx.addLine(to: CGPoint(x: box.maxX, y: box.minY))
                    ctx.addLine(to: CGPoint(x: box.maxX, y: box.minY + corner))
                    ctx.move(to: CGPoint(x: box.minX, y: box.maxY - corner))
                    ctx.addLine(to: CGPoint(x: box.minX, y: box.maxY))
                    ctx.addLine(to: CGPoint(x: box.minX + corner, y: box.maxY))
                    ctx.move(to: CGPoint(x: box.maxX - corner, y: box.maxY))
                    ctx.addLine(to: CGPoint(x: box.maxX, y: box.maxY))
                    ctx.addLine(to: CGPoint(x: box.maxX, y: box.maxY - corner))
                    ctx.strokePath()
                } else if obs.contour.count >= 3 {
                    // Walls / Pillars / Structural obstacles: draw EXACT polygon contour shape!
                    ctx.beginPath()
                    for (idx, pt) in obs.contour.enumerated() where pt.count >= 2 {
                        let p = CGPoint(x: rect.minX + CGFloat(pt[0]) * rect.width,
                                        y: rect.minY + CGFloat(pt[1]) * rect.height)
                        if idx == 0 { ctx.move(to: p) } else { ctx.addLine(to: p) }
                    }
                    ctx.closePath()
                    ctx.setFillColor(col.copy(alpha: 0.26) ?? col)
                    ctx.fillPath()

                    ctx.beginPath()
                    for (idx, pt) in obs.contour.enumerated() where pt.count >= 2 {
                        let p = CGPoint(x: rect.minX + CGFloat(pt[0]) * rect.width,
                                        y: rect.minY + CGFloat(pt[1]) * rect.height)
                        if idx == 0 { ctx.move(to: p) } else { ctx.addLine(to: p) }
                    }
                    ctx.closePath()
                    ctx.setStrokeColor(col)
                    ctx.setLineWidth(2.6)
                    ctx.strokePath()
                } else {
                    // Flat wall fallback: distinct hatched polygon silhouette
                    ctx.setFillColor(col.copy(alpha: 0.22) ?? col)
                    ctx.fill(box)
                    ctx.setStrokeColor(col)
                    ctx.setLineWidth(2.2)
                    ctx.stroke(box)
                    ctx.setStrokeColor(col.copy(alpha: 0.45) ?? col)
                    ctx.setLineWidth(1.0)
                    var hx = box.minX + 12
                    while hx < box.maxX {
                        ctx.move(to: CGPoint(x: hx, y: box.minY))
                        ctx.addLine(to: CGPoint(x: max(box.minX, hx - box.height * 0.4), y: box.maxY))
                        hx += 18
                    }
                    ctx.strokePath()
                }
                ctx.restoreGState()

                let srcTag = isPerson ? "[PERSON]" : (isVehicle ? "[CAR BOX]" : "[WALL SHAPE]")
                let ttcStr = obs.ttcSeconds.map { $0 < 8.0 ? String(format: " TTC:%.1fs", $0) : "" } ?? ""
                let tag = String(format: "%@ %.1fm %@%@", obs.label, obs.distM, srcTag, ttcStr)
                let labelY = max(rect.minY + 28, box.minY - 15)
                drawText(tag,
                         at: CGPoint(x: max(rect.minX + 4, min(rect.maxX - 180, box.minX)), y: labelY),
                         size: 10, bold: true, color: rgba(1, 1, 1, 1),
                         bgColor: rgba(0.05, 0.06, 0.09, 0.80), borderColor: col, ctx: ctx)
            }
        } else {
            // On-foot or no FSD obstacles yet: render raw YOLO vehicle / person detections so target car lock is visible!
            for obj in ov.detectedObjects.prefix(8) {
                let isVeh = ["car", "truck", "bus", "motorcycle"].contains(obj.label.lowercased())
                let col = isVeh ? rgba(0.20, 0.92, 0.85, 0.95) : rgba(0.95, 0.75, 0.25, 0.85)
                let box = CGRect(
                    x: rect.minX + CGFloat(obj.x) * rect.width,
                    y: rect.minY + CGFloat(obj.y) * rect.height,
                    width: max(4, CGFloat(obj.w) * rect.width),
                    height: max(4, CGFloat(obj.h) * rect.height)
                )
                ctx.saveGState()
                ctx.setStrokeColor(col)
                ctx.setLineWidth(2.2)
                ctx.stroke(box)
                ctx.restoreGState()
                let tag = String(format: "%@ w=%d%% %@ (%d%%)", obj.label.uppercased(), Int(obj.w * 100), obj.distanceTag, obj.depthOpenPct)
                drawText(tag,
                         at: CGPoint(x: max(rect.minX + 4, min(rect.maxX - 150, box.minX)), y: max(rect.minY + 28, box.minY - 15)),
                         size: 10, bold: true, color: rgba(1, 1, 1, 1),
                         bgColor: rgba(0.05, 0.06, 0.09, 0.75), borderColor: col, ctx: ctx)
            }
        }

        // Pulsing Center Alert Banners for □ Struggle QTE / In-Water / Ladder Awareness
        var alertY = rect.minY + 34
        if ov.squareQTEActive {
            drawText(String(format: "🥊 [QTE] 搶車/警察掙脫 □ 連按中！(15Hz・□訊號=%.1f%%)", ov.squarePinkRatio * 100.0),
                     at: CGPoint(x: rect.midX - 185, y: alertY),
                     size: 12.5, bold: true, color: rgba(1, 1, 1, 1),
                     bgColor: rgba(0.85, 0.10, 0.55, 0.92), borderColor: rgba(1, 0.8, 0.95, 1), ctx: ctx)
            alertY += 24
        }
        if ov.isInWater {
            drawText(String(format: "🌊 [水域狀態] 在水裡！(水=%.0f%%) → 游泳靠岸＋按 □ 爬梯/上岸", ov.waterPct * 100.0),
                     at: CGPoint(x: rect.midX - 190, y: alertY),
                     size: 12, bold: true, color: rgba(1, 1, 1, 1),
                     bgColor: rgba(0.05, 0.45, 0.88, 0.92), borderColor: rgba(0.45, 0.95, 1.0, 1.0), ctx: ctx)
            alertY += 24
        } else if ov.waterAheadHazard {
            drawText(String(format: "⚠️ [水域警戒] 前方水體/運河 (水=%.0f%%) → 提前轉向陸地避水", ov.waterPct * 100.0),
                     at: CGPoint(x: rect.midX - 185, y: alertY),
                     size: 11.5, bold: true, color: rgba(1, 0.96, 0.75, 1),
                     bgColor: rgba(0.65, 0.35, 0.05, 0.88), borderColor: rgba(1, 0.78, 0.25, 1), ctx: ctx)
            alertY += 24
        }
        if ov.ladderDetected {
            drawText("🪜 [梯子偵測] 障礙物牆面偵測到梯子/攀爬點",
                     at: CGPoint(x: rect.minX + 8, y: alertY),
                     size: 11, bold: true, color: rgba(1, 0.95, 0.70, 1),
                     bgColor: rgba(0.18, 0.14, 0.04, 0.85), borderColor: rgba(0.98, 0.78, 0.22, 0.95), ctx: ctx)
        }
    }

    private static func drawGameplayTopPills(_ ov: ProofCompositeOverlaySnapshot, in rect: CGRect, ctx: CGContext) {
        let lane = ov.fsd.lane
        let s0 = ov.fsd.s0
        let leftPill = String(
            format: "LANE: L=%@ R=%@ | W=%.1fm | CONF=%d%% | CAP=%d%%",
            lane.leftType, lane.rightType, lane.laneWidthM,
            Int((lane.laneConfidence * 100).rounded()),
            Int((s0.safeSpeedCap * 100).rounded())
        )
        drawText(leftPill,
                 at: CGPoint(x: rect.minX + 8, y: rect.minY + 6),
                 size: 10.5, bold: true, color: rgba(0.96, 0.97, 0.99, 1.0),
                 bgColor: rgba(0.05, 0.06, 0.09, 0.80),
                 borderColor: s0.safeSpeedCap < 0.5 ? rgba(0.98, 0.35, 0.30, 0.9) : rgba(0.30, 0.85, 0.65, 0.75),
                 ctx: ctx)

        let starStr = ov.wantedStars > 0 ? String(repeating: "★", count: min(5, ov.wantedStars)) : "0★"
        let cashStr: String
        if ov.cashCurrentUSD >= 0 {
            let delta = ov.cashStartUSD >= 0 ? (ov.cashCurrentUSD - ov.cashStartUSD) : 0
            cashStr = String(format: "$%d (%@%d/$%d)", ov.cashCurrentUSD, delta >= 0 ? "+" : "", delta, ov.cashTargetUSD)
        } else {
            cashStr = "$---"
        }
        let rightPill = String(format: "%@ | %@ | %dFPS | D:%dms", starStr, cashStr, ov.videoFPS, ov.depthLatencyMs)
        drawText(rightPill,
                 at: CGPoint(x: rect.maxX - 275, y: rect.minY + 6),
                 size: 10.5, bold: true,
                 color: ov.wantedStars > 0 ? rgba(1.0, 0.45, 0.45, 1.0) : rgba(0.55, 1.0, 0.72, 1.0),
                 bgColor: rgba(0.05, 0.06, 0.09, 0.82),
                 borderColor: ov.wantedStars > 0 ? rgba(1.0, 0.3, 0.3, 0.9) : rgba(0.30, 0.70, 0.95, 0.75),
                 ctx: ctx)
    }

    // MARK: - Pane 2: DepthAnythingV2 (ANE) + Residual Heatmap

    private static func drawDepthHeatmapPane(_ ov: ProofCompositeOverlaySnapshot, titleRect: CGRect, mapRect: CGRect, ctx: CGContext) {
        drawText(String(format: "DepthAnythingV2 (ANE) • %.0f FPS (%dms)", ov.depthFPS, ov.depthLatencyMs),
                 at: CGPoint(x: titleRect.minX + 4, y: titleRect.minY + 4),
                 size: 11, bold: true, color: rgba(0.75, 0.82, 0.98, 1.0), ctx: ctx)

        ctx.saveGState()
        ctx.setFillColor(rgba(0.09, 0.07, 0.14, 1.0))
        ctx.fill(mapRect)
        if let hm = ov.depthHeatmap {
            drawImageUpright(hm, in: mapRect, ctx: ctx)
        } else {
            drawText("Depth Heatmap Warming Up...",
                     at: CGPoint(x: mapRect.minX + 68, y: mapRect.midY - 8),
                     size: 11, bold: false, color: rgba(0.6, 0.65, 0.75, 0.9), ctx: ctx)
        }

        // Overlay wall polygon contours & vehicle boxes on the depth heatmap (just like `lane_aim_depth_obstacles_proof.mp4`!)
        for obs in ov.fsd.obstacles.prefix(6) {
            if obs.contour.count >= 3 {
                ctx.beginPath()
                for (idx, pt) in obs.contour.enumerated() where pt.count >= 2 {
                    let p = CGPoint(x: mapRect.minX + CGFloat(pt[0]) * mapRect.width,
                                    y: mapRect.minY + CGFloat(pt[1]) * mapRect.height)
                    if idx == 0 { ctx.move(to: p) } else { ctx.addLine(to: p) }
                }
                ctx.closePath()
                ctx.setStrokeColor(rgba(1, 1, 1, 0.95))
                ctx.setLineWidth(1.6)
                ctx.strokePath()
            } else {
                let b = CGRect(
                    x: mapRect.minX + CGFloat(obs.x1) * mapRect.width,
                    y: mapRect.minY + CGFloat(obs.y1) * mapRect.height,
                    width: max(3, CGFloat(obs.w) * mapRect.width),
                    height: max(3, CGFloat(obs.h) * mapRect.height)
                )
                ctx.setStrokeColor(rgba(0.35, 0.96, 1.0, 0.92))
                ctx.setLineWidth(1.5)
                ctx.stroke(b)
            }
        }

        // 3-Sector L / C / R openness strip at bottom of Depth pane
        let barH: CGFloat = 18
        let barY = mapRect.maxY - barH
        ctx.setFillColor(rgba(0, 0, 0, 0.68))
        ctx.fill(CGRect(x: mapRect.minX, y: barY, width: mapRect.width, height: barH))
        let lcr = String(format: "DEPTH OPEN  L:%d%%   C:%d%%   R:%d%%",
                         Int((ov.depthOpenL * 100).rounded()),
                         Int((ov.depthOpenC * 100).rounded()),
                         Int((ov.depthOpenR * 100).rounded()))
        drawText(lcr,
                 at: CGPoint(x: mapRect.minX + 10, y: barY + 2),
                 size: 10.5, bold: true, color: rgba(0.95, 0.95, 0.98, 1.0), ctx: ctx)
        ctx.restoreGState()
    }

    // MARK: - Pane 3: 2D BEV Corridor, GPS Route & Obstacle Radar

    private static func drawBEVRadarPane(_ ov: ProofCompositeOverlaySnapshot, titleRect: CGRect, radarRect: CGRect, ctx: CGContext) {
        drawText("2D BEV CORRIDOR & OBSTACLE RADAR",
                 at: CGPoint(x: titleRect.minX + 4, y: titleRect.minY + 4),
                 size: 11, bold: true, color: rgba(0.95, 0.85, 0.55, 1.0), ctx: ctx)

        ctx.saveGState()
        ctx.setFillColor(rgba(0.08, 0.09, 0.12, 1.0))
        ctx.fill(radarRect)
        ctx.clip(to: radarRect)

        let egoX = radarRect.midX
        let egoY = radarRect.maxY - 38
        let pxPerMeterY = (radarRect.height - 64) / 32.0   // 0..32m forward
        let pxPerMeterX = (radarRect.width * 0.46) / 14.0  // -14m..+14m lateral

        // Curved range arcs: 8m RED, 16m ORANGE, 28m YELLOW
        let arcs: [(Double, CGColor, String)] = [
            (8.0, rgba(0.92, 0.25, 0.22, 0.55), "8m"),
            (16.0, rgba(0.98, 0.60, 0.18, 0.45), "16m"),
            (28.0, rgba(0.95, 0.88, 0.25, 0.35), "28m")
        ]
        for (rM, col, lbl) in arcs {
            let rPx = CGFloat(rM) * pxPerMeterY
            ctx.setStrokeColor(col)
            ctx.setLineWidth(1.1)
            ctx.beginPath()
            ctx.addArc(center: CGPoint(x: egoX, y: egoY), radius: rPx, startAngle: .pi * 1.15, endAngle: .pi * 1.85, clockwise: false)
            ctx.strokePath()
            drawText(lbl, at: CGPoint(x: radarRect.maxX - 30, y: egoY - rPx - 6), size: 9.5, bold: true, color: col, ctx: ctx)
        }

        // Projected drivable ego corridor (2.8m wide, curved by steer `lxNorm`)
        let halfW = CGFloat(max(1.2, min(2.4, ov.fsd.lane.laneWidthM * 0.5))) * pxPerMeterX
        let steerCurve = CGFloat(ov.lxNorm) * 4.5 * pxPerMeterX
        ctx.beginPath()
        ctx.move(to: CGPoint(x: egoX - halfW, y: egoY))
        ctx.addQuadCurve(to: CGPoint(x: egoX - halfW + steerCurve, y: egoY - 26 * pxPerMeterY),
                         control: CGPoint(x: egoX - halfW + steerCurve * 0.35, y: egoY - 13 * pxPerMeterY))
        ctx.addLine(to: CGPoint(x: egoX + halfW + steerCurve, y: egoY - 26 * pxPerMeterY))
        ctx.addQuadCurve(to: CGPoint(x: egoX + halfW, y: egoY),
                         control: CGPoint(x: egoX + halfW + steerCurve * 0.35, y: egoY - 13 * pxPerMeterY))
        ctx.closePath()
        ctx.setFillColor(rgba(0.20, 0.88, 0.42, 0.16))
        ctx.fillPath()
        ctx.setStrokeColor(rgba(0.28, 0.96, 0.48, 0.85))
        ctx.setLineWidth(1.8)
        ctx.strokePath()

        // Cyan GPS PurePursuit target vector (from minimap route!)
        if ov.purePursuitDetected {
            let rad = CGFloat(ov.purePursuitHeadingDeg) * .pi / 180.0
            let len: CGFloat = 22.0 * pxPerMeterY
            let endPt = CGPoint(x: egoX + sin(rad) * len * 0.72, y: egoY - cos(rad) * len)
            ctx.setStrokeColor(rgba(0.18, 0.94, 0.96, 0.92))
            ctx.setLineWidth(2.6)
            ctx.beginPath()
            ctx.move(to: CGPoint(x: egoX, y: egoY))
            ctx.addLine(to: endPt)
            ctx.strokePath()
            ctx.setFillColor(rgba(0.18, 0.94, 0.96, 1.0))
            ctx.fillEllipse(in: CGRect(x: endPt.x - 4, y: endPt.y - 4, width: 8, height: 8))
            drawText(String(format: "GPS %+.0f°", ov.purePursuitHeadingDeg),
                     at: CGPoint(x: max(radarRect.minX + 6, min(radarRect.maxX - 70, endPt.x + 6)),
                                 y: max(radarRect.minY + 6, endPt.y - 6)),
                     size: 9.5, bold: true, color: rgba(0.25, 0.96, 0.98, 1.0), ctx: ctx)
        }

        // Blue water hazard / in-water overlay zone in 2D BEV Radar!
        if ov.isInWater {
            ctx.setFillColor(rgba(0.06, 0.45, 0.85, 0.34))
            ctx.fill(radarRect)
            drawText("🌊 WATER (IN WATER)",
                     at: CGPoint(x: radarRect.minX + 10, y: radarRect.minY + 8),
                     size: 10, bold: true, color: rgba(0.45, 0.96, 1.0, 1.0), ctx: ctx)
        } else if ov.waterAheadHazard || ov.waterPct >= 0.18 {
            let waterBand = CGRect(x: radarRect.minX, y: radarRect.minY, width: radarRect.width, height: radarRect.height * 0.38)
            ctx.setFillColor(rgba(0.08, 0.48, 0.88, 0.28))
            ctx.fill(waterBand)
            drawText(String(format: "💧 WATER AHEAD %.0f%%", ov.waterPct * 100),
                     at: CGPoint(x: radarRect.minX + 10, y: radarRect.minY + 8),
                     size: 9.5, bold: true, color: rgba(0.45, 0.92, 1.0, 0.95), ctx: ctx)
        }

        // Plot metric BEV obstacles with distinct modeling:
        // - Vehicles: solid filled car box + white headlight strip (+ interactive △ ring when on-foot!)
        // - Walls/Barriers: wide structural barrier segment (+ yellow 🪜 marker if ladder detected!)
        let plotted: [(label: String, latM: Double, distM: Double, widthM: Double, threat: String, isVehicle: Bool)] = {
            if !ov.fsd.bevMemory.obstacles.isEmpty {
                return ov.fsd.bevMemory.obstacles.prefix(10).map { tr in
                    let isVeh = tr.source == "YOLO+DEPTH" || ["CAR", "TRUCK", "BUS", "MOTORCYCLE", "VEHICLE", "VEHICLE/OBS"].contains(tr.label.uppercased())
                    return (tr.label, tr.lateralM, tr.distM, tr.widthM, tr.threat, isVeh)
                }
            }
            return ov.fsd.obstacles.prefix(10).map { ob in
                let isVeh = ob.source == "YOLO+DEPTH" || ["CAR", "TRUCK", "BUS", "MOTORCYCLE", "VEHICLE", "VEHICLE/OBS"].contains(ob.label.uppercased())
                return (ob.label, ob.lateralM, ob.distM, ob.widthM, ob.threat, isVeh)
            }
        }()
        for ob in plotted {
            guard ob.distM >= -2.0 && ob.distM <= 32.0 else { continue }
            let bx = egoX + CGFloat(ob.latM) * pxPerMeterX
            let by = egoY - CGFloat(ob.distM) * pxPerMeterY
            let bw = max(14, min(84, CGFloat(max(0.9, ob.widthM)) * pxPerMeterX))
            let col = threatColor(ob.threat)
            if ob.isVehicle {
                let bh: CGFloat = 18
                let obRect = CGRect(x: bx - bw * 0.5, y: by - bh * 0.5, width: bw, height: bh)
                let vehCol = ob.threat == "RED" ? col : rgba(0.20, 0.88, 0.95, 0.88)
                ctx.setFillColor(vehCol.copy(alpha: 0.82) ?? vehCol)
                ctx.fill(obRect)
                ctx.setStrokeColor(rgba(1, 1, 1, 0.95))
                ctx.setLineWidth(1.3)
                ctx.stroke(obRect)
                // Interactive target halo when on-foot (`find_car`) and close enough to board!
                if ov.cleanPhase == "find_car" && ob.distM <= 14.0 {
                    ctx.setStrokeColor(rgba(0.35, 1.0, 0.55, 0.95))
                    ctx.setLineWidth(1.5)
                    ctx.strokeEllipse(in: obRect.insetBy(dx: -6, dy: -6))
                }
                let lbl = String(format: "🚗 %@ %.0fm", ob.label, ob.distM)
                drawText(lbl,
                         at: CGPoint(x: max(radarRect.minX + 4, min(radarRect.maxX - 88, obRect.minX)), y: obRect.minY - 13),
                         size: 9.0, bold: true, color: rgba(0.85, 0.98, 1.0, 0.98), ctx: ctx)
            } else {
                // Wall / Pillar / Barrier structural segment
                let bh: CGFloat = 8
                let obRect = CGRect(x: bx - bw * 0.5, y: by - bh * 0.5, width: bw, height: bh)
                ctx.setFillColor(col.copy(alpha: 0.35) ?? col)
                ctx.fill(obRect)
                ctx.setStrokeColor(col)
                ctx.setLineWidth(2.2)
                ctx.stroke(obRect)
                let ladderSuffix = ov.ladderDetected ? " 🪜" : ""
                let lbl = String(format: "%@ %.0fm%@", ob.label, ob.distM, ladderSuffix)
                drawText(lbl,
                         at: CGPoint(x: max(radarRect.minX + 4, min(radarRect.maxX - 88, obRect.minX)), y: obRect.minY - 13),
                         size: 9.0, bold: true, color: rgba(1.0, 0.88, 0.72, 0.96), ctx: ctx)
            }
        }

        // Ego vehicle box at bottom center
        let egoBox = CGRect(x: egoX - 14, y: egoY - 10, width: 28, height: 22)
        ctx.setFillColor(rgba(0.18, 0.85, 0.42, 0.92))
        ctx.fill(egoBox)
        ctx.setStrokeColor(rgba(1, 1, 1, 0.95))
        ctx.setLineWidth(1.4)
        ctx.stroke(egoBox)
        drawText("EGO", at: CGPoint(x: egoX - 11, y: egoY - 5), size: 9, bold: true, color: rgba(0.03, 0.08, 0.04, 1.0), ctx: ctx)

        // Legend strip at bottom of BEV
        drawText("RED<8m ORG<16m YEL<28m | Cyan:GPS Fill:YOLO Box:Depth",
                 at: CGPoint(x: radarRect.minX + 6, y: radarRect.maxY - 15),
                 size: 8.8, bold: false, color: rgba(0.70, 0.74, 0.80, 0.9), ctx: ctx)
        ctx.restoreGState()
    }

    // MARK: - Pane 4: Bottom-Left Intent, Decision & DualSense Telemetry

    private static func drawTelemetryPanel(_ ov: ProofCompositeOverlaySnapshot, in rect: CGRect, ctx: CGContext) {
        ctx.saveGState()
        ctx.setFillColor(rgba(0.082, 0.090, 0.114, 1.0))
        ctx.fill(rect)

        let x0 = rect.minX + 12
        var y = rect.minY + 8

        // Row 1: Intent Chain + Phase + GPS + Elapsed
        let gpsStr = ov.gpsDistanceMeters.map { $0 > 0 ? String(format: "GPS: %.0fm (%.2f mi)", $0, $0 / 1609.34) : "GPS: --" } ?? "GPS: --"
        let row1 = String(format: "意圖鏈: [%@ / %@]  •  Phase: %@  •  %@  •  t=%.1fs",
                          ov.domainTag.isEmpty ? "-" : ov.domainTag,
                          ov.intentTag.isEmpty ? "-" : ov.intentTag,
                          ov.cleanPhase.isEmpty ? "-" : ov.cleanPhase,
                          gpsStr,
                          ov.elapsedSec)
        drawText(row1, at: CGPoint(x: x0, y: y), size: 12, bold: true, color: rgba(0.98, 0.84, 0.40, 1.0), ctx: ctx)
        y += 24

        // Row 2: Exact Live Decision Reason (Traditional Chinese)
        let decClipped = String(ov.decisionSource.prefix(74))
        drawText("決策判斷: \(decClipped)", at: CGPoint(x: x0, y: y), size: 12.5, bold: true, color: rgba(0.45, 0.96, 1.0, 1.0), ctx: ctx)
        y += 26

        // Row 3: FSD Lane Aim + Depth + BEV Metrics
        let s0 = ov.fsd.s0
        let bevInfo = ov.purePursuitDetected
            ? String(format: "BEV Hdg=%+.0f° Arrow=%+.0f° CTE=%+.1fm", ov.purePursuitHeadingDeg, ov.purePursuitArrowDeg, ov.purePursuitCTE)
            : "BEV GPS=未偵測"
        let row3 = String(
            format: "LaneAim: %+.2f | ObsShift: %+.2f -> RoadOff: %+.2f | MinObs: %.1fm | %@",
            s0.laneAimOffset, s0.obsAvoidShift, s0.roadCenterOffset, s0.minCorridorDistM, bevInfo
        )
        drawText(row3, at: CGPoint(x: x0, y: y), size: 11.5, bold: false, color: rgba(0.84, 0.90, 0.96, 1.0), ctx: ctx)
        y += 24

        // Row 4: DualSense Live Output + Visual Steer/R2/L2 Bars
        let r2Pct = Int((Double(ov.r2) / 255.0 * 100.0).rounded())
        let l2Pct = Int((Double(ov.l2) / 255.0 * 100.0).rounded())
        let row4 = String(
            format: "DualSense: LX=%+.2f LY=%+.2f RX=%+.2f | R2=%d(%d%%) L2=%d(%d%%) | BTN=[%@]",
            ov.lxNorm, ov.lyNorm, ov.rxNorm, ov.r2, r2Pct, ov.l2, l2Pct,
            ov.activeButtonsText.isEmpty ? "none" : ov.activeButtonsText
        )
        drawText(row4, at: CGPoint(x: x0, y: y), size: 11.5, bold: true, color: rgba(0.55, 1.0, 0.65, 1.0), ctx: ctx)
        y += 24

        // Visual Gauge Bars (STEER, R2, L2)
        drawGaugeRow(lxNorm: ov.lxNorm, r2: ov.r2, l2: ov.l2, x: x0, y: y, ctx: ctx)
        y += 24

        // Row 5: Obstacles + Water/Ladder/QTE Environment Flags
        let obsNames = ov.fsd.obstacles.prefix(3).map { String(format: "%@(%.1fm)", $0.label, $0.distM) }.joined(separator: ", ")
        let waterFlag = ov.isInWater ? "🌊在水裡" : (ov.waterAheadHazard ? String(format: "⚠️前方水域%.0f%%", ov.waterPct * 100) : String(format: "💧陸地(水%.0f%%)", ov.waterPct * 100))
        let ladderFlag = ov.ladderDetected ? " | 🪜梯子" : ""
        let qteFlag = ov.squareQTEActive ? " | 🥊□QTE" : ""
        let obsLine = "\(waterFlag)\(ladderFlag)\(qteFlag) | 障礙: \(obsNames.isEmpty ? "無" : obsNames)"
        drawText(obsLine, at: CGPoint(x: x0, y: y), size: 11, bold: false, color: rgba(0.95, 0.76, 0.48, 1.0), ctx: ctx)
        y += 22

        // Row 6: Latest VLM Scene Caption
        let vlmClipped = String(ov.vlmSummary.replacingOccurrences(of: "\n", with: " ").prefix(82))
        drawText("VLM 視覺: \(vlmClipped.isEmpty ? "-" : vlmClipped)", at: CGPoint(x: x0, y: y), size: 10.5, bold: false, color: rgba(0.72, 0.78, 0.86, 0.95), ctx: ctx)

        ctx.restoreGState()
    }

    private static func drawGaugeRow(lxNorm: Double, r2: Int, l2: Int, x: CGFloat, y: CGFloat, ctx: CGContext) {
        // 1) STEER bidirectional bar
        drawText("STEER", at: CGPoint(x: x, y: y + 1), size: 9.5, bold: true, color: rgba(0.75, 0.80, 0.88, 1.0), ctx: ctx)
        let sBar = CGRect(x: x + 44, y: y + 2, width: 160, height: 12)
        ctx.setFillColor(rgba(0.16, 0.18, 0.23, 1.0))
        ctx.fill(sBar)
        let midX = sBar.midX
        let clampedLX = max(-1.0, min(1.0, lxNorm))
        let fillW = CGFloat(abs(clampedLX)) * (sBar.width * 0.5)
        let fillX = clampedLX >= 0 ? midX : (midX - fillW)
        ctx.setFillColor(rgba(0.28, 0.82, 1.0, 0.92))
        ctx.fill(CGRect(x: fillX, y: sBar.minY, width: fillW, height: sBar.height))
        ctx.setStrokeColor(rgba(1, 1, 1, 0.6))
        ctx.setLineWidth(1.0)
        ctx.move(to: CGPoint(x: midX, y: sBar.minY))
        ctx.addLine(to: CGPoint(x: midX, y: sBar.maxY))
        ctx.strokePath()

        // 2) R2 throttle bar
        let r2X = x + 226
        drawText("R2", at: CGPoint(x: r2X, y: y + 1), size: 9.5, bold: true, color: rgba(0.45, 1.0, 0.60, 1.0), ctx: ctx)
        let r2Bar = CGRect(x: r2X + 24, y: y + 2, width: 140, height: 12)
        ctx.setFillColor(rgba(0.16, 0.18, 0.23, 1.0))
        ctx.fill(r2Bar)
        ctx.setFillColor(rgba(0.22, 0.90, 0.45, 0.92))
        ctx.fill(CGRect(x: r2Bar.minX, y: r2Bar.minY, width: r2Bar.width * CGFloat(max(0, min(255, r2))) / 255.0, height: r2Bar.height))

        // 3) L2 brake/reverse bar
        let l2X = x + 408
        drawText("L2", at: CGPoint(x: l2X, y: y + 1), size: 9.5, bold: true, color: rgba(1.0, 0.48, 0.45, 1.0), ctx: ctx)
        let l2Bar = CGRect(x: l2X + 24, y: y + 2, width: 140, height: 12)
        ctx.setFillColor(rgba(0.16, 0.18, 0.23, 1.0))
        ctx.fill(l2Bar)
        ctx.setFillColor(rgba(0.96, 0.30, 0.28, 0.92))
        ctx.fill(CGRect(x: l2Bar.minX, y: l2Bar.minY, width: l2Bar.width * CGFloat(max(0, min(255, l2))) / 255.0, height: l2Bar.height))
    }

    // MARK: - Helpers

    // MARK: - Pane 6 (Default when BEV OFF): 15-Bin Vehicle-Width Depth Corridor + GPS Route + Tail Lock

    private static func drawPureCorridorPane(
        _ ov: ProofCompositeOverlaySnapshot,
        titleRect: CGRect,
        paneRect: CGRect,
        ctx: CGContext
    ) {
        ctx.saveGState()
        // Header bar
        ctx.setFillColor(rgba(0.08, 0.14, 0.22, 1.0))
        ctx.fill(titleRect)
        drawText("15-BIN VEHICLE-WIDTH DEPTH CORRIDOR (BEV OFF)",
                 at: CGPoint(x: titleRect.minX + 6, y: titleRect.minY + 4),
                 size: 10, bold: true, color: rgba(0.25, 0.92, 1.0, 1.0), ctx: ctx)

        // Pane background
        ctx.setFillColor(rgba(0.045, 0.065, 0.10, 1.0))
        ctx.fill(paneRect)
        ctx.setStrokeColor(rgba(0.22, 0.72, 0.90, 0.45))
        ctx.setLineWidth(1.0)
        ctx.stroke(paneRect.insetBy(dx: 0.5, dy: 0.5))

        // 1. Top 62%: 15-Bin Raw Depth (ghost) + 3-Bin Vehicle-Width Corridor Bars + Envelope + GPS Line
        let rawBins: [Double] = ov.depthBins15.count == 15
            ? ov.depthBins15
            : (0..<15).map { b in
                let u = Double(b) / 14.0
                return u < 0.5
                    ? (ov.depthOpenL * (1.0 - u * 2.0) + ov.depthOpenC * (u * 2.0))
                    : (ov.depthOpenC * (1.0 - (u - 0.5) * 2.0) + ov.depthOpenR * ((u - 0.5) * 2.0))
            }
        let corrBins = CleanSellCarController.computeVehicleCorridor15(rawBins: rawBins)
        let frontCenterCorr = min(corrBins[6], min(corrBins[7], corrBins[8]))
        let routeNorm = ov.purePursuitDetected ? max(-0.88, min(0.88, ov.purePursuitHeadingDeg / 48.0)) : 0.0
        let baseLambda: Double = ov.purePursuitDetected ? 0.52 : 0.22
        let lambdaRoute: Double = (frontCenterCorr < 0.36) ? min(baseLambda, 0.20) : baseLambda

        var bestIdx = 7
        var bestScore = -1e9
        for i in 0..<15 {
            let u = -0.88 + Double(i) * (1.76 / 14.0)
            let open = corrBins[i]
            let pen: Double = open < 0.32 ? -0.85 : (open < 0.44 ? -0.35 * (0.44 - open) / 0.12 : 0.0)
            let sc = open + pen - lambdaRoute * abs(u - routeNorm)
            if sc > bestScore { bestScore = sc; bestIdx = i }
        }

        let plotX = paneRect.minX + 14
        let plotW = paneRect.width - 28
        let plotTop = paneRect.minY + 26
        let plotH = paneRect.height * 0.50
        let plotBot = plotTop + plotH

        // Horizontal reference lines (32% hard vehicle-width block, 50%, 80%)
        for (pct, isRed) in [(0.32, true), (0.50, false), (0.80, false)] {
            let y = plotBot - CGFloat(pct) * plotH
            ctx.setStrokeColor(isRed ? rgba(1.0, 0.30, 0.30, 0.65) : rgba(1.0, 1.0, 1.0, 0.14))
            ctx.setLineWidth(isRed ? 1.2 : 0.7)
            if isRed { ctx.setLineDash(phase: 0, lengths: [5, 4]) } else { ctx.setLineDash(phase: 0, lengths: []) }
            ctx.move(to: CGPoint(x: plotX, y: y))
            ctx.addLine(to: CGPoint(x: plotX + plotW, y: y))
            ctx.strokePath()
        }
        ctx.setLineDash(phase: 0, lengths: [])

        // Draw 15 bins: ghost raw depth + solid 3-bin vehicle-width corridor
        let slotW = plotW / 15.0
        for i in 0..<15 {
            let rawH = CGFloat(max(0.03, min(1.0, rawBins[i]))) * plotH
            let corrVal = max(0.03, min(1.0, corrBins[i]))
            let corrH = CGFloat(corrVal) * plotH
            let bx = plotX + CGFloat(i) * slotW + 2
            let bw = max(4, slotW - 4)

            ctx.setFillColor(rgba(1.0, 1.0, 1.0, 0.12))
            ctx.fill(CGRect(x: bx, y: plotBot - rawH, width: bw, height: rawH))

            let isSpan = abs(i - bestIdx) <= 1
            if i == bestIdx {
                ctx.setFillColor(rgba(0.14, 0.96, 0.70, 0.95))
            } else if corrVal < 0.32 {
                ctx.setFillColor(rgba(0.96, 0.26, 0.26, 0.85))
            } else if isSpan {
                ctx.setFillColor(rgba(0.14, 0.96, 0.70, 0.45))
            } else {
                ctx.setFillColor(rgba(0.18, 0.78, 0.95, CGFloat(0.35 + corrVal * 0.45)))
            }
            let r = CGRect(x: bx, y: plotBot - corrH, width: bw, height: corrH)
            ctx.fill(r)
            if i == bestIdx {
                ctx.setStrokeColor(rgba(1.0, 1.0, 1.0, 0.95))
                ctx.setLineWidth(1.5)
                ctx.stroke(r)
            }
        }

        // Vehicle-width envelope polyline
        ctx.setStrokeColor(rgba(0.22, 1.0, 0.78, 0.92))
        ctx.setLineWidth(1.8)
        for i in 0..<15 {
            let px = plotX + (CGFloat(i) + 0.5) * slotW
            let py = plotBot - CGFloat(max(0.03, min(1.0, corrBins[i]))) * plotH
            if i == 0 { ctx.move(to: CGPoint(x: px, y: py)) } else { ctx.addLine(to: CGPoint(x: px, y: py)) }
        }
        ctx.strokePath()

        // Green GPS route vertical target line
        if ov.purePursuitDetected {
            let gx = plotX + CGFloat((routeNorm + 1.0) * 0.5) * plotW
            ctx.setStrokeColor(rgba(0.16, 1.0, 0.62, 0.95))
            ctx.setLineWidth(2.2)
            ctx.setLineDash(phase: 0, lengths: [6, 4])
            ctx.move(to: CGPoint(x: gx, y: plotTop - 4))
            ctx.addLine(to: CGPoint(x: gx, y: plotBot + 4))
            ctx.strokePath()
            ctx.setLineDash(phase: 0, lengths: [])
            drawText(String(format: "GPS %+.0f°", ov.purePursuitHeadingDeg),
                     at: CGPoint(x: max(plotX, min(plotX + plotW - 64, gx - 24)), y: plotTop - 18),
                     size: 9.5, bold: true, color: rgba(0.20, 1.0, 0.65, 1.0), ctx: ctx)
        }

        // Yellow LX steering triangle marker on baseline
        let lxX = plotX + CGFloat((max(-1.0, min(1.0, ov.lxNorm)) + 1.0) * 0.5) * plotW
        ctx.setFillColor(rgba(1.0, 0.88, 0.18, 0.98))
        ctx.beginPath()
        ctx.move(to: CGPoint(x: lxX, y: plotBot + 2))
        ctx.addLine(to: CGPoint(x: lxX - 6, y: plotBot + 12))
        ctx.addLine(to: CGPoint(x: lxX + 6, y: plotBot + 12))
        ctx.closePath()
        ctx.fillPath()

        // 2. Bottom Telemetry Readouts + Tail-Lock Compass Ring
        let infoY = plotBot + 22
        drawText(String(format: "CAR WIDTH CORRIDOR: Best=%d%% (bin %d) | Front3=%d%%",
                        Int((corrBins[bestIdx] * 100).rounded()), bestIdx, Int((frontCenterCorr * 100).rounded())),
                 at: CGPoint(x: plotX, y: infoY),
                 size: 9.5, bold: true,
                 color: frontCenterCorr < 0.36 ? rgba(1.0, 0.45, 0.30, 1.0) : rgba(0.35, 1.0, 0.80, 1.0),
                 ctx: ctx)
        drawText(String(format: "CTRL: LX=%+.2f  R2=%d  L2=%d  Arrow=%+.1f°",
                        ov.lxNorm, ov.r2, ov.l2, ov.purePursuitArrowDeg),
                 at: CGPoint(x: plotX, y: infoY + 18),
                 size: 9.5, bold: true, color: rgba(0.92, 0.95, 1.0, 1.0), ctx: ctx)

        // Tail-lock ±20° visual dial
        let dialCx = paneRect.midX
        let dialCy = min(paneRect.maxY - 62, infoY + 95)
        let dialR: CGFloat = 44
        ctx.setStrokeColor(rgba(0.35, 0.50, 0.65, 0.55))
        ctx.setLineWidth(1.4)
        ctx.strokeEllipse(in: CGRect(x: dialCx - dialR, y: dialCy - dialR, width: dialR * 2, height: dialR * 2))

        // ±20° green safe wedge at top
        ctx.setFillColor(rgba(0.12, 0.92, 0.58, 0.22))
        ctx.move(to: CGPoint(x: dialCx, y: dialCy))
        ctx.addArc(center: CGPoint(x: dialCx, y: dialCy), radius: dialR,
                   startAngle: -.pi / 2.0 - CGFloat(20.0 * .pi / 180.0),
                   endAngle: -.pi / 2.0 + CGFloat(20.0 * .pi / 180.0), clockwise: false)
        ctx.closePath()
        ctx.fillPath()

        // Arrow heading needle
        let rad = CGFloat(ov.purePursuitArrowDeg * .pi / 180.0) - .pi / 2.0
        let nx = dialCx + cos(rad) * (dialR - 5)
        let ny = dialCy + sin(rad) * (dialR - 5)
        let in20 = abs(ov.purePursuitArrowDeg) <= 20.0
        ctx.setStrokeColor(in20 ? rgba(0.20, 1.0, 0.65, 0.98) : rgba(1.0, 0.65, 0.18, 0.98))
        ctx.setLineWidth(2.6)
        ctx.move(to: CGPoint(x: dialCx, y: dialCy))
        ctx.addLine(to: CGPoint(x: nx, y: ny))
        ctx.strokePath()
        drawText(String(format: "TAIL LOCK %+.0f° (%@)", ov.purePursuitArrowDeg, in20 ? "OK" : "PULL"),
                 at: CGPoint(x: dialCx - 64, y: dialCy + dialR + 6),
                 size: 9.2, bold: true,
                 color: in20 ? rgba(0.25, 1.0, 0.65, 1.0) : rgba(1.0, 0.68, 0.20, 1.0),
                 ctx: ctx)

        ctx.restoreGState()
    }

    private static func drawImageUpright(_ image: CGImage, in rect: CGRect, ctx: CGContext) {
        ctx.saveGState()
        ctx.translateBy(x: rect.minX, y: rect.maxY)
        ctx.scaleBy(x: 1, y: -1)
        ctx.interpolationQuality = .medium
        ctx.draw(image, in: CGRect(x: 0, y: 0, width: rect.width, height: rect.height))
        ctx.restoreGState()
    }

    private static func drawText(
        _ text: String,
        at origin: CGPoint,
        size: CGFloat,
        bold: Bool,
        color: CGColor,
        bgColor: CGColor? = nil,
        borderColor: CGColor? = nil,
        ctx: CGContext
    ) {
        // 100% thread-safe pure CoreText rendering on background recorder queue (never touches AppKit NSGraphicsContext!)
        let fontName: CFString = (bold ? "Menlo-Bold" : "Menlo-Regular") as CFString
        let font = CTFontCreateWithName(fontName, size, nil)
        let attrs: [NSAttributedString.Key: Any] = [
            NSAttributedString.Key(kCTFontAttributeName as String): font,
            NSAttributedString.Key(kCTForegroundColorAttributeName as String): color
        ]
        let attrStr = CFAttributedStringCreate(kCFAllocatorDefault, text as CFString, attrs as CFDictionary)!
        let line = CTLineCreateWithAttributedString(attrStr)
        var ascent: CGFloat = 0
        var descent: CGFloat = 0
        var leading: CGFloat = 0
        let textWidth = CGFloat(CTLineGetTypographicBounds(line, &ascent, &descent, &leading))
        let textHeight = ascent + descent

        if let bgColor {
            let padX: CGFloat = 5
            let padY: CGFloat = 2
            let pill = CGRect(x: origin.x - padX, y: origin.y - padY, width: textWidth + padX * 2, height: textHeight + padY * 2)
            ctx.saveGState()
            ctx.setFillColor(bgColor)
            ctx.fill(pill)
            if let borderColor {
                ctx.setStrokeColor(borderColor)
                ctx.setLineWidth(1.1)
                ctx.stroke(pill)
            }
            ctx.restoreGState()
        }

        // Un-flip vertically around baseline so CoreText draws right-side up inside our top-left flipped CGContext!
        ctx.saveGState()
        ctx.translateBy(x: origin.x, y: origin.y + ascent)
        ctx.scaleBy(x: 1, y: -1)
        ctx.textMatrix = .identity
        ctx.textPosition = .zero
        CTLineDraw(line, ctx)
        ctx.restoreGState()
    }

    private static func rgba(_ r: CGFloat, _ g: CGFloat, _ b: CGFloat, _ a: CGFloat) -> CGColor {
        CGColor(red: r, green: g, blue: b, alpha: a)
    }

    private static func threatColor(_ threat: String) -> CGColor {
        switch threat.uppercased() {
        case "RED": return rgba(0.98, 0.24, 0.22, 0.95)
        case "ORANGE": return rgba(0.98, 0.58, 0.16, 0.95)
        default: return rgba(0.95, 0.88, 0.25, 0.92)
        }
    }

    private static func laneEdgeColor(_ type: String) -> CGColor {
        switch type.uppercased() {
        case "YELLOW": return rgba(1.0, 0.86, 0.18, 0.95)
        case "CURB": return rgba(0.22, 0.88, 0.98, 0.95)
        case "WHITE": return rgba(0.94, 0.96, 1.0, 0.92)
        default: return rgba(0.30, 0.78, 0.98, 0.80)
        }
    }
}
