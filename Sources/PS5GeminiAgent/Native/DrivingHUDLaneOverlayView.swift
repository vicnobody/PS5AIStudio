import SwiftUI

/// Lightweight ADAS / FSD-style driving lane corridor + forward-direction obstacle HUD overlay.
/// Renders via pure SwiftUI Canvas on top of the zero-copy 60 FPS `HardwareVideoLayerView` (ZERO frame drop!).
struct DrivingHUDLaneOverlayView: View {
    @ObservedObject var model: NativePS5StudioModel
    /// Show lane corridor even when not explicitly in driving branch (useful in Debug view).
    var alwaysShowInDebug: Bool = false
    var showLaneLayer: Bool = true
    var showYoloLayer: Bool = true

    private var shouldRenderLane: Bool {
        guard model.isConnected else { return false }
        return alwaysShowInDebug
            || model.isConfirmedDriving
            || model.activeBranch == .driving
            || model.activeBranch == .wantedEvasion
    }

    private var laneTint: Color {
        if model.lastANE.frontCollisionRisk {
            return .red
        }
        if model.lastANE.depthAvailable && model.lastANE.depthCenterOpen < 0.55 {
            return .orange
        }
        return .cyan
    }

    private func fitted16by9Rect(in size: CGSize) -> CGRect {
        let targetAspect: CGFloat = 16.0 / 9.0
        guard size.width > 0, size.height > 0 else { return .zero }
        let containerAspect = size.width / size.height
        if containerAspect > targetAspect {
            let vh = size.height
            let vw = vh * targetAspect
            return CGRect(x: (size.width - vw) * 0.5, y: 0, width: vw, height: vh)
        } else {
            let vw = size.width
            let vh = vw / targetAspect
            return CGRect(x: 0, y: (size.height - vh) * 0.5, width: vw, height: vh)
        }
    }

    var body: some View {
        GeometryReader { geo in
            let vRect = fitted16by9Rect(in: geo.size)
            ZStack(alignment: .topLeading) {
                if showLaneLayer && model.isConnected && model.lastANE.depthAvailable {
                    depthAnythingHeatmapMask(size: vRect.size)
                }
                if shouldRenderLane && showLaneLayer {
                    laneCorridorCanvas(size: vRect.size)
                    bevRadarOverlay(size: vRect.size)
                    drivableRoadBadge(size: vRect.size)
                    vehicleGyroSignalBadge(size: vRect.size)
                }
                if showYoloLayer {
                    characterOverlayBox(size: vRect.size)
                    cvAndDepthObstacleBoxes(size: vRect.size)
                    forwardObstacleBadges(size: vRect.size)
                }
            }
            .frame(width: vRect.width, height: vRect.height, alignment: .topLeading)
            .offset(x: vRect.minX, y: vRect.minY)
        }
        .allowsHitTesting(false)
    }

    @ViewBuilder
    private func characterOverlayBox(size: CGSize) -> some View {
        let ane = model.lastANE
        if ane.characterDetected && ane.characterBoxW > 0.02 && ane.characterBoxH > 0.04 {
            let w = size.width
            let h = size.height
            ZStack(alignment: .topLeading) {
                RoundedRectangle(cornerRadius: 4)
                    .stroke(Color.green, lineWidth: 2.2)
                    .background(RoundedRectangle(cornerRadius: 4).fill(Color.green.opacity(0.08)))
                    .frame(width: max(14, w * ane.characterBoxW), height: max(14, h * ane.characterBoxH))
                    .shadow(color: Color.green.opacity(0.5), radius: 5)
                Text("🧍 主角 (\(Int((ane.characterBoxH * 100).rounded()))%)")
                    .font(.system(size: 9.5, weight: .heavy, design: .monospaced))
                    .foregroundColor(.black)
                    .padding(.horizontal, 5)
                    .padding(.vertical, 1.5)
                    .background(Color.green.opacity(0.92))
                    .cornerRadius(4)
                    .offset(y: -16)
            }
            .offset(x: w * ane.characterBoxX, y: h * ane.characterBoxY)
        }
    }

    private func drivableRoadBadge(size: CGSize) -> some View {
        let cv = model.lastDirectCV
        let road = model.lastANE.lightweightCV.road
        let ttc = model.lastANE.lightweightCV.approach
        let aimText = cv.laneDetected
            ? String(format: "🎯 車道瞄準 %+.2f (信心%d%%) • 避障偏移 %+.2f • 障礙 %d",
                     cv.laneAimOffset, Int((cv.laneConfidence * 100).rounded()),
                     cv.obstacleAvoidShift, cv.cvObstacles.count)
            : String(format: "🛣️ 柏油中心 %+.2f (%d%%)", road.asphaltLaneOffset, Int((road.asphaltCoverage * 100).rounded()))
        let warnText = road.onSidewalkRisk ? " ⚠️偏離車道" : ""
        let ttcText = (ttc.hasClosingFastHazard && ttc.minTTCSeconds != nil) ? String(format: " • 🚨TTC %.1fs", ttc.minTTCSeconds ?? 9.9) : ""
        return Text(aimText + warnText + ttcText)
            .font(.system(size: 9.5, weight: .bold, design: .monospaced))
            .foregroundColor(.white)
            .padding(.horizontal, 7)
            .padding(.vertical, 3)
            .background((road.onSidewalkRisk || ttc.hasClosingFastHazard || abs(cv.obstacleAvoidShift) >= 0.14 ? Color.red : Color.black).opacity(0.72))
            .overlay(RoundedRectangle(cornerRadius: 5).stroke(laneTint.opacity(0.75)))
            .cornerRadius(5)
            .position(x: size.width * 0.50, y: size.height * 0.88)
    }

    // MARK: - Live DepthAnythingV2 3x3 Semi-Transparent Obstacle Mask (Directly Visible on Game Video!)

    private func depthAnythingHeatmapMask(size: CGSize) -> some View {
        let w = size.width
        let h = size.height
        let ane = model.lastANE
        let grid = ane.depthGrid3x3

        return Canvas { ctx, _ in
            guard grid.count == 9 else { return }
            let colXs: [CGFloat] = [0.06, 0.35, 0.65, 0.94]
            let rowYs: [CGFloat] = [0.16, 0.36, 0.58, 0.78]
            for r in 0..<3 {
                for c in 0..<3 {
                    let open = grid[r * 3 + c]
                    // Mask out ego car bottom-center cell (row 2, col 1)
                    if r == 2 && c == 1 { continue }
                    let rect = CGRect(
                        x: w * colXs[c],
                        y: h * rowYs[r],
                        width: w * (colXs[c + 1] - colXs[c]),
                        height: h * (rowYs[r + 1] - rowYs[r])
                    ).insetBy(dx: 2, dy: 2)
                    let path = Path(roundedRect: rect, cornerRadius: 5)
                    if open < 0.38 {
                        ctx.fill(path, with: .color(Color.red.opacity(0.24)))
                        ctx.stroke(path, with: .color(Color.red.opacity(0.78)), style: StrokeStyle(lineWidth: 1.6, dash: [5, 3]))
                    } else if open < 0.60 {
                        ctx.fill(path, with: .color(Color.orange.opacity(0.14)))
                        ctx.stroke(path, with: .color(Color.orange.opacity(0.55)), style: StrokeStyle(lineWidth: 1.2, dash: [4, 4]))
                    } else {
                        ctx.stroke(path, with: .color(Color.cyan.opacity(0.18)), lineWidth: 0.8)
                    }
                }
            }
        }
    }

    // MARK: - Internal Car Gyroscope + Turn Signal + Horn + Rear-Anchor HUD

    private func vehicleGyroSignalBadge(size: CGSize) -> some View {
        let yaw = Int(model.liveCarGyroYawDeg.rounded())
        let sig = model.liveTurnSignal
        let sigText = sig < 0 ? "◀ 左轉燈" : (sig > 0 ? "▶ 右轉燈" : "直行")
        let sigColor: Color = sig != 0 ? .yellow : .cyan
        let hornText = model.liveHornActive ? " • 📢 喇叭(L3)" : ""
        let rearText = model.liveRearAnchored ? "📹車尾鎖定" : "📹對齊中"
        let depthTag = model.lastANE.depthAvailable
            ? String(format: " • 3D遮罩 L%d/C%d/R%d%%", Int(model.lastANE.depthLeftOpen * 100), Int(model.lastANE.depthCenterOpen * 100), Int(model.lastANE.depthRightOpen * 100))
            : ""
        return Text("🧭 陀螺 \(yaw)° • \(sigText)\(hornText) • \(rearText)\(depthTag)")
            .font(.system(size: 9.0, weight: .bold, design: .monospaced))
            .foregroundColor(model.liveHornActive ? .black : sigColor)
            .padding(.horizontal, 7)
            .padding(.vertical, 2.5)
            .background((model.liveHornActive ? Color.yellow : Color.black).opacity(0.76))
            .overlay(RoundedRectangle(cornerRadius: 5).stroke(sigColor.opacity(0.70)))
            .cornerRadius(5)
            .position(x: size.width * 0.50, y: size.height * 0.935)
    }

    // MARK: - Real-Time FSD Lane Corridor + 1s Aim Reticle + DepthAnything 3x3 Threat Overlay

    private func laneCorridorCanvas(size: CGSize) -> some View {
        let w = size.width
        let h = size.height
        let ane = model.lastANE
        let cv = model.lastDirectCV
        let steerNorm = max(-1.0, min(1.0, Double(model.lastAppliedLX) / 32767.0))
        let biasNorm = max(-1.0, min(1.0, ane.depthSteerBias))
        let tint = laneTint

        return Canvas { ctx, _ in
            let bandYsNorm: [CGFloat] = [0.76, 0.70, 0.64, 0.58, 0.52]
            let hasRealLane = cv.laneDetected && cv.laneLeftBands.count == 5 && cv.laneRightBands.count == 5 && cv.laneCenterBands.count == 5

            if hasRealLane {
                // 1A. REAL 5-band detected asphalt lane corridor polygon!
                var poly = Path()
                poly.move(to: CGPoint(x: w * CGFloat(cv.laneLeftBands[0]), y: h * bandYsNorm[0]))
                for i in 1..<5 {
                    poly.addLine(to: CGPoint(x: w * CGFloat(cv.laneLeftBands[i]), y: h * bandYsNorm[i]))
                }
                for i in stride(from: 4, through: 0, by: -1) {
                    poly.addLine(to: CGPoint(x: w * CGFloat(cv.laneRightBands[i]), y: h * bandYsNorm[i]))
                }
                poly.closeSubpath()
                ctx.fill(
                    poly,
                    with: .linearGradient(
                        Gradient(colors: [Color.green.opacity(0.24), tint.opacity(0.08)]),
                        startPoint: CGPoint(x: w * 0.5, y: h * 0.76),
                        endPoint: CGPoint(x: w * CGFloat(cv.laneAimX), y: h * 0.52)
                    )
                )

                var lRail = Path()
                var rRail = Path()
                var cLine = Path()
                lRail.move(to: CGPoint(x: w * CGFloat(cv.laneLeftBands[0]), y: h * bandYsNorm[0]))
                rRail.move(to: CGPoint(x: w * CGFloat(cv.laneRightBands[0]), y: h * bandYsNorm[0]))
                cLine.move(to: CGPoint(x: w * CGFloat(cv.laneCenterBands[0]), y: h * bandYsNorm[0]))
                for i in 1..<5 {
                    lRail.addLine(to: CGPoint(x: w * CGFloat(cv.laneLeftBands[i]), y: h * bandYsNorm[i]))
                    rRail.addLine(to: CGPoint(x: w * CGFloat(cv.laneRightBands[i]), y: h * bandYsNorm[i]))
                    cLine.addLine(to: CGPoint(x: w * CGFloat(cv.laneCenterBands[i]), y: h * bandYsNorm[i]))
                }
                ctx.stroke(lRail, with: .color(Color.cyan.opacity(0.95)), lineWidth: 2.6)
                ctx.stroke(rRail, with: .color(Color.cyan.opacity(0.95)), lineWidth: 2.6)
                ctx.stroke(cLine, with: .color(Color.green.opacity(0.90)), style: StrokeStyle(lineWidth: 2.2, dash: [7, 5]))

                // 1B. Target Lane Aiming Crosshair Reticle (1.0s lookahead + safe obstacle-avoidance shift!)
                let safeAimNorm = max(0.18, min(0.82, cv.laneAimX + cv.obstacleAvoidShift * 0.25))
                let aimPt = CGPoint(x: w * CGFloat(safeAimNorm), y: h * 0.58)
                let ring = Path(ellipseIn: CGRect(x: aimPt.x - 10, y: aimPt.y - 10, width: 20, height: 20))
                ctx.stroke(ring, with: .color(abs(cv.obstacleAvoidShift) >= 0.10 ? .orange : .green), lineWidth: 2.4)
                var cross = Path()
                cross.move(to: CGPoint(x: aimPt.x - 14, y: aimPt.y))
                cross.addLine(to: CGPoint(x: aimPt.x + 14, y: aimPt.y))
                cross.move(to: CGPoint(x: aimPt.x, y: aimPt.y - 14))
                cross.addLine(to: CGPoint(x: aimPt.x, y: aimPt.y + 14))
                ctx.stroke(cross, with: .color(Color.white.opacity(0.92)), lineWidth: 1.5)
            } else {
                // Fallback curved corridor when asphalt road mask is occluded
                let botY = h * 0.82
                let topY = h * 0.38
                let midY = h * 0.58
                let botCenterX = w * 0.50
                let botHalfW = w * 0.21
                let topHalfW = w * 0.075
                let curveShift = CGFloat(steerNorm) * w * 0.16
                let topCenterX = botCenterX + curveShift
                let midCenterX = botCenterX + curveShift * 0.42
                let botLeft = CGPoint(x: botCenterX - botHalfW, y: botY)
                let botRight = CGPoint(x: botCenterX + botHalfW, y: botY)
                let topLeft = CGPoint(x: topCenterX - topHalfW, y: topY)
                let topRight = CGPoint(x: topCenterX + topHalfW, y: topY)
                let ctrlLeft = CGPoint(x: midCenterX - (botHalfW + topHalfW) * 0.46, y: midY)
                let ctrlRight = CGPoint(x: midCenterX + (botHalfW + topHalfW) * 0.46, y: midY)

                var carpet = Path()
                carpet.move(to: botLeft)
                carpet.addQuadCurve(to: topLeft, control: ctrlLeft)
                carpet.addLine(to: topRight)
                carpet.addQuadCurve(to: botRight, control: ctrlRight)
                carpet.closeSubpath()
                ctx.fill(
                    carpet,
                    with: .linearGradient(
                        Gradient(colors: [tint.opacity(ane.frontCollisionRisk ? 0.32 : 0.20), tint.opacity(0.03)]),
                        startPoint: CGPoint(x: botCenterX, y: botY),
                        endPoint: CGPoint(x: topCenterX, y: topY)
                    )
                )
                var leftRail = Path(); leftRail.move(to: botLeft); leftRail.addQuadCurve(to: topLeft, control: ctrlLeft)
                var rightRail = Path(); rightRail.move(to: botRight); rightRail.addQuadCurve(to: topRight, control: ctrlRight)
                ctx.stroke(leftRail, with: .color(tint.opacity(0.92)), lineWidth: 2.5)
                ctx.stroke(rightRail, with: .color(tint.opacity(0.92)), lineWidth: 2.5)
            }

            // 2. Recommended 3D Open-Path Evasion Vector (DepthAnythingV2)
            if ane.depthAvailable && (ane.frontCollisionRisk || abs(biasNorm) > 0.25) {
                let avoidTopX = w * 0.50 + CGFloat(biasNorm) * w * 0.22
                var avoidPath = Path()
                avoidPath.move(to: CGPoint(x: w * 0.50, y: h * 0.78))
                avoidPath.addQuadCurve(
                    to: CGPoint(x: avoidTopX, y: h * 0.44),
                    control: CGPoint(x: (w * 0.50 + avoidTopX) * 0.5, y: h * 0.60)
                )
                ctx.stroke(
                    avoidPath,
                    with: .color(Color.yellow.opacity(0.9)),
                    style: StrokeStyle(lineWidth: 2.2, dash: [4, 4])
                )
            }

            // 3. DepthAnythingV2 3-Zone Forward Depth Gate Band (L | C | R)
            if ane.depthAvailable {
                let gateY = h * 0.34
                let zones: [(CGFloat, CGFloat, Double)] = [
                    (w * 0.14, w * 0.36, ane.depthLeftOpen),
                    (w * 0.38, w * 0.62, ane.depthCenterOpen),
                    (w * 0.64, w * 0.86, ane.depthRightOpen)
                ]
                for (x1, x2, open) in zones {
                    let zColor: Color = open < 0.38 ? .red : (open < 0.55 ? .orange : .green)
                    var bar = Path()
                    bar.move(to: CGPoint(x: x1, y: gateY))
                    bar.addLine(to: CGPoint(x: x2, y: gateY))
                    ctx.stroke(bar, with: .color(zColor.opacity(0.85)), lineWidth: 3.0)
                }
            }
        }
    }

    // MARK: - Non-YOLO Structural & DepthAnythingV2 Obstacle Boxes (Pillars, Walls, Fences, Curbs)

    private func cvAndDepthObstacleBoxes(size: CGSize) -> some View {
        let w = size.width
        let h = size.height
        let ane = model.lastANE
        let cvObs = model.lastDirectCV.cvObstacles

        return ZStack(alignment: .topLeading) {
            ForEach(cvObs) { obs in
                let col: Color = obs.threat >= 2 ? .red : (obs.threat == 1 ? .orange : .yellow)
                ZStack(alignment: .topLeading) {
                    RoundedRectangle(cornerRadius: 4)
                        .stroke(col, style: StrokeStyle(lineWidth: obs.threat >= 2 ? 2.4 : 1.6, dash: [6, 3]))
                        .background(RoundedRectangle(cornerRadius: 4).fill(col.opacity(obs.threat >= 2 ? 0.16 : 0.08)))
                        .frame(width: max(14, w * obs.w), height: max(16, h * obs.h))
                    Text(String(format: "🧱 障礙 %.1fm [CV]", obs.distM))
                        .font(.system(size: 8.5, weight: .heavy, design: .monospaced))
                        .foregroundColor(.white)
                        .padding(.horizontal, 4)
                        .padding(.vertical, 1.5)
                        .background(col.opacity(0.90))
                        .cornerRadius(3)
                        .offset(y: -15)
                }
                .offset(x: w * obs.x, y: h * obs.y)
            }

            // DepthAnythingV2 middle-band near-wall blocks (catches flat walls / overpass columns YOLO misses!)
            if ane.depthAvailable && ane.depthGrid3x3.count == 9 {
                let midCells: [(Int, CGFloat, CGFloat, String)] = [
                    (3, 0.10, 0.24, "左障[Depth]"),
                    (4, 0.38, 0.24, "前障[Depth]"),
                    (5, 0.66, 0.24, "右障[Depth]")
                ]
                ForEach(midCells, id: \.0) { idx, xNorm, wNorm, tag in
                    let open = ane.depthGrid3x3[idx]
                    if open < 0.56 {
                        let col: Color = open < 0.34 ? .red : .orange
                        let estM = max(2.5, open * 22.0)
                        ZStack(alignment: .topLeading) {
                            RoundedRectangle(cornerRadius: 5)
                                .stroke(col, lineWidth: open < 0.34 ? 2.4 : 1.7)
                                .background(RoundedRectangle(cornerRadius: 5).fill(col.opacity(open < 0.34 ? 0.20 : 0.11)))
                                .frame(width: w * wNorm, height: h * 0.22)
                            Text(String(format: "📐 %@ %.1fm (%d%%)", tag, estM, Int((open * 100).rounded())))
                                .font(.system(size: 8.5, weight: .heavy, design: .monospaced))
                                .foregroundColor(.white)
                                .padding(.horizontal, 4)
                                .padding(.vertical, 1.5)
                                .background(col.opacity(0.92))
                                .cornerRadius(3)
                                .offset(y: -15)
                        }
                        .offset(x: w * xNorm, y: h * 0.37)
                    }
                }
            }
        }
    }

    // MARK: - Live 2D Bird's-Eye Local Corridor & Obstacle Radar (Top-Right Driving HUD)

    private func bevRadarOverlay(size: CGSize) -> some View {
        let radarW: CGFloat = 114
        let radarH: CGFloat = 132
        let cv = model.lastDirectCV
        let ane = model.lastANE
        let combinedAim = max(-1.0, min(1.0, cv.laneAimOffset + cv.obstacleAvoidShift))

        return Canvas { ctx, sz in
            let bg = Path(roundedRect: CGRect(origin: .zero, size: sz), cornerRadius: 8)
            ctx.fill(bg, with: .color(Color.black.opacity(0.66)))
            ctx.stroke(bg, with: .color(Color.cyan.opacity(0.55)), lineWidth: 1.2)

            let egoX = sz.width * 0.50
            let egoY = sz.height - 16
            let pxPerM: CGFloat = (sz.height - 28) / 26.0
            let latPxPerM: CGFloat = (sz.width * 0.44) / 10.0

            for (distM, col) in [(8.0, Color.red.opacity(0.35)), (16.0, Color.orange.opacity(0.28))] {
                let r = CGFloat(distM) * pxPerM
                var arc = Path()
                arc.addArc(center: CGPoint(x: egoX, y: egoY), radius: r, startAngle: .degrees(205), endAngle: .degrees(335), clockwise: false)
                ctx.stroke(arc, with: .color(col), style: StrokeStyle(lineWidth: 1.0, dash: [3, 3]))
            }

            let shiftPx = CGFloat(combinedAim) * 24.0
            let halfLanePx: CGFloat = 14.0
            var lanePath = Path()
            lanePath.move(to: CGPoint(x: egoX - halfLanePx, y: egoY))
            lanePath.addLine(to: CGPoint(x: egoX + shiftPx - halfLanePx * 0.85, y: 14))
            lanePath.addLine(to: CGPoint(x: egoX + shiftPx + halfLanePx * 0.85, y: 14))
            lanePath.addLine(to: CGPoint(x: egoX + halfLanePx, y: egoY))
            lanePath.closeSubpath()
            ctx.fill(lanePath, with: .color(Color.green.opacity(0.18)))
            ctx.stroke(lanePath, with: .color(Color.green.opacity(0.75)), lineWidth: 1.4)

            for obs in cv.cvObstacles {
                let ox = egoX + CGFloat(obs.lateralM) * latPxPerM
                let oy = egoY - CGFloat(obs.distM) * pxPerM
                if oy > 8 && oy < egoY && ox > 4 && ox < sz.width - 4 {
                    let col: Color = obs.threat >= 2 ? .red : (obs.threat == 1 ? .orange : .yellow)
                    let rect = CGRect(x: ox - 6, y: oy - 4, width: 12, height: 8)
                    ctx.fill(Path(roundedRect: rect, cornerRadius: 2), with: .color(col.opacity(0.85)))
                }
            }

            for obj in ane.detectedObjects where obj.isVehicle || obj.label.lowercased() == "person" {
                let cx = obj.x + obj.w * 0.5
                let isEgo = obj.isVehicle && obj.y2 > 0.78 && cx > 0.30 && cx < 0.70 && obj.w > 0.26
                if !isEgo && obj.y2 >= 0.32 && obj.y2 <= 0.82 {
                    let estDistM = max(3.0, min(25.0, Double(obj.depthOpenPct) * 0.26))
                    let latM = (cx - 0.50) * estDistM * 1.1
                    let ox = egoX + CGFloat(latM) * latPxPerM
                    let oy = egoY - CGFloat(estDistM) * pxPerM
                    if oy > 8 && oy < egoY && ox > 4 && ox < sz.width - 4 {
                        let col: Color = estDistM < 8.0 ? .red : (estDistM < 16.0 ? .orange : .yellow)
                        let rect = CGRect(x: ox - 5, y: oy - 6, width: 10, height: 12)
                        ctx.stroke(Path(roundedRect: rect, cornerRadius: 2), with: .color(.white), lineWidth: 1.2)
                        ctx.fill(Path(roundedRect: rect, cornerRadius: 2), with: .color(col.opacity(0.75)))
                    }
                }
            }

            let egoRect = CGRect(x: egoX - 5, y: egoY - 8, width: 10, height: 14)
            ctx.fill(Path(roundedRect: egoRect, cornerRadius: 2.5), with: .color(.cyan))
            ctx.stroke(Path(roundedRect: egoRect, cornerRadius: 2.5), with: .color(.white), lineWidth: 1.0)
        }
        .frame(width: radarW, height: radarH)
        .overlay(alignment: .top) {
            Text("BEV 雷達")
                .font(.system(size: 8.0, weight: .heavy, design: .monospaced))
                .foregroundColor(.cyan)
                .padding(.top, 2)
        }
        .position(x: size.width - radarW * 0.5 - 12, y: radarH * 0.5 + 48)
    }

    // MARK: - Forward-Direction Obstacle Bounding Boxes & Warning Tags

    private func forwardObstacleBadges(size: CGSize) -> some View {
        let w = size.width
        let h = size.height
        let steerNorm = max(-1.0, min(1.0, Double(model.lastAppliedLX) / 32767.0))
        // Shift forward corridor center slightly toward steering direction
        let laneCenterX = 0.50 + steerNorm * 0.10

        return ForEach(model.lastANE.detectedObjects) { obj in
            let cx = obj.x + obj.w * 0.5
            let isPlayerOwnCar = obj.isVehicle && obj.y2 > 0.78 && cx > 0.30 && cx < 0.70 && obj.w > 0.26
            if !isPlayerOwnCar {
                let inDrivingPath = abs(cx - laneCenterX) <= 0.22 && obj.y2 >= 0.32 && obj.y2 <= 0.80
                let isHazard = inDrivingPath && (obj.isVehicle || obj.label.lowercased() == "person")
                let isCritical = isHazard && (obj.distanceTag == "NEAR" || (obj.w * obj.h) >= 0.032)

                let boxColor: Color = isCritical ? .red : (isHazard ? .orange : Color.yellow.opacity(0.45))
                let lineW: CGFloat = isCritical ? 2.6 : (isHazard ? 1.8 : 1.0)

                ZStack(alignment: .topLeading) {
                    RoundedRectangle(cornerRadius: 4)
                        .stroke(boxColor, lineWidth: lineW)
                        .background(
                            RoundedRectangle(cornerRadius: 4)
                                .fill(isCritical ? Color.red.opacity(0.18) : (isHazard ? Color.orange.opacity(0.10) : Color.clear))
                        )
                        .frame(width: max(12, w * obj.w), height: max(12, h * obj.h))
                        .shadow(color: isCritical ? Color.red.opacity(0.65) : .clear, radius: 6)

                    if isHazard {
                        Text(isCritical ? "⚠️ 障礙 \(obj.label) [\(obj.distanceTag)]" : "🚧 \(obj.label) \(obj.depthOpenPct)%")
                            .font(.system(size: 9.5, weight: .heavy, design: .monospaced))
                            .foregroundColor(.white)
                            .padding(.horizontal, 5)
                            .padding(.vertical, 2)
                            .background(boxColor.opacity(0.92))
                            .cornerRadius(4)
                            .offset(y: -17)
                    }
                }
                .offset(x: w * obj.x, y: h * obj.y)
            }
        }
    }
}
