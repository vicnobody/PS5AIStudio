import SwiftUI

/// High-Precision Tesla FSD / Waymo-Style Live Driving HUD Overlay.
/// Renders the live 214x120 DepthAnythingV2 ground-plane residual structural obstacles (pillars, walls, barriers),
/// fused YOLO11n+Depth distance-tiered obstacles (RED <8m, ORANGE 8-16m, YELLOW >16m),
/// 12-band perspective yellow/white lane corridor + safe offset avoidance path, and 2D BEV Bird's-Eye Radar
/// directly over the zero-copy 60 FPS `HardwareVideoLayerView` with ZERO frame drop!
struct DrivingHUDLaneOverlayView: View {
    @ObservedObject var model: NativePS5StudioModel
    /// Show lane corridor even when not explicitly in driving branch (useful in Debug view).
    var alwaysShowInDebug: Bool = false
    var showLaneLayer: Bool = true
    var showYoloLayer: Bool = true

    private var isMenuSuppressed: Bool {
        model.isPausedForVLM
            || model.activeBranch == .menuOCR
            || model.lastANE.cvMode == "menu_or_cutscene"
            || model.lastANE.cvMode == "menu_cv"
            || model.lastANE.multiTileVision.menuDetected
    }

    private var shouldRenderLane: Bool {
        guard model.isConnected, !isMenuSuppressed else { return false }
        return alwaysShowInDebug
            || model.fsdLiveHUDEnabled
            || model.isConfirmedDriving
            || model.activeBranch == .driving
            || model.activeBranch == .wantedEvasion
    }

    private var hasFreshFSD: Bool {
        model.lastANE.fsd.available && !model.lastANE.fsd.lane.ysNorm.isEmpty
    }

    private var laneTint: Color {
        if hasFreshFSD {
            if model.lastANE.fsd.s0.isFlatWall || model.lastANE.fsd.s0.minCorridorDistM < 8.0 {
                return .red
            }
            if model.lastANE.fsd.s0.minCorridorDistM < 16.0 {
                return .orange
            }
            return Color(red: 0.15, green: 0.92, blue: 0.65)
        }
        if model.lastANE.frontCollisionRisk { return .red }
        if model.lastANE.depthAvailable && model.lastANE.depthCenterOpen < 0.55 { return .orange }
        return .cyan
    }

    private func threatColor(_ threat: String) -> Color {
        switch threat {
        case "RED": return Color(red: 1.0, green: 0.24, blue: 0.24)
        case "ORANGE": return Color(red: 1.0, green: 0.62, blue: 0.12)
        default: return Color(red: 1.0, green: 0.88, blue: 0.20)
        }
    }

    private func railColor(_ kind: String) -> Color {
        switch kind {
        case "YELLOW": return Color(red: 1.0, green: 0.86, blue: 0.16)
        case "WHITE": return Color.white.opacity(0.95)
        case "CURB": return Color(red: 1.0, green: 0.55, blue: 0.18)
        default: return Color.cyan.opacity(0.85)
        }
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
                if !isMenuSuppressed {
                    if shouldRenderLane && showLaneLayer {
                        if hasFreshFSD {
                            fsdCorridorCanvas(size: vRect.size, fsd: model.lastANE.fsd)
                        } else {
                            legacyCorridorCanvas(size: vRect.size)
                        }
                        intentTargetLockAndConnector(size: vRect.size)
                    }
                    if showYoloLayer {
                        characterOverlayBox(size: vRect.size)
                        if hasFreshFSD && shouldRenderLane {
                            fsdObstaclesCanvasAndLabels(size: vRect.size, fsd: model.lastANE.fsd)
                        } else {
                            legacyObstacleBoxes(size: vRect.size)
                        }
                    }
                    // Restored `lane_aim_depth_obstacles_proof` Top-Left Lane/Clearance Pill + Bottom-Right 2D BEV Radar!
                    if shouldRenderLane {
                        fsdTopLeftStatusPill(size: vRect.size)
                        fsdBEVRadarOverlay(size: vRect.size)
                    }
                }
            }
            .frame(width: vRect.width, height: vRect.height, alignment: .topLeading)
            .offset(x: vRect.minX, y: vRect.minY)
        }
        .allowsHitTesting(false)
    }

    // MARK: - 1. High-Precision 12-Band Perspective Lane Corridor & Safe Offset Path

    private func fsdCorridorCanvas(size: CGSize, fsd: FSDPerceptionSnapshot) -> some View {
        let lane = fsd.lane
        let s0 = fsd.s0
        let n = min(lane.ysNorm.count, min(lane.leftX.count, lane.rightX.count))

        return Canvas { ctx, sz in
            guard n >= 2 else { return }
            let w = sz.width
            let h = sz.height

            // 1. Semi-transparent perspective drivable corridor fill
            var poly = Path()
            poly.move(to: CGPoint(x: w * lane.leftX[n - 1], y: h * lane.ysNorm[n - 1]))
            for i in stride(from: n - 2, through: 0, by: -1) {
                poly.addLine(to: CGPoint(x: w * lane.leftX[i], y: h * lane.ysNorm[i]))
            }
            for i in 0..<n {
                poly.addLine(to: CGPoint(x: w * lane.rightX[i], y: h * lane.ysNorm[i]))
            }
            poly.closeSubpath()

            let fillBase: Color = s0.isFlatWall || s0.minCorridorDistM < 8.0
                ? Color.red
                : (s0.minCorridorDistM < 16.0 ? Color.orange : Color(red: 0.12, green: 0.90, blue: 0.62))
            ctx.fill(
                poly,
                with: .linearGradient(
                    Gradient(colors: [fillBase.opacity(0.06), fillBase.opacity(0.24)]),
                    startPoint: CGPoint(x: w * 0.5, y: h * lane.ysNorm[0]),
                    endPoint: CGPoint(x: w * 0.5, y: h * lane.ysNorm[n - 1])
                )
            )

            // 2. Horizontal distance perspective rungs (subtle tactical grid)
            for i in stride(from: 1, to: n - 1, by: 2) {
                var rung = Path()
                rung.move(to: CGPoint(x: w * lane.leftX[i], y: h * lane.ysNorm[i]))
                rung.addLine(to: CGPoint(x: w * lane.rightX[i], y: h * lane.ysNorm[i]))
                ctx.stroke(rung, with: .color(Color.white.opacity(0.14)), lineWidth: 1.0)
            }

            // 3. Left & Right rails colored by detected marking type (YELLOW / WHITE / CURB / PRIOR)
            var leftRail = Path()
            var rightRail = Path()
            leftRail.move(to: CGPoint(x: w * lane.leftX[0], y: h * lane.ysNorm[0]))
            rightRail.move(to: CGPoint(x: w * lane.rightX[0], y: h * lane.ysNorm[0]))
            for i in 1..<n {
                leftRail.addLine(to: CGPoint(x: w * lane.leftX[i], y: h * lane.ysNorm[i]))
                rightRail.addLine(to: CGPoint(x: w * lane.rightX[i], y: h * lane.ysNorm[i]))
            }
            ctx.stroke(leftRail, with: .color(railColor(lane.leftType)), style: StrokeStyle(lineWidth: 3.0, lineCap: .round, lineJoin: .round))
            ctx.stroke(rightRail, with: .color(railColor(lane.rightType)), style: StrokeStyle(lineWidth: 3.0, lineCap: .round, lineJoin: .round))

            // 4. Raw lane centerline (subtle dashed white)
            if lane.centerX.count == n {
                var rawCenter = Path()
                rawCenter.move(to: CGPoint(x: w * lane.centerX[0], y: h * lane.ysNorm[0]))
                for i in 1..<n {
                    rawCenter.addLine(to: CGPoint(x: w * lane.centerX[i], y: h * lane.ysNorm[i]))
                }
                ctx.stroke(rawCenter, with: .color(Color.white.opacity(0.35)), style: StrokeStyle(lineWidth: 1.4, dash: [6, 5]))
            }

            // 5. Glowing Safe Offset Avoidance Path (bows smoothly around pillars/cars!)
            if lane.safePathX.count == n {
                var safePath = Path()
                safePath.move(to: CGPoint(x: w * lane.safePathX[n - 1], y: h * lane.ysNorm[n - 1]))
                for i in stride(from: n - 2, through: 0, by: -1) {
                    safePath.addLine(to: CGPoint(x: w * lane.safePathX[i], y: h * lane.ysNorm[i]))
                }
                let pathColor = abs(s0.obsAvoidShift) > 0.12
                    ? Color(red: 0.25, green: 0.96, blue: 1.0)
                    : Color(red: 0.20, green: 1.0, blue: 0.58)
                ctx.stroke(safePath, with: .color(pathColor.opacity(0.32)), style: StrokeStyle(lineWidth: 7.0, lineCap: .round, lineJoin: .round))
                ctx.stroke(safePath, with: .color(pathColor), style: StrokeStyle(lineWidth: 2.6, lineCap: .round, lineJoin: .round))
            }

            // 6. 1.0s Lookahead Aim Reticle at y = 0.56
            let aimPt = CGPoint(x: w * lane.laneAimX, y: h * 0.56)
            let ringR: CGFloat = 10.0
            let aimRing = Path(ellipseIn: CGRect(x: aimPt.x - ringR, y: aimPt.y - ringR, width: ringR * 2, height: ringR * 2))
            ctx.stroke(aimRing, with: .color(Color.yellow), lineWidth: 2.2)
            var cross = Path()
            cross.move(to: CGPoint(x: aimPt.x - 14, y: aimPt.y))
            cross.addLine(to: CGPoint(x: aimPt.x + 14, y: aimPt.y))
            cross.move(to: CGPoint(x: aimPt.x, y: aimPt.y - 14))
            cross.addLine(to: CGPoint(x: aimPt.x, y: aimPt.y + 14))
            ctx.stroke(cross, with: .color(Color.yellow.opacity(0.9)), lineWidth: 1.4)

            // 7. Horizon reference ticks (left/right edges)
            let hy = h * lane.yHorizon
            var hLine = Path()
            hLine.move(to: CGPoint(x: w * 0.03, y: hy))
            hLine.addLine(to: CGPoint(x: w * 0.08, y: hy))
            hLine.move(to: CGPoint(x: w * 0.92, y: hy))
            hLine.addLine(to: CGPoint(x: w * 0.97, y: hy))
            ctx.stroke(hLine, with: .color(Color.cyan.opacity(0.45)), lineWidth: 1.2)
        }
        .frame(width: size.width, height: size.height)
    }

    // MARK: - 2. Fused YOLO+Depth & 214x120 Depth Structural Contours (Pillars / Concrete Walls / Vehicles)

    private func fsdObstaclesCanvasAndLabels(size: CGSize, fsd: FSDPerceptionSnapshot) -> some View {
        let w = size.width
        let h = size.height
        let ane = model.lastANE
        let filteredObs = fsd.obstacles.filter { obs in
            if !model.isConfirmedDriving && ane.characterDetected && obs.label == "PERSON" {
                let charCx = ane.characterBoxX + ane.characterBoxW * 0.5
                if abs(obs.cx - charCx) < 0.14 && obs.y2 > 0.72 { return false }
            }
            return true
        }
        return ZStack(alignment: .topLeading) {
            // Vector contours & corner-bracketed boxes in one GPU-accelerated Canvas
            Canvas { ctx, sz in
                for obs in filteredObs {
                    let col = threatColor(obs.threat)
                    let rect = CGRect(
                        x: sz.width * obs.x1,
                        y: sz.height * obs.y1,
                        width: max(8, sz.width * obs.w),
                        height: max(8, sz.height * obs.h)
                    )

                    if !obs.contour.isEmpty && obs.contour.count >= 3 {
                        // Structural Depth Obstacle (PILLAR / WALL / BARRIER / WALL AHEAD): crisp 3D silhouette polygon + ground-contact baseline!
                        var poly = Path()
                        poly.move(to: CGPoint(x: sz.width * obs.contour[0][0], y: sz.height * obs.contour[0][1]))
                        for pt in obs.contour.dropFirst() {
                            poly.addLine(to: CGPoint(x: sz.width * pt[0], y: sz.height * pt[1]))
                        }
                        poly.closeSubpath()
                        ctx.fill(poly, with: .color(col.opacity(obs.source == "DEPTH_WALL" ? 0.24 : 0.19)))
                        ctx.stroke(poly, with: .color(col), style: StrokeStyle(lineWidth: obs.inCorridor ? 2.4 : 1.7, lineJoin: .round))
                        // Crisp white ground-contact baseline matching `lane_aim_depth_obstacles_proof.mp4`
                        var baseLine = Path()
                        baseLine.move(to: CGPoint(x: rect.minX, y: rect.maxY))
                        baseLine.addLine(to: CGPoint(x: rect.maxX, y: rect.maxY))
                        ctx.stroke(baseLine, with: .color(.white.opacity(0.92)), lineWidth: 1.8)
                    } else {
                        // YOLO+Depth Dynamic Vehicle / Pedestrian: translucent fill + Tesla-style corner brackets
                        let rPath = Path(roundedRect: rect, cornerRadius: 4)
                        ctx.fill(rPath, with: .color(col.opacity(obs.inCorridor ? 0.16 : 0.08)))
                        ctx.stroke(rPath, with: .color(col.opacity(0.55)), lineWidth: 1.2)

                        let br = min(14.0, min(rect.width, rect.height) * 0.28)
                        var brackets = Path()
                        // TL
                        brackets.move(to: CGPoint(x: rect.minX, y: rect.minY + br))
                        brackets.addLine(to: CGPoint(x: rect.minX, y: rect.minY))
                        brackets.addLine(to: CGPoint(x: rect.minX + br, y: rect.minY))
                        // TR
                        brackets.move(to: CGPoint(x: rect.maxX - br, y: rect.minY))
                        brackets.addLine(to: CGPoint(x: rect.maxX, y: rect.minY))
                        brackets.addLine(to: CGPoint(x: rect.maxX, y: rect.minY + br))
                        // BL
                        brackets.move(to: CGPoint(x: rect.minX, y: rect.maxY - br))
                        brackets.addLine(to: CGPoint(x: rect.minX, y: rect.maxY))
                        brackets.addLine(to: CGPoint(x: rect.minX + br, y: rect.maxY))
                        // BR
                        brackets.move(to: CGPoint(x: rect.maxX - br, y: rect.maxY))
                        brackets.addLine(to: CGPoint(x: rect.maxX, y: rect.maxY))
                        brackets.addLine(to: CGPoint(x: rect.maxX, y: rect.maxY - br))
                        ctx.stroke(brackets, with: .color(col), style: StrokeStyle(lineWidth: obs.inCorridor ? 2.8 : 2.0, lineCap: .round))
                    }
                }
            }
            .frame(width: w, height: h)

            // Crisp floating distance + threat + source tags (`[Y+D]` / `[D]` matching `lane_aim_depth_obstacles_proof.mp4`)
            ForEach(filteredObs) { obs in
                let col = threatColor(obs.threat)
                let srcTag = obs.source == "YOLO+DEPTH" ? " [Y+D]" : " [D]"
                let ttcStr = obs.ttcSeconds.map { String(format: " TTC:%.1fs", $0) } ?? ""
                let tag = String(format: "%@ %.1fm%@%@", obs.label, obs.distM, srcTag, ttcStr)
                Text(tag)
                    .font(.system(size: 8.5, weight: .black, design: .monospaced))
                    .foregroundColor(.white)
                    .padding(.horizontal, 4.5)
                    .padding(.vertical, 1.5)
                    .background(Color.black.opacity(0.78))
                    .overlay(RoundedRectangle(cornerRadius: 3).stroke(col, lineWidth: 1.2))
                    .cornerRadius(3)
                    .position(
                        x: max(54, min(w - 54, w * obs.cx)),
                        y: max(12, h * obs.y1 - 8)
                    )
            }
        }
    }

    // MARK: - 2b. Top-Left FSD Lane & SpeedCap Status Pill (exact `lane_aim_depth_obstacles_proof.mp4` style)

    private func fsdTopLeftStatusPill(size: CGSize) -> some View {
        let fsd = model.lastANE.fsd
        let lane = fsd.lane
        let s0 = fsd.s0
        let laneText = hasFreshFSD
            ? String(format: "LANE: L=%@ R=%@ | W=%.1fm | CONF=%d%%", lane.leftType, lane.rightType, lane.laneWidthM, Int((lane.laneConfidence * 100).rounded()))
            : "LANE: CV STANDBY"
        let clearText = hasFreshFSD
            ? String(format: "CLR %.1fm | CAP %d%% | AIM %+.2f | OBS %+.2f", min(40.0, s0.minCorridorDistM), Int((s0.safeSpeedCap * 100).rounded()), s0.laneAimOffset, s0.obsAvoidShift)
            : ""
        return VStack(alignment: .leading, spacing: 2) {
            Text(laneText)
                .font(.system(size: 9.0, weight: .bold, design: .monospaced))
                .foregroundColor(Color(red: 0.90, green: 0.98, blue: 0.42))
                .padding(.horizontal, 6)
                .padding(.vertical, 2)
                .background(Color.black.opacity(0.72))
                .overlay(RoundedRectangle(cornerRadius: 3).stroke(Color(red: 0.72, green: 0.85, blue: 0.25).opacity(0.85), lineWidth: 1.0))
                .cornerRadius(3)
            if !clearText.isEmpty {
                Text(clearText)
                    .font(.system(size: 8.2, weight: .bold, design: .monospaced))
                    .foregroundColor(s0.minCorridorDistM < 8.0 ? .red : (s0.minCorridorDistM < 16.0 ? .orange : .mint))
                    .padding(.horizontal, 6)
                    .padding(.vertical, 1.5)
                    .background(Color.black.opacity(0.68))
                    .cornerRadius(3)
            }
        }
        .position(x: min(size.width * 0.42, 136), y: 20)
    }

    // MARK: - 3. Bottom-Right High-Precision 2D BEV Bird's-Eye Radar (0..30m Range Rings + Obstacles + Safe Path)

    private func fsdBEVRadarOverlay(size: CGSize) -> some View {
        let radarW = min(158.0, max(116.0, size.width * 0.21))
        let radarH = min(180.0, max(126.0, size.height * 0.42))
        let fsd = model.lastANE.fsd
        let useFSD = hasFreshFSD
        let maxDistM = 30.0
        let halfLatM = 11.0

        return ZStack(alignment: .topLeading) {
            RoundedRectangle(cornerRadius: 9)
                .fill(Color(red: 0.04, green: 0.06, blue: 0.10).opacity(0.84))
                .overlay(RoundedRectangle(cornerRadius: 9).stroke(laneTint.opacity(0.55), lineWidth: 1.2))

            Canvas { ctx, sz in
                let w = sz.width
                let h = sz.height
                let padTop: CGFloat = 18
                let padBot: CGFloat = 18
                let usableH = max(20, h - padTop - padBot)
                let egoY = h - padBot

                func m2px(latM: Double, distM: Double) -> CGPoint {
                    let nx = 0.5 + (latM / (halfLatM * 2.0))
                    let ny = max(0.0, min(1.0, distM / maxDistM))
                    return CGPoint(
                        x: max(4, min(w - 4, w * nx)),
                        y: egoY - usableH * ny
                    )
                }

                // Curved distance range arcs (8m RED, 16m ORANGE, 28m YELLOW — matching `lane_aim_depth_obstacles_proof.mp4`!)
                let rings: [(Double, Color)] = [
                    (8.0, Color.red.opacity(0.55)),
                    (16.0, Color.orange.opacity(0.48)),
                    (28.0, Color.yellow.opacity(0.35))
                ]
                for (dm, col) in rings {
                    let rPx = usableH * CGFloat(dm / maxDistM)
                    var arc = Path()
                    arc.addArc(
                        center: CGPoint(x: w * 0.5, y: egoY),
                        radius: rPx,
                        startAngle: .degrees(205),
                        endAngle: .degrees(335),
                        clockwise: false
                    )
                    ctx.stroke(arc, with: .color(col), style: StrokeStyle(lineWidth: 1.0))
                }

                // 0. Live 16x16 Ego-Aligned Bottom-Left Minimap Road / Intersection / Police / Shop Ground Map Layer!
                let cv = model.lastDirectCV
                if cv.minimapBevGrid.count == 256 {
                    let cellW = w / 16.0
                    let cellH = (h - 28.0) / 16.0
                    for gy in 0..<16 {
                        for gx in 0..<16 {
                            let cell = cv.minimapBevGrid[gy * 16 + gx]
                            guard cell != 0 else { continue }
                            let rx = CGFloat(gx) * cellW
                            let ry = 10.0 + CGFloat(gy) * cellH
                            let rect = CGRect(x: rx, y: ry, width: cellW + 0.6, height: cellH + 0.6)
                            let fillCol: Color
                            switch cell {
                            case 1: fillCol = Color(red: 0.58, green: 0.66, blue: 0.74).opacity(0.22) // Minimap asphalt road / intersection
                            case 2: fillCol = Color.cyan.opacity(0.28)                               // Cyan GPS corridor
                            case 3: fillCol = Color.red.opacity(0.32)                                // Police search/vision cone
                            case 4: fillCol = Color.purple.opacity(0.45)                             // Shop / Pay 'n' Spray POI
                            default: continue
                            }
                            ctx.fill(Path(rect), with: .color(fillCol))
                        }
                    }
                }

                // Live Unified BEV GPS Polyline + Obstacle-Avoiding Planned Path (EXACT same plan fed into S0!)
                let bevPlan = model.liveBEVLocalPlan
                let hasRealGPSPoly = bevPlan.gpsPoints.count >= 2
                let hasGPS = hasRealGPSPoly || cv.purePursuitDetected || cv.gpsDetected
                let gpsSteer: Double = cv.purePursuitDetected
                    ? max(-1.0, min(1.0, cv.purePursuitSteer))
                    : (cv.gpsDetected ? max(-1.0, min(1.0, cv.nearOffset * 0.65 + cv.farOffset * 0.35)) : 0.0)
                // Signed bend (NEVER unsigned abs(curvature)!) if falling back when minimap polyline is unavailable
                let signedFarBend: Double = cv.gpsDetected ? max(-1.0, min(1.0, cv.farOffset)) : gpsSteer

                func gpsCenterLatM(atDistM dm: Double) -> Double {
                    if hasRealGPSPoly {
                        // Interpolate directly along the real arrow-compensated minimap cyan GPS polyline!
                        let pts = bevPlan.gpsPoints
                        if dm <= pts[0].distM { return pts[0].latM }
                        for i in 1..<pts.count {
                            if dm <= pts[i].distM {
                                let d0 = pts[i - 1].distM, d1 = pts[i].distM
                                let frac = abs(d1 - d0) > 0.05 ? max(0.0, min(1.0, (dm - d0) / (d1 - d0))) : 0.0
                                return pts[i - 1].latM + (pts[i].latM - pts[i - 1].latM) * frac
                            }
                        }
                        return pts.last?.latM ?? 0.0
                    }
                    guard hasGPS else { return 0.0 }
                    let t = max(0.0, min(1.0, dm / 28.0))
                    return gpsSteer * 3.8 * t + signedFarBend * 4.0 * t * t
                }

                let laneHalfW = useFSD ? (fsd.lane.laneWidthM * 0.5) : 2.1
                var lanePoly = Path()
                var railPathL = Path()
                var railPathR = Path()
                for step in 0...10 {
                    let dm = Double(step) * 2.8
                    let cLat = gpsCenterLatM(atDistM: dm)
                    let ptL = m2px(latM: cLat - laneHalfW, distM: dm)
                    if step == 0 {
                        lanePoly.move(to: ptL)
                        railPathL.move(to: ptL)
                    } else {
                        lanePoly.addLine(to: ptL)
                        railPathL.addLine(to: ptL)
                    }
                }
                for step in stride(from: 10, through: 0, by: -1) {
                    let dm = Double(step) * 2.8
                    let cLat = gpsCenterLatM(atDistM: dm)
                    let ptR = m2px(latM: cLat + laneHalfW, distM: dm)
                    lanePoly.addLine(to: ptR)
                }
                lanePoly.closeSubpath()
                for step in 0...10 {
                    let dm = Double(step) * 2.8
                    let cLat = gpsCenterLatM(atDistM: dm)
                    let ptR = m2px(latM: cLat + laneHalfW, distM: dm)
                    if step == 0 { railPathR.move(to: ptR) } else { railPathR.addLine(to: ptR) }
                }
                ctx.fill(lanePoly, with: .color(Color.green.opacity(0.11)))
                ctx.stroke(railPathL, with: .color(useFSD ? railColor(fsd.lane.leftType).opacity(0.85) : Color.cyan.opacity(0.7)), lineWidth: 1.5)
                ctx.stroke(railPathR, with: .color(useFSD ? railColor(fsd.lane.rightType).opacity(0.85) : Color.cyan.opacity(0.7)), lineWidth: 1.5)

                // 1. REAL Arrow-Compensated Cyan GPS Navigation Polyline inside BEV Radar
                if hasRealGPSPoly {
                    var gpsPath = Path()
                    gpsPath.move(to: m2px(latM: 0, distM: 0))
                    for p in bevPlan.gpsPoints where p.distM >= -2.0 && p.distM <= maxDistM + 4.0 {
                        gpsPath.addLine(to: m2px(latM: p.latM, distM: max(0.0, p.distM)))
                    }
                    ctx.stroke(gpsPath, with: .color(Color.cyan.opacity(0.32)), style: StrokeStyle(lineWidth: 5.5, lineCap: .round, lineJoin: .round))
                    ctx.stroke(gpsPath, with: .color(Color.cyan.opacity(0.95)), style: StrokeStyle(lineWidth: 2.2, lineCap: .round, lineJoin: .round, dash: [5, 3]))
                } else if hasGPS {
                    var gpsPath = Path()
                    gpsPath.move(to: m2px(latM: 0, distM: 0))
                    for step in 1...12 {
                        let dm = Double(step) * 2.35
                        gpsPath.addLine(to: m2px(latM: gpsCenterLatM(atDistM: dm), distM: dm))
                    }
                    ctx.stroke(gpsPath, with: .color(Color.cyan.opacity(0.32)), style: StrokeStyle(lineWidth: 5.5, lineCap: .round))
                    ctx.stroke(gpsPath, with: .color(Color.cyan.opacity(0.95)), style: StrokeStyle(lineWidth: 2.0, lineCap: .round, dash: [5, 3]))
                }

                // 2. Unified BEV-to-S0 Obstacle-Avoiding Planned Trajectory (EXACT curve fed back to S0!)
                if bevPlan.valid && bevPlan.plannedPoints.count >= 2 {
                    var traj = Path()
                    traj.move(to: m2px(latM: 0, distM: 0))
                    for p in bevPlan.plannedPoints where p.distM >= 0.0 && p.distM <= maxDistM + 4.0 {
                        traj.addLine(to: m2px(latM: p.latM, distM: p.distM))
                    }
                    let trajCol = bevPlan.blockedAhead
                        ? Color.orange
                        : (abs(bevPlan.avoidShiftM) >= 0.45 ? Color.yellow : Color(red: 0.20, green: 1.0, blue: 0.65))
                    ctx.stroke(traj, with: .color(trajCol), style: StrokeStyle(lineWidth: 2.6, lineCap: .round, lineJoin: .round))
                } else {
                    let steer = useFSD ? fsd.s0.s0Steer : model.leftStickX
                    let avoidShift = useFSD ? fsd.s0.obsAvoidShift : model.lastDirectCV.obstacleAvoidShift
                    var traj = Path()
                    traj.move(to: m2px(latM: 0, distM: 0))
                    for step in 1...10 {
                        let dm = Double(step) * 2.4
                        let t = dm / 24.0
                        let lat = steer * 4.2 * t * t + avoidShift * 2.4 * sin(t * Double.pi * 0.85)
                        traj.addLine(to: m2px(latM: lat, distM: dm))
                    }
                    ctx.stroke(traj, with: .color(Color(red: 0.20, green: 1.0, blue: 0.65)), style: StrokeStyle(lineWidth: 2.3, lineCap: .round))
                }

                // Plot Obstacles in metric BEV space
                if useFSD {
                    for obs in fsd.obstacles where obs.distM <= maxDistM {
                        let col = threatColor(obs.threat)
                        let center = m2px(latM: obs.lateralM, distM: obs.distM)
                        let pxW = max(8.0, min(w * 0.72, (obs.widthM / (halfLatM * 2.0)) * w))
                        let pxH: CGFloat = (obs.source == "DEPTH_WALL") ? 7.0 : (obs.label == "PILLAR" || obs.label == "POLE" ? 8.0 : 12.0)
                        let rect = CGRect(x: center.x - pxW * 0.5, y: center.y - pxH * 0.5, width: pxW, height: pxH)
                        ctx.fill(Path(roundedRect: rect, cornerRadius: 2.5), with: .color(col.opacity(0.82)))
                        ctx.stroke(Path(roundedRect: rect, cornerRadius: 2.5), with: .color(.white.opacity(0.75)), lineWidth: 0.8)
                    }
                } else {
                    for obs in model.lastDirectCV.cvObstacles {
                        let center = m2px(latM: obs.lateralM, distM: min(maxDistM, obs.distM))
                        let col: Color = obs.threat == 2 ? .red : (obs.threat == 1 ? .orange : .yellow)
                        let rect = CGRect(x: center.x - 6, y: center.y - 4, width: 12, height: 8)
                        ctx.fill(Path(roundedRect: rect, cornerRadius: 2), with: .color(col.opacity(0.85)))
                    }
                }

                // Plot Locked Intent Target Diamond + Lane-to-Target Guidance Curve on BEV Radar!
                let target = model.liveIntentTargetLock
                if target.active && target.distM > 0.5 && target.distM <= maxDistM {
                    let tp = m2px(latM: target.lateralM, distM: target.distM)
                    let startPt = m2px(latM: 0, distM: 2.0)
                    let ctrlPt = CGPoint(x: (startPt.x + tp.x) * 0.5, y: max(18, (startPt.y + tp.y) * 0.5 - 10))
                    var guide = Path()
                    guide.move(to: startPt)
                    guide.addQuadCurve(to: tp, control: ctrlPt)
                    ctx.stroke(guide, with: .color(Color(red: 1.0, green: 0.25, blue: 0.82).opacity(0.9)), style: StrokeStyle(lineWidth: 2.0, lineCap: .round, dash: [4, 3]))
                    var diamond = Path()
                    let dr: CGFloat = 6.5
                    diamond.move(to: CGPoint(x: tp.x, y: tp.y - dr))
                    diamond.addLine(to: CGPoint(x: tp.x + dr, y: tp.y))
                    diamond.addLine(to: CGPoint(x: tp.x, y: tp.y + dr))
                    diamond.addLine(to: CGPoint(x: tp.x - dr, y: tp.y))
                    diamond.closeSubpath()
                    ctx.fill(diamond, with: .color(Color(red: 1.0, green: 0.82, blue: 0.15)))
                    ctx.stroke(diamond, with: .color(Color(red: 1.0, green: 0.20, blue: 0.80)), lineWidth: 1.8)
                }

                // Ego Vehicle Marker at bottom center
                let egoRect = CGRect(x: w * 0.5 - 6.5, y: egoY - 9, width: 13, height: 17)
                ctx.fill(Path(roundedRect: egoRect, cornerRadius: 3), with: .color(Color.cyan))
                ctx.stroke(Path(roundedRect: egoRect, cornerRadius: 3), with: .color(.white), lineWidth: 1.2)
            }

            // Header + Distance Legend
            HStack(spacing: 3) {
                Text(useFSD ? "BEV 30m" : "BEV CV")
                    .font(.system(size: 8.5, weight: .black, design: .monospaced))
                    .foregroundColor(.cyan)
                Spacer()
                if useFSD {
                    Text(String(format: "%.1fm", min(40.0, fsd.s0.minCorridorDistM)))
                        .font(.system(size: 8.5, weight: .black, design: .monospaced))
                        .foregroundColor(fsd.s0.minCorridorDistM < 8.0 ? .red : (fsd.s0.minCorridorDistM < 16.0 ? .orange : .mint))
                }
            }
            .padding(.horizontal, 6)
            .padding(.top, 3)

            // Bottom BEV->S0 Feedback Readout (real planned steer + obstacle shift!)
            let bevPlanFoot = model.liveBEVLocalPlan
            if bevPlanFoot.valid || useFSD {
                HStack(spacing: 4) {
                    Text(String(format: "BEV→S0 %+.2f", bevPlanFoot.valid ? bevPlanFoot.bevSteer : fsd.s0.s0Steer))
                        .foregroundColor(abs(bevPlanFoot.avoidShiftM) >= 0.45 ? .yellow : .mint)
                    Spacer()
                    if abs(bevPlanFoot.avoidShiftM) >= 0.45 {
                        Text(String(format: "閃%+.1fm", bevPlanFoot.avoidShiftM))
                            .foregroundColor(.yellow)
                    } else if useFSD && fsd.s0.s0Brake > 0.05 {
                        Text(String(format: "BRK %d%%", Int((fsd.s0.s0Brake * 100).rounded())))
                            .foregroundColor(.red)
                    } else {
                        Text(String(format: "CLR %.0fm", min(40.0, bevPlanFoot.minClearanceM)))
                            .foregroundColor(bevPlanFoot.blockedAhead ? .red : .cyan)
                    }
                }
                .font(.system(size: 7.5, weight: .bold, design: .monospaced))
                .padding(.horizontal, 6)
                .padding(.bottom, 3)
                .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .bottom)
            }
        }
        .frame(width: radarW, height: radarH)
        .position(x: size.width - radarW * 0.5 - 8, y: size.height - radarH * 0.5 - 8)
    }

    // MARK: - 3b. Intent Target Highlight & Lane-Endpoint-to-Target Guidance Connector

    private func intentTargetLockAndConnector(size: CGSize) -> some View {
        let target = model.liveIntentTargetLock
        let fsd = model.lastANE.fsd
        let w = size.width
        let h = size.height
        return Group {
            if target.active {
                ZStack(alignment: .topLeading) {
                    Canvas { ctx, sz in
                        let sw = sz.width
                        let sh = sz.height
                        let tx = sw * target.anchorX
                        let ty = sh * target.anchorY
                        let endPt = CGPoint(x: tx, y: ty)

                        // Start from far endpoint of FSD safePath (or bottom center if lane not ready)
                        let startPt: CGPoint = {
                            if hasFreshFSD, let sx = fsd.lane.safePathX.first, let sy = fsd.lane.ysNorm.first {
                                return CGPoint(x: sw * sx, y: sh * sy)
                            }
                            return CGPoint(x: sw * 0.50, y: sh * 0.78)
                        }()

                        // 1. Glowing curved Bezier guidance line connecting Lane Endpoint -> Locked Target!
                        let ctrlPt = CGPoint(
                            x: startPt.x * 0.35 + endPt.x * 0.65,
                            y: min(startPt.y, endPt.y) - abs(endPt.x - startPt.x) * 0.16
                        )
                        var curve = Path()
                        curve.move(to: startPt)
                        curve.addQuadCurve(to: endPt, control: ctrlPt)

                        let magenta = Color(red: 1.0, green: 0.22, blue: 0.80)
                        let gold = Color(red: 1.0, green: 0.85, blue: 0.18)
                        ctx.stroke(curve, with: .color(magenta.opacity(0.35)), style: StrokeStyle(lineWidth: 8.0, lineCap: .round))
                        ctx.stroke(
                            curve,
                            with: .linearGradient(Gradient(colors: [Color(red: 0.20, green: 1.0, blue: 0.65), magenta, gold]), startPoint: startPt, endPoint: endPt),
                            style: StrokeStyle(lineWidth: 3.0, lineCap: .round, dash: [8, 5])
                        )

                        // 2. Target bounding highlight (solid corner lock for YOLO+CLIP+ViT, dashed zone for CLIP_TILE)
                        let box = CGRect(
                            x: sw * target.x1,
                            y: sh * target.y1,
                            width: max(18, sw * (target.x2 - target.x1)),
                            height: max(18, sh * (target.y2 - target.y1))
                        )
                        if target.source == "CLIP_TILE" {
                            ctx.fill(Path(roundedRect: box, cornerRadius: 8), with: .color(magenta.opacity(0.10)))
                            ctx.stroke(Path(roundedRect: box, cornerRadius: 8), with: .color(gold.opacity(0.85)), style: StrokeStyle(lineWidth: 2.0, dash: [7, 5]))
                        } else {
                            ctx.fill(Path(roundedRect: box, cornerRadius: 5), with: .color(magenta.opacity(0.14)))
                            ctx.stroke(Path(roundedRect: box, cornerRadius: 5), with: .color(gold), lineWidth: 2.6)
                        }

                        // 3. Endpoint Lock Diamond + Ring at ground contact (anchorX, anchorY)
                        let ring = Path(ellipseIn: CGRect(x: endPt.x - 11, y: endPt.y - 11, width: 22, height: 22))
                        ctx.stroke(ring, with: .color(magenta), lineWidth: 2.2)
                        var dia = Path()
                        let r: CGFloat = 6.0
                        dia.move(to: CGPoint(x: endPt.x, y: endPt.y - r))
                        dia.addLine(to: CGPoint(x: endPt.x + r, y: endPt.y))
                        dia.addLine(to: CGPoint(x: endPt.x, y: endPt.y + r))
                        dia.addLine(to: CGPoint(x: endPt.x - r, y: endPt.y))
                        dia.closeSubpath()
                        ctx.fill(dia, with: .color(gold))
                        ctx.stroke(dia, with: .color(.white), lineWidth: 1.2)
                    }
                    .frame(width: w, height: h)

                    // Floating Intent Target Badge above locked object
                    let badgeText = String(
                        format: "🎯 %@ • CLIP %.2f • %.1fm",
                        target.targetLabel, target.clipScore, target.distM
                    )
                    Text(badgeText)
                        .font(.system(size: 9.0, weight: .black, design: .monospaced))
                        .foregroundColor(.black)
                        .padding(.horizontal, 6)
                        .padding(.vertical, 2)
                        .background(
                            LinearGradient(
                                colors: [Color(red: 1.0, green: 0.85, blue: 0.20), Color(red: 1.0, green: 0.45, blue: 0.85)],
                                startPoint: .leading, endPoint: .trailing
                            )
                        )
                        .cornerRadius(4)
                        .shadow(color: Color.black.opacity(0.65), radius: 3)
                        .position(
                            x: max(90, min(w - 90, w * target.anchorX)),
                            y: max(16, h * target.y1 - 12)
                        )
                }
            }
        }
    }

    // MARK: - 4. Compact Telemetry Strip & Vehicle Gyro Badge

    private func fsdStatusBanner(size: CGSize) -> some View {
        let fsd = model.lastANE.fsd
        let label: String
        let isAlert: Bool
        if hasFreshFSD {
            let wallTag = fsd.s0.isFlatWall ? " 🚨WALL AHEAD!" : ""
            let obsCount = fsd.obstacles.count
            let structCount = fsd.obstacles.filter { $0.source != "YOLO+DEPTH" }.count
            let dFPS = model.lastANE.depthFPS
            let dTTC = model.lastANE.depthTTCSeconds
            let ttcTag = dTTC < 9.5 ? String(format: " • 3F-TTC %.1fs", dTTC) : ""
            label = String(
                format: "🛣️ Depth %.0fFPS[3F中位]%@ • 車道%d%%(%.1fm) • 障礙%d(3D:%d) • 最近%.1fm • 避障%+.2f%@",
                dFPS,
                ttcTag,
                Int((fsd.lane.laneConfidence * 100).rounded()),
                fsd.lane.laneWidthM,
                obsCount, structCount,
                min(40.0, fsd.s0.minCorridorDistM),
                fsd.s0.obsAvoidShift,
                wallTag
            )
            isAlert = fsd.s0.isFlatWall || fsd.s0.minCorridorDistM < 8.0
        } else {
            let cv = model.lastDirectCV
            label = String(
                format: "🛣️ 待機/預熱中 • CV車道 %+.2f (%d%%) • 等待 DepthAnythingV2...",
                cv.laneAimOffset, Int((cv.laneConfidence * 100).rounded())
            )
            isAlert = false
        }

        return Text(label)
            .font(.system(size: 9.0, weight: .bold, design: .monospaced))
            .foregroundColor(.white)
            .padding(.horizontal, 7)
            .padding(.vertical, 3)
            .background((isAlert ? Color.red : Color.black).opacity(0.76))
            .overlay(RoundedRectangle(cornerRadius: 5).stroke(laneTint.opacity(0.8)))
            .cornerRadius(5)
            .position(x: size.width * 0.44, y: size.height * 0.94)
    }

    private func vehicleGyroSignalBadge(size: CGSize) -> some View {
        let controllerYaw = model.liveCarGyroYawDeg
        let fallbackYaw: Double = {
            if abs(controllerYaw) >= 0.5 || model.liveRearAnchored {
                return controllerYaw
            }
            if model.lastDirectCV.purePursuitDetected {
                return model.lastDirectCV.purePursuitArrowDeg
            }
            if model.lastDirectCV.compassHeadingDeg >= 0 {
                var h = model.lastDirectCV.compassHeadingDeg
                if h > 180 { h -= 360 }
                return h
            }
            return 0.0
        }()
        let sig = model.liveTurnSignal
        let horn = model.liveHornActive
        let anchored = model.liveRearAnchored
        let showBadge = sig != 0 || horn || abs(fallbackYaw) >= 0.5 || anchored || model.isConfirmedDriving || hasFreshFSD
        return Group {
            if showBadge {
                HStack(spacing: 5) {
                    if sig < 0 {
                        Text("⬅️ 左轉燈").foregroundColor(.yellow)
                    } else if sig > 0 {
                        Text("➡️ 右轉燈").foregroundColor(.yellow)
                    }
                    Text(String(format: "🧭 車況陀螺儀 %+.0f°", fallbackYaw))
                        .foregroundColor(abs(fallbackYaw) > 25 ? .orange : .cyan)
                    if horn { Text("📯 喇叭").foregroundColor(.red) }
                    if anchored { Text("🎥 車尾鎖定").foregroundColor(.mint) }
                }
                .font(.system(size: 9.0, weight: .bold, design: .monospaced))
                .padding(.horizontal, 6)
                .padding(.vertical, 2.5)
                .background(Color.black.opacity(0.72))
                .overlay(RoundedRectangle(cornerRadius: 5).stroke(Color.cyan.opacity(0.6)))
                .cornerRadius(5)
                .position(x: size.width * 0.50, y: 16)
            }
        }
    }

    // MARK: - 5. Protagonist Box & Lightweight Legacy Fallbacks (When Depth isn't warmed up yet)

    @ViewBuilder
    private func characterOverlayBox(size: CGSize) -> some View {
        let ane = model.lastANE
        if ane.characterDetected && ane.characterBoxW > 0.02 && ane.characterBoxH > 0.04 && !model.isConfirmedDriving {
            let w = size.width
            let h = size.height
            ZStack(alignment: .topLeading) {
                RoundedRectangle(cornerRadius: 4)
                    .stroke(Color.green, lineWidth: 2.0)
                    .background(RoundedRectangle(cornerRadius: 4).fill(Color.green.opacity(0.08)))
                    .frame(width: max(14, w * ane.characterBoxW), height: max(14, h * ane.characterBoxH))
                Text("🧍 主角 (\(Int((ane.characterBoxH * 100).rounded()))%)")
                    .font(.system(size: 9.0, weight: .heavy, design: .monospaced))
                    .foregroundColor(.black)
                    .padding(.horizontal, 4)
                    .padding(.vertical, 1)
                    .background(Color.green.opacity(0.92))
                    .cornerRadius(3)
                    .offset(y: -15)
            }
            .offset(x: w * ane.characterBoxX, y: h * ane.characterBoxY)
        }
    }

    private func legacyCorridorCanvas(size: CGSize) -> some View {
        let cv = model.lastDirectCV
        return Canvas { ctx, sz in
            guard cv.laneDetected && cv.laneLeftBands.count >= 5 && cv.laneRightBands.count >= 5 else { return }
            let ys: [CGFloat] = [0.76, 0.70, 0.64, 0.58, 0.52]
            var poly = Path()
            poly.move(to: CGPoint(x: sz.width * cv.laneLeftBands[0], y: sz.height * ys[0]))
            for i in 1..<5 { poly.addLine(to: CGPoint(x: sz.width * cv.laneLeftBands[i], y: sz.height * ys[i])) }
            for i in stride(from: 4, through: 0, by: -1) { poly.addLine(to: CGPoint(x: sz.width * cv.laneRightBands[i], y: sz.height * ys[i])) }
            poly.closeSubpath()
            ctx.fill(poly, with: .color(Color.cyan.opacity(0.16)))
            ctx.stroke(poly, with: .color(Color.cyan.opacity(0.75)), lineWidth: 2.0)
        }
        .frame(width: size.width, height: size.height)
    }

    private func legacyObstacleBoxes(size: CGSize) -> some View {
        let w = size.width
        let h = size.height
        return ZStack(alignment: .topLeading) {
            ForEach(model.lastANE.detectedObjects.prefix(8)) { obj in
                let col: Color = obj.distanceTag == "NEAR" ? .red : (obj.distanceTag == "MID" ? .orange : .yellow)
                ZStack(alignment: .topLeading) {
                    RoundedRectangle(cornerRadius: 4)
                        .stroke(col, lineWidth: 1.8)
                        .frame(width: max(12, w * obj.w), height: max(12, h * obj.h))
                    Text("\(obj.label) \(obj.distanceTag)")
                        .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                        .foregroundColor(.black)
                        .padding(.horizontal, 4)
                        .padding(.vertical, 1)
                        .background(col.opacity(0.9))
                        .cornerRadius(3)
                        .offset(y: -14)
                }
                .offset(x: w * obj.x, y: h * obj.y)
            }
        }
    }
}
