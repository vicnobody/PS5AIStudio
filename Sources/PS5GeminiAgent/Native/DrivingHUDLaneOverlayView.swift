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
                    // Show FSD Top-Left Pill & Bottom-Right 2D BEV Radar ONLY when BEV feedback is enabled!
                    if shouldRenderLane && model.moduleToggles.enableBEVFeedback {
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

            // 5. Highlighted GREEN Navigation Route on Gameplay Video
            if lane.safePathX.count == n {
                var safePath = Path()
                safePath.move(to: CGPoint(x: w * lane.safePathX[n - 1], y: h * lane.ysNorm[n - 1]))
                for i in stride(from: n - 2, through: 0, by: -1) {
                    safePath.addLine(to: CGPoint(x: w * lane.safePathX[i], y: h * lane.ysNorm[i]))
                }
                let navGreen = Color(red: 0.20, green: 1.0, blue: 0.45)
                ctx.stroke(safePath, with: .color(navGreen.opacity(0.36)), style: StrokeStyle(lineWidth: 9.0, lineCap: .round, lineJoin: .round))
                ctx.stroke(safePath, with: .color(navGreen), style: StrokeStyle(lineWidth: 3.2, lineCap: .round, lineJoin: .round))
            }

            // 6. Short-Term Green Navigation Target Reticle at y = 0.56
            let aimPt = CGPoint(x: w * lane.laneAimX, y: h * 0.56)
            let ringR: CGFloat = 10.0
            let aimRing = Path(ellipseIn: CGRect(x: aimPt.x - ringR, y: aimPt.y - ringR, width: ringR * 2, height: ringR * 2))
            ctx.stroke(aimRing, with: .color(Color(red: 0.22, green: 1.0, blue: 0.48)), lineWidth: 2.2)
            var cross = Path()
            cross.move(to: CGPoint(x: aimPt.x - 14, y: aimPt.y))
            cross.addLine(to: CGPoint(x: aimPt.x + 14, y: aimPt.y))
            cross.move(to: CGPoint(x: aimPt.x, y: aimPt.y - 14))
            cross.addLine(to: CGPoint(x: aimPt.x, y: aimPt.y + 14))
            ctx.stroke(cross, with: .color(Color(red: 0.22, green: 1.0, blue: 0.48).opacity(0.95)), lineWidth: 1.4)

            // 7. Horizon reference line + Nav-Coupled Dark-Depth Aim Reticle
            let hAim = model.lastANE.horizonAim
            let hy = h * (hAim.available ? hAim.vHorizonNorm : lane.yHorizon)
            var hLine = Path()
            hLine.move(to: CGPoint(x: w * 0.03, y: hy))
            hLine.addLine(to: CGPoint(x: w * 0.97, y: hy))
            ctx.stroke(hLine, with: .color(Color.cyan.opacity(hAim.available ? 0.55 : 0.32)), style: StrokeStyle(lineWidth: 1.2, dash: [6, 5]))

            if hAim.available {
                let darkPt = CGPoint(x: w * hAim.aimXNorm, y: min(h * 0.72, hy + h * 0.055))
                let darkCol: Color = hAim.imminentCollision
                    ? Color(red: 1.0, green: 0.22, blue: 0.22)
                    : (hAim.evadingVehicle ? Color(red: 1.0, green: 0.58, blue: 0.12) : Color(red: 0.08, green: 0.96, blue: 1.0))
                var sightRay = Path()
                sightRay.move(to: CGPoint(x: w * 0.50, y: h * 0.76))
                sightRay.addLine(to: darkPt)
                ctx.stroke(sightRay, with: .color(darkCol.opacity(0.65)), style: StrokeStyle(lineWidth: 2.2, lineCap: .round, dash: [5, 4]))

                let dRing = Path(ellipseIn: CGRect(x: darkPt.x - 11, y: darkPt.y - 11, width: 22, height: 22))
                ctx.stroke(dRing, with: .color(darkCol), lineWidth: 2.4)
                ctx.fill(Path(ellipseIn: CGRect(x: darkPt.x - 3.5, y: darkPt.y - 3.5, width: 7, height: 7)), with: .color(darkCol))

                let tagStr = hAim.evadingVehicle ? "EVADE CAR" : (hAim.navAligned ? "NAV×DARK" : "DARK AIM")
                ctx.draw(
                    Text(tagStr).font(.system(size: 8.5, weight: .black, design: .monospaced)).foregroundColor(darkCol),
                    at: CGPoint(x: darkPt.x, y: max(12, darkPt.y - 17))
                )
            }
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
                obsTagView(obs: obs, w: w, h: h)
            }
        }
    }

    private func obsTagView(obs: FSDDetectedObstacle, w: CGFloat, h: CGFloat) -> some View {
        let col = threatColor(obs.threat)
        let srcTag = obs.source == "YOLO+DEPTH" ? " [Y+D]" : " [D]"
        let ttcStr = obs.ttcSeconds.map { String(format: " TTC:%.1fs", $0) } ?? ""
        let tag = String(format: "%@ %.1fm%@%@", obs.label, obs.distM, srcTag, ttcStr)
        let px = max(54, min(w - 54, w * obs.cx))
        let py = max(12, h * obs.y1 - 8)
        return Text(tag)
            .font(.system(size: 8.5, weight: .black, design: .monospaced))
            .foregroundColor(.white)
            .padding(.horizontal, 4.5)
            .padding(.vertical, 1.5)
            .background(Color.black.opacity(0.78))
            .overlay(RoundedRectangle(cornerRadius: 3).stroke(col, lineWidth: 1.2))
            .cornerRadius(3)
            .position(x: px, y: py)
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
        let maxDistM = 3.0 // ±3.0m BEV @ 25cm/cell = 24x24 (backed by 12m memory!)
        let halfLatM = 3.0

        return ZStack(alignment: .topLeading) {
            RoundedRectangle(cornerRadius: 9)
                .fill(Color(red: 0.055, green: 0.065, blue: 0.088).opacity(0.88))
                .overlay(RoundedRectangle(cornerRadius: 9).stroke(Color.green.opacity(0.55), lineWidth: 1.2))

            Canvas { ctx, sz in
                let w = sz.width
                let h = sz.height
                let padTop: CGFloat = 16
                let padBot: CGFloat = 16
                let side = min(w - 8, max(20, h - padTop - padBot))
                let x0 = (w - side) * 0.5
                let y0 = padTop + max(0, (h - padTop - padBot - side) * 0.5)
                let cx = x0 + side * 0.5
                let cy = y0 + side * 0.5
                let pxPerM = (side * 0.5) / CGFloat(maxDistM)
                let cellN = 24
                let cellPx = side / CGFloat(cellN)

                func m2px(latM: Double, distM: Double) -> CGPoint {
                    let dx = max(-side * 0.5, min(side * 0.5, CGFloat(latM) * pxPerM))
                    let dy = max(-side * 0.5, min(side * 0.5, CGFloat(-distM) * pxPerM))
                    return CGPoint(x: cx + dx, y: cy + dy)
                }

                // Crisp 25cm gridlines (roads/movable stay BLANK!)
                for i in 0...cellN {
                    let isMajor = (i % 4 == 0)
                    let col = isMajor ? Color.white.opacity(0.18) : Color.white.opacity(0.06)
                    let gx = x0 + CGFloat(i) * cellPx
                    let gy = y0 + CGFloat(i) * cellPx
                    var vl = Path(); vl.move(to: CGPoint(x: gx, y: y0)); vl.addLine(to: CGPoint(x: gx, y: y0 + side))
                    var hl = Path(); hl.move(to: CGPoint(x: x0, y: gy)); hl.addLine(to: CGPoint(x: x0 + side, y: gy))
                    ctx.stroke(vl, with: .color(col), lineWidth: isMajor ? 0.8 : 0.4)
                    ctx.stroke(hl, with: .color(col), lineWidth: isMajor ? 0.8 : 0.4)
                }

                // Layer 1 (Base Map from 12m occupancy memory): Road=BLANK | Water=LIGHT BLUE | Obstacles=RED
                let occ = model.lastANE.occupancyGrid
                if occ.cells.count == occ.gridSize * occ.gridSize && occ.gridSize > 0 {
                    let gN = occ.gridSize
                    let halfG = Double(gN) * 0.5
                    let cM = occ.cellSizeM
                    let drawCellPx = max(2.2, CGFloat(cM) * pxPerM)
                    for gy in 0..<gN {
                        let distM = (halfG - (Double(gy) + 0.5)) * cM
                        let rowOff = gy * gN
                        for gx in 0..<gN {
                            let k = occ.cells[rowOff + gx]
                            guard k == 2 || k == 3 || k == 5 else { continue }
                            let latM = ((Double(gx) + 0.5) - halfG) * cM
                            guard abs(latM) <= halfLatM && abs(distM) <= maxDistM else { continue }
                            let pt = m2px(latM: latM, distM: distM)
                            let rect = CGRect(x: pt.x - drawCellPx * 0.5, y: pt.y - drawCellPx * 0.5, width: drawCellPx, height: drawCellPx)
                            ctx.fill(Path(rect), with: .color(k == 3 ? Color(red: 0.42, green: 0.80, blue: 1.0).opacity(0.78) : Color(red: 0.96, green: 0.22, blue: 0.24).opacity(0.88)))
                        }
                    }
                }

                // Layer 2 (Objects OVERWRITE Map State!): Cars & People overwrite terrain/water/wall!
                let cv = model.lastDirectCV
                if useFSD {
                    for obs in fsd.obstacles where abs(obs.lateralM) <= halfLatM + 0.5 && abs(obs.distM) <= maxDistM + 0.5 {
                        let upper = obs.label.uppercased()
                        let isPerson = ["PERSON", "PEDESTRIAN", "COP", "POLICE"].contains(upper)
                        let isCar = obs.source == "YOLO+DEPTH" && !isPerson
                        let c = m2px(latM: obs.lateralM, distM: obs.distM)
                        if isCar {
                            let cw = max(cellPx * 3, CGFloat(max(1.5, min(2.4, obs.widthM))) * pxPerM)
                            let ch = max(cellPx * 4, CGFloat(3.4) * pxPerM)
                            let rect = CGRect(x: c.x - cw * 0.5, y: c.y - ch * 0.5, width: cw, height: ch)
                            ctx.fill(Path(roundedRect: rect, cornerRadius: 2), with: .color(Color(red: 0.14, green: 0.80, blue: 0.96).opacity(0.92)))
                            ctx.stroke(Path(roundedRect: rect, cornerRadius: 2), with: .color(.white.opacity(0.8)), lineWidth: 0.8)
                        } else if isPerson {
                            let pCol: Color = (upper == "POLICE" || upper == "COP" || model.hudWantedStars > 0) ? .red : .yellow
                            let rect = CGRect(x: c.x - cellPx * 0.9, y: c.y - cellPx * 0.9, width: cellPx * 1.8, height: cellPx * 1.8)
                            ctx.fill(Path(roundedRect: rect, cornerRadius: 2), with: .color(pCol))
                        } else {
                            let ow = max(cellPx * 1.4, CGFloat(max(0.4, obs.widthM)) * pxPerM)
                            let rect = CGRect(x: c.x - ow * 0.5, y: c.y - cellPx * 0.6, width: ow, height: cellPx * 1.2)
                            ctx.fill(Path(rect), with: .color(Color(red: 0.96, green: 0.22, blue: 0.24).opacity(0.92)))
                        }
                    }
                }

                // Layer 3 (NO side lanes!): Highlighted GREEN Nav Route + Short-Term Target + Own Steering Arc!
                let navSteer: Double = cv.purePursuitDetected
                    ? max(-1.0, min(1.0, cv.purePursuitSteer))
                    : (cv.gpsDetected ? max(-1.0, min(1.0, cv.nearOffset * 0.65 + cv.farOffset * 0.35)) : (useFSD ? fsd.s0.s0Steer : model.leftStickX))
                var navPath = Path()
                navPath.move(to: CGPoint(x: cx, y: cy))
                var shortTargetPt = m2px(latM: 0, distM: 2.1)
                for step in 1...10 {
                    let dm = Double(step) * 0.30
                    let ang = navSteer * 0.75 * (0.45 + 0.55 * (dm / 3.0))
                    let pt = m2px(latM: sin(ang) * dm, distM: cos(ang) * dm)
                    navPath.addLine(to: pt)
                    if step == 7 { shortTargetPt = pt }
                }
                ctx.stroke(navPath, with: .color(Color(red: 0.16, green: 1.0, blue: 0.42).opacity(0.32)), style: StrokeStyle(lineWidth: 5.5, lineCap: .round))
                ctx.stroke(navPath, with: .color(Color(red: 0.22, green: 1.0, blue: 0.48)), style: StrokeStyle(lineWidth: 2.2, lineCap: .round))

                // Own Steering Arc (white curve — expected to overlap green short-term target!)
                let steer = useFSD ? (fsd.s0.s0Steer * 0.55 + model.leftStickX * 0.45) : model.leftStickX
                var steerArc = Path()
                steerArc.move(to: CGPoint(x: cx, y: cy))
                for step in 1...10 {
                    let dm = Double(step) * 0.28
                    let ang = steer * 0.75 * (0.45 + 0.55 * (dm / 2.8))
                    steerArc.addLine(to: m2px(latM: sin(ang) * dm, distM: cos(ang) * dm))
                }
                ctx.stroke(steerArc, with: .color(.white.opacity(0.95)), style: StrokeStyle(lineWidth: 1.8, lineCap: .round))

                // Green Short-Term Target Crosshair
                ctx.stroke(Path(ellipseIn: CGRect(x: shortTargetPt.x - 5, y: shortTargetPt.y - 5, width: 10, height: 10)), with: .color(Color(red: 0.22, green: 1.0, blue: 0.48)), lineWidth: 1.6)

                // Ego marker at center
                var egoTri = Path()
                egoTri.move(to: CGPoint(x: cx, y: cy - 6.5))
                egoTri.addLine(to: CGPoint(x: cx - 4.5, y: cy + 5))
                egoTri.addLine(to: CGPoint(x: cx + 4.5, y: cy + 5))
                egoTri.closeSubpath()
                ctx.fill(egoTri, with: .color(.white))
                ctx.stroke(egoTri, with: .color(.green), lineWidth: 1.1)
            }

            // Header + Distance Legend
            HStack(spacing: 3) {
                Text("BEV ±3m (25cm)")
                    .font(.system(size: 8.2, weight: .black, design: .monospaced))
                    .foregroundColor(.green)
                Spacer()
                Text("記憶12m")
                    .font(.system(size: 7.5, weight: .bold, design: .monospaced))
                    .foregroundColor(.white.opacity(0.75))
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
