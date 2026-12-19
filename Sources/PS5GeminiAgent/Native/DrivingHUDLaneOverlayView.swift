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
        return model.isConfirmedDriving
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
                if shouldRenderLane && showLaneLayer {
                    laneCorridorCanvas(size: vRect.size)
                    drivableRoadBadge(size: vRect.size)
                }
                if showYoloLayer {
                    characterOverlayBox(size: vRect.size)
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
        let road = model.lastANE.lightweightCV.road
        let ttc = model.lastANE.lightweightCV.approach
        let roadText = String(format: "🛣️ 柏油中心 %+.2f (%d%%)", road.asphaltLaneOffset, Int((road.asphaltCoverage * 100).rounded()))
        let warnText = road.onSidewalkRisk ? " ⚠️偏離車道" : ""
        let ttcText = (ttc.hasClosingFastHazard && ttc.minTTCSeconds != nil) ? String(format: " • 🚨TTC %.1fs", ttc.minTTCSeconds ?? 9.9) : ""
        return Text(roadText + warnText + ttcText)
            .font(.system(size: 9.5, weight: .bold, design: .monospaced))
            .foregroundColor(.white)
            .padding(.horizontal, 7)
            .padding(.vertical, 3)
            .background((road.onSidewalkRisk || ttc.hasClosingFastHazard ? Color.red : Color.black).opacity(0.68))
            .overlay(RoundedRectangle(cornerRadius: 5).stroke(laneTint.opacity(0.7)))
            .cornerRadius(5)
            .position(x: size.width * 0.50, y: size.height * 0.88)
    }

    // MARK: - Curved Driving Lane Corridor + Direction Arrow + 3-Zone Depth Gates

    private func laneCorridorCanvas(size: CGSize) -> some View {
        let w = size.width
        let h = size.height
        let ane = model.lastANE
        let steerNorm = max(-1.0, min(1.0, Double(model.lastAppliedLX) / 32767.0))
        let biasNorm = max(-1.0, min(1.0, ane.depthSteerBias))
        let tint = laneTint

        return Canvas { ctx, _ in
            // Perspective lane anchors: bottom hood (y=0.80) -> far horizon (y=0.38)
            let botY = h * 0.82
            let topY = h * 0.38
            let midY = h * 0.58

            let botCenterX = w * 0.50
            let botHalfW = w * 0.21
            let topHalfW = w * 0.075

            // Curve top center horizontally with active steering command
            let curveShift = CGFloat(steerNorm) * w * 0.16
            let topCenterX = botCenterX + curveShift
            let midCenterX = botCenterX + curveShift * 0.42

            let botLeft = CGPoint(x: botCenterX - botHalfW, y: botY)
            let botRight = CGPoint(x: botCenterX + botHalfW, y: botY)
            let topLeft = CGPoint(x: topCenterX - topHalfW, y: topY)
            let topRight = CGPoint(x: topCenterX + topHalfW, y: topY)

            let ctrlLeft = CGPoint(x: midCenterX - (botHalfW + topHalfW) * 0.46, y: midY)
            let ctrlRight = CGPoint(x: midCenterX + (botHalfW + topHalfW) * 0.46, y: midY)

            // 1. Translucent Lane Carpet Fill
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

            // 2. Crisp Left & Right Lane Boundary Rails
            var leftRail = Path()
            leftRail.move(to: botLeft)
            leftRail.addQuadCurve(to: topLeft, control: ctrlLeft)
            var rightRail = Path()
            rightRail.move(to: botRight)
            rightRail.addQuadCurve(to: topRight, control: ctrlRight)

            ctx.stroke(leftRail, with: .color(tint.opacity(0.92)), lineWidth: 2.5)
            ctx.stroke(rightRail, with: .color(tint.opacity(0.92)), lineWidth: 2.5)

            // 3. Center Trajectory Spine + Forward Direction Arrowhead
            var spine = Path()
            spine.move(to: CGPoint(x: botCenterX, y: botY - 4))
            spine.addQuadCurve(
                to: CGPoint(x: topCenterX, y: topY + 6),
                control: CGPoint(x: midCenterX, y: midY)
            )
            ctx.stroke(
                spine,
                with: .color(Color.white.opacity(0.85)),
                style: StrokeStyle(lineWidth: 2.0, dash: [8, 6])
            )

            // Arrowhead at top of trajectory spine
            let tip = CGPoint(x: topCenterX, y: topY + 2)
            var arrow = Path()
            arrow.move(to: tip)
            arrow.addLine(to: CGPoint(x: tip.x - 8, y: tip.y + 12))
            arrow.addLine(to: CGPoint(x: tip.x + 8, y: tip.y + 12))
            arrow.closeSubpath()
            ctx.fill(arrow, with: .color(tint))

            // 4. Recommended 3D Open-Path Evasion Vector (shown when Depth3D/YOLO suggests steering around obstacle)
            if ane.depthAvailable && (ane.frontCollisionRisk || abs(biasNorm) > 0.25) {
                let avoidTopX = botCenterX + CGFloat(biasNorm) * w * 0.22
                var avoidPath = Path()
                avoidPath.move(to: CGPoint(x: botCenterX, y: botY - 8))
                avoidPath.addQuadCurve(
                    to: CGPoint(x: avoidTopX, y: topY + 14),
                    control: CGPoint(x: (botCenterX + avoidTopX) * 0.5, y: midY)
                )
                ctx.stroke(
                    avoidPath,
                    with: .color(Color.green.opacity(0.9)),
                    style: StrokeStyle(lineWidth: 2.4, dash: [4, 4])
                )
            }

            // 5. 3-Zone Forward Depth Gate Band (L | C | R at y = 33%..65%, matching ANEPerceptor corridor)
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
