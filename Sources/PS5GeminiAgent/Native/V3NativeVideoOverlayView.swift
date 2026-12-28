import AppKit
import CoreGraphics
import QuartzCore
import SwiftUI

/// Direct 60 FPS CALayer image view shared by the perception strip and the native video AR overlay.
/// Renders into a dedicated child `CALayer` sublayer so AppKit never overwrites `contents` on SwiftUI redraws,
/// and detaches on dismantle so background CPU work drops to zero when overlay/strip is hidden.
struct V3LiveCALayerImageView: NSViewRepresentable {
    let relay: V3PreviewLayerRelay
    let channel: V3PreviewLayerRelay.Channel
    let pixelated: Bool
    var transparentBackground: Bool = false

    final class LayerHostView: NSView {
        let contentLayer = CALayer()
        weak var attachedRelay: V3PreviewLayerRelay?
        var attachedChannel: V3PreviewLayerRelay.Channel?

        override init(frame frameRect: NSRect) {
            super.init(frame: frameRect)
            setupLayer()
        }
        required init?(coder: NSCoder) {
            super.init(coder: coder)
            setupLayer()
        }
        private func setupLayer() {
            wantsLayer = true
            layer?.backgroundColor = NSColor.clear.cgColor
            contentLayer.backgroundColor = NSColor.clear.cgColor
            contentLayer.contentsGravity = .resizeAspectFill
            contentLayer.masksToBounds = true
            contentLayer.actions = [
                "contents": NSNull(),
                "bounds": NSNull(),
                "position": NSNull()
            ]
            layer?.addSublayer(contentLayer)
        }
        override func layout() {
            super.layout()
            CATransaction.begin()
            CATransaction.setDisableActions(true)
            contentLayer.frame = bounds
            CATransaction.commit()
        }
    }

    func makeNSView(context: Context) -> LayerHostView {
        let v = LayerHostView()
        v.contentLayer.isOpaque = !transparentBackground
        v.contentLayer.contentsGravity = transparentBackground ? .resize : .resizeAspectFill
        v.contentLayer.magnificationFilter = pixelated ? .nearest : .linear
        v.contentLayer.minificationFilter = .linear
        v.attachedRelay = relay
        v.attachedChannel = channel
        relay.attach(layer: v.contentLayer, channel: channel)
        return v
    }

    func updateNSView(_ nsView: LayerHostView, context: Context) {
        let targetFilter: CALayerContentsFilter = pixelated ? .nearest : .linear
        if nsView.contentLayer.magnificationFilter != targetFilter {
            nsView.contentLayer.magnificationFilter = targetFilter
        }
        nsView.contentLayer.isOpaque = !transparentBackground
        nsView.contentLayer.contentsGravity = transparentBackground ? .resize : .resizeAspectFill
        if nsView.attachedRelay !== relay || nsView.attachedChannel != channel {
            if let prevRelay = nsView.attachedRelay, let prevCh = nsView.attachedChannel {
                prevRelay.detach(layer: nsView.contentLayer, channel: prevCh)
            }
            nsView.attachedRelay = relay
            nsView.attachedChannel = channel
            relay.attach(layer: nsView.contentLayer, channel: channel)
        }
    }

    static func dismantleNSView(_ nsView: LayerHostView, coordinator: ()) {
        if let prevRelay = nsView.attachedRelay, let prevCh = nsView.attachedChannel {
            prevRelay.detach(layer: nsView.contentLayer, channel: prevCh)
        }
        nsView.attachedRelay = nil
        nsView.attachedChannel = nil
        nsView.contentLayer.contents = nil
    }
}

/// Tracks third-person protagonist facing direction in screen-ground space:
/// `(0, -1)` = facing away from camera (normal forward), `(0, +1)` = facing TOWARD camera (left/right mirrored!).
@MainActor
final class V3NativeFacingTracker: ObservableObject {
    private(set) var fx: Double = 0.0
    private(set) var fy: Double = -1.0
    private var lastTs: TimeInterval = 0

    struct State {
        let fx: Double
        let fy: Double
        let lx: Double
        let ly: Double
        let rx: Double
        let facingCamera: Bool
        let facingSide: Bool
        let mirrorSign: Double
        let badgeZh: String
    }

    func update(
        s1State: V3S1State,
        lxInt: Int,
        lyInt: Int,
        rxInt: Int,
        minimapNav: V3MinimapNavSnapshot = .empty
    ) -> State {
        let now = Date().timeIntervalSinceReferenceDate
        let dt = lastTs > 0 ? max(0.01, min(0.25, now - lastTs)) : 0.05
        lastTs = now

        let lx = max(-1.0, min(1.0, Double(lxInt) / 32767.0))
        let ly = max(-1.0, min(1.0, Double(lyInt) / 32767.0))
        let rx = max(-1.0, min(1.0, Double(rxInt) / 32767.0))

        // Prefer ground-truth 360° player arrow heading from the bottom-left minimap when detected!
        if minimapNav.arrowDetected {
            let rad = minimapNav.arrowHeadingDeg * Double.pi / 180.0
            let tx = sin(rad)
            let ty = -cos(rad) // 0° -> (0, -1) forward; ±180° -> (0, +1) facing camera!
            let a = min(0.65, dt * 10.0)
            fx += (tx - fx) * a
            fy += (ty - fy) * a
        } else if s1State == .inVehicle {
            let a = min(0.35, dt * 5.0)
            fx += (0.0 - fx) * a
            fy += (-1.0 - fy) * a
        } else {
            let mag = hypot(lx, ly)
            if mag >= 0.14 {
                let tx = lx / mag
                let ty = ly / mag
                let a = min(0.45, dt * 6.5)
                fx += (tx - fx) * a
                fy += (ty - fy) * a
            } else if abs(rx) >= 0.12 {
                let dAng = -rx * dt * 2.1
                let ca = cos(dAng), sa = sin(dAng)
                let nfx = fx * ca - fy * sa
                let nfy = fx * sa + fy * ca
                fx = nfx
                fy = nfy
            }
        }
        let norm = hypot(fx, fy)
        if norm > 1e-4 {
            fx /= norm
            fy /= norm
        } else {
            fx = 0.0
            fy = -1.0
        }

        let facingCamera = (s1State != .inVehicle) && (fy > 0.22)
        let facingSide = (s1State != .inVehicle) && !facingCamera && (abs(fx) > 0.62)
        let badgeZh: String
        if facingCamera {
            badgeZh = "👤 面向鏡頭(鏡像)"
        } else if facingSide {
            badgeZh = fx < 0 ? "👤 側向左" : "👤 側向右"
        } else {
            badgeZh = ""
        }
        return State(
            fx: fx, fy: fy, lx: lx, ly: ly, rx: rx,
            facingCamera: facingCamera,
            facingSide: facingSide,
            mirrorSign: facingCamera ? -1.0 : 1.0,
            badgeZh: badgeZh
        )
    }
}

/// Native 60 FPS AR overlay matching Web Gateway (`ps5_web_gateway.py`):
/// 1. Smoothstep Depth Fog (`CALayer`, near 0..35% transparent -> far solid `#071022`)
/// 2. Borderless High-Contrast Vivid SemSeg (`CALayer`, protagonist/ego untouched!)
/// 3. Facing-Aware Classic Perspective Corridor + Sightline Extension Triangle + Object Name Pills + Compass/Telemetry
struct V3NativeVideoOverlayView: View {
    let previewRelay: V3PreviewLayerRelay
    let output: V3PipelineOutput
    let showDepthFog: Bool
    let showSemSeg: Bool
    let showNavCorridor: Bool
    @StateObject private var facingTracker = V3NativeFacingTracker()

    var body: some View {
        GeometryReader { geo in
            let aspect: CGFloat = 16.0 / 9.0
            let bw = geo.size.width
            let bh = geo.size.height
            let fittedW: CGFloat = (bw / max(1, bh) > aspect) ? (bh * aspect) : bw
            let fittedH: CGFloat = (bw / max(1, bh) > aspect) ? bh : (bw / aspect)

            ZStack {
                if showDepthFog {
                    V3LiveCALayerImageView(
                        relay: previewRelay,
                        channel: .depthFog,
                        pixelated: false,
                        transparentBackground: true
                    )
                    .allowsHitTesting(false)
                }
                if showSemSeg {
                    V3LiveCALayerImageView(
                        relay: previewRelay,
                        channel: .semSegVivid,
                        pixelated: false,
                        transparentBackground: true
                    )
                    .allowsHitTesting(false)
                }
                if showNavCorridor {
                    V3NativeSightlineCanvas(
                        output: output,
                        facing: facingTracker.update(
                            s1State: output.s1.state,
                            lxInt: Int(output.lx),
                            lyInt: Int(output.ly),
                            rxInt: Int(output.rx),
                            minimapNav: output.s1.minimapNav
                        )
                    )
                    .allowsHitTesting(false)
                }
            }
            .frame(width: fittedW, height: fittedH)
            .position(x: bw * 0.5, y: bh * 0.5)
        }
        .allowsHitTesting(false)
        .onDisappear {
            previewRelay.detach(channel: .depthFog)
            previewRelay.detach(channel: .semSegVivid)
        }
    }
}

private struct V3NativeSightlineCanvas: View {
    let output: V3PipelineOutput
    let facing: V3NativeFacingTracker.State

    private func detMeta(_ det: V3DetBox, isInVehicle: Bool) -> (name: String, color: Color) {
        if det.isEgo {
            return isInVehicle
                ? ("🚗 自車 (自身)", Color(red: 45/255, green: 212/255, blue: 191/255))
                : ("👤 主角 (已排除)", Color(red: 148/255, green: 163/255, blue: 184/255))
        }
        switch det.label.lowercased() {
        case "vehicle": return ("🚗 車輛", Color(red: 14/255, green: 165/255, blue: 233/255))
        case "person":  return ("🚶 行人", Color(red: 244/255, green: 63/255, blue: 94/255))
        case "door":    return ("🚪 車門", Color(red: 16/255, green: 185/255, blue: 129/255))
        case "obstacle":return ("🚧 障礙", Color(red: 249/255, green: 115/255, blue: 22/255))
        case "target":  return ("🎯 目標", Color(red: 192/255, green: 132/255, blue: 252/255))
        default:        return ("📦 物件", Color(red: 250/255, green: 204/255, blue: 21/255))
        }
    }

    var body: some View {
        let s1 = output.s1
        let s0 = output.s0
        let isInVehicle = (s1.state == .inVehicle)

        ZStack {
            // 1. Classic Perspective Sightline Corridor + Horizon Triangle + Top Compass Bar
            Canvas { ctx, size in
                let bw = size.width
                let bh = size.height
                guard bw >= 80, bh >= 60 else { return }
                let cx = bw * 0.5

                let clearL = s1.depthClearanceLeft
                let clearC = s1.depthClearanceCenter
                let clearR = s1.depthClearanceRight
                let minClr = min(clearL, min(clearC, clearR))
                let rcx = max(-1.0, min(1.0, s1.roadCenterX))
                let navSteer = max(-1.0, min(1.0, s1.navSteerAux))
                let hasGps = s1.hasGpsAux
                let riskVal = s0.riskProbCal
                let trajAim: Double = {
                    guard let last = s0.traj5.last, !last.isEmpty else { return 0.0 }
                    return max(-0.85, min(0.85, last[0]))
                }()
                let egoIntendedSteer = hasGps ? navSteer : (s1.hasRoad ? rcx * 0.80 : trajAim * 0.70)

                let isRed = riskVal > 0.60 || clearC < 0.25 || output.safetyBrakeActive
                let isOrg = !isRed && (riskVal > 0.35 || clearC < 0.45 || minClr < 0.28)
                let railColor: Color = isRed
                    ? Color(red: 239/255, green: 68/255, blue: 68/255)
                    : (isOrg ? Color(red: 249/255, green: 115/255, blue: 22/255) : Color(red: 34/255, green: 225/255, blue: 155/255))

                let egoDet = (!isInVehicle) ? s1.detections.first(where: { $0.isEgo }) : nil
                let anchorX = egoDet.map { max(bw * 0.28, min(bw * 0.72, CGFloat($0.cx) * bw)) } ?? cx
                let anchorY = egoDet.map { max(bh * 0.62, min(bh * 0.94, CGFloat($0.cy + $0.h * 0.42) * bh)) } ?? (bh * 0.95)

                let steps = 10
                var leftPts: [CGPoint] = []
                var rightPts: [CGPoint] = []
                var midPts: [CGPoint] = []
                leftPts.reserveCapacity(steps + 1)
                rightPts.reserveCapacity(steps + 1)
                midPts.reserveCapacity(steps + 1)
                var gradStartY: CGFloat = bh * 0.56
                var gradEndY: CGFloat = bh * 0.96

                if facing.facingCamera {
                    // Protagonist facing camera: mirror ego-left (-steer) -> screen RIGHT (+x)!
                    let stickActive = hypot(facing.lx, facing.ly) >= 0.14
                    let mirroredEgo = -egoIntendedSteer
                    let screenBias = max(-0.92, min(0.92,
                        stickActive ? (facing.lx * 0.55 + mirroredEgo * 0.45) : (mirroredEgo * 0.85 + facing.fx * 0.35)
                    ))
                    let yStart = max(bh * 0.60, min(bh * 0.76, anchorY - bh * 0.08))
                    let yEnd = bh * 0.97
                    let halfNear = bw * 0.055
                    let halfFront = bw * 0.21
                    gradStartY = yStart; gradEndY = yEnd
                    for i in 0...steps {
                        let t = CGFloat(i) / CGFloat(steps)
                        let y = yStart + (yEnd - yStart) * t
                        let halfW = halfNear * (1 - t) + halfFront * pow(t, 0.92)
                        let curveX = anchorX + CGFloat(screenBias) * bw * 0.26 * (t * t)
                        midPts.append(CGPoint(x: curveX, y: y))
                        leftPts.append(CGPoint(x: curveX - halfW, y: y))
                        rightPts.append(CGPoint(x: curveX + halfW, y: y))
                    }
                } else if facing.facingSide {
                    let sideSign: CGFloat = facing.fx >= 0 ? 1.0 : -1.0
                    let xStart = anchorX
                    let xEnd = max(bw * 0.10, min(bw * 0.90, anchorX + sideSign * bw * 0.30))
                    let yStart = min(bh * 0.92, anchorY)
                    let yEnd = max(bh * 0.58, yStart - bh * 0.16 + CGFloat(facing.fy) * bh * 0.10)
                    gradStartY = min(yStart, yEnd); gradEndY = max(yStart, yEnd)
                    for i in 0...steps {
                        let t = CGFloat(i) / CGFloat(steps)
                        let mx = xStart + (xEnd - xStart) * t
                        let my = yStart + (yEnd - yStart) * t
                        let halfH = bh * (0.095 * (1 - t) + 0.032 * t)
                        midPts.append(CGPoint(x: mx, y: my))
                        leftPts.append(CGPoint(x: mx, y: my - halfH))
                        rightPts.append(CGPoint(x: mx, y: my + halfH))
                    }
                } else {
                    let aimBias = max(-0.85, min(0.85, egoIntendedSteer + facing.fx * 0.25))
                    let yBot = bh * 0.96
                    let yTop = bh * 0.56
                    let halfBot = bw * 0.23
                    let halfTop = bw * 0.048
                    gradStartY = yTop; gradEndY = yBot
                    for i in 0...steps {
                        let t = CGFloat(i) / CGFloat(steps)
                        let y = yBot + (yTop - yBot) * t
                        let halfW = halfBot * pow(1 - t, 1.15) + halfTop * t
                        let curveX = cx + CGFloat(aimBias) * bw * 0.24 * (t * t)
                        midPts.append(CGPoint(x: curveX, y: y))
                        leftPts.append(CGPoint(x: curveX - halfW, y: y))
                        rightPts.append(CGPoint(x: curveX + halfW, y: y))
                    }
                }

                // Corridor ribbon fill
                var ribbon = Path()
                ribbon.move(to: leftPts[0])
                for i in 1...steps { ribbon.addLine(to: leftPts[i]) }
                for i in stride(from: steps, through: 0, by: -1) { ribbon.addLine(to: rightPts[i]) }
                ribbon.closeSubpath()
                ctx.fill(
                    ribbon,
                    with: .linearGradient(
                        Gradient(colors: [railColor.opacity(0.06), railColor.opacity(0.15), railColor.opacity(0.26)]),
                        startPoint: CGPoint(x: cx, y: gradStartY),
                        endPoint: CGPoint(x: cx, y: gradEndY)
                    )
                )

                // Depth rungs
                var rungs = Path()
                for i in stride(from: 2, to: steps, by: 2) {
                    rungs.move(to: leftPts[i])
                    rungs.addLine(to: rightPts[i])
                }
                ctx.stroke(rungs, with: .color(.white.opacity(0.14)), lineWidth: 1)

                // Left & Right glowing perspective rails
                for rail in [leftPts, rightPts] {
                    var p = Path()
                    p.move(to: rail[0])
                    for i in 1...steps { p.addLine(to: rail[i]) }
                    ctx.stroke(p, with: .color(railColor.opacity(0.35)), style: StrokeStyle(lineWidth: 6.0, lineCap: .round))
                    ctx.stroke(p, with: .color(railColor), style: StrokeStyle(lineWidth: 2.3, lineCap: .round))
                }

                // Dashed center sightline axis
                var axis = Path()
                axis.move(to: midPts[0])
                for i in 1...steps { axis.addLine(to: midPts[i]) }
                ctx.stroke(axis, with: .color(.white.opacity(0.42)), style: StrokeStyle(lineWidth: 1.4, dash: [6, 6]))

                // Forward Sightline Extension Triangle
                let pTip = midPts[steps]
                let pPrev = midPts[steps - 2]
                let ang = atan2(pTip.y - pPrev.y, pTip.x - pPrev.x)
                let triLen: CGFloat = 18
                let triHalf: CGFloat = 11
                var tri = Path()
                tri.move(to: CGPoint(x: pTip.x + cos(ang) * triLen, y: pTip.y + sin(ang) * triLen))
                tri.addLine(to: CGPoint(x: pTip.x + cos(ang + .pi * 0.5) * triHalf, y: pTip.y + sin(ang + .pi * 0.5) * triHalf))
                tri.addLine(to: CGPoint(x: pTip.x + cos(ang - .pi * 0.5) * triHalf, y: pTip.y + sin(ang - .pi * 0.5) * triHalf))
                tri.closeSubpath()
                let triFill = (facing.facingCamera || hasGps) ? Color.yellow.opacity(0.90) : railColor.opacity(0.86)
                ctx.fill(tri, with: .color(triFill))
                ctx.stroke(tri, with: .color(.white), lineWidth: 1.5)
            }

            // 2. Borderless Chinese Object-Name Pills (deduplicated ego label)
            GeometryReader { geo in
                let bw = geo.size.width
                let bh = geo.size.height
                let visibleDets: [V3DetBox] = {
                    var seenEgo = false
                    var out: [V3DetBox] = []
                    for d in s1.detections.prefix(8) {
                        if d.isEgo {
                            if seenEgo { continue }
                            seenEgo = true
                        }
                        out.append(d)
                    }
                    return out
                }()
                ForEach(Array(visibleDets.enumerated()), id: \.offset) { _, det in
                    let meta = detMeta(det, isInVehicle: isInVehicle)
                    let labelTxt = det.isEgo ? meta.name : "\(meta.name) \(Int((det.confidence * 100).rounded()))%"
                    let px = max(56, min(bw - 56, CGFloat(det.cx) * bw))
                    let py = max(48, min(bh - 52, CGFloat(det.cy - det.h * 0.5) * bh - 8))
                    HStack(spacing: 4) {
                        Circle().fill(meta.color).frame(width: 6, height: 6)
                        Text(labelTxt)
                            .font(.system(size: 10.5, weight: .bold))
                            .foregroundColor(det.isEgo ? Color(white: 0.82) : .white)
                            .lineLimit(1)
                    }
                    .padding(.horizontal, 7)
                    .padding(.vertical, 3)
                    .background(Color(red: 7/255, green: 12/255, blue: 23/255).opacity(det.isEgo ? 0.68 : 0.84))
                    .clipShape(Capsule())
                    .position(x: px, y: py)
                }
            }

            // 3. Top-Center Compass Bar & Bottom-Left V3.3 Telemetry Strip
            VStack {
                HStack(spacing: 8) {
                    let mn = s1.minimapNav
                    let arrowStr = mn.arrowDetected
                        ? String(format: "🧭箭頭%+.0f°", mn.arrowHeadingDeg)
                        : (!facing.badgeZh.isEmpty ? facing.badgeZh : "🧭箭頭--")
                    let gpsStr = mn.gpsRouteDetected
                        ? String(format: "🗺️修%+.0f°", mn.correctedTurnDeg)
                        : (s1.hasGpsAux ? String(format: "GPS%+.2f", s1.navSteerAux) : String(format: "路心%+.2f", s1.roadCenterX))
                    Text(facing.facingCamera ? "👤鏡像 · \(arrowStr)" : arrowStr)
                        .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                        .foregroundColor(facing.facingCamera ? .yellow : .white)
                    Text(gpsStr)
                        .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                        .foregroundColor(mn.gpsRouteDetected ? .green : .secondary)
                    Spacer(minLength: 6)
                    Text(String(format: "L%.0f C%.0f R%.0f%%", s1.depthClearanceLeft * 100, s1.depthClearanceCenter * 100, s1.depthClearanceRight * 100))
                        .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                        .foregroundColor(.cyan)
                }
                .padding(.horizontal, 10)
                .padding(.vertical, 5)
                .frame(maxWidth: 440)
                .background(Color(red: 7/255, green: 12/255, blue: 23/255).opacity(0.72))
                .overlay(
                    RoundedRectangle(cornerRadius: 7)
                        .stroke(facing.facingCamera ? Color.yellow.opacity(0.75) : Color.cyan.opacity(0.45), lineWidth: 1)
                )
                .cornerRadius(7)
                .padding(.top, 10)

                Spacer()

                HStack {
                    let riskPct = Int((s0.riskProbCal * 100).rounded())
                    Text("\(s1.state.displayNameZh)  |  🏎️ \(String(format: "%.2f", s0.egoSpeed))  |  ⚠️ Risk \(riskPct)%  |  FSM: \(output.fsmOverride.isEmpty ? "IDLE" : output.fsmOverride)")
                        .font(.system(size: 10.5, weight: .bold, design: .monospaced))
                        .foregroundColor(.white)
                        .padding(.horizontal, 10)
                        .padding(.vertical, 4)
                        .background(Color(red: 7/255, green: 12/255, blue: 23/255).opacity(0.74))
                        .overlay(
                            RoundedRectangle(cornerRadius: 6)
                                .stroke(riskPct > 50 ? Color.red : Color.cyan.opacity(0.45), lineWidth: 1)
                        )
                        .cornerRadius(6)
                    Spacer()
                }
                .padding(.leading, 10)
                .padding(.bottom, 10)
            }
        }
    }
}
