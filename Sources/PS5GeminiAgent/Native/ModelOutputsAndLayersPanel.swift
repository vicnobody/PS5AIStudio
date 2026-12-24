import AppKit
import SwiftUI

/// Dedicated Per-Model Live Output Inspector + Live DualSense Gamepad + Visual Layer Overlay Controls.
/// In `compactSideMode` (docked directly beside Game Video), tightly packs:
/// - Top: Live DualSense Controller + Overlay Layer toggles
/// - Bottom: Consolidated Depth3D / HUD / YOLO + Lane dense readout, Detected Objects, Depth3D Heatmap, and Top-Right HUD Crop
/// with strictly fixed computed geometry for ZERO layout jitter.
struct ModelOutputsAndLayersPanel: View {
    @ObservedObject var model: NativePS5StudioModel
    @Binding var showLaneOverlay: Bool
    @Binding var showYoloOverlay: Bool
    @Binding var showDepthSidePanel: Bool
    var compactSideMode: Bool = false
    @State private var isEmbeddedXPUExpanded: Bool = true
    @State private var isLegacyBEVExpanded: Bool = false
    @State private var depthXpuMode: Int = 0 // 0 = Depth3D + xPU 並排, 1 = 純 xPU 展開, 2 = 純 Depth3D + HUD

    var body: some View {
        if compactSideMode {
            compactSideBody
        } else {
            VStack(alignment: .leading, spacing: 8) {
                layerToggleBar
                perModelGrid
            }
            .padding(9)
            .background(Color.black.opacity(0.28))
            .cornerRadius(9)
            .overlay(RoundedRectangle(cornerRadius: 9).stroke(Color.cyan.opacity(0.28)))
        }
    }

    // MARK: - Spatial Map-First Cockpit — 4-Row Un-Crowded Right Telemetry Tower (ALL OPEN by default!)
    // Row 1 (24px):        Intent Action Chain step-by-step LED lights (100% width)
    // Row 2 (~44% H):      HERO Full-Width BEV Bird's-Eye Grid (+10m fwd / -3m rear / ±6.5m, 1:1 aligned with Minimap!)
    // Row 3 (~22% H):      DualSense Pad (30%) | Integrated Perception (43%) | Detected Objects w/ ViT+Dist+TTC (27%)
    // Row 4 (~34% H):      Full-Width xPU 60f (4 stacked bars + wide readable all-tasks latency table)
    // (1. Minimap Crop, 3. Depth Mask, 4. Obstacle Mask sit in the spacious 3-pane Spatial Lab under Game Video!)

    private var compactSideBody: some View {
        GeometryReader { geo in
            let w = max(280, geo.size.width)
            let h = max(320, geo.size.height)
            let pad: CGFloat = 5
            let gap: CGFloat = 5
            let innerW = max(260, w - pad * 2)
            let innerH = max(300, h - pad * 2)

            let intentBarH: CGFloat = 24
            let remH = max(260, innerH - intentBarH - gap)

            // Row 2: Pure Route + Vehicle-Width Deepest-Depth Corridor Card (Hero, NO BEV!)
            let bevHeroH = min(300, max(190, floor(remH * 0.36)))

            // Row 3: DualSense + Integrated Perception + Detected Objects
            let dataH = min(170, max(112, floor(remH * 0.21)))
            let padW = floor((innerW - gap * 2) * 0.30)
            let percW = floor((innerW - gap * 2) * 0.43)
            let objsW = max(100, innerW - padW - percW - gap * 2)

            // Row 3b (Below Depth/Perception): Legacy BEV collapsible drawer (DEFAULT COLLAPSED, 22px header only!)
            let bevDrawerH: CGFloat = isLegacyBEVExpanded ? min(240, max(155, floor(remH * 0.26))) : 22

            // Row 4: Full-Width xPU 60f (4 bars + wide scrollable latency table — fills all remaining height cleanly!)
            let xpuH = max(120, remH - bevHeroH - dataH - bevDrawerH - gap * 3)

            VStack(spacing: gap) {
                // Row 1: Step-by-Step Intent LED Lights
                compactIntentLightsBar(width: innerW, height: intentBarH)

                // Row 2: Pure Route + 15-Bin Vehicle-Width Depth Corridor Card
                compactLaneAndGyroCard(width: innerW, height: bevHeroH)
                    .frame(width: innerW, height: bevHeroH)

                // Row 3: DualSense Gamepad + Integrated Perception + Detected Objects
                HStack(alignment: .top, spacing: gap) {
                    compactGamepadCard(width: padW, height: dataH)
                        .frame(width: padW, height: dataH)
                    unifiedPerceptionCard(height: dataH)
                        .frame(width: percW, height: dataH)
                    compactDetectedObjectsBox(height: dataH)
                        .frame(width: objsW, height: dataH)
                }
                .frame(width: innerW, height: dataH, alignment: .topLeading)

                // Row 3b: Collapsed-by-default Legacy BEV Drawer placed BELOW Perception/Depth
                collapsedLegacyBEVDrawer(width: innerW, height: bevDrawerH)
                    .frame(width: innerW, height: bevDrawerH)

                // Row 4: Full-Width xPU 60f Profiler + Complete Readable Task Latency Table
                SystemResourceChartPanelView(model: model, isExpanded: $isEmbeddedXPUExpanded, fixedHeight: xpuH)
                    .frame(width: innerW, height: xpuH)
            }
            .padding(pad)
            .frame(width: w, height: h, alignment: .topLeading)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(Color(red: 0.044, green: 0.058, blue: 0.092))
        .clipped()
    }

    /// Collapsible Legacy BEV Drawer placed BELOW Perception/Depth (DEFAULT COLLAPSED & OFF).
    /// Keeps the main cockpit 100% focused on Pure Route + Vehicle-Width Depth Corridor while still allowing
    /// manual inspection or re-enabling BEV feedback whenever desired.
    private func collapsedLegacyBEVDrawer(width: CGFloat, height: CGFloat) -> some View {
        let bevOn = model.moduleToggles.enableBEVFeedback
        return VStack(alignment: .leading, spacing: 3) {
            HStack(spacing: 6) {
                Button {
                    withAnimation(.easeInOut(duration: 0.15)) {
                        isLegacyBEVExpanded.toggle()
                    }
                } label: {
                    HStack(spacing: 4) {
                        Image(systemName: isLegacyBEVExpanded ? "chevron.down" : "chevron.right")
                            .font(.system(size: 8.5, weight: .bold))
                            .foregroundColor(.secondary)
                        Text("🗺️ 舊版 BEV（已放棄・預設收折）")
                            .font(.system(size: 9.0, weight: .bold))
                            .foregroundColor(bevOn ? .green : .secondary)
                    }
                }
                .buttonStyle(.plain)
                Spacer()
                Text(bevOn ? "回饋 ON" : "回饋 OFF")
                    .font(.system(size: 8.0, weight: .bold, design: .monospaced))
                    .foregroundColor(bevOn ? .green : .secondary)
                Button {
                    let next = !model.moduleToggles.enableBEVFeedback
                    model.moduleToggles.enableBEVFeedback = next
                    model.saveModuleToggles()
                    model.setFSDLiveHUDEnabled(next)
                } label: {
                    Text(bevOn ? "關閉回饋" : "啟用回饋")
                        .font(.system(size: 7.5, weight: .bold))
                        .foregroundColor(bevOn ? .orange : .cyan)
                        .padding(.horizontal, 5)
                        .padding(.vertical, 1.5)
                        .background(Color.white.opacity(0.08))
                        .cornerRadius(3)
                }
                .buttonStyle(.plain)
            }
            .padding(.horizontal, 7)
            .frame(height: 22)

            if isLegacyBEVExpanded {
                let occ = model.lastANE.occupancyGrid
                VStack(alignment: .leading, spacing: 4) {
                    Text(bevOn
                         ? "✅ BEV 回饋已手動啟用（紅牆 \(occ.redWallCount) • 水 \(occ.waterCellCount) • 物件 \(occ.objects.count)）"
                         : "⏸️ BEV 已停用，不參與任何方向盤/油門/煞車控制。目前由上方「純路線 + 15槽車寬安全走廊」獨佔控車。")
                        .font(.system(size: 9.0, design: .monospaced))
                        .foregroundColor(bevOn ? .mint : .secondary)
                        .fixedSize(horizontal: false, vertical: true)
                    if bevOn && occ.gridSize > 0 && occ.cells.count == occ.gridSize * occ.gridSize {
                        Canvas { ctx, sz in
                            let side = min(sz.width, sz.height) - 4
                            let ox = (sz.width - side) * 0.5
                            let oy = (sz.height - side) * 0.5
                            let gN = occ.gridSize
                            let cellPx = side / CGFloat(gN)
                            for gy in 0..<gN {
                                for gx in 0..<gN {
                                    let k = occ.cells[gy * gN + gx]
                                    guard k >= 2 else { continue }
                                    let r = CGRect(x: ox + CGFloat(gx) * cellPx, y: oy + CGFloat(gy) * cellPx, width: max(1.5, cellPx), height: max(1.5, cellPx))
                                    let c: Color = (k == 3) ? .cyan : ((k == 6) ? .brown : .red.opacity(0.75))
                                    ctx.fill(Path(r), with: .color(c))
                                }
                            }
                            ctx.fill(Path(ellipseIn: CGRect(x: sz.width * 0.5 - 3.5, y: sz.height * 0.5 - 3.5, width: 7, height: 7)), with: .color(.green))
                        }
                        .frame(maxWidth: .infinity, maxHeight: .infinity)
                        .background(Color.black.opacity(0.45))
                        .cornerRadius(4)
                    }
                }
                .padding(.horizontal, 8)
                .padding(.bottom, 6)
            }
        }
        .frame(width: width, height: height, alignment: .topLeading)
        .background(Color(red: 0.055, green: 0.068, blue: 0.098))
        .cornerRadius(6)
        .overlay(RoundedRectangle(cornerRadius: 6).stroke(bevOn ? Color.green.opacity(0.35) : Color.white.opacity(0.10), lineWidth: 0.8))
    }

    /// Compact Top-Right Half-Column Card: Pure Route + Vehicle-Width Depth Corridor & Control Sliders.
    private func compactLaneAndGyroCard(width: CGFloat, height: CGFloat) -> some View {
        let bevEnabled = false // Main Row 2 card is now dedicated strictly to Pure Route + Vehicle-Width Depth Corridor; Legacy BEV lives collapsed below Depth!
        let fsd = model.lastANE.fsd
        let hasFSD = false
        let yaw = model.liveCarGyroYawDeg
        let sig = model.liveTurnSignal
        let horn = model.liveHornActive
        let anchored = model.liveRearAnchored
        let target = model.liveIntentTargetLock
        let headerH: CGFloat = 17
        let sliderBarH: CGFloat = 34
        let bodyH = max(120, height - headerH - sliderBarH - 8)
        let radarD = min(bodyH, max(160, floor(width * 0.62)))
        let isMenuSuppressed = model.isPausedForVLM
            || model.activeBranch == .menuOCR
            || model.lastANE.cvMode == "menu_or_cutscene"
            || model.lastANE.cvMode == "menu_cv"
            || model.lastANE.multiTileVision.menuDetected

        func threatCol(_ t: String) -> Color {
            if t == "RED" { return Color(red: 1.0, green: 0.24, blue: 0.24) }
            if t == "ORANGE" { return Color(red: 1.0, green: 0.62, blue: 0.12) }
            return Color(red: 1.0, green: 0.88, blue: 0.20)
        }

        func railCol(_ k: String) -> Color {
            switch k {
            case "YELLOW": return Color(red: 1.0, green: 0.86, blue: 0.16)
            case "WHITE": return Color.white.opacity(0.95)
            case "CURB": return Color(red: 1.0, green: 0.55, blue: 0.18)
            default: return Color.cyan.opacity(0.85)
            }
        }

        return VStack(alignment: .leading, spacing: 2) {
            // Header: Title + Gyro Yaw + Turn Signal (BEV abandoned & collapsed below)
            HStack(spacing: 4) {
                Text("🧭 2. 純路線 + 車寬安全 Depth 走廊 (過阻尼)")
                    .font(.system(size: 9.2, weight: .bold))
                    .foregroundColor(.cyan)
                    .lineLimit(1)
                Spacer(minLength: 2)
                if sig < 0 {
                    Text("⬅️左燈").font(.system(size: 8, weight: .black)).foregroundColor(.yellow)
                } else if sig > 0 {
                    Text("➡️右燈").font(.system(size: 8, weight: .black)).foregroundColor(.yellow)
                }
                if horn {
                    Text("📯").font(.system(size: 8))
                }
                if anchored {
                    Text("🎥鎖尾").font(.system(size: 7.8, weight: .bold)).foregroundColor(.mint)
                }
                Text(String(format: "%+.0f°", yaw))
                    .font(.system(size: 8.5, weight: .black, design: .monospaced))
                    .monospacedDigit()
                    .foregroundColor(abs(yaw) > 25 ? .orange : .cyan)
            }
            .padding(.horizontal, 5)
            .frame(height: headerH)

            HStack(spacing: 4) {
                // Left sub-strip: Gyro dial bar + FSD Lane & S0 telemetry (all moved cleanly off the video!)
                VStack(alignment: .leading, spacing: 2.5) {
                    // Compact Gyro Compass Gauge (-90..+90 deg)
                    HStack(spacing: 3) {
                        Text("🧭")
                            .font(.system(size: 8))
                        GeometryReader { g in
                            let mid = g.size.width * 0.5
                            let norm = max(-1.0, min(1.0, yaw / 90.0))
                            ZStack(alignment: .leading) {
                                Capsule().fill(Color.white.opacity(0.10))
                                Rectangle().fill(Color.white.opacity(0.35)).frame(width: 1).offset(x: mid)
                                Capsule()
                                    .fill(abs(yaw) > 25 ? Color.orange : Color.cyan)
                                    .frame(width: max(3, abs(norm) * mid))
                                    .offset(x: norm >= 0 ? mid : (mid + norm * mid))
                            }
                        }
                        .frame(height: 6)
                    }
                    .frame(height: 11)

                    if bevEnabled {
                        if hasFSD {
                            let structCnt = fsd.obstacles.filter { $0.source != "YOLO+DEPTH" }.count
                            denseRow(
                                tag: "道",
                                tagColor: fsd.s0.isFlatWall ? .red : .cyan,
                                text: String(format: "%d%% %.1fm • 瞄%+.2f", Int((fsd.lane.laneConfidence * 100).rounded()), fsd.lane.laneWidthM, fsd.lane.laneAimOffset),
                                valueColor: .white
                            )
                            denseRow(
                                tag: "障",
                                tagColor: fsd.s0.minCorridorDistM < 8.0 ? .red : (fsd.s0.minCorridorDistM < 16.0 ? .orange : .mint),
                                text: String(format: "%d(3D:%d) 近%.1fm%@", fsd.obstacles.count, structCnt, min(40.0, fsd.s0.minCorridorDistM), fsd.s0.isFlatWall ? " 🚨牆!" : ""),
                                valueColor: fsd.s0.isFlatWall || fsd.s0.minCorridorDistM < 8.0 ? .red : .white
                            )
                            denseRow(
                                tag: "S0",
                                tagColor: fsd.s0.s0Brake > 0.05 ? .red : .mint,
                                text: fsd.s0.s0Brake > 0.05
                                    ? String(format: "轉%+.2f • 🚨煞%d%% • %.1fms", fsd.s0.s0Steer, Int((fsd.s0.s0Brake * 100).rounded()), fsd.cvMs)
                                    : String(format: "轉%+.2f • 油%d%% • %.1fms", fsd.s0.s0Steer, Int((fsd.s0.s0Throttle * 100).rounded()), fsd.cvMs),
                                valueColor: fsd.s0.s0Brake > 0.05 ? .red : .mint
                            )
                        } else {
                            let cv = model.lastDirectCV
                            denseRow(
                                tag: "道",
                                tagColor: .cyan,
                                text: String(format: "CV瞄%+.2f (%d%%)", cv.laneAimOffset, Int((cv.laneConfidence * 100).rounded())),
                                valueColor: .secondary
                            )
                            denseRow(
                                tag: "S0",
                                tagColor: .gray,
                                text: model.fsdLiveHUDEnabled ? "FSD 214×120 預熱中..." : "開啟 BEV 即顯示",
                                valueColor: .secondary
                            )
                        }
                        // Bird's-Eye VO & Unclimbable Red-Wall / Water / Stairs status row
                        let occ = model.lastANE.occupancyGrid
                        denseRow(
                            tag: occ.stairsAhead ? "🪜" : (occ.redWallCount > 0 ? "🟥" : "VO"),
                            tagColor: occ.stairsAhead ? .green : (occ.detourActive ? .red : (occ.voValid ? .cyan : .gray)),
                            text: occ.detourActive && !occ.detourReasonZh.isEmpty
                                ? occ.detourReasonZh
                                : (occ.stairsAhead
                                    ? "🪜 偵測樓梯可通行 • " + String(format: "%.1fm/s", occ.voSpeedMps)
                                    : String(format: "%.1fm/s • 紅牆%d 水%d 梯%d", occ.voSpeedMps, occ.redWallCount, occ.waterCellCount, occ.stairsCellCount)),
                            valueColor: occ.stairsAhead ? .green : (occ.detourActive ? .orange : (occ.voValid ? .white : .secondary))
                        )
                        let hAimRow = model.lastANE.horizonAim
                        if hAimRow.available {
                            denseRow(
                                tag: hAimRow.evadingVehicle ? "避車" : (hAimRow.navAligned ? "重合" : "深遠"),
                                tagColor: hAimRow.imminentCollision ? .red : (hAimRow.evadingVehicle ? .orange : .cyan),
                                text: hAimRow.summaryZh,
                                valueColor: hAimRow.imminentCollision ? .red : (hAimRow.evadingVehicle ? .orange : .cyan)
                            )
                        }
                    } else {
                        let cv = model.lastDirectCV
                        let ane = model.lastANE
                        denseRow(
                            tag: "線",
                            tagColor: cv.purePursuitDetected ? .green : .orange,
                            text: cv.purePursuitDetected
                                ? String(format: "GPS導航 瞄%+.2f • 偏%+.0f°", cv.purePursuitSteer, cv.purePursuitHeadingDeg)
                                : "無青綠導航線 • 純追最深槽",
                            valueColor: cv.purePursuitDetected ? .mint : .orange
                        )
                        denseRow(
                            tag: "深",
                            tagColor: ane.depthCenterOpen < 0.30 ? .red : .cyan,
                            text: String(format: "左%d%% 中%d%% 右%d%% (15槽)", Int((ane.depthLeftOpen * 100).rounded()), Int((ane.depthCenterOpen * 100).rounded()), Int((ane.depthRightOpen * 100).rounded())),
                            valueColor: ane.depthCenterOpen < 0.30 ? .red : .white
                        )
                        denseRow(
                            tag: "尾",
                            tagColor: abs(cv.purePursuitArrowDeg) <= 20 ? .mint : .orange,
                            text: String(format: "箭頭%+.0f° • RX %d (%@)", cv.purePursuitArrowDeg, Int(model.liveTailLockRx), abs(cv.purePursuitArrowDeg) <= 20 ? "鎖定±20°" : "回正中"),
                            valueColor: abs(cv.purePursuitArrowDeg) <= 20 ? .mint : .orange
                        )
                        denseRow(
                            tag: "控",
                            tagColor: .cyan,
                            text: String(format: "過阻尼 LX%+.2f • R2 %d%% • L2 %d%%", model.leftStickX, Int((Double(model.lastAppliedR2) / 2.55).rounded()), Int((Double(model.lastAppliedL2) / 2.55).rounded())),
                            valueColor: .white
                        )
                        let rawB = ane.depthBins15.count == 15 ? ane.depthBins15 : [Double](repeating: ane.depthCenterOpen, count: 15)
                        let corrB = CleanSellCarController.computeVehicleCorridor15(rawBins: rawB)
                        let frontC3 = min(corrB[6], min(corrB[7], corrB[8]))
                        denseRow(
                            tag: "寬",
                            tagColor: frontC3 < 0.36 ? .red : .mint,
                            text: String(format: "車頭3槽淨空 %d%% • 3槽車寬防撞 ON", Int((frontC3 * 100).rounded())),
                            valueColor: frontC3 < 0.36 ? .orange : .mint
                        )
                    }
                    Spacer(minLength: 0)
                }
                .frame(maxWidth: .infinity, maxHeight: bodyH, alignment: .topLeading)

                // Right sub-box: Show BEV Grid ONLY when enableBEVFeedback is ON;
                // otherwise show the live 15-Bin Deepest-Depth + GPS Route Aim visualizer!
                if !bevEnabled {
                    ZStack {
                        RoundedRectangle(cornerRadius: 5)
                            .fill(Color(red: 0.050, green: 0.068, blue: 0.098))
                            .overlay(RoundedRectangle(cornerRadius: 5).stroke(Color.cyan.opacity(0.45), lineWidth: 1.1))

                        Canvas { ctx, sz in
                            let padX: CGFloat = 10
                            let topY: CGFloat = 22
                            let botY: CGFloat = sz.height - 22
                            let plotW = max(20, sz.width - padX * 2)
                            let plotH = max(20, botY - topY)
                            let bins = model.lastANE.depthBins15.count == 15
                                ? model.lastANE.depthBins15
                                : [Double](repeating: model.lastANE.depthCenterOpen, count: 15)
                            let corr = CleanSellCarController.computeVehicleCorridor15(rawBins: bins)
                            let frontCenterCorr = min(corr[6], min(corr[7], corr[8]))
                            let cv = model.lastDirectCV
                            let routeNorm: Double = cv.purePursuitDetected
                                ? max(-0.88, min(0.88, cv.purePursuitHeadingDeg / 48.0))
                                : (cv.gpsDetected ? max(-0.88, min(0.88, cv.nearOffset * 0.72 + cv.farOffset * 0.28)) : 0.0)
                            let hasRoute = cv.purePursuitDetected || cv.gpsDetected
                            let baseLambda: Double = hasRoute ? 0.52 : 0.22
                            let lambdaRoute: Double = (frontCenterCorr < 0.36) ? min(baseLambda, 0.20) : baseLambda

                            // Exact Vehicle-Width Corridor score matching CleanSellCarController!
                            var bestIdx = 7
                            var bestScore = -999.0
                            for i in 0..<15 {
                                let u = -0.88 + Double(i) * (1.76 / 14.0)
                                let open = corr[i]
                                let penalty: Double = open < 0.32 ? -0.85 : (open < 0.44 ? -0.35 * (0.44 - open) / 0.12 : 0.0)
                                let sc = open + penalty - lambdaRoute * abs(u - routeNorm)
                                if sc > bestScore { bestScore = sc; bestIdx = i }
                            }

                            // Horizontal reference lines (32% hard vehicle-width block + 50% + 80%)
                            for pct in [0.32, 0.50, 0.80] {
                                let y = botY - CGFloat(pct) * plotH
                                var hl = Path()
                                hl.move(to: CGPoint(x: padX, y: y))
                                hl.addLine(to: CGPoint(x: padX + plotW, y: y))
                                let c = pct < 0.35 ? Color.red.opacity(0.48) : Color.white.opacity(0.10)
                                ctx.stroke(hl, with: .color(c), style: StrokeStyle(lineWidth: pct < 0.35 ? 1.1 : 0.6, dash: pct < 0.35 ? [4, 3] : []))
                            }

                            // 15 Raw Depth Bars (dimmed backdrop) + Vehicle-Width Corridor Bars (solid foreground)
                            let slotW = plotW / 15.0
                            var envPath = Path()
                            for i in 0..<15 {
                                let rawOpen = max(0.04, min(1.0, bins[i]))
                                let corrOpen = max(0.04, min(1.0, corr[i]))
                                let bx = padX + CGFloat(i) * slotW + 1.5
                                let bw = max(3, slotW - 3.0)

                                // Raw depth ghost bar (shows narrow gap blocked by vehicle width)
                                let rbh = CGFloat(rawOpen) * plotH
                                ctx.fill(Path(roundedRect: CGRect(x: bx, y: botY - rbh, width: bw, height: rbh), cornerRadius: 2),
                                         with: .color(Color.white.opacity(0.11)))

                                // Vehicle-width corridor bar
                                let bh = CGFloat(corrOpen) * plotH
                                let rect = CGRect(x: bx, y: botY - bh, width: bw, height: bh)
                                let isChosenSpan = abs(i - bestIdx) <= 1
                                let col: Color = (i == bestIdx)
                                    ? Color(red: 0.12, green: 0.96, blue: 0.72)
                                    : (corrOpen < 0.32 ? Color(red: 1.0, green: 0.28, blue: 0.28).opacity(0.80)
                                        : (isChosenSpan ? Color(red: 0.12, green: 0.96, blue: 0.72).opacity(0.42)
                                            : Color.cyan.opacity(0.35 + corrOpen * 0.40)))
                                ctx.fill(Path(roundedRect: rect, cornerRadius: 2), with: .color(col))
                                if i == bestIdx {
                                    ctx.stroke(Path(roundedRect: rect, cornerRadius: 2), with: .color(.white), lineWidth: 1.3)
                                }

                                let ep = CGPoint(x: bx + bw * 0.5, y: botY - bh)
                                if i == 0 { envPath.move(to: ep) } else { envPath.addLine(to: ep) }
                            }
                            ctx.stroke(envPath, with: .color(Color(red: 0.22, green: 0.98, blue: 0.80).opacity(0.85)), lineWidth: 1.4)

                            // Green GPS Route Vertical Target Line
                            if hasRoute {
                                let rx = padX + CGFloat((routeNorm + 1.0) * 0.5) * plotW
                                var rl = Path()
                                rl.move(to: CGPoint(x: rx, y: topY - 4))
                                rl.addLine(to: CGPoint(x: rx, y: botY + 2))
                                ctx.stroke(rl, with: .color(Color(red: 0.16, green: 1.0, blue: 0.62)), style: StrokeStyle(lineWidth: 2.0, dash: [5, 3]))
                                ctx.draw(
                                    Text("GPS線").font(.system(size: 6.5, weight: .black, design: .monospaced)).foregroundColor(Color(red: 0.16, green: 1.0, blue: 0.62)),
                                    at: CGPoint(x: max(padX + 18, min(padX + plotW - 18, rx)), y: topY - 8)
                                )
                            }

                            // Live Steering LX Marker on Baseline
                            let lxX = padX + CGFloat((max(-1.0, min(1.0, model.leftStickX)) + 1.0) * 0.5) * plotW
                            var tri = Path()
                            tri.move(to: CGPoint(x: lxX, y: botY + 2))
                            tri.addLine(to: CGPoint(x: lxX - 5, y: botY + 10))
                            tri.addLine(to: CGPoint(x: lxX + 5, y: botY + 10))
                            tri.closeSubpath()
                            ctx.fill(tri, with: .color(.yellow))
                        }
                        .clipShape(RoundedRectangle(cornerRadius: 5))

                        VStack {
                            HStack {
                                Text("🛣️ 15槽車寬安全走廊 × GPS路線")
                                    .font(.system(size: 6.8, weight: .black, design: .monospaced))
                                    .foregroundColor(.cyan)
                                    .padding(.horizontal, 4)
                                    .padding(.vertical, 1)
                                    .background(Color.black.opacity(0.55))
                                    .cornerRadius(3)
                                Spacer()
                                Text("3槽車寬卷積")
                                    .font(.system(size: 6.4, weight: .black, design: .monospaced))
                                    .foregroundColor(.mint)
                                    .padding(.horizontal, 4)
                                    .padding(.vertical, 1)
                                    .background(Color.black.opacity(0.55))
                                    .cornerRadius(3)
                            }
                            .padding(.horizontal, 4)
                            .padding(.top, 3)
                            Spacer()
                            Text("🟩3槽車寬通道 🟥窄縫禁入(<32%) ┆GPS線 ▲實際LX")
                                .font(.system(size: 6.0, weight: .bold, design: .monospaced))
                                .foregroundColor(.white.opacity(0.86))
                                .padding(.horizontal, 5)
                                .padding(.vertical, 1)
                                .background(Color.black.opacity(0.55))
                                .cornerRadius(3)
                                .padding(.bottom, 3)
                        }
                    }
                    .frame(width: radarD, height: radarD)
                } else {
                ZStack {
                    RoundedRectangle(cornerRadius: 5)
                        .fill(Color(red: 0.055, green: 0.065, blue: 0.088))
                        .overlay(RoundedRectangle(cornerRadius: 5).stroke(isMenuSuppressed ? Color.yellow.opacity(0.45) : Color.green.opacity(0.45), lineWidth: 1.1))

                    TimelineView(.animation(minimumInterval: 1.0 / 60.0)) { timeline in
                        Canvas { ctx, sz in
                            // Exact User Spec (#6 & #7): Forward +10.0m, Rear -3.0m, Lateral ±6.5m (13m x 13m 1:1 square)
                            // Ego sits at (cx, egoY) = 10/13 (76.9%) down from top — matching bottom-left GTA minimap arrow (~74%)!
                            let side = min(sz.width, sz.height) - 4
                            let halfPx = side * 0.5
                            let cx = sz.width * 0.5
                            let x0 = cx - halfPx
                            let y0 = (sz.height - side) * 0.5
                            let fwdMaxM: Double = 10.0
                            let rearMaxM: Double = 3.0
                            let spanM: Double = fwdMaxM + rearMaxM // 13.0m
                            let latHalfM: Double = spanM * 0.5     // ±6.5m
                            let pxPerM = side / CGFloat(spanM)
                            let egoY = y0 + CGFloat(fwdMaxM) * pxPerM
                            let isDrivingNow = model.isConfirmedDriving || model.lastANE.cvMode == "driving"

                            // Direct 30+ Hz World-Anchored BEV Rendering (NO 60Hz stick extrapolation sawtooth bounce!):
                            // Previously `BEVDeadReckoningTransform` extrapolated up to 0.65s then snapped back on every ANE update,
                            // causing visible 10-30Hz sawtooth shimmer on real hardware. Using `.identity` renders rock-solid world cells!
                            let dr = BEVDeadReckoningTransform.identity

                            func m2px(latM: Double, distM: Double, extrapolate: Bool = true) -> CGPoint {
                                let p = extrapolate ? dr.apply(latM: latM, distM: distM) : (latM: latM, distM: distM)
                                let dx = max(-halfPx, min(halfPx, CGFloat(p.latM) * pxPerM))
                                let py = max(y0, min(y0 + side, egoY - CGFloat(p.distM) * pxPerM))
                                return CGPoint(x: cx + dx, y: py)
                            }

                            // Crisp 1-meter metric grid lines (-6m..+6m lateral, -3m..+10m forward/rear)
                            for lm in -6...6 {
                                let gx = cx + CGFloat(lm) * pxPerM
                                let isCenter = (lm == 0)
                                let isMajor = (lm % 2 == 0)
                                let col = isCenter ? Color.cyan.opacity(0.28) : (isMajor ? Color.white.opacity(0.14) : Color.white.opacity(0.055))
                                var vl = Path(); vl.move(to: CGPoint(x: gx, y: y0)); vl.addLine(to: CGPoint(x: gx, y: y0 + side))
                                ctx.stroke(vl, with: .color(col), lineWidth: isCenter ? 0.9 : (isMajor ? 0.7 : 0.4))
                            }
                            for dmInt in -3...10 {
                                let gy = egoY - CGFloat(dmInt) * pxPerM
                                let isOrigin = (dmInt == 0)
                                let isMajor = (dmInt % 2 == 0)
                                let col = isOrigin ? Color.green.opacity(0.35) : (isMajor ? Color.white.opacity(0.14) : Color.white.opacity(0.055))
                                var hl = Path(); hl.move(to: CGPoint(x: x0, y: gy)); hl.addLine(to: CGPoint(x: x0 + side, y: gy))
                                ctx.stroke(hl, with: .color(col), lineWidth: isOrigin ? 1.0 : (isMajor ? 0.7 : 0.4))
                                if dmInt == 10 || dmInt == 8 || dmInt == 6 || dmInt == 4 || dmInt == 2 || dmInt == 0 || dmInt == -2 || dmInt == -3 {
                                    let lbl = dmInt > 0 ? "+\(dmInt)m" : (dmInt == 0 ? "0m" : "\(dmInt)m")
                                    ctx.draw(
                                        Text(lbl).font(.system(size: 6.2, weight: .bold, design: .monospaced)).foregroundColor(isOrigin ? .green.opacity(0.85) : .white.opacity(0.55)),
                                        at: CGPoint(x: x0 + 13, y: max(y0 + 5, min(y0 + side - 5, gy)))
                                    )
                                }
                            }

                            let mem = fsd.bevMemory
                            if isMenuSuppressed {
                                ctx.draw(
                                    Text("選單中").font(.system(size: 10.0, weight: .black, design: .monospaced)).foregroundColor(.yellow.opacity(0.9)),
                                    at: CGPoint(x: cx, y: egoY - CGFloat(5.0) * pxPerM)
                                )
                            } else {
                                // Layer 0 (Bottom-Left Minimap 1:1 Aligned Base Layer: +10m fwd / -3m rear / ±6.5m lateral!):
                                // Directly mirrors H264HardwareDecoder's 16x16 minimapBevGrid sampled around the GTA minimap player arrow.
                                let cvNow = model.lastDirectCV
                                if cvNow.minimapBevGrid.count == 256 {
                                    let mCellW = (side / 16.0) + 0.8
                                    let mCellH = (side / 16.0) + 0.8
                                    for gy in 0..<16 {
                                        let distM = fwdMaxM - (Double(gy) / 15.0) * spanM // +10.0m .. -3.0m
                                        let rowOff = gy * 16
                                        for gx in 0..<16 {
                                            let cell = cvNow.minimapBevGrid[rowOff + gx]
                                            guard cell != 0 else { continue }
                                            let latM = ((Double(gx) / 15.0) * 2.0 - 1.0) * latHalfM // -6.5m .. +6.5m
                                            let pt = m2px(latM: latM, distM: distM, extrapolate: false)
                                            let rect = CGRect(x: pt.x - mCellW * 0.5, y: pt.y - mCellH * 0.5, width: mCellW, height: mCellH)
                                            switch cell {
                                            case 1:
                                                // Real Minimap Drivable Road / Parking Asphalt
                                                ctx.fill(Path(rect), with: .color(Color.white.opacity(0.22)))
                                            case 2:
                                                // Real Minimap Cyan GPS Route Band
                                                ctx.fill(Path(rect), with: .color(Color(red: 0.08, green: 0.94, blue: 0.80).opacity(0.42)))
                                            case 3:
                                                // Minimap Police Vision Cone
                                                ctx.fill(Path(rect), with: .color(Color.red.opacity(0.40)))
                                            case 4:
                                                // Minimap Shop / Waypoint Marker
                                                ctx.fill(Path(ellipseIn: rect.insetBy(dx: 1.5, dy: 1.5)), with: .color(Color.purple.opacity(0.80)))
                                            case 5:
                                                // Minimap Static Building Footprint (architectural backing for red Depth walls)
                                                ctx.fill(Path(rect), with: .color(Color(red: 0.52, green: 0.28, blue: 0.34).opacity(0.36)))
                                            default:
                                                break
                                            }
                                        }
                                    }
                                }

                                // Helper: determine if a vehicle is ACTUALLY moving in world space (not just ego walking/driving past a parked car!)
                                // Subtract ego forward speed (VO speed or stick/throttle estimate) from ego-relative vzMps:
                                // a stationary parked car has vzMps ≈ -egoSpeedMps => worldVz = vzMps + egoSpeedMps ≈ 0!
                                let movingCarCol = Color(red: 0.72, green: 0.34, blue: 1.00)  // 移動的車子 = 紫色
                                let staticCarCol = Color(red: 0.66, green: 0.44, blue: 0.24)  // 靜止的汽車 = 咖啡色
                                let occForSpeed = model.lastANE.occupancyGrid
                                let stickSpeedEst: Double = isDrivingNow
                                    ? ((Double(model.lastAppliedR2) / 255.0) * 14.0 - (Double(model.lastAppliedL2) / 255.0) * 6.0)
                                    : (model.leftStickY < -0.12 ? (-model.leftStickY * 3.2) : (model.leftStickY > 0.12 ? (-model.leftStickY * 2.2) : 0.0))
                                let egoForwardSpeedMps: Double = occForSpeed.voValid ? occForSpeed.voSpeedMps : stickSpeedEst
                                let isRapidPanning = abs(model.rightStickX) > 0.30 || abs(model.leftStickX) > 0.45
                                func isVehicleMoving(latM: Double, distM: Double) -> Bool {
                                    // During rapid camera pan/turn or walking around parked cars, depth jitter causes fake velocity -> keep brown!
                                    if isRapidPanning || !isDrivingNow { return false }
                                    for mo in mem.obstacles {
                                        if hypot(mo.lateralM - latM, mo.distM - distM) <= 2.8 {
                                            let worldVz = mo.vzMps + egoForwardSpeedMps
                                            let worldSpeed = hypot(mo.vxMps, worldVz)
                                            if worldSpeed >= 4.5 { return true }
                                        }
                                    }
                                    return false
                                }

                                // Deduplicate nearby structured OBBs (within 2.4m for vehicles, 1.8m for buildings)
                                // so spinning 360° renders ONE crisp car silhouette instead of stacked boxes!
                                let occ = model.lastANE.occupancyGrid
                                let occCoverageM = (Double(occ.gridSize) * occ.cellSizeM) * 0.5
                                let sortedObjs = occ.objects.sorted {
                                    if $0.isLocked != $1.isLocked { return $0.isLocked }
                                    return $0.confidence > $1.confidence
                                }
                                var mergedObjs: [BEVFootprintObject] = []
                                for obj in sortedObjs {
                                    let isVeh = (obj.category == "CAR" || obj.category == "VAN" || obj.category == "TRUCK" || obj.category == "MOTO")
                                    let minSep: Double = isVeh ? 2.4 : 1.8
                                    let duplicate = mergedObjs.contains { ex in
                                        let exVeh = (ex.category == "CAR" || ex.category == "VAN" || ex.category == "TRUCK" || ex.category == "MOTO")
                                        return (exVeh == isVeh) && hypot(ex.centerLatM - obj.centerLatM, ex.centerDistM - obj.centerDistM) < minSep
                                    }
                                    if !duplicate { mergedObjs.append(obj) }
                                }
                                let mergedVehObjs = mergedObjs.filter {
                                    $0.category == "CAR" || $0.category == "VAN" || $0.category == "TRUCK" || $0.category == "MOTO"
                                }

                                // Layer 1 (Fine-Grained DepthAnythingV2 + Occupancy Grid Cells — decluttered):
                                // Skip raw k==6 vehicle pixel blocks wherever a clean vehicle OBB already exists!
                                if occ.cells.count == occ.gridSize * occ.gridSize && occ.gridSize > 0 {
                                    let gN = occ.gridSize
                                    let halfG = Double(gN) * 0.5
                                    let cM = occ.cellSizeM
                                    let drawCellPx = max(2.2, CGFloat(cM) * pxPerM + 0.25)
                                    for gy in 0..<gN {
                                        let distM = (halfG - (Double(gy) + 0.5)) * cM
                                        let rowOff = gy * gN
                                        for gx in 0..<gN {
                                            let k = occ.cells[rowOff + gx]
                                            guard k >= 2 else { continue }
                                            let latM = ((Double(gx) + 0.5) - halfG) * cM
                                            let ep = dr.apply(latM: latM, distM: distM)
                                            guard abs(ep.latM) <= latHalfM && ep.distM >= -rearMaxM && ep.distM <= fwdMaxM else { continue }
                                            if k == 6 {
                                                // Hide raw vehicle pixel squares if covered by a clean OBB silhouette
                                                let nearOBB = mergedVehObjs.contains { hypot($0.centerLatM - ep.latM, $0.centerDistM - ep.distM) <= 2.6 }
                                                if nearOBB { continue }
                                            }
                                            let pt = m2px(latM: ep.latM, distM: ep.distM, extrapolate: false)
                                            let rect = CGRect(x: pt.x - drawCellPx * 0.5, y: pt.y - drawCellPx * 0.5, width: drawCellPx, height: drawCellPx)
                                            switch k {
                                            case 3:
                                                ctx.fill(Path(roundedRect: rect, cornerRadius: 0.8), with: .color(Color(red: 0.10, green: 0.65, blue: 1.0).opacity(0.75)))
                                            case 4:
                                                ctx.fill(Path(roundedRect: rect, cornerRadius: 0.8), with: .color(Color(red: 0.20, green: 0.96, blue: 0.72).opacity(0.75)))
                                            case 6:
                                                let col = isVehicleMoving(latM: ep.latM, distM: ep.distM) ? movingCarCol : staticCarCol
                                                ctx.fill(Path(roundedRect: rect, cornerRadius: 1.0), with: .color(col.opacity(0.55)))
                                            case 7:
                                                ctx.fill(Path(roundedRect: rect, cornerRadius: 0.8), with: .color(Color(red: 1.0, green: 0.62, blue: 0.10).opacity(0.75)))
                                            case 8:
                                                let pCellCol: Color = model.hudWantedStars > 0 ? .red : .yellow
                                                ctx.fill(Path(ellipseIn: rect), with: .color(pCellCol.opacity(0.88)))
                                            default:
                                                ctx.fill(Path(roundedRect: rect, cornerRadius: 0.6), with: .color(Color(red: 0.92, green: 0.24, blue: 0.26).opacity(0.62)))
                                            }
                                        }
                                    }
                                }

                                // Layer 1b (Deduplicated World-Locked Vehicles & Buildings — Moving=Purple, Static=Brown):
                                for obj in mergedObjs {
                                    let ep = dr.apply(latM: obj.centerLatM, distM: obj.centerDistM)
                                    guard abs(ep.latM) <= latHalfM + 1.5 && ep.distM >= -rearMaxM - 1.5 && ep.distM <= fwdMaxM + 1.5 else { continue }
                                    let c = m2px(latM: ep.latM, distM: ep.distM, extrapolate: false)
                                    let isVeh = (obj.category == "CAR" || obj.category == "VAN" || obj.category == "TRUCK" || obj.category == "MOTO")
                                    let moving = isVeh && isVehicleMoving(latM: ep.latM, distM: ep.distM)
                                    let clampedW: Double = isVeh ? max(1.5, min(2.4, obj.widthM)) : obj.widthM
                                    let clampedL: Double = isVeh ? max(3.2, min(5.4, obj.lengthM)) : obj.lengthM
                                    let bw: CGFloat = max(5.5, CGFloat(clampedW) * pxPerM)
                                    let bl: CGFloat = max(8.5, CGFloat(clampedL) * pxPerM)
                                    let obbCol: Color = isVeh
                                        ? (moving ? movingCarCol : staticCarCol)
                                        : Color(red: 0.96, green: 0.34, blue: 0.36)
                                    let obbDeg: Double = obj.yawDeg - dr.headingOffsetDeg
                                    ctx.drawLayer { lctx in
                                        lctx.translateBy(x: c.x, y: c.y)
                                        lctx.rotate(by: .degrees(obbDeg))
                                        let box = CGRect(x: -bw * 0.5, y: -bl * 0.5, width: bw, height: bl)
                                        if isVeh {
                                            // Crisp top-down car chassis + windshield bar
                                            lctx.fill(Path(roundedRect: box, cornerRadius: 3.0), with: .color(obbCol.opacity(0.88)))
                                            lctx.stroke(Path(roundedRect: box, cornerRadius: 3.0), with: .color(.white.opacity(0.85)), lineWidth: 1.0)
                                            let wind = CGRect(x: -bw * 0.34, y: -bl * 0.24, width: bw * 0.68, height: bl * 0.22)
                                            lctx.fill(Path(roundedRect: wind, cornerRadius: 1.0), with: .color(Color.black.opacity(0.45)))
                                        } else {
                                            lctx.fill(Path(roundedRect: box, cornerRadius: 1.5), with: .color(obbCol.opacity(0.18)))
                                            lctx.stroke(Path(roundedRect: box, cornerRadius: 1.5), with: .color(obbCol.opacity(0.70)), lineWidth: 1.0)
                                        }
                                    }
                                    if isVeh {
                                        let tag = (moving ? "動車 " : "靜車 ") + String(format: "%.1fm", max(0.3, hypot(ep.latM, ep.distM)))
                                        ctx.draw(
                                            Text(tag).font(.system(size: 5.8, weight: .black, design: .monospaced)).foregroundColor(moving ? Color(red: 0.88, green: 0.68, blue: 1.0) : Color(red: 0.94, green: 0.78, blue: 0.62)),
                                            at: CGPoint(x: c.x, y: c.y - bl * 0.5 - 5)
                                        )
                                    }
                                }

                                // Layer 2 (Far-Field Obstacles ONLY outside fine BEV grid — Moving Car=Purple, Static Car=Brown):
                                let breakableKeys = ["FENCE", "圍欄", "可移", "SIGN", "POLE", "BENCH", "CHAIR", "HYDRANT", "PLANT", "BUSH", "BARRIER", "CONE", "POST", "TABLE", "UMBRELLA", "METER", "TREE", "PROP", "GUARDRAIL", "TRASH", "BOLLARD"]
                                let allObs = (hasFSD && !mem.obstacles.isEmpty) ? mem.obstacles.map { ($0.label, $0.lateralM, $0.distM, $0.widthM, $0.source, $0.fadeAlpha, isRapidPanning ? 0.0 : hypot($0.vxMps, $0.vzMps + egoForwardSpeedMps)) }
                                    : (hasFSD ? fsd.obstacles.map { ($0.label, $0.lateralM, $0.distM, $0.widthM, $0.source, 1.0, 0.0) } : [])
                                for obs in allObs {
                                    let ep = dr.apply(latM: obs.1, distM: obs.2)
                                    guard abs(ep.latM) <= latHalfM + 0.5 && ep.distM >= -rearMaxM - 0.5 && ep.distM <= fwdMaxM + 0.5 else { continue }
                                    let coveredByFineGrid = (occ.cells.count == occ.gridSize * occ.gridSize)
                                        && abs(ep.latM) <= occCoverageM - 0.5
                                        && abs(ep.distM) <= occCoverageM - 0.5
                                    if coveredByFineGrid { continue }
                                    let upper = obs.0.uppercased()
                                    let isPerson = ["PERSON", "PEDESTRIAN", "COP", "POLICE"].contains(upper)
                                    let isBreakable = breakableKeys.contains { upper.contains($0) }
                                    let isCar = obs.4 == "YOLO+DEPTH" && !isPerson && !isBreakable
                                    let c = m2px(latM: ep.latM, distM: ep.distM, extrapolate: false)
                                    let distTag = String(format: "%.1fm", max(0.3, ep.distM))
                                    if isCar {
                                        let isHeavy: Bool = upper.contains("TRUCK") || upper.contains("BUS")
                                        let isMoto: Bool = upper.contains("MOTO") || upper.contains("BIKE")
                                        let clampedW: Double = max(1.5, min(2.45, obs.3))
                                        let rawCarW: Double = isMoto ? 0.85 : clampedW
                                        let rawCarH: Double = isHeavy ? 5.6 : (isMoto ? 2.1 : 4.2)
                                        let cw: CGFloat = max(5.5, CGFloat(rawCarW) * pxPerM)
                                        let ch: CGFloat = max(8.5, CGFloat(rawCarH) * pxPerM)
                                        let rect = CGRect(x: c.x - cw * 0.5, y: c.y - ch * 0.5, width: cw, height: ch)
                                        let moving = obs.6 >= 2.4
                                        let carCol: Color = moving ? movingCarCol : staticCarCol
                                        ctx.fill(Path(roundedRect: rect, cornerRadius: 2.5), with: .color(carCol.opacity(0.90 * obs.5)))
                                        ctx.stroke(Path(roundedRect: rect, cornerRadius: 2.5), with: .color(.white.opacity(0.85)), lineWidth: 0.8)
                                        let carLbl: String = (moving ? "動車 " : "靜車 ") + distTag
                                        let carTxt = Text(carLbl).font(.system(size: 5.8, weight: .black, design: .monospaced)).foregroundColor(.white)
                                        ctx.draw(carTxt, at: CGPoint(x: c.x, y: c.y - ch * 0.5 - 5))
                                    } else if isPerson {
                                        let isCop: Bool = (upper == "POLICE" || upper == "COP")
                                        let pCol: Color = (isCop || model.hudWantedStars > 0) ? .red : .yellow
                                        let pr: CGFloat = max(4.0, CGFloat(0.62) * pxPerM)
                                        ctx.fill(Path(ellipseIn: CGRect(x: c.x - pr * 0.5, y: c.y - pr * 0.5, width: pr, height: pr)), with: .color(pCol.opacity(0.95)))
                                        let pedLbl: String = (isCop ? "POL " : "PED ") + distTag
                                        let pedTxt = Text(pedLbl).font(.system(size: 5.8, weight: .bold, design: .monospaced)).foregroundColor(pCol)
                                        ctx.draw(pedTxt, at: CGPoint(x: c.x, y: c.y - 7))
                                    } else if isBreakable {
                                        let ow: CGFloat = max(5.0, CGFloat(max(0.5, obs.3)) * pxPerM)
                                        let rect = CGRect(x: c.x - ow * 0.5, y: c.y - 3.5, width: ow, height: 7)
                                        ctx.fill(Path(roundedRect: rect, cornerRadius: 1.5), with: .color(Color(red: 1.0, green: 0.62, blue: 0.10).opacity(0.92 * obs.5)))
                                        let brkLbl: String = String(obs.0.prefix(6)) + " " + distTag
                                        let brkTxt = Text(brkLbl).font(.system(size: 5.8, weight: .bold, design: .monospaced)).foregroundColor(Color(red: 1.0, green: 0.80, blue: 0.28))
                                        ctx.draw(brkTxt, at: CGPoint(x: c.x, y: c.y - 7))
                                    } else {
                                        let ow: CGFloat = max(5.0, CGFloat(max(0.4, obs.3)) * pxPerM)
                                        let rect = CGRect(x: c.x - ow * 0.5, y: c.y - 3, width: ow, height: 6)
                                        ctx.fill(Path(rect), with: .color(Color(red: 0.96, green: 0.20, blue: 0.22).opacity(0.92 * obs.5)))
                                        let wallLbl: String = String(upper.prefix(5)) + " " + distTag
                                        let wallTxt = Text(wallLbl).font(.system(size: 5.8, weight: .bold, design: .monospaced)).foregroundColor(Color(red: 1.0, green: 0.45, blue: 0.45))
                                        ctx.draw(wallTxt, at: CGPoint(x: c.x, y: c.y - 7))
                                    }
                                }
                                // Off-screen / blindspot WorldMemory tags ONLY when outside live occupancy OBBs
                                for ent in model.lastANE.worldMemory where !ent.visible {
                                    let ep = dr.apply(latM: ent.xRightM, distM: ent.zForwardM)
                                    guard abs(ep.latM) <= latHalfM && ep.distM >= -rearMaxM && ep.distM <= fwdMaxM else { continue }
                                    let p = m2px(latM: ep.latM, distM: ep.distM, extrapolate: false)
                                    let isPed = ent.fineLabelZh.contains("人") || ent.fineLabelZh.contains("警")
                                    let col: Color = isPed ? (ent.fineLabelZh.contains("警") ? .red : .yellow) : Color(red: 0.25, green: 0.85, blue: 0.96)
                                    ctx.stroke(Path(ellipseIn: CGRect(x: p.x - 5, y: p.y - 5, width: 10, height: 10)), with: .color(col.opacity(0.85)), lineWidth: 1.2)
                                    let memLbl: String = String(ent.fineLabelZh.prefix(4))
                                    let memTxt = Text(memLbl).font(.system(size: 5.5, weight: .bold, design: .monospaced)).foregroundColor(col.opacity(0.92))
                                    ctx.draw(memTxt, at: CGPoint(x: p.x, y: p.y - 9))
                                }

                                // Layer 3: REAL Bottom-Left Minimap Cyan GPS Navigation Polyline + Lookahead Target + S0 Steer Arc!
                                let hasRealPolyline = cvNow.purePursuitDetected
                                    && cvNow.purePursuitBevLatM.count >= 2
                                    && cvNow.purePursuitBevLatM.count == cvNow.purePursuitBevDistM.count
                                var navPath = Path()
                                navPath.move(to: CGPoint(x: cx, y: egoY))
                                var shortTargetPt = CGPoint(x: cx, y: egoY - CGFloat(6.0) * pxPerM)

                                if hasRealPolyline {
                                    let ptsN = cvNow.purePursuitBevLatM.count
                                    let targetIdx = min(ptsN - 1, max(1, ptsN / 2))
                                    for i in 0..<ptsN {
                                        let latM = cvNow.purePursuitBevLatM[i]
                                        let distM = cvNow.purePursuitBevDistM[i]
                                        guard abs(latM) <= latHalfM + 1.5 && distM >= -rearMaxM && distM <= fwdMaxM + 1.5 else { continue }
                                        let pt = m2px(latM: latM, distM: distM, extrapolate: false)
                                        navPath.addLine(to: pt)
                                        if i == targetIdx { shortTargetPt = pt }
                                    }
                                    ctx.stroke(navPath, with: .color(Color(red: 0.05, green: 0.96, blue: 0.78).opacity(0.36)), style: StrokeStyle(lineWidth: 6.5, lineCap: .round, lineJoin: .round))
                                    ctx.stroke(navPath, with: .color(Color(red: 0.16, green: 1.0, blue: 0.62)), style: StrokeStyle(lineWidth: 2.4, lineCap: .round, lineJoin: .round))
                                } else {
                                    let navSteer: Double = {
                                        if cvNow.purePursuitDetected { return max(-1.0, min(1.0, cvNow.purePursuitSteer)) }
                                        if cvNow.gpsDetected { return max(-1.0, min(1.0, cvNow.nearOffset * 0.7 + cvNow.farOffset * 0.3)) }
                                        if abs(cvNow.minimapRoadSteerX) > 0.05 { return max(-1.0, min(1.0, cvNow.minimapRoadSteerX)) }
                                        return hasFSD ? fsd.s0.s0Steer : model.leftStickX
                                    }()
                                    let arcRange = isDrivingNow ? 8.5 : 5.5
                                    for st in 1...10 {
                                        let dm = (Double(st) / 10.0) * arcRange
                                        let ang = navSteer * 0.75 * (0.45 + 0.55 * (Double(st) / 10.0))
                                        let pt = m2px(latM: sin(ang) * dm, distM: cos(ang) * dm, extrapolate: false)
                                        navPath.addLine(to: pt)
                                        if st == 7 { shortTargetPt = pt }
                                    }
                                    ctx.stroke(navPath, with: .color(Color(red: 0.16, green: 1.0, blue: 0.42).opacity(0.30)), style: StrokeStyle(lineWidth: 5.0, lineCap: .round))
                                    ctx.stroke(navPath, with: .color(Color(red: 0.22, green: 1.0, blue: 0.48)), style: StrokeStyle(lineWidth: 2.0, lineCap: .round))
                                }

                                // Own S0 Steering Arc (white curve from ego — shows live DualSense steering vs GPS navigation line!)
                                let ownSteer = model.leftStickX
                                let steerRange = isDrivingNow ? 7.5 : 4.5
                                var steerArc = Path()
                                steerArc.move(to: CGPoint(x: cx, y: egoY))
                                for st in 1...10 {
                                    let dm = (Double(st) / 10.0) * steerRange
                                    let ang = ownSteer * 0.78 * (0.45 + 0.55 * (Double(st) / 10.0))
                                    steerArc.addLine(to: m2px(latM: sin(ang) * dm, distM: cos(ang) * dm, extrapolate: false))
                                }
                                ctx.stroke(steerArc, with: .color(.white.opacity(0.95)), style: StrokeStyle(lineWidth: 1.8, lineCap: .round))

                                // Nav-Coupled Dark-Depth Horizon Aim Vector (cyan when aligned with nav, orange-red when evading car!)
                                let hAim = model.lastANE.horizonAim
                                if hAim.available && isDrivingNow {
                                    let clampedAimDist = max(2.5, min(fwdMaxM - 0.4, hAim.aimTargetDistM))
                                    let clampedAimLat = max(-latHalfM + 0.4, min(latHalfM - 0.4, hAim.aimTargetLatM * (clampedAimDist / max(1.0, hAim.aimTargetDistM))))
                                    let aimBeVPt = m2px(latM: clampedAimLat, distM: clampedAimDist, extrapolate: false)
                                    let aimCol: Color = hAim.imminentCollision
                                        ? Color(red: 1.0, green: 0.24, blue: 0.24)
                                        : (hAim.evadingVehicle ? Color(red: 1.0, green: 0.60, blue: 0.12) : Color(red: 0.08, green: 0.96, blue: 1.0))
                                    var darkRay = Path()
                                    darkRay.move(to: CGPoint(x: cx, y: egoY))
                                    darkRay.addLine(to: aimBeVPt)
                                    ctx.stroke(darkRay, with: .color(aimCol.opacity(0.88)), style: StrokeStyle(lineWidth: 2.0, lineCap: .round, dash: [4, 3]))
                                    ctx.fill(Path(ellipseIn: CGRect(x: aimBeVPt.x - 4, y: aimBeVPt.y - 4, width: 8, height: 8)), with: .color(aimCol))
                                    let aimLbl = hAim.evadingVehicle ? "避車" : (hAim.navAligned ? "深×導" : "深遠")
                                    ctx.draw(
                                        Text(aimLbl).font(.system(size: 5.8, weight: .black, design: .monospaced)).foregroundColor(aimCol),
                                        at: CGPoint(x: aimBeVPt.x, y: max(y0 + 7, aimBeVPt.y - 9))
                                    )
                                }

                                // Glowing Cyan-Green Navigation Lookahead Crosshair
                                let tRect = CGRect(x: shortTargetPt.x - 5.5, y: shortTargetPt.y - 5.5, width: 11, height: 11)
                                ctx.stroke(Path(ellipseIn: tRect), with: .color(Color(red: 0.16, green: 1.0, blue: 0.62)), lineWidth: 1.8)
                                var ch = Path()
                                ch.move(to: CGPoint(x: shortTargetPt.x - 7, y: shortTargetPt.y)); ch.addLine(to: CGPoint(x: shortTargetPt.x + 7, y: shortTargetPt.y))
                                ch.move(to: CGPoint(x: shortTargetPt.x, y: shortTargetPt.y - 7)); ch.addLine(to: CGPoint(x: shortTargetPt.x, y: shortTargetPt.y + 7))
                                ctx.stroke(ch, with: .color(Color(red: 0.16, green: 1.0, blue: 0.62)), lineWidth: 1.0)

                                // Short-Term Goal Loop Path (25cm Grid BFS strictly avoiding RED walls -> routes to remembered car even if off-screen!)
                                if occ.shortTermGoalActive && occ.shortTermGoalPath.count >= 2 {
                                    var stgPath = Path()
                                    for (idx, ptArr) in occ.shortTermGoalPath.enumerated() where ptArr.count >= 2 {
                                        let pt = m2px(latM: ptArr[0], distM: ptArr[1], extrapolate: false)
                                        if idx == 0 { stgPath.move(to: pt) } else { stgPath.addLine(to: pt) }
                                    }
                                    ctx.stroke(
                                        stgPath,
                                        with: .color(Color.yellow.opacity(0.92)),
                                        style: StrokeStyle(lineWidth: 2.2, lineCap: .round, lineJoin: .round, dash: [5, 3])
                                    )
                                    let gp = m2px(latM: occ.shortTermGoalLatM, distM: occ.shortTermGoalDistM, extrapolate: false)
                                    let gRect = CGRect(x: gp.x - 6, y: gp.y - 6, width: 12, height: 12)
                                    ctx.stroke(Path(ellipseIn: gRect), with: .color(.yellow), lineWidth: 1.8)
                                    let gDist: Double = hypot(occ.shortTermGoalLatM, occ.shortTermGoalDistM)
                                    let goalTag: String = "🎯" + String(occ.shortTermGoalLabel.prefix(4)) + " " + String(format: "%.1fm", gDist)
                                    let goalTxt = Text(goalTag).font(.system(size: 5.5, weight: .black, design: .monospaced)).foregroundColor(.yellow)
                                    ctx.draw(goalTxt, at: CGPoint(x: gp.x, y: gp.y - 10))
                                }

                                // Optional locked intent target inside +10m/-3m BEV window
                                if target.active && target.distM >= -rearMaxM && target.distM <= fwdMaxM && abs(target.lateralM) <= latHalfM {
                                    let tp = m2px(latM: target.lateralM, distM: target.distM)
                                    ctx.fill(Path(ellipseIn: CGRect(x: tp.x - 4.5, y: tp.y - 4.5, width: 9, height: 9)), with: .color(.yellow))
                                }
                            }

                            // Dynamic Ego Footprint at exact (0m, 0m) -> (cx, egoY):
                            // Lock to 0° while walking or without locked minimap GPS arrow so EGO never twitches from arrow noise!
                            let egoRelDeg: Double = (isDrivingNow && model.lastDirectCV.purePursuitDetected && abs(model.lastDirectCV.purePursuitArrowDeg) <= 179.0)
                                ? model.lastDirectCV.purePursuitArrowDeg
                                : 0.0
                            if isDrivingNow {
                                let ew = max(10.0, CGFloat(1.90) * pxPerM)
                                let eh = max(18.0, CGFloat(4.30) * pxPerM)
                                ctx.drawLayer { lctx in
                                    lctx.translateBy(x: cx, y: egoY)
                                    lctx.rotate(by: .degrees(egoRelDeg))
                                    let eRect = CGRect(x: -ew * 0.5, y: -eh * 0.5, width: ew, height: eh)
                                    lctx.fill(Path(roundedRect: eRect, cornerRadius: 3.0), with: .color(Color(red: 0.10, green: 0.78, blue: 0.42).opacity(0.95)))
                                    lctx.stroke(Path(roundedRect: eRect, cornerRadius: 3.0), with: .color(.white), lineWidth: 1.3)
                                    // Crisp forward nose arrow on rotated car hood
                                    var carNose = Path()
                                    carNose.move(to: CGPoint(x: 0, y: -eh * 0.5 - 5.0))
                                    carNose.addLine(to: CGPoint(x: -4.5, y: -eh * 0.5 + 2.0))
                                    carNose.addLine(to: CGPoint(x: 4.5, y: -eh * 0.5 + 2.0))
                                    carNose.closeSubpath()
                                    lctx.fill(carNose, with: .color(.white))
                                    lctx.draw(Text("EGO").font(.system(size: 5.5, weight: .black, design: .monospaced)).foregroundColor(.white), at: .zero)
                                }
                            } else {
                                let hr = max(4.5, CGFloat(0.38) * pxPerM)
                                ctx.drawLayer { lctx in
                                    lctx.translateBy(x: cx, y: egoY)
                                    lctx.rotate(by: .degrees(egoRelDeg))
                                    lctx.fill(Path(ellipseIn: CGRect(x: -hr, y: -hr, width: hr * 2, height: hr * 2)), with: .color(Color(red: 0.25, green: 1.0, blue: 0.55)))
                                    lctx.stroke(Path(ellipseIn: CGRect(x: -hr, y: -hr, width: hr * 2, height: hr * 2)), with: .color(.white), lineWidth: 1.1)
                                    var nose = Path()
                                    nose.move(to: CGPoint(x: 0, y: -hr - 4.5))
                                    nose.addLine(to: CGPoint(x: -4.0, y: -hr + 1.0))
                                    nose.addLine(to: CGPoint(x: 4.0, y: -hr + 1.0))
                                    nose.closeSubpath()
                                    lctx.fill(nose, with: .color(.white))
                                }
                            }
                        }
                    }
                    .clipShape(RoundedRectangle(cornerRadius: 5))

                    VStack {
                        HStack {
                            let isDrvHdr = model.isConfirmedDriving || model.lastANE.cvMode == "driving"
                            let navTag = model.lastDirectCV.purePursuitDetected
                                ? String(format: "🗺️GPS %+.0f°", model.lastDirectCV.purePursuitHeadingDeg)
                                : "🗺️小地圖對齊"
                            Text("前10m / 後3m • \(isDrvHdr ? "載具" : "步行") \(navTag)")
                                .font(.system(size: 6.8, weight: .black, design: .monospaced))
                                .foregroundColor(.green.opacity(0.95))
                                .padding(.horizontal, 4)
                                .padding(.vertical, 1)
                                .background(Color.black.opacity(0.55))
                                .cornerRadius(3)
                            Spacer()
                            Text("▲前")
                                .font(.system(size: 6.8, weight: .black, design: .monospaced))
                                .foregroundColor(.white.opacity(0.90))
                                .padding(.horizontal, 4)
                                .padding(.vertical, 1)
                                .background(Color.black.opacity(0.55))
                                .cornerRadius(3)
                        }
                        .padding(.horizontal, 4)
                        .padding(.top, 3)
                        Spacer()
                        Text(isMenuSuppressed ? "選單暫停" : "🟥不可移牆 🟧可移圍欄 🟩車 🟨人 🩵水")
                            .font(.system(size: 6.0, weight: .bold, design: .monospaced))
                            .foregroundColor(isMenuSuppressed ? .yellow : .white.opacity(0.88))
                            .padding(.horizontal, 5)
                            .padding(.vertical, 1)
                            .background(Color.black.opacity(0.55))
                            .cornerRadius(3)
                            .padding(.bottom, 3)
                    }
                }
                .frame(width: radarD, height: radarD)
                }
            }
            .padding(.horizontal, 5)

            // Bottom Driving Control Signal Sliders Bar (轉向左右 / 油門 / 煞車 / 轉向重合度)
            let steerVal = max(-1.0, min(1.0, (bevEnabled && hasFSD) ? (fsd.s0.s0Steer * 0.5 + model.leftStickX * 0.5) : model.leftStickX))
            let throttleVal = max(0.0, min(1.0, Double(model.lastAppliedR2) / 255.0))
            let brakeVal = max(0.0, min(1.0, Double(model.lastAppliedL2) / 255.0))
            let navRef = model.lastDirectCV.purePursuitDetected ? model.lastDirectCV.purePursuitSteer : (hasFSD ? fsd.s0.s0Steer : steerVal)
            let alignPct = max(0, min(100, Int(((1.0 - min(1.0, abs(steerVal - navRef))) * 100.0).rounded())))

            HStack(spacing: 6) {
                // 1. Bidirectional Steering Slider (L <--- | ---> R)
                VStack(alignment: .leading, spacing: 1.5) {
                    Text(String(format: "轉向 %+.2f", steerVal))
                        .font(.system(size: 7.0, weight: .bold, design: .monospaced))
                        .foregroundColor(.cyan)
                    GeometryReader { g in
                        let mid = g.size.width * 0.5
                        let wBar = max(2, abs(steerVal) * mid)
                        ZStack(alignment: .leading) {
                            Capsule().fill(Color.white.opacity(0.12))
                            Rectangle().fill(Color.white.opacity(0.55)).frame(width: 1).offset(x: mid)
                            Capsule()
                                .fill(steerVal >= 0 ? Color.green : Color.cyan)
                                .frame(width: wBar)
                                .offset(x: steerVal >= 0 ? mid : (mid - wBar))
                            Circle()
                                .fill(Color.white)
                                .frame(width: 7, height: 7)
                                .offset(x: max(0, min(g.size.width - 7, mid + steerVal * mid - 3.5)))
                        }
                    }
                    .frame(height: 8)
                }
                .frame(maxWidth: .infinity)

                // 2. Throttle Slider (R2)
                VStack(alignment: .leading, spacing: 1.5) {
                    Text(String(format: "油門 %d%%", Int((throttleVal * 100).rounded())))
                        .font(.system(size: 7.0, weight: .bold, design: .monospaced))
                        .foregroundColor(.green)
                    GeometryReader { g in
                        ZStack(alignment: .leading) {
                            Capsule().fill(Color.white.opacity(0.12))
                            Capsule().fill(Color.green).frame(width: max(2, g.size.width * throttleVal))
                        }
                    }
                    .frame(height: 8)
                }
                .frame(maxWidth: .infinity)

                // 3. Brake Slider (L2)
                VStack(alignment: .leading, spacing: 1.5) {
                    Text(String(format: "煞車 %d%%", Int((brakeVal * 100).rounded())))
                        .font(.system(size: 7.0, weight: .bold, design: .monospaced))
                        .foregroundColor(.red)
                    GeometryReader { g in
                        ZStack(alignment: .leading) {
                            Capsule().fill(Color.white.opacity(0.12))
                            Capsule().fill(Color.red).frame(width: max(2, g.size.width * brakeVal))
                        }
                    }
                    .frame(height: 8)
                }
                .frame(maxWidth: .infinity)

                // 4. Steer <-> Short-Term Target Overlap Meter
                VStack(alignment: .leading, spacing: 1.5) {
                    Text("重合 \(alignPct)%")
                        .font(.system(size: 7.0, weight: .bold, design: .monospaced))
                        .foregroundColor(.mint)
                    GeometryReader { g in
                        ZStack(alignment: .leading) {
                            Capsule().fill(Color.white.opacity(0.12))
                            Capsule().fill(Color.mint).frame(width: max(2, g.size.width * Double(alignPct) / 100.0))
                        }
                    }
                    .frame(height: 8)
                }
                .frame(width: 48)
            }
            .padding(.horizontal, 6)
            .padding(.vertical, 3)
            .frame(height: sliderBarH)
            .background(Color.black.opacity(0.32))
            .cornerRadius(4)
            .padding(.horizontal, 4)
            .padding(.bottom, 2)
        }
        .padding(.vertical, 2)
        .frame(width: width, height: height, alignment: .topLeading)
        .background(Color(red: 0.055, green: 0.072, blue: 0.112))
        .cornerRadius(5)
        .overlay(RoundedRectangle(cornerRadius: 5).stroke(Color.cyan.opacity(0.26), lineWidth: 0.7))
        .clipped()
    }

    private func compactGamepadCard(width: CGFloat, height: CGFloat) -> some View {
        let headerH: CGFloat = 15
        let padH = max(44, height - headerH - 4)
        let padScale = min(0.72, min((width - 8) / 260.0, padH / 124.0))

        return VStack(spacing: 1) {
            HStack(spacing: 3) {
                Circle()
                    .fill(model.isAIRunning ? Color.green : Color.gray.opacity(0.6))
                    .frame(width: 5.5, height: 5.5)
                Text(width >= 250 ? "手把" : "Pad")
                    .font(.system(size: 8.5, weight: .bold))
                    .foregroundColor(.white)
                    .lineLimit(1)

                if model.isQTEActive {
                    Text("QTE \(model.activeQTEType)")
                        .font(.system(size: 8, weight: .bold, design: .monospaced))
                        .padding(.horizontal, 3)
                        .padding(.vertical, 0.5)
                        .background(Color.red.opacity(0.85))
                        .foregroundColor(.white)
                        .cornerRadius(3)
                        .lineLimit(1)
                } else {
                    Text(String(format: "R%d L%d",
                                Int(Double(model.lastAppliedR2) / 2.55),
                                Int(Double(model.lastAppliedL2) / 2.55)))
                        .font(.system(size: 8, weight: .semibold, design: .monospaced))
                        .monospacedDigit()
                        .foregroundColor(.secondary)
                        .lineLimit(1)
                }

                Spacer(minLength: 2)

                compactLayerToggle("道", isOn: $showLaneOverlay, tint: .cyan)
                compactLayerToggle("YO", isOn: $showYoloOverlay, tint: .orange)
                compactLayerToggle("3D", isOn: $showDepthSidePanel, tint: .mint)
            }
            .padding(.horizontal, 4)
            .frame(height: headerH)

            DualSenseControllerView(
                activeKeys: model.activeKeys,
                leftX: model.leftStickX,
                leftY: model.leftStickY,
                rightX: model.rightStickX,
                rightY: model.rightStickY,
                onPress: { key in model.pressManual(key) },
                onLeftStickDrag: { x, y, active in model.setManualLeftStick(x: x, y: y, active: active) },
                onRightStickDrag: { x, y, active in model.setManualRightStick(x: x, y: y, active: active) }
            )
            .scaleEffect(padScale)
            .frame(width: max(108, width - 4), height: padH)
            .clipped()
        }
        .padding(.vertical, 2)
        .frame(width: width, height: height, alignment: .top)
        .background(Color(red: 0.055, green: 0.072, blue: 0.112))
        .cornerRadius(5)
        .overlay(RoundedRectangle(cornerRadius: 5).stroke(Color.white.opacity(0.08), lineWidth: 0.7))
        .clipped()
    }

    /// Single ultra-dense consolidated card merging Depth3D + YOLO/TTC + HUD + Drivable Road/Lane (zero wasted space!).
    private func unifiedPerceptionCard(height: CGFloat) -> some View {
        let ane = model.lastANE
        let road = ane.lightweightCV.road
        let ttc = ane.lightweightCV.approach
        let hud = ane.lightweightCV.hud
        let cv = model.lastDirectCV
        let mt = ane.multiTileVision
        let target = model.liveIntentTargetLock

        let ttcVal = ttc.minTTCSeconds ?? 99.0
        let ttcStr = ttcVal < 9.0 ? String(format: "%.2fs", ttcVal) : "安全"
        let starsText = hud.wantedStars > 0 ? String(repeating: "★", count: hud.wantedStars) : "0★"
        let covPct = Int((road.asphaltCoverage * 100).rounded())
        let clipTopText: String = {
            if !mt.modelLoaded { return "待命（未執行）" }
            let top = mt.topClipConcepts.isEmpty ? mt.tileTopLabels.prefix(3).joined(separator: "·") : mt.topClipConcepts.prefix(3).joined(separator: " · ")
            return "\(top)\(mt.isSemanticStuck ? " ⚠️卡死" : "") (\(mt.latencyMs)ms)"
        }()
        let vitTopText: String = {
            if !mt.vitModelLoaded { return "待命（未執行）" }
            let objStr = mt.objectTags.prefix(2).map { "\($0.yoloLabel)→\($0.vitLabel)" }.joined(separator: ", ")
            let base = String(format: "%@(%d%%) %dms", mt.vitGlobalLabel.isEmpty ? "-" : mt.vitGlobalLabel, Int((mt.vitGlobalConf * 100).rounded()), mt.vitLatencyMs)
            return objStr.isEmpty ? base : "\(base) • \(objStr)"
        }()

        return VStack(alignment: .leading, spacing: 2) {
            HStack(spacing: 4) {
                Text("🎛️ Depth3D / YOLO / CLIP / ViT 整合感知")
                    .font(.system(size: 8.8, weight: .bold))
                    .foregroundColor(.cyan)
                    .lineLimit(1)
                Spacer(minLength: 2)
                Text("D:\(ane.depthLatencyMs) Y:\(ane.objectLatencyMs) S:\(ane.semanticScene.latencyMs) C:\(mt.latencyMs)ms")
                    .font(.system(size: 7.8, weight: .bold, design: .monospaced))
                    .monospacedDigit()
                    .foregroundColor(.secondary)
                    .lineLimit(1)
            }
            .frame(height: 14)

            ScrollView(.vertical, showsIndicators: false) {
                VStack(alignment: .leading, spacing: 3) {
                    // Depth3D row
                    denseRow(
                        tag: "3D",
                        tagColor: ane.frontCollisionRisk ? .red : .mint,
                        text: String(format: "L%d/C%d/R%d%% • 偏%+.2f • %@",
                                     Int(ane.depthLeftOpen * 100), Int(ane.depthCenterOpen * 100), Int(ane.depthRightOpen * 100),
                                     ane.depthSteerBias,
                                     ane.frontCollisionRisk ? "🚨碰撞風險" : "安全"),
                        valueColor: ane.frontCollisionRisk ? .red : .white
                    )

                    // MobileCLIP-S0 zero-shot semantic row
                    denseRow(
                        tag: "CL",
                        tagColor: mt.isSemanticStuck ? .orange : .cyan,
                        text: clipTopText,
                        valueColor: mt.modelLoaded ? .cyan : .secondary
                    )

                    // FastViT-T8 fine-grained ViT row
                    denseRow(
                        tag: "VT",
                        tagColor: Color(red: 0.45, green: 0.95, blue: 0.50),
                        text: vitTopText,
                        valueColor: mt.vitModelLoaded ? Color(red: 0.72, green: 1.0, blue: 0.75) : .secondary
                    )

                    // Intent Target Lock row (shows what CLIP+ViT+YOLO locked for lane endpoint!)
                    if target.active {
                        denseRow(
                            tag: "🎯",
                            tagColor: Color(red: 1.0, green: 0.82, blue: 0.20),
                            text: String(format: "%@ • CLIP %.2f • %.1fm [%@]", target.targetLabel, target.clipScore, target.distM, target.source),
                            valueColor: Color(red: 1.0, green: 0.85, blue: 0.35)
                        )
                    }

                    // YOLO + TTC row
                    denseRow(
                        tag: "YO",
                        tagColor: ttc.hasClosingFastHazard ? .red : .orange,
                        text: String(format: "%@(%d件) • TTC:%@ • 閃%+.2f",
                                     ane.cvMode, ane.detectedObjects.count, ttcStr, ttc.evasionSteerHint),
                        valueColor: ttc.hasClosingFastHazard ? .red : .orange
                    )

                    // YOLO26n-sem ADE20K large-area semantic segmentation row (water/sea/sky/road/wall)
                    let sem = ane.semanticScene
                    denseRow(
                        tag: "語",
                        tagColor: sem.waterAheadHazard ? .red : Color(red: 0.25, green: 0.78, blue: 1.0),
                        text: sem.modelLoaded
                            ? "\(sem.summaryZh)\(sem.waterAheadHazard ? " 🌊前方水域!" : "") (\(sem.latencyMs)ms)"
                            : "ADE20K 待命（水面/海面/天空/路面）",
                        valueColor: sem.waterAheadHazard ? .red : (sem.modelLoaded ? Color(red: 0.60, green: 0.90, blue: 1.0) : .secondary)
                    )

                    // HUD + QTE CV row
                    denseRow(
                        tag: "HD",
                        tagColor: (hud.takingDamage || cv.policeAlert || model.hudHealthCritical) ? .red : .purple,
                        text: String(format: "HP:%@ 盾:%d%% %@ • 紅%.1f%% □%.1f%% %@",
                                     model.hudHealthBars >= 0 ? "\(model.hudHealthBars)/\(model.hudHealthMaxBars)格(\(String(format: "%.1f", max(0, model.hudHealthBarsFloat))))" : "滿血",
                                     hud.armorPct,
                                     starsText,
                                     cv.redGlowRatio * 100,
                                     cv.squarePinkRatio * 100,
                                     cv.policeAlert ? "🚨警" : ""),
                        valueColor: (hud.takingDamage || cv.policeAlert || model.hudHealthCritical) ? .red : .white.opacity(0.9)
                    )
                }
            }
        }
        .padding(.horizontal, 6)
        .padding(.vertical, 4)
        .frame(maxWidth: .infinity, minHeight: height, maxHeight: height, alignment: .topLeading)
        .background(Color.white.opacity(0.038))
        .cornerRadius(5)
        .overlay(RoundedRectangle(cornerRadius: 5).stroke(Color.cyan.opacity(0.24), lineWidth: 0.7))
        .clipped()
    }

    private func denseRow(tag: String, tagColor: Color, text: String, valueColor: Color) -> some View {
        HStack(spacing: 4) {
            Text(tag)
                .font(.system(size: 8, weight: .heavy, design: .monospaced))
                .foregroundColor(.black)
                .frame(width: 20, height: 13)
                .background(tagColor.opacity(0.9))
                .cornerRadius(3)
            Text(text)
                .font(.system(size: 8.5, weight: .semibold, design: .monospaced))
                .monospacedDigit()
                .foregroundColor(valueColor)
                .lineLimit(1)
                .truncationMode(.tail)
            Spacer(minLength: 0)
        }
        .frame(height: 14)
    }

    private func compactLayerToggle(_ label: String, isOn: Binding<Bool>, tint: Color) -> some View {
        Button {
            isOn.wrappedValue.toggle()
        } label: {
            HStack(spacing: 2.5) {
                Circle()
                    .fill(isOn.wrappedValue ? tint : Color.white.opacity(0.2))
                    .frame(width: 4.5, height: 4.5)
                Text(label)
                    .font(.system(size: 8, weight: .bold))
            }
            .padding(.horizontal, 4.5)
            .padding(.vertical, 1.5)
            .foregroundColor(isOn.wrappedValue ? .white : .secondary)
            .background(isOn.wrappedValue ? tint.opacity(0.24) : Color.white.opacity(0.05))
            .overlay(RoundedRectangle(cornerRadius: 3.5).stroke(isOn.wrappedValue ? tint.opacity(0.6) : Color.white.opacity(0.1)))
            .cornerRadius(3.5)
        }
        .buttonStyle(.plain)
    }

    /// Compact Right-Side Top Strip: Intent Action Chain step-by-step LED indicator lights.
    private func compactIntentLightsBar(width: CGFloat, height: CGFloat) -> some View {
        let snap = model.currentActionChainSnapshot
        return HStack(spacing: 5) {
            Text(snap.goalModeZh)
                .font(.system(size: 8.5, weight: .bold))
                .padding(.horizontal, 5)
                .padding(.vertical, 1.5)
                .background(Color.cyan.opacity(0.20))
                .foregroundColor(.cyan)
                .cornerRadius(4)
                .fixedSize()

            Text("\(min(snap.currentStepIndex + 1, max(1, snap.totalSteps)))/\(max(1, snap.totalSteps))")
                .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                .monospacedDigit()
                .foregroundColor(.yellow)
                .fixedSize()

            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 4) {
                    ForEach(Array(snap.steps.enumerated()), id: \.element.id) { idx, step in
                        let isPreempt = (step.status == "preempted")
                        let isAct = (step.status == "active" || isPreempt)
                        let isDone = (step.status == "done")
                        let ledCol: Color = isPreempt ? .orange : (isAct ? Color(red: 0.18, green: 0.96, blue: 0.48) : (isDone ? .cyan : Color.gray.opacity(0.35)))
                        HStack(spacing: 3) {
                            Circle()
                                .fill(ledCol)
                                .frame(width: isAct ? 6.5 : 5.5, height: isAct ? 6.5 : 5.5)
                                .shadow(color: (isAct || isDone) ? ledCol.opacity(0.95) : .clear, radius: isAct ? 3.5 : 1.5)
                            Text(step.titleZh)
                                .font(.system(size: 8.6, weight: isAct ? .heavy : (isDone ? .semibold : .regular)))
                                .foregroundColor(isAct ? .white : (isDone ? .cyan : .secondary.opacity(0.75)))
                                .lineLimit(1)
                        }
                        .padding(.horizontal, 5)
                        .padding(.vertical, 2)
                        .background(ledCol.opacity(isAct ? 0.24 : (isDone ? 0.11 : 0.05)))
                        .overlay(
                            RoundedRectangle(cornerRadius: 99)
                                .stroke(ledCol.opacity(isAct ? 0.92 : (isDone ? 0.35 : 0.14)), lineWidth: isAct ? 1.1 : 0.6)
                        )
                        .cornerRadius(99)
                        .help("\(step.intentId) (\(step.s0Type)) · \(step.detailZh)")

                        if idx < snap.steps.count - 1 {
                            Rectangle()
                                .fill(isDone ? Color.cyan.opacity(0.65) : Color.white.opacity(0.14))
                                .frame(width: 6, height: 1.2)
                        }
                    }
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        }
        .padding(.horizontal, 6)
        .frame(width: width, height: height, alignment: .leading)
        .background(Color.white.opacity(0.038))
        .cornerRadius(5)
        .overlay(RoundedRectangle(cornerRadius: 5).stroke(Color.cyan.opacity(0.24), lineWidth: 0.7))
        .clipped()
    }

    /// Bottom-Right Panel uniting Depth 3D Heatmap + xPU 60f Profiler (with 1-click view toggle).
    private func depthAndXPUPanel(colW: CGFloat, depthW: CGFloat, xpuW: CGFloat, height: CGFloat, gap: CGFloat) -> some View {
        let modeToggle: some View = HStack(spacing: 2) {
            ForEach([(0, "並排"), (1, "xPU"), (2, "3D")], id: \.0) { tag, lbl in
                Button {
                    depthXpuMode = tag
                } label: {
                    Text(lbl)
                        .font(.system(size: 7.5, weight: .bold))
                        .padding(.horizontal, 4)
                        .padding(.vertical, 1)
                        .background(depthXpuMode == tag ? Color.mint.opacity(0.26) : Color.white.opacity(0.06))
                        .foregroundColor(depthXpuMode == tag ? .mint : .secondary)
                        .cornerRadius(3)
                }
                .buttonStyle(.plain)
            }
        }

        return Group {
            if depthXpuMode == 1 {
                ZStack(alignment: .topTrailing) {
                    SystemResourceChartPanelView(model: model, isExpanded: $isEmbeddedXPUExpanded, fixedHeight: height)
                        .frame(width: colW, height: height)
                    modeToggle.padding(.top, 3).padding(.trailing, 34)
                }
            } else if depthXpuMode == 2 {
                HStack(spacing: gap) {
                    ZStack(alignment: .topTrailing) {
                        compactDepthHeatmapBox(height: height)
                        modeToggle.padding(.top, 2).padding(.trailing, 36)
                    }
                    .frame(width: floor((colW - gap) * 0.62), height: height)
                    compactHUDCropBox(height: height)
                        .frame(width: max(60, colW - floor((colW - gap) * 0.62) - gap), height: height)
                }
                .frame(width: colW, height: height)
            } else {
                HStack(spacing: gap) {
                    if showDepthSidePanel {
                        ZStack(alignment: .topTrailing) {
                            compactDepthHeatmapBox(height: height)
                            modeToggle.padding(.top, 2).padding(.trailing, 34)
                        }
                        .frame(width: depthW, height: height)
                        SystemResourceChartPanelView(model: model, isExpanded: $isEmbeddedXPUExpanded, fixedHeight: height)
                            .frame(width: xpuW, height: height)
                    } else {
                        ZStack(alignment: .topTrailing) {
                            SystemResourceChartPanelView(model: model, isExpanded: $isEmbeddedXPUExpanded, fixedHeight: height)
                                .frame(width: colW, height: height)
                            modeToggle.padding(.top, 3).padding(.trailing, 34)
                        }
                    }
                }
                .frame(width: colW, height: height)
            }
        }
    }

    private func compactDepthHeatmapBox(height: CGFloat) -> some View {
        TimelineView(.periodic(from: .now, by: 1.0 / 30.0)) { _ in
            let compFPS = model.anePerceptor.latestCompositeDepthFPS
            VStack(alignment: .leading, spacing: 2) {
                HStack(spacing: 4) {
                    Text(String(format: "🧱 Depth 4Hz+GPU • %.0ffps • ★%d", compFPS, model.hudWantedStars))
                        .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                        .foregroundColor(.mint)
                        .lineLimit(1)
                    Spacer()
                    Text("\(model.lastANE.depthLatencyMs)ms")
                        .font(.system(size: 8, weight: .bold, design: .monospaced))
                        .monospacedDigit()
                        .foregroundColor(.secondary)
                }
                .padding(.horizontal, 5)
                .padding(.top, 3)
                .frame(height: 14)

                GeometryReader { geo in
                    ZStack {
                        Color.black
                        if let hm = model.anePerceptor.latestDepthHeatmap() {
                            Image(nsImage: NSImage(cgImage: hm, size: NSSize(width: hm.width, height: hm.height)))
                                .resizable()
                                .interpolation(.medium)
                                .aspectRatio(contentMode: .fill)
                                .frame(width: geo.size.width, height: geo.size.height)
                                .clipped()
                        } else if !model.isDepthModelInstalled {
                            Button(model.isLocalModelInstalling ? "安裝中..." : "⬇️ 下載 DepthV2") {
                                model.installLocalModelTarget("depth")
                            }
                            .buttonStyle(.borderedProminent)
                            .tint(.mint)
                            .controlSize(.mini)
                            .disabled(model.isLocalModelInstalling)
                        } else {
                            Text("等待 Depth3D...")
                                .font(.system(size: 8.5, design: .monospaced))
                                .foregroundColor(.secondary)
                        }
                    }
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                .clipped()
            }
        }
        .frame(maxWidth: .infinity, minHeight: height, maxHeight: height, alignment: .topLeading)
        .background(Color.white.opacity(0.035))
        .cornerRadius(5)
        .overlay(RoundedRectangle(cornerRadius: 5).stroke(Color.mint.opacity(0.26), lineWidth: 0.7))
        .clipped()
    }

    private func compactHUDCropBox(height: CGFloat) -> some View {
        HStack(spacing: 5) {
            if let crop = model.anePerceptor.latestTopRightHUDCrop() {
                Image(nsImage: NSImage(cgImage: crop, size: NSSize(width: crop.width, height: crop.height)))
                    .resizable()
                    .interpolation(.high)
                    .aspectRatio(contentMode: .fit)
                    .frame(width: 78, height: max(22, height - 8))
                    .background(Color.black)
                    .cornerRadius(3)
                    .overlay(RoundedRectangle(cornerRadius: 3).stroke(Color.yellow.opacity(0.5), lineWidth: 0.7))
            } else {
                Text("HUD")
                    .font(.system(size: 8, design: .monospaced))
                    .foregroundColor(.secondary)
                    .frame(width: 44, height: max(22, height - 8))
                    .background(Color.black.opacity(0.4))
                    .cornerRadius(3)
            }

            VStack(alignment: .leading, spacing: 1) {
                Text("📷 右上HUD • ★\(model.hudWantedStars)")
                    .font(.system(size: 8.2, weight: .bold, design: .monospaced))
                    .foregroundColor(.yellow)
                    .lineLimit(1)
                Text(model.lastANE.topRightStatusTexts.isEmpty ? "無明確數值" : model.lastANE.topRightStatusTexts.joined(separator: " • "))
                    .font(.system(size: 8.2, weight: .medium, design: .monospaced))
                    .foregroundColor(.white.opacity(0.85))
                    .lineLimit(1)
                    .truncationMode(.tail)
            }
            Spacer(minLength: 0)
        }
        .padding(.horizontal, 5)
        .padding(.vertical, 3)
        .frame(maxWidth: .infinity, minHeight: height, maxHeight: height, alignment: .leading)
        .background(Color.white.opacity(0.038))
        .cornerRadius(5)
        .overlay(RoundedRectangle(cornerRadius: 5).stroke(Color.yellow.opacity(0.24), lineWidth: 0.7))
        .clipped()
    }

    private func compactDetectedObjectsBox(height: CGFloat) -> some View {
        let ane = model.lastANE
        let objs = ane.detectedObjects
        let vitTags = ane.multiTileVision.objectTags
        let fsdObs = ane.fsd.obstacles
        let worldEnts = ane.worldMemory

        /// Match ViT fine-grained label + FSD/WorldMemory metric distance & TTC for each detected YOLO object.
        func enrich(_ obj: DetectedSceneObject) -> (vitName: String?, distM: Double?, ttcS: Double?) {
            let cx = obj.x + obj.w * 0.5
            let cy = obj.y + obj.h * 0.5
            let lblLow = obj.label.lowercased()

            // 1. Match FSD obstacle by normalized bounding-box center proximity for exact metric distance & TTC
            var bestFsd: FSDDetectedObstacle?
            var bestFsdDist = 0.22
            for f in fsdObs where f.source == "YOLO+DEPTH" {
                let fcx = 0.5 * (f.x1 + f.x2)
                let fcy = 0.5 * (f.y1 + f.y2)
                let d = hypot(fcx - cx, fcy - cy)
                if d < bestFsdDist {
                    bestFsdDist = d
                    bestFsd = f
                }
            }

            // 2. Match WorldMemory entity for FastViT fineLabelZh + distance/TTC
            var bestWorld: WorldMemoryEntity?
            if let f = bestFsd {
                var bestWD = 4.5
                for w in worldEnts where w.visible {
                    let wd = hypot(w.xRightM - f.lateralM, w.zForwardM - f.distM)
                    if wd < bestWD {
                        bestWD = wd
                        bestWorld = w
                    }
                }
            } else {
                bestWorld = worldEnts.first(where: { $0.visible && $0.yoloLabel.lowercased() == lblLow })
            }

            // 3. Resolve FastViT fine-grained name: WorldMemory fineLabelZh -> MultiTileVision objectTags -> nil
            var vitName: String? = nil
            if let w = bestWorld, !w.fineLabelZh.isEmpty {
                vitName = w.fineLabelZh
            } else if let tag = vitTags.first(where: { $0.yoloLabel.lowercased() == lblLow && !$0.vitLabel.isEmpty }) {
                vitName = tag.vitLabel
            }

            let distM: Double? = bestFsd?.distM ?? bestWorld?.zForwardM
            let ttcS: Double? = bestFsd?.ttcSeconds ?? bestWorld?.ttcSeconds
            return (vitName, distM, ttcS)
        }

        return VStack(alignment: .leading, spacing: 2) {
            HStack(spacing: 4) {
                Text("📦 偵測物件 (ViT細分 • 距離 • TTC)")
                    .font(.system(size: 8.2, weight: .bold))
                    .foregroundColor(.orange)
                    .lineLimit(1)
                Spacer()
                Text("\(objs.count) 件")
                    .font(.system(size: 8, weight: .bold, design: .monospaced))
                    .monospacedDigit()
                    .foregroundColor(objs.isEmpty ? .secondary : .orange)
            }
            .frame(height: 13)

            if objs.isEmpty {
                Text("目前無高信心物件（YOLO 待機或空曠）")
                    .font(.system(size: 8.2, design: .monospaced))
                    .foregroundColor(.secondary.opacity(0.75))
                    .lineLimit(1)
                Spacer(minLength: 0)
            } else {
                ScrollView(.vertical, showsIndicators: true) {
                    VStack(alignment: .leading, spacing: 2) {
                        ForEach(Array(objs.prefix(12).enumerated()), id: \.offset) { _, obj in
                            let info = enrich(obj)
                            let ttcUrgent = (info.ttcS ?? 99.0) < 2.5
                            let ttcWarn = (info.ttcS ?? 99.0) < 5.0
                            HStack(spacing: 4) {
                                Text(obj.label)
                                    .font(.system(size: 8.1, weight: .bold, design: .monospaced))
                                    .foregroundColor(.white)
                                    .lineLimit(1)
                                if let vit = info.vitName {
                                    Text("→\(vit)")
                                        .font(.system(size: 7.9, weight: .semibold))
                                        .foregroundColor(Color(red: 0.48, green: 0.96, blue: 0.68))
                                        .lineLimit(1)
                                        .truncationMode(.tail)
                                }
                                Spacer(minLength: 2)
                                if let d = info.distM {
                                    Text(String(format: "%.1fm", max(0.0, d)))
                                        .font(.system(size: 7.8, weight: .bold, design: .monospaced))
                                        .monospacedDigit()
                                        .foregroundColor(d < 8.0 ? .red : (d < 16.0 ? .orange : .cyan))
                                        .lineLimit(1)
                                } else {
                                    Text(obj.distanceTag)
                                        .font(.system(size: 7.5, design: .monospaced))
                                        .foregroundColor(.secondary)
                                        .lineLimit(1)
                                }
                                if let ttc = info.ttcS, ttc > 0 && ttc < 15.0 {
                                    Text(String(format: "TTC %.1fs", ttc))
                                        .font(.system(size: 7.8, weight: .heavy, design: .monospaced))
                                        .monospacedDigit()
                                        .foregroundColor(ttcUrgent ? .red : (ttcWarn ? .orange : .mint))
                                        .lineLimit(1)
                                } else {
                                    Text("TTC 安全")
                                        .font(.system(size: 7.4, design: .monospaced))
                                        .foregroundColor(.secondary.opacity(0.75))
                                        .lineLimit(1)
                                }
                                Text(String(format: "%.0f%%", obj.confidence * 100))
                                    .font(.system(size: 7.4, design: .monospaced))
                                    .monospacedDigit()
                                    .foregroundColor(.orange.opacity(0.85))
                                    .lineLimit(1)
                            }
                            .padding(.horizontal, 4)
                            .padding(.vertical, 1.5)
                            .background(ttcUrgent ? Color.red.opacity(0.16) : Color.orange.opacity(0.08))
                            .cornerRadius(3)
                        }
                    }
                }
            }
        }
        .padding(.horizontal, 5)
        .padding(.vertical, 3)
        .frame(maxWidth: .infinity, minHeight: height, maxHeight: height, alignment: .topLeading)
        .background(Color.white.opacity(0.035))
        .cornerRadius(5)
        .overlay(RoundedRectangle(cornerRadius: 5).stroke(Color.orange.opacity(0.24), lineWidth: 0.7))
        .clipped()
    }

    // MARK: - Classic Full-Width Mode

    private var layerToggleBar: some View {
        HStack(spacing: 8) {
            Text("🎨 圖層疊加控制:")
                .font(.system(size: 10.5, weight: .bold))
                .foregroundColor(.secondary)

            layerToggle("🛣️ 車道/柏油路疊加", isOn: $showLaneOverlay, tint: .cyan)
            layerToggle("👁️ YOLO/TTC 框", isOn: $showYoloOverlay, tint: .orange)
            layerToggle("🧱 Depth 獨立並排", isOn: $showDepthSidePanel, tint: .mint)

            Spacer()

            Text("Jev 摘要: \(model.lastANE.lightweightCV.jevStateLine)")
                .font(.system(size: 9.5, design: .monospaced))
                .foregroundColor(.green.opacity(0.9))
                .lineLimit(1)
        }
    }

    private var perModelGrid: some View {
        let cols = [
            GridItem(.flexible(), spacing: 8),
            GridItem(.flexible(), spacing: 8),
            GridItem(.flexible(), spacing: 8),
            GridItem(.flexible(), spacing: 8),
            GridItem(.flexible(), spacing: 8)
        ]
        return LazyVGrid(columns: cols, spacing: 8) {
            laneAndRoadCard
            depthModelCard
            yoloAndTTCCard
            vitAndClipCard
            hudStatusCard
        }
    }

    private var vitAndClipCard: some View {
        let mt = model.lastANE.multiTileVision
        let target = model.liveIntentTargetLock
        return VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text("🔮 CLIP-S0 / 🧠 FastViT")
                    .font(.system(size: 10, weight: .bold))
                    .foregroundColor(.cyan)
                Spacer()
                Text("\(mt.latencyMs)ms")
                    .font(.system(size: 9, weight: .bold, design: .monospaced))
                    .foregroundColor(.secondary)
            }
            Text(mt.modelLoaded ? "CLIP: \(mt.topClipConcepts.joined(separator: " · "))" : "CLIP: 待命")
                .font(.system(size: 9.2, weight: .semibold, design: .monospaced))
                .foregroundColor(.white)
                .lineLimit(2)
            Text(mt.vitModelLoaded ? String(format: "ViT: %@ (%d%%) %dms", mt.vitGlobalLabel, Int((mt.vitGlobalConf * 100).rounded()), mt.vitLatencyMs) : "ViT: 待命")
                .font(.system(size: 9.2, weight: .semibold, design: .monospaced))
                .foregroundColor(Color(red: 0.68, green: 1.0, blue: 0.70))
                .lineLimit(1)
            if !mt.objectTags.isEmpty {
                Text("物件: \(mt.objectTags.prefix(2).map { "\($0.yoloLabel)→\($0.vitLabel)/\($0.clipTopLabelZh)" }.joined(separator: ", "))")
                    .font(.system(size: 8.8, design: .monospaced))
                    .foregroundColor(.yellow)
                    .lineLimit(1)
            }
            if target.active {
                Text(String(format: "🎯 %@ (%.1fm)", target.targetLabel, target.distM))
                    .font(.system(size: 8.8, weight: .bold, design: .monospaced))
                    .foregroundColor(Color(red: 1.0, green: 0.62, blue: 0.92))
                    .lineLimit(1)
            }
            Spacer(minLength: 0)
        }
        .padding(7)
        .frame(maxWidth: .infinity, minHeight: 88, maxHeight: 88, alignment: .topLeading)
        .background(Color.white.opacity(0.04))
        .cornerRadius(7)
        .overlay(RoundedRectangle(cornerRadius: 7).stroke(Color.cyan.opacity(0.28)))
    }

    private var laneAndRoadCard: some View {
        let road = model.lastANE.lightweightCV.road
        let laneOff = road.asphaltLaneOffset
        let covPct = Int((road.asphaltCoverage * 100).rounded())
        let headText = road.freeRoamRoadDetected
            ? String(format: "%+.2f", road.freeRoamRoadHeading)
            : "無骨架"
        return modelBox(title: "🛣️ 車道／可通行柏油路", badge: road.onSidewalkRisk ? "⚠️ 偏離車道" : "柏油路內", tint: road.onSidewalkRisk ? .orange : .cyan) {
            kvRow("柏油中心偏移", String(format: "%+.2f", laneOff), color: abs(laneOff) > 0.35 ? .orange : .cyan)
            centerOffsetBar(offset: laneOff, tint: road.onSidewalkRisk ? .orange : .cyan)
            kvRow("柏油覆蓋率", "\(covPct)%", color: covPct >= 30 ? .green : .orange)
            kvRow("小地圖道路向", headText, color: road.freeRoamRoadDetected ? .mint : .secondary)
            kvRow("疊加狀態", showLaneOverlay ? "已疊加於主畫面" : "僅看數值", color: showLaneOverlay ? .cyan : .secondary)
        }
    }

    private var depthModelCard: some View {
        let ane = model.lastANE
        return modelBox(title: "🧱 DepthAnythingV2 3D", badge: ane.depthAvailable ? "\(ane.depthLatencyMs)ms ANE" : "未載入", tint: ane.frontCollisionRisk ? .red : .mint) {
            kvRow("左 / 中 / 右淨空", "\(Int(ane.depthLeftOpen*100))% / \(Int(ane.depthCenterOpen*100))% / \(Int(ane.depthRightOpen*100))%", color: ane.frontCollisionRisk ? .red : .white)
            kvRow("避障建議偏轉", String(format: "%+.2f", ane.depthSteerBias), color: .mint)
            kvRow("碰撞風險", ane.frontCollisionRisk ? "🚨 HIGH" : "✅ 安全", color: ane.frontCollisionRisk ? .red : .green)
            kvRow("顯示模式", showDepthSidePanel ? "獨立並排熱力圖" : "隱藏熱力圖", color: showDepthSidePanel ? .mint : .secondary)
        }
    }

    private var yoloAndTTCCard: some View {
        let ane = model.lastANE
        let ttc = ane.lightweightCV.approach
        let ttcVal = ttc.minTTCSeconds ?? 99.0
        let ttcStr = ttcVal < 9.0 ? String(format: "%.2fs", ttcVal) : "安全"
        return modelBox(title: "👁️ YOLO11n + 🎯 TTC", badge: "\(ane.objectLatencyMs)ms • \(ane.detectedObjects.count)件", tint: ttc.hasClosingFastHazard ? .red : .orange) {
            kvRow("場景判斷", "\(ane.cvMode) (\(ane.cvModeReason))", color: ane.cvMode == "driving" ? .cyan : .green)
            kvRow("最快逼近 TTC", ttcStr, color: ttc.hasClosingFastHazard ? .red : .green)
            kvRow("急逼近警示", ttc.hasClosingFastHazard ? "🚨 急煞閃避" : "無", color: ttc.hasClosingFastHazard ? .red : .secondary)
            kvRow("閃避方向建議", String(format: "%+.2f", ttc.evasionSteerHint), color: .orange)
        }
    }

    private var hudStatusCard: some View {
        let hud = model.lastANE.lightweightCV.hud
        let starsText = hud.wantedStars > 0 ? String(repeating: "★", count: hud.wantedStars) : "0 ★"
        return modelBox(title: "📊 HUD 狀態偵測", badge: "<0.3ms CPU", tint: hud.takingDamage ? .red : .purple) {
            kvRow("血量(3格量化) / 護甲",
                  "\(model.hudHealthBars >= 0 ? "\(model.hudHealthBars)/\(model.hudHealthMaxBars)格 (\(String(format: "%.1f", max(0, model.hudHealthBarsFloat)))格·\(model.hudHealthPct)%\(model.hudHealthCritical ? " 紅血" : ""))" : "滿血(HUD隱藏)") / \(hud.armorPct)%",
                  color: model.hudHealthBars < 0 ? .secondary : ((model.hudHealthCritical || model.hudHealthBars <= 1) ? .red : .green))
            kvRow("通緝星數", starsText, color: hud.wantedStars > 0 ? .yellow : .secondary)
            kvRow("受擊狀態", hud.takingDamage ? "🩸 扣血中" : "正常", color: hud.takingDamage ? .red : .green)
            kvRow("武器輪盤 (L1)", hud.weaponWheelOpen ? "⚠️ 開啟中" : "關閉", color: hud.weaponWheelOpen ? .orange : .secondary)
        }
    }

    // MARK: - Helpers

    private func layerToggle(_ label: String, isOn: Binding<Bool>, tint: Color) -> some View {
        Button {
            isOn.wrappedValue.toggle()
        } label: {
            HStack(spacing: 4) {
                Circle()
                    .fill(isOn.wrappedValue ? tint : Color.white.opacity(0.2))
                    .frame(width: 6, height: 6)
                Text(label)
                    .font(.system(size: 10, weight: .bold))
            }
            .padding(.horizontal, 7)
            .padding(.vertical, 3)
            .foregroundColor(isOn.wrappedValue ? .white : .secondary)
            .background(isOn.wrappedValue ? tint.opacity(0.24) : Color.white.opacity(0.04))
            .overlay(RoundedRectangle(cornerRadius: 5).stroke(isOn.wrappedValue ? tint.opacity(0.65) : Color.white.opacity(0.1)))
            .cornerRadius(5)
        }
        .buttonStyle(.plain)
    }

    private func modelBox<Content: View>(title: String, badge: String, tint: Color, @ViewBuilder content: () -> Content) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text(title)
                    .font(.system(size: 10, weight: .bold))
                    .foregroundColor(tint)
                    .lineLimit(1)
                Spacer(minLength: 2)
                Text(badge)
                    .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                    .foregroundColor(tint)
                    .padding(.horizontal, 4)
                    .padding(.vertical, 1)
                    .background(tint.opacity(0.15))
                    .cornerRadius(3)
            }
            Divider().background(Color.white.opacity(0.08))
            content()
        }
        .padding(7)
        .frame(maxWidth: .infinity, minHeight: 118, maxHeight: 118, alignment: .topLeading)
        .background(Color.white.opacity(0.04))
        .cornerRadius(7)
        .overlay(RoundedRectangle(cornerRadius: 7).stroke(tint.opacity(0.32)))
    }

    private func kvRow(_ key: String, _ value: String, color: Color) -> some View {
        HStack(spacing: 4) {
            Text(key)
                .font(.system(size: 9.5))
                .foregroundColor(.secondary)
                .lineLimit(1)
            Spacer(minLength: 2)
            Text(value)
                .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                .foregroundColor(color)
                .lineLimit(1)
        }
    }

    private func centerOffsetBar(offset: Double, tint: Color) -> some View {
        let clamped = max(-1.0, min(1.0, offset))
        return GeometryReader { geo in
            let mid = geo.size.width * 0.5
            let barW = abs(clamped) * mid
            ZStack(alignment: .leading) {
                Capsule().fill(Color.white.opacity(0.10))
                Rectangle().fill(Color.white.opacity(0.35)).frame(width: 1).offset(x: mid)
                Capsule()
                    .fill(tint)
                    .frame(width: max(3, barW))
                    .offset(x: clamped >= 0 ? mid : (mid - barW))
            }
        }
        .frame(height: 5)
    }
}
