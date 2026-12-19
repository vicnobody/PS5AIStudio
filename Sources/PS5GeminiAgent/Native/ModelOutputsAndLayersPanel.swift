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

    // MARK: - Dense Full-Bleed Side Mode (Right of Game Video: DualSense + Consolidated Depth3D / HUD / YOLO)

    private var compactSideBody: some View {
        GeometryReader { geo in
            let w = max(240, geo.size.width)
            let h = max(170, geo.size.height)
            let pad: CGFloat = 4
            let innerW = max(200, w - pad * 2)
            let innerH = max(150, h - pad * 2)

            // Fixed proportional heights so live telemetry updates NEVER cause vertical jitter
            let gamepadH: CGFloat = min(124, max(92, floor(innerH * 0.39)))
            let perceptionH: CGFloat = max(68, innerH - gamepadH - 4)
            let leftColW: CGFloat = showDepthSidePanel ? floor((innerW - 4) * 0.52) : innerW
            let rightColW: CGFloat = showDepthSidePanel ? max(80, innerW - leftColW - 4) : 0
            let unifiedCardH: CGFloat = min(perceptionH, max(96, floor(perceptionH * 0.62)))
            let objectsH: CGFloat = max(0, perceptionH - unifiedCardH - 4)
            let hudCropH: CGFloat = min(40, max(32, floor(perceptionH * 0.28)))
            let heatmapH: CGFloat = max(32, perceptionH - hudCropH - 4)

            VStack(spacing: 4) {
                // 1. TOP: Live DualSense Controller + Overlay Toggles (strictly fixed height)
                compactGamepadCard(width: innerW, height: gamepadH)

                // 2. BOTTOM: Consolidated Dense Depth3D / HUD / YOLO + Heatmap + HUD Crop + Objects
                HStack(spacing: 4) {
                    VStack(spacing: 4) {
                        unifiedPerceptionCard(height: objectsH >= 34 ? unifiedCardH : perceptionH)
                        if objectsH >= 34 {
                            compactDetectedObjectsBox(height: objectsH)
                        }
                    }
                    .frame(width: leftColW, height: perceptionH, alignment: .topLeading)

                    if showDepthSidePanel {
                        VStack(spacing: 4) {
                            compactDepthHeatmapBox(height: heatmapH)
                            compactHUDCropBox(height: hudCropH)
                        }
                        .frame(width: rightColW, height: perceptionH, alignment: .topLeading)
                    }
                }
                .frame(width: innerW, height: perceptionH, alignment: .topLeading)
            }
            .padding(pad)
            .frame(width: w, height: h, alignment: .topLeading)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(Color(red: 0.044, green: 0.058, blue: 0.092))
        .clipped()
    }

    private func compactGamepadCard(width: CGFloat, height: CGFloat) -> some View {
        let headerH: CGFloat = 18
        let padH = max(64, height - headerH - 6)
        let padScale = min(0.76, max(0.54, padH / 128.0))

        return VStack(spacing: 2) {
            HStack(spacing: 4) {
                Circle()
                    .fill(model.isAIRunning ? Color.green : Color.gray.opacity(0.6))
                    .frame(width: 6, height: 6)
                Text("即時手把")
                    .font(.system(size: 9, weight: .bold))
                    .foregroundColor(.white)
                    .lineLimit(1)

                if model.isQTEActive {
                    Text("QTE \(model.activeQTEType)")
                        .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                        .padding(.horizontal, 4)
                        .padding(.vertical, 1)
                        .background(Color.red.opacity(0.85))
                        .foregroundColor(.white)
                        .cornerRadius(3)
                        .lineLimit(1)
                } else {
                    Text(String(format: "R2 %3d%% L2 %3d%% • %2.0ffps",
                                Int(Double(model.lastAppliedR2) / 2.55),
                                Int(Double(model.lastAppliedL2) / 2.55),
                                model.aiActionFPS))
                        .font(.system(size: 8.5, weight: .semibold, design: .monospaced))
                        .monospacedDigit()
                        .foregroundColor(.secondary)
                        .lineLimit(1)
                }

                Spacer(minLength: 2)

                compactLayerToggle("車道", isOn: $showLaneOverlay, tint: .cyan)
                compactLayerToggle("YOLO", isOn: $showYoloOverlay, tint: .orange)
                compactLayerToggle("Depth", isOn: $showDepthSidePanel, tint: .mint)
            }
            .padding(.horizontal, 5)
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
            .frame(width: max(160, width - 6), height: padH)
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

        let ttcVal = ttc.minTTCSeconds ?? 99.0
        let ttcStr = ttcVal < 9.0 ? String(format: "%.2fs", ttcVal) : "安全"
        let starsText = hud.wantedStars > 0 ? String(repeating: "★", count: hud.wantedStars) : "0★"
        let covPct = Int((road.asphaltCoverage * 100).rounded())

        return VStack(alignment: .leading, spacing: 2) {
            HStack(spacing: 4) {
                Text("🎛️ Depth3D / YOLO / HUD 整合感知")
                    .font(.system(size: 8.8, weight: .bold))
                    .foregroundColor(.cyan)
                    .lineLimit(1)
                Spacer(minLength: 2)
                Text("D:\(ane.depthLatencyMs)ms Y:\(ane.objectLatencyMs)ms")
                    .font(.system(size: 8, weight: .bold, design: .monospaced))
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

                    // YOLO + TTC row
                    denseRow(
                        tag: "YO",
                        tagColor: ttc.hasClosingFastHazard ? .red : .orange,
                        text: String(format: "%@(%d件) • TTC:%@ • 閃%+.2f",
                                     ane.cvMode, ane.detectedObjects.count, ttcStr, ttc.evasionSteerHint),
                        valueColor: ttc.hasClosingFastHazard ? .red : .orange
                    )

                    // Road / Lane row + compact bar
                    HStack(spacing: 4) {
                        Text("路")
                            .font(.system(size: 8, weight: .heavy, design: .monospaced))
                            .foregroundColor(.black)
                            .frame(width: 20, height: 13)
                            .background((road.onSidewalkRisk ? Color.orange : Color.cyan).opacity(0.9))
                            .cornerRadius(3)
                        Text(String(format: "偏%+.2f 覆%d%%", road.asphaltLaneOffset, covPct))
                            .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                            .monospacedDigit()
                            .foregroundColor(road.onSidewalkRisk ? .orange : .cyan)
                            .lineLimit(1)
                        centerOffsetBar(offset: road.asphaltLaneOffset, tint: road.onSidewalkRisk ? .orange : .cyan)
                    }
                    .frame(height: 14)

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

    private func compactDepthHeatmapBox(height: CGFloat) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            HStack(spacing: 4) {
                Text("🧱 Depth 3D 熱力圖")
                    .font(.system(size: 8.5, weight: .bold))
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
        let objs = model.lastANE.detectedObjects
        return VStack(alignment: .leading, spacing: 2) {
            HStack(spacing: 4) {
                Text("📦 偵測物件")
                    .font(.system(size: 8.2, weight: .bold))
                    .foregroundColor(.orange)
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
                            HStack(spacing: 4) {
                                Text(obj.label)
                                    .font(.system(size: 8.2, weight: .bold, design: .monospaced))
                                    .foregroundColor(.white)
                                    .lineLimit(1)
                                Spacer(minLength: 2)
                                Text(String(format: "%.0f%% (%d,%d)", obj.confidence * 100, Int((obj.x + obj.w * 0.5) * 100), Int((obj.y + obj.h * 0.5) * 100)))
                                    .font(.system(size: 7.8, design: .monospaced))
                                    .monospacedDigit()
                                    .foregroundColor(.orange.opacity(0.9))
                                    .lineLimit(1)
                            }
                            .padding(.horizontal, 4)
                            .padding(.vertical, 1)
                            .background(Color.orange.opacity(0.08))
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
            GridItem(.flexible(), spacing: 8)
        ]
        return LazyVGrid(columns: cols, spacing: 8) {
            laneAndRoadCard
            depthModelCard
            yoloAndTTCCard
            hudStatusCard
        }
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
