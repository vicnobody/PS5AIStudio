import SwiftUI

/// Dedicated Per-Model Live Output Inspector + Visual Layer Overlay Controls for Debug Studio.
/// Shows the live output of EVERY perception model independently (Drivable Road/Lane, DepthAnythingV2,
/// YOLO11n + TTC Tracker, HUD Status) and lets the user toggle each visual overlay layer on/off.
struct ModelOutputsAndLayersPanel: View {
    @ObservedObject var model: NativePS5StudioModel
    @Binding var showLaneOverlay: Bool
    @Binding var showYoloOverlay: Bool
    @Binding var showDepthSidePanel: Bool

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            layerToggleBar
            perModelGrid
        }
        .padding(9)
        .background(Color.black.opacity(0.28))
        .cornerRadius(9)
        .overlay(RoundedRectangle(cornerRadius: 9).stroke(Color.cyan.opacity(0.28)))
    }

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

    // 1. Drivable Road & Lane Detection Model Output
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

    // 2. DepthAnythingV2 3D Model Output
    private var depthModelCard: some View {
        let ane = model.lastANE
        return modelBox(title: "🧱 DepthAnythingV2 3D", badge: ane.depthAvailable ? "\(ane.depthLatencyMs)ms ANE" : "未載入", tint: ane.frontCollisionRisk ? .red : .mint) {
            kvRow("左 / 中 / 右淨空", "\(Int(ane.depthLeftOpen*100))% / \(Int(ane.depthCenterOpen*100))% / \(Int(ane.depthRightOpen*100))%", color: ane.frontCollisionRisk ? .red : .white)
            kvRow("避障建議偏轉", String(format: "%+.2f", ane.depthSteerBias), color: .mint)
            kvRow("碰撞風險", ane.frontCollisionRisk ? "🚨 HIGH" : "✅ 安全", color: ane.frontCollisionRisk ? .red : .green)
            kvRow("顯示模式", showDepthSidePanel ? "獨立並排熱力圖" : "隱藏熱力圖", color: showDepthSidePanel ? .mint : .secondary)
        }
    }

    // 3. YOLO11n + TTC Tracker Output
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

    // 4. HUD Status Detector Output
    private var hudStatusCard: some View {
        let hud = model.lastANE.lightweightCV.hud
        let starsText = hud.wantedStars > 0 ? String(repeating: "★", count: hud.wantedStars) : "0 ★"
        return modelBox(title: "📊 HUD 狀態偵測", badge: "<0.3ms CPU", tint: hud.takingDamage ? .red : .purple) {
            kvRow("血量 / 護甲", "\(hud.healthPct >= 0 ? "\(hud.healthPct)%" : "--") / \(hud.armorPct)%", color: hud.healthPct < 0 ? .secondary : (hud.healthPct < 40 ? .red : .green))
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
