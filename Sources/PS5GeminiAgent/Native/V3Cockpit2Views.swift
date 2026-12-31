import AppKit
import Foundation
import SwiftUI

// MARK: - Vic's Exact 3-Mode Studio Architecture (#2006) & BEV 3D/2D/Dual View Mode

enum StudioPanelMode: Int, Hashable, CaseIterable {
    case cockpit = 0      // 🚀 駕駛艙 [DEFAULT — Zero-Scroll 1-Page, 50%/50% Equal 16:9 Video | 3D Voxel]
    case engineering = 1  // 🔧 工程模式 (Compact 1/4 Video + Compact 3D Voxel + Full Engineering Panels)
    case training = 2     // 🎬 訓練模式 (Pure FULL-WIDTH LARGE 60 FPS PS5 Video, NO 3D Voxel sidebar)
}

enum V3BEVViewMode: Int, Hashable, CaseIterable {
    case voxel3D = 0      // 3D 立體 (Metal 64×96×8 Voxel 32m)
    case radar2D = 1      // 2D 測距 (Top-Down Dual-Res 32m)
    case dual = 2         // 雙視圖 (3D + 2D)
}

// MARK: - Shared Reusable 3D/2D/Dual Occupancy Voxel Viewport Card (`[3D 立體 | 2D 測距 | 雙視圖]`)

struct V3BEVOccupancyViewportCard: View {
    enum LayoutStyle {
        case heroEqual16x9  // Exact 50%/50% equal 16:9 viewport paired side-by-side with PS5 video in Cockpit
        case standard       // Balanced card inside scrollable dashboard
        case compact        // Engineering left-rail compact card
    }

    let previewRelay: V3PreviewLayerRelay
    let initialGridFrame: V3BEV25cmGridFrame
    let bev: V3BEV25cmSnapshot
    var style: LayoutStyle = .standard
    var fixedViewportHeight: CGFloat? = nil
    var compactMode: Bool = false

    @AppStorage("ps5_studio_bev_view_mode") private var storedViewMode: Int = V3BEVViewMode.voxel3D.rawValue
    @State private var cameraResetToken: Int = 0
    @State private var isManualOrbit: Bool = false

    private var viewModeBinding: Binding<V3BEVViewMode> {
        Binding<V3BEVViewMode>(
            get: { V3BEVViewMode(rawValue: storedViewMode) ?? .voxel3D },
            set: { storedViewMode = $0.rawValue }
        )
    }

    private var activeMode: V3BEVViewMode {
        V3BEVViewMode(rawValue: storedViewMode) ?? .voxel3D
    }

    private var revDirLabel: String {
        switch bev.bestRevDir {
        case -1: return "↖左倒"
        case 1: return "↗右倒"
        default: return "↓直倒"
        }
    }

    private var ttcLabel: String {
        if bev.minTtcSec >= 90.0 { return "SAFE" }
        return String(format: "TTC %.1fs", bev.minTtcSec)
    }

    private var ttcColor: Color {
        if bev.minTtcSec < 1.5 { return .red }
        if bev.minTtcSec < 3.0 { return .orange }
        return .mint
    }

    private var depthShortBadge: String {
        switch bev.activeDepthEngine {
        case "V2_SHARP": return "V2 SHARP"
        case "V1_SHARP": return "V1 SHARP"
        case "DAV2": return "DAV2"
        default:
            return bev.modelDepthVersion.lowercased().contains("dav2") ? "DAV2" : "V31"
        }
    }

    private var borderAccent: Color {
        if bev.l5ContactLocked { return Color(red: 1.0, green: 0.25, blue: 0.85) }
        if bev.corroboratedAebFlag || bev.cmdArcBlocked || bev.minTtcSec < 1.5 { return .red }
        return .cyan
    }

    var body: some View {
        let isHero = (style == .heroEqual16x9)
        let isTight = compactMode || style == .compact
        VStack(alignment: .leading, spacing: isTight ? 4 : 5) {
            // Slim Header Row (`22px` height — compact title never truncates to `3D Occu...`!)
            HStack(spacing: 4) {
                Text(isTight ? "🧊 3D Voxel" : "🧊 3D Voxel 32m")
                    .font(.system(size: isTight ? 10.0 : 10.6, weight: .bold))
                    .foregroundColor(.cyan)
                    .lineLimit(1)
                    .fixedSize(horizontal: true, vertical: false)

                if bev.isOnFootMode {
                    badge("🚶步行", fg: Color(red: 0.45, green: 0.96, blue: 1.0), bg: Color.cyan.opacity(0.22))
                }
                if bev.lockedTarget.active && !(!bev.isOnFootMode && bev.lockedTarget.kind == "car") {
                    let tgt = bev.lockedTarget
                    let tgtDist = hypot(tgt.fwdM, tgt.latM)
                    let tgtIcon: String = (tgt.kind == "car") ? "🚗" : (tgt.kind == "paynspray" ? "🔧" : "📍")
                    let tgtCol: Color = (tgt.kind == "car") ? Color(red: 1.0, green: 0.84, blue: 0.16)
                        : (tgt.kind == "paynspray" ? Color(red: 1.0, green: 0.36, blue: 0.90) : .cyan)
                    let tgtTitle = tgt.label.isEmpty ? (tgt.kind == "car" ? "車輛" : (tgt.kind == "paynspray" ? "噴漆店" : "導航點")) : tgt.label
                    badge(String(format: "%@%@ %.0fm", tgtIcon, isTight ? "" : tgtTitle, tgtDist), fg: tgtCol, bg: tgtCol.opacity(0.22))
                }

                if bev.l5ContactLocked {
                    badge("L5", fg: Color(red: 1.0, green: 0.35, blue: 0.88), bg: Color.pink.opacity(0.28))
                }
                if bev.topDownActive {
                    badge(String(format: "俯%.0f°", bev.pitchDeg), fg: Color(red: 0.72, green: 0.78, blue: 1.0), bg: Color.indigo.opacity(0.32))
                }
                if bev.parallaxCells > 0 {
                    let pDist = bev.parallaxFrontMinM < 90.0 ? String(format: "%.0fm", bev.parallaxFrontMinM) : ""
                    badge("⚡牆\(bev.parallaxCells)\(pDist)", fg: Color(red: 0.25, green: 0.95, blue: 1.0), bg: Color.purple.opacity(0.32))
                } else if bev.orbitalParallaxActive {
                    badge("🌀軌道", fg: .mint, bg: Color.mint.opacity(0.22))
                } else if !isTight && bev.parallaxFusionActive {
                    badge(String(format: "✨×%d", bev.parallaxFramesFused), fg: .mint, bg: Color.mint.opacity(0.22))
                }
                if bev.corroboratedAebFlag {
                    badge("AEB", fg: .red, bg: Color.red.opacity(0.28))
                }
                if !isTight && bev.flashOccActive {
                    badge(String(format: "ANE %.1fms", bev.flashOccAneMs), fg: Color(red: 0.96, green: 0.98, blue: 1.0), bg: Color.white.opacity(0.18))
                }
                badge(ttcLabel, fg: ttcColor, bg: ttcColor.opacity(0.20))

                Spacer(minLength: 2)

                Text(String(format: "%.2fms", bev.bevGpuMs))
                    .font(.system(size: 8.3, weight: .bold, design: .monospaced))
                    .monospacedDigit()
                    .foregroundColor(bev.bevGpuMs <= 1.25 ? .mint : .orange)
                    .lineLimit(1)

                if activeMode != .radar2D {
                    Button {
                        isManualOrbit = false
                        cameraResetToken &+= 1
                    } label: {
                        Text(isManualOrbit ? (isTight ? "↺跟隨" : "↺ 重置跟隨") : (isTight ? "↺重置" : "↺ 重置視角"))
                            .font(.system(size: isTight ? 8.1 : 8.5, weight: .bold))
                            .lineLimit(1)
                    }
                    .buttonStyle(.borderedProminent)
                    .tint(isManualOrbit ? .orange : .cyan.opacity(0.75))
                    .controlSize(.mini)
                    .help("重置 3D 攝影機並恢復即時高低+左右跟隨（亦可在畫面中雙擊重置）")
                }

                ZeroLeakSegmentedPicker(
                    selection: viewModeBinding,
                    options: isTight
                        ? [
                            .init(value: .voxel3D, label: "3D"),
                            .init(value: .radar2D, label: "2D"),
                            .init(value: .dual, label: "雙視")
                        ]
                        : [
                            .init(value: .voxel3D, label: "3D 立體"),
                            .init(value: .radar2D, label: "2D 測距"),
                            .init(value: .dual, label: "雙視圖")
                        ],
                    accent: .cyan,
                    fontSize: isTight ? 8.2 : 8.7,
                    verticalPadding: 1.6
                )
                .frame(width: isTight ? 110 : 156)
            }
            .frame(height: 22)

            // Main Viewport Canvas (Exact matching `16:9` height in Hero mode!)
            Group {
                if let fixedH = fixedViewportHeight {
                    viewportBody
                        .frame(maxWidth: .infinity)
                        .frame(height: fixedH)
                } else {
                    viewportBody
                        .frame(maxWidth: .infinity)
                        .frame(
                            minHeight: style == .standard ? 186 : 148,
                            maxHeight: style == .standard ? 220 : 178
                        )
                }
            }
            .background(Color(red: 0.028, green: 0.042, blue: 0.072))
            .clipShape(RoundedRectangle(cornerRadius: 6))
            .overlay(
                RoundedRectangle(cornerRadius: 6)
                    .stroke(borderAccent.opacity(0.55), lineWidth: bev.l5ContactLocked || bev.cmdArcBlocked ? 1.5 : 0.9)
            )

            // Slim Compact Footer Bar (`20–22px` height — matches Left Video footer height identically in hero mode!)
            if isHero {
                HStack(spacing: isTight ? 4 : 6) {
                    inlineMetric("令#\(bev.cmdArcIdx)", String(format: "%.1fm%@", bev.cmdArcClearM, bev.cmdArcBlocked ? "⛔" : "✓"), tint: bev.cmdArcBlocked ? .red : .green)
                    inlineMetric("佳#\(bev.bestFwdArcIdx)", String(format: "%.1fm", bev.bestFwdClearM), tint: bev.bestFwdClearM >= 3.0 ? .cyan : .yellow)
                    inlineMetric("倒\(revDirLabel)", String(format: "%.1fm", bev.bestRevClearM), tint: .mint)
                    if !isTight {
                        inlineMetric("左右", String(format: "%.1f/%.1fm", bev.leftClearM, bev.rightClearM), tint: .white.opacity(0.9))
                    }
                    Spacer(minLength: 2)
                    HStack(spacing: 4) {
                        Text("■牆\(bev.staticCells)").foregroundColor(Color(red: 0.96, green: 0.30, blue: 0.34))
                        if bev.parallaxCells > 0 {
                            Text("■視\(bev.parallaxCells)").foregroundColor(Color(red: 0.32, green: 0.94, blue: 1.0))
                        }
                        Text("■車\(bev.dynCells)").foregroundColor(.orange)
                        Text("■路\(bev.roadCells)").foregroundColor(.green)
                        if !isTight && bev.lowCurbCells > 0 {
                            Text("■緣\(bev.lowCurbCells)").foregroundColor(Color(red: 0.16, green: 0.90, blue: 0.82))
                        }
                        Text(String(format: "P%+.0f° %@", bev.pitchDeg, depthShortBadge)).foregroundColor(.secondary)
                    }
                    .font(.system(size: isTight ? 7.6 : 8.0, weight: .semibold, design: .monospaced))
                    .monospacedDigit()
                    .lineLimit(1)
                }
                .frame(height: isTight ? 20 : 22)
            } else {
                // Standard & Compact multi-tile footer
                HStack(spacing: 5) {
                    telemetryPill(
                        title: "指令 Arc#\(bev.cmdArcIdx)",
                        value: String(format: "%.2fm %@", bev.cmdArcClearM, bev.cmdArcBlocked ? "阻擋" : "暢通"),
                        tint: bev.cmdArcBlocked ? .red : .green
                    )
                    telemetryPill(
                        title: "最佳 Arc#\(bev.bestFwdArcIdx)",
                        value: String(format: "%.2fm", bev.bestFwdClearM),
                        tint: bev.bestFwdClearM >= 3.0 ? .cyan : (bev.bestFwdClearM >= 1.5 ? .yellow : .red)
                    )
                    telemetryPill(
                        title: "左 / 右淨空",
                        value: String(format: "%.1f / %.1fm", bev.leftClearM, bev.rightClearM),
                        tint: .white
                    )
                }

                HStack(spacing: 6) {
                    Text("■牆\(bev.staticCells)").foregroundColor(Color(red: 0.96, green: 0.30, blue: 0.34))
                    Text("■車\(bev.dynCells)").foregroundColor(.orange)
                    Text("■路\(bev.roadCells)").foregroundColor(.green)
                    if bev.lowCurbCells > 0 {
                        Text("■緣\(bev.lowCurbCells)").foregroundColor(Color(red: 0.16, green: 0.90, blue: 0.82))
                    }
                    if bev.overheadCells > 0 {
                        Text("■頂\(bev.overheadCells)").foregroundColor(Color(red: 0.35, green: 0.88, blue: 1.0))
                    }
                    if bev.l5ContactCells > 0 {
                        Text("■L5:\(bev.l5ContactCells)").foregroundColor(Color(red: 1.0, green: 0.35, blue: 0.88))
                    }
                    Spacer(minLength: 2)
                    Text(String(format: "%dT · %.0fm · %@", bev.tracks.count, bev.dwaHorizonM, depthShortBadge))
                        .foregroundColor(.secondary)
                }
                .font(.system(size: 8.1, weight: .semibold, design: .monospaced))
                .monospacedDigit()
                .lineLimit(1)
            }
        }
        .padding(isTight ? 6 : 7)
        .frame(maxWidth: .infinity, alignment: .topLeading)
        .background(Color(red: 0.062, green: 0.084, blue: 0.132))
        .cornerRadius(8)
        .overlay(
            RoundedRectangle(cornerRadius: 8)
                .stroke(borderAccent.opacity(0.32), lineWidth: 1)
        )
    }

    @ViewBuilder
    private var viewportBody: some View {
        switch activeMode {
        case .voxel3D:
            ZStack {
                V3MetalBEVVoxel3DView(
                    previewRelay: previewRelay,
                    initialFrame: initialGridFrame,
                    resetToken: cameraResetToken,
                    onManualOrbitChanged: { manual in
                        isManualOrbit = manual
                    }
                )
                VStack {
                    headingUpTopPill
                    Spacer(minLength: 0)
                    HStack {
                        voxel3DOverlayLegend
                        Spacer(minLength: 0)
                    }
                }
            }

        case .radar2D:
            ZStack {
                Color(red: 0.028, green: 0.042, blue: 0.072)
                V3LiveCALayerImageView(relay: previewRelay, channel: .bev25cm, pixelated: false)
                    .aspectRatio(1.0, contentMode: .fit)
                    .padding(4)
            }

        case .dual:
            GeometryReader { g in
                HStack(spacing: 4) {
                    ZStack {
                        V3MetalBEVVoxel3DView(
                            previewRelay: previewRelay,
                            initialFrame: initialGridFrame,
                            resetToken: cameraResetToken,
                            onManualOrbitChanged: { manual in
                                isManualOrbit = manual
                            }
                        )
                        VStack {
                            headingUpTopPill
                            Spacer(minLength: 0)
                            HStack {
                                voxel3DOverlayLegend
                                Spacer(minLength: 0)
                            }
                        }
                    }
                    .frame(width: max(120, g.size.width * 0.64))

                    Divider().background(Color.cyan.opacity(0.25))

                    ZStack(alignment: .topLeading) {
                        Color(red: 0.028, green: 0.042, blue: 0.072)
                        V3LiveCALayerImageView(relay: previewRelay, channel: .bev25cm, pixelated: false)
                            .aspectRatio(1.0, contentMode: .fit)
                            .frame(maxWidth: .infinity, maxHeight: .infinity)
                            .padding(3)
                        Text("2D 測距 16m")
                            .font(.system(size: 7.8, weight: .bold, design: .monospaced))
                            .padding(.horizontal, 4)
                            .padding(.vertical, 1)
                            .background(Color.black.opacity(0.68))
                            .foregroundColor(.cyan)
                            .cornerRadius(3)
                            .padding(4)
                    }
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                }
            }
        }
    }

    private var headingUpTopPill: some View {
        let bodyDeg = Int((bev.egoBodyYawRelRad * 180.0 / Double.pi).rounded())
        let faceSuffix = (bev.isOnFootMode && abs(bodyDeg) >= 15)
            ? " · L臉朝 \(bodyDeg >= 0 ? "+\(bodyDeg)" : "\(bodyDeg)")°"
            : ""
        let followTag = isManualOrbit
            ? " · 手動視角"
            : String(format: " · 跟隨P%+.0f°", max(-65.0, min(15.0, bev.pitchDeg)))
        return HStack(spacing: 6) {
            Text(bev.isOnFootMode ? "▲ 鏡頭前方 · 步行跟隨\(faceSuffix)\(followTag)" : "▲ 鏡頭前方 · 車頭跟隨\(followTag)")
                .font(.system(size: 8.2, weight: .bold, design: .monospaced))
                .foregroundColor(isManualOrbit ? Color(red: 1.0, green: 0.84, blue: 0.42) : Color(red: 0.72, green: 0.98, blue: 1.0))
            if bev.lockedTarget.active && !(!bev.isOnFootMode && bev.lockedTarget.kind == "car") {
                let tgt = bev.lockedTarget
                let dist = hypot(tgt.fwdM, tgt.latM)
                let col: Color = (tgt.kind == "car") ? Color(red: 1.0, green: 0.84, blue: 0.16)
                    : (tgt.kind == "paynspray" ? Color(red: 1.0, green: 0.36, blue: 0.90) : .cyan)
                let tag = tgt.label.isEmpty ? tgt.kind : tgt.label
                Text(String(format: "· 🎯 %@ %.1fm", tag, dist))
                    .font(.system(size: 8.2, weight: .black, design: .monospaced))
                    .foregroundColor(col)
            }
        }
        .padding(.horizontal, 8)
        .padding(.vertical, 2.5)
        .background(Color.black.opacity(0.62))
        .cornerRadius(4.5)
        .overlay(RoundedRectangle(cornerRadius: 4.5).stroke(Color.cyan.opacity(0.32), lineWidth: 0.7))
        .padding(.top, 5)
        .allowsHitTesting(false)
    }

    private var voxel3DOverlayLegend: some View {
        HStack(spacing: 5.5) {
            Text("▲L角色朝向").foregroundColor(Color(red: 1.0, green: 0.86, blue: 0.18))
            Text("▽R鏡頭視錐").foregroundColor(Color(red: 0.24, green: 0.86, blue: 1.0))
            Text("≋規劃路徑").foregroundColor(Color(red: 0.12, green: 0.98, blue: 0.72))
            Text("■牆").foregroundColor(Color(red: 0.96, green: 0.30, blue: 0.34))
            Text("■車").foregroundColor(.orange)
            Text("■走/駛").foregroundColor(Color(red: 0.24, green: 0.86, blue: 0.72))
            Text("■標線").foregroundColor(.white)
            Text("■緣").foregroundColor(Color(red: 0.16, green: 0.90, blue: 0.82))
            Text("■橋").foregroundColor(Color(red: 0.36, green: 0.90, blue: 1.0))
            if style == .heroEqual16x9 && !compactMode {
                Text("• 拖曳旋轉 / 雙擊重置跟隨").foregroundColor(.white.opacity(0.62))
            }
        }
        .font(.system(size: 8.0, weight: .semibold, design: .monospaced))
        .padding(.horizontal, 6)
        .padding(.vertical, 2.5)
        .background(Color.black.opacity(0.58))
        .cornerRadius(4)
        .padding(5)
        .allowsHitTesting(false)
    }

    private func badge(_ text: String, fg: Color, bg: Color) -> some View {
        Text(text)
            .font(.system(size: 7.8, weight: .black, design: .monospaced))
            .padding(.horizontal, 4.5)
            .padding(.vertical, 1)
            .background(bg)
            .foregroundColor(fg)
            .cornerRadius(3.5)
            .lineLimit(1)
    }

    private func inlineMetric(_ label: String, _ value: String, tint: Color) -> some View {
        HStack(spacing: 3) {
            Text(label)
                .font(.system(size: 8.0, weight: .semibold))
                .foregroundColor(.secondary)
            Text(value)
                .font(.system(size: 8.8, weight: .bold, design: .monospaced))
                .monospacedDigit()
                .foregroundColor(tint)
        }
        .padding(.horizontal, 5)
        .padding(.vertical, 2.5)
        .background(Color(red: 0.036, green: 0.048, blue: 0.076))
        .cornerRadius(4)
        .overlay(RoundedRectangle(cornerRadius: 4).stroke(tint.opacity(0.24), lineWidth: 0.6))
        .lineLimit(1)
    }

    private func telemetryPill(title: String, value: String, tint: Color) -> some View {
        VStack(alignment: .leading, spacing: 1) {
            Text(title)
                .font(.system(size: 7.8, weight: .medium))
                .foregroundColor(.secondary)
                .lineLimit(1)
            Text(value)
                .font(.system(size: 9.6, weight: .bold, design: .monospaced))
                .monospacedDigit()
                .foregroundColor(tint)
                .lineLimit(1)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(.horizontal, 6)
        .padding(.vertical, 3)
        .background(Color(red: 0.036, green: 0.048, blue: 0.076))
        .cornerRadius(5)
        .overlay(RoundedRectangle(cornerRadius: 5).stroke(tint.opacity(0.22), lineWidth: 0.7))
    }
}

// MARK: - Live V2 Epoch Scoreboard File Reader (Read-Only, mtime-Cached, 1.5s Poll)

struct V3EpochScoreboardSnapshot: Equatable {
    let available: Bool
    let epochId: Int
    let phase: String
    let elapsedSec: Double
    let durationSec: Double
    let scoreS: Double
    let dS: Double
    let uEffPct: Double
    let distClosedKm: Double
    let sellsCount: Int
    let stealsCount: Int
    let gpsCount: Int
    let escapesCount: Int
    let topFailureCause: String

    static let empty = V3EpochScoreboardSnapshot(
        available: false,
        epochId: 0,
        phase: "IDLE",
        elapsedSec: 0,
        durationSec: 600,
        scoreS: 0,
        dS: 0,
        uEffPct: 0,
        distClosedKm: 0,
        sellsCount: 0,
        stealsCount: 0,
        gpsCount: 0,
        escapesCount: 0,
        topFailureCause: ""
    )
}

@MainActor
final class V3LiveScoreboardMonitor: ObservableObject {
    @Published private(set) var snapshot: V3EpochScoreboardSnapshot = .empty
    private var timer: Timer?
    private var lastMTime: TimeInterval = 0

    func start() {
        guard timer == nil else { return }
        pollNow()
        let t = Timer(timeInterval: 1.5, repeats: true) { [weak self] _ in
            Task { @MainActor [weak self] in
                self?.pollNow()
            }
        }
        RunLoop.main.add(t, forMode: .common)
        timer = t
    }

    func stop() {
        timer?.invalidate()
        timer = nil
    }

    private nonisolated static func resolveJSONURL() -> URL? {
        let fm = FileManager.default
        let candidates = [
            URL(fileURLWithPath: fm.currentDirectoryPath)
                .appendingPathComponent("world_model/v3_live_audit/epoch_scoreboard_live.json"),
            URL(fileURLWithPath: "/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/world_model/v3_live_audit/epoch_scoreboard_live.json")
        ]
        for url in candidates {
            if fm.fileExists(atPath: url.path) { return url }
        }
        return nil
    }

    private func pollNow() {
        let prevMTime = lastMTime
        DispatchQueue.global(qos: .utility).async { [weak self] in
            guard let url = Self.resolveJSONURL(),
                  let attrs = try? FileManager.default.attributesOfItem(atPath: url.path),
                  let modDate = attrs[.modificationDate] as? Date else {
                return
            }
            let mtime = modDate.timeIntervalSince1970
            if mtime == prevMTime && prevMTime > 0 { return }
            guard let data = try? Data(contentsOf: url),
                  let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
                return
            }
            let cur = obj["current"] as? [String: Any] ?? [:]
            let mc = obj["milestoneCounts"] as? [String: Any] ?? [:]
            let sells = (mc["car_sold"] as? Int)
                ?? ((cur["sellsOver1km"] as? Int ?? 0) + (cur["sellsShort1km"] as? Int ?? 0))
            let parsed = V3EpochScoreboardSnapshot(
                available: true,
                epochId: obj["epochId"] as? Int ?? 0,
                phase: (obj["phase"] as? String ?? "IDLE").uppercased(),
                elapsedSec: cur["elapsedSec"] as? Double ?? (obj["elapsedSec"] as? Double ?? 0),
                durationSec: obj["durationSec"] as? Double ?? 600,
                scoreS: cur["S"] as? Double ?? 0,
                dS: cur["dS"] as? Double ?? 0,
                uEffPct: cur["U_eff_pct"] as? Double ?? 0,
                distClosedKm: cur["distClosedKm"] as? Double ?? 0,
                sellsCount: sells,
                stealsCount: mc["car_stolen"] as? Int ?? 0,
                gpsCount: mc["waypoint_set"] as? Int ?? 0,
                escapesCount: mc["survival_escape"] as? Int ?? 0,
                topFailureCause: cur["topFailureCause"] as? String ?? ""
            )
            Task { @MainActor [weak self] in
                guard let self else { return }
                self.lastMTime = mtime
                if self.snapshot != parsed {
                    self.snapshot = parsed
                }
            }
        }
    }
}

struct V3CompactScoreboardV2Card: View {
    let scoreboard: V3EpochScoreboardSnapshot
    let vitality: V3LiveVitalitySnapshot
    let isHumanTakeover: Bool

    private var scoreColor: Color {
        if !scoreboard.available { return vitality.liveScore >= 60 ? .mint : .orange }
        if scoreboard.scoreS >= 1500 { return .mint }
        if scoreboard.scoreS >= 0 { return .cyan }
        return .orange
    }

    private func formatMMSS(_ sec: Double) -> String {
        let s = max(0, Int(sec.rounded()))
        return String(format: "%02d:%02d", s / 60, s % 60)
    }

    var body: some View {
        let vInt = Int(vitality.liveScore.rounded())
        let vCol: Color = vitality.liveScore >= 70 ? .green : (vitality.liveScore >= 40 ? .orange : .red)
        let isRunning = scoreboard.phase == "RUNNING" || scoreboard.phase == "RUN"

        VStack(alignment: .leading, spacing: 5) {
            HStack(spacing: 5) {
                Text(scoreboard.available ? "🏆 Epoch #\(scoreboard.epochId) V2 戰績" : "📈 即時戰力評分")
                    .font(.system(size: 10.0, weight: .bold))
                    .foregroundColor(.cyan)
                    .lineLimit(1)
                if scoreboard.available {
                    Text(isRunning ? "LIVE \(formatMMSS(scoreboard.elapsedSec))" : scoreboard.phase)
                        .font(.system(size: 7.8, weight: .black, design: .monospaced))
                        .monospacedDigit()
                        .padding(.horizontal, 4)
                        .padding(.vertical, 1)
                        .background(isRunning ? Color.green.opacity(0.24) : Color.white.opacity(0.10))
                        .foregroundColor(isRunning ? .green : .secondary)
                        .cornerRadius(3.5)
                }
                Spacer(minLength: 2)
                Text("V(t) \(vInt)")
                    .font(.system(size: 8.8, weight: .black, design: .monospaced))
                    .monospacedDigit()
                    .padding(.horizontal, 5)
                    .padding(.vertical, 1)
                    .background(vCol.opacity(0.22))
                    .foregroundColor(vCol)
                    .cornerRadius(4)
            }

            HStack(spacing: 5) {
                VStack(alignment: .leading, spacing: 1) {
                    Text("V2 Score S(t)")
                        .font(.system(size: 7.6))
                        .foregroundColor(.secondary)
                    HStack(spacing: 3) {
                        Text(scoreboard.available ? String(format: "%.0f", scoreboard.scoreS) : "--")
                            .font(.system(size: 13.5, weight: .heavy, design: .monospaced))
                            .monospacedDigit()
                            .foregroundColor(scoreColor)
                            .lineLimit(1)
                        if scoreboard.available {
                            Text(scoreboard.dS >= 0.05 ? "▲" : (scoreboard.dS <= -0.05 ? "▼" : "▶"))
                                .font(.system(size: 8.5, weight: .bold))
                                .foregroundColor(scoreboard.dS >= 0.05 ? .green : (scoreboard.dS <= -0.05 ? .red : .secondary))
                        }
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(.horizontal, 6)
                .padding(.vertical, 3)
                .background(Color(red: 0.036, green: 0.048, blue: 0.076))
                .cornerRadius(5)

                VStack(alignment: .leading, spacing: 1) {
                    Text("💰 賣車 / 有效率")
                        .font(.system(size: 7.6))
                        .foregroundColor(.secondary)
                    HStack(spacing: 4) {
                        Text("\(scoreboard.sellsCount)")
                            .font(.system(size: 13.5, weight: .heavy, design: .monospaced))
                            .monospacedDigit()
                            .foregroundColor(scoreboard.sellsCount > 0 ? .green : .yellow)
                        Text(String(format: "· %.0f%%", scoreboard.uEffPct))
                            .font(.system(size: 9.0, weight: .bold, design: .monospaced))
                            .monospacedDigit()
                            .foregroundColor(.white.opacity(0.84))
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(.horizontal, 6)
                .padding(.vertical, 3)
                .background(Color(red: 0.036, green: 0.048, blue: 0.076))
                .cornerRadius(5)
            }

            HStack(spacing: 6) {
                Text("🚗搶 \(scoreboard.stealsCount)").foregroundColor(.cyan)
                Text("📍GPS \(scoreboard.gpsCount)").foregroundColor(.mint)
                Text("🛡️逃 \(scoreboard.escapesCount)").foregroundColor(.orange)
                Text(String(format: "📏%.2fkm", scoreboard.distClosedKm)).foregroundColor(.white.opacity(0.84))
                Spacer(minLength: 2)
                if isHumanTakeover {
                    Text("🎮接管").foregroundColor(.green)
                }
            }
            .font(.system(size: 8.2, weight: .bold, design: .monospaced))
            .monospacedDigit()
            .lineLimit(1)
        }
        .padding(7)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color(red: 0.036, green: 0.048, blue: 0.076).opacity(0.55))
        .cornerRadius(7)
        .overlay(RoundedRectangle(cornerRadius: 7).stroke(scoreColor.opacity(0.28), lineWidth: 0.8))
    }
}

// MARK: - Live DualSense + Audio FFT Telemetry Poller (Zero-Bloat 12.5Hz, Weak Model-Read)

@MainActor
final class V3ControlWaveformBuffer: ObservableObject {
    struct LiveTelemetry: Equatable {
        let lx: Double       // [-1, +1]
        let ly: Double       // [-1, +1]
        let rx: Double       // [-1, +1]
        let ry: Double       // [-1, +1]
        let r2: Double       // [0, 1]
        let l2: Double       // [0, 1]
        let rawR2: Double    // [0, 1] neural pre-taper R2
        let activeKeys: Set<String>
        let isHumanTakeover: Bool
        let audio: V3AudioSnapshot

        static let zero = LiveTelemetry(
            lx: 0, ly: 0, rx: 0, ry: 0,
            r2: 0, l2: 0, rawR2: 0,
            activeKeys: [],
            isHumanTakeover: false,
            audio: .empty
        )
    }

    @Published private(set) var live: LiveTelemetry = .zero
    private var timer: Timer?

    func start(model: NativePS5StudioModel) {
        stop()
        sampleOnce(model: model)
        let t = Timer(timeInterval: 0.08, repeats: true) { [weak self, weak model] _ in
            Task { @MainActor [weak self, weak model] in
                guard let self, let model else { return }
                self.sampleOnce(model: model)
            }
        }
        RunLoop.main.add(t, forMode: .common)
        timer = t
    }

    private func sampleOnce(model: NativePS5StudioModel) {
        let curOut = model.v3Output
        let curTakeover = model.isHumanTakingOver || curOut.humanTakeover
        let useAI = curOut.valid && !curTakeover

        let clampStick: (Double) -> Double = { v in
            v.isFinite ? max(-1.0, min(1.0, v)) : 0.0
        }
        let clamp01: (Double) -> Double = { v in
            v.isFinite ? max(0.0, min(1.0, v)) : 0.0
        }

        let appliedLX = Double(model.lastAppliedLX) / 32767.0
        let appliedLY = Double(model.lastAppliedLY) / 32767.0
        let curLX: Double = curTakeover
            ? clampStick(model.leftStickX)
            : clampStick(abs(appliedLX) > 0.01 ? appliedLX : (abs(model.leftStickX) > 0.01 ? model.leftStickX : Double(curOut.lx) / 32767.0))
        let curLY: Double = curTakeover
            ? clampStick(model.leftStickY)
            : clampStick(abs(appliedLY) > 0.01 ? appliedLY : (abs(model.leftStickY) > 0.01 ? model.leftStickY : Double(curOut.ly) / 32767.0))

        let curRX: Double = curTakeover
            ? clampStick(model.rightStickX)
            : clampStick(abs(model.rightStickX) > 0.01 ? model.rightStickX : Double(curOut.rx) / 32767.0)
        let curRY: Double = curTakeover
            ? clampStick(model.rightStickY)
            : clampStick(abs(model.rightStickY) > 0.01 ? model.rightStickY : Double(curOut.ry) / 32767.0)

        let curR2 = clamp01(max(Double(model.lastAppliedR2) / 255.0, useAI ? Double(curOut.r2) / 255.0 : 0.0))
        let curL2 = clamp01(max(Double(model.lastAppliedL2) / 255.0, useAI ? Double(curOut.l2) / 255.0 : 0.0))
        let curRawR2 = useAI ? clamp01(curOut.s0.rawR2) : 0.0

        var keys = model.activeKeys
        if useAI {
            keys.formUnion(curOut.activeKeys)
        }
        let audioNow = model.audioEventAnalyzer.currentSnapshot()
        let next = LiveTelemetry(
            lx: curLX, ly: curLY,
            rx: curRX, ry: curRY,
            r2: curR2, l2: curL2, rawR2: curRawR2,
            activeKeys: keys,
            isHumanTakeover: curTakeover,
            audio: audioNow
        )
        if next != live {
            live = next
        }
    }

    func stop() {
        timer?.invalidate()
        timer = nil
    }

    deinit {
        timer?.invalidate()
    }
}

// MARK: - Crisp DualSense Live Telemetry Pad (`[L2] [D-Pad] [圓心雙色 L/R 搖桿靶] [△○✕□] [R2]`)

struct V3DualSenseTelemetryPadCard: View {
    let live: V3ControlWaveformBuffer.LiveTelemetry
    let out: V3PipelineOutput
    let activeEngine: String
    var fixedCompact: Bool = false

    private static let cyanL = Color(red: 0.22, green: 0.74, blue: 0.97)    // #38BDF8 Left Stick
    private static let orangeR = Color(red: 0.98, green: 0.57, blue: 0.24)  // #FB923C Right Stick
    private static let roseL2 = Color(red: 0.96, green: 0.25, blue: 0.37)   // #F43F5E L2 Trigger
    private static let emeraldR2 = Color(red: 0.13, green: 0.77, blue: 0.37) // #22C55E R2 Trigger

    private func isPressed(_ names: [String]) -> Bool {
        for n in names {
            if live.activeKeys.contains(n) { return true }
        }
        return false
    }

    var body: some View {
        let speedInfo = V3MeaningInterpreter.calibratedSpeedInfo(
            s1State: out.s1.state,
            motionEma: out.s1.motionEma,
            egoSpeed: out.s0.egoSpeed,
            flowMagMean: out.s0.flowMagMean,
            finalR2: live.r2,
            finalL2: live.l2
        )
        let k6Active = (live.r2 > 0.05 && live.l2 > 0.05)
        let sourceLabel: String = live.isHumanTakeover
            ? "🎮接管"
            : (!out.fsmOverride.isEmpty ? "⚡SF" : "🧠\(activeEngine.uppercased())")
        let sourceTint: Color = live.isHumanTakeover
            ? .green
            : (!out.fsmOverride.isEmpty ? .orange : .cyan)

        VStack(alignment: .leading, spacing: fixedCompact ? 3.5 : 5) {
            // Header
            HStack(spacing: 4) {
                Text(fixedCompact ? "🎮 DualSense" : "🎮 DualSense 即時遙測")
                    .font(.system(size: fixedCompact ? 9.6 : 10.2, weight: .bold))
                    .foregroundColor(.cyan)
                    .lineLimit(1)
                Text(sourceLabel)
                    .font(.system(size: 7.5, weight: .black, design: .monospaced))
                    .padding(.horizontal, 4)
                    .padding(.vertical, 0.8)
                    .background(sourceTint.opacity(0.22))
                    .foregroundColor(sourceTint)
                    .cornerRadius(3)
                if k6Active {
                    Text("K6")
                        .font(.system(size: 7.4, weight: .black, design: .monospaced))
                        .padding(.horizontal, 3.5)
                        .padding(.vertical, 0.8)
                        .background(Color.red.opacity(0.35))
                        .foregroundColor(.white)
                        .cornerRadius(3)
                }
                Spacer(minLength: 2)
                Text(speedInfo.shortBadgeZh)
                    .font(.system(size: 7.9, weight: .bold, design: .monospaced))
                    .foregroundColor(speedInfo.color)
                    .lineLimit(1)
            }

            // Main 5-Zone Telemetry Pad: [L2] [D-Pad] [Concentric L/R Target] [△○✕□] [R2] (CONSTANT fixed physical size!)
            HStack(alignment: .center, spacing: fixedCompact ? 4.5 : 8) {
                triggerBar(
                    label: "L2",
                    value: live.l2,
                    taperRef: nil,
                    tint: Self.roseL2
                )

                dpadCross

                concentricStickTarget

                faceButtonCross

                triggerBar(
                    label: "R2",
                    value: live.r2,
                    taperRef: (live.rawR2 > live.r2 + 0.08) ? live.rawR2 : nil,
                    tint: Self.emeraldR2
                )
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)

            // Bottom Aux Shoulder / Utility Pills (`L1 / R1 / L3 / R3 / OPT / PAD`) + active keys readout
            HStack(spacing: fixedCompact ? 2.5 : 4) {
                auxPill("L1", active: isPressed(["l1"]))
                auxPill("R1", active: isPressed(["r1"]))
                auxPill("L3", active: isPressed(["l3", "focus"]))
                auxPill("R3", active: isPressed(["r3", "focus"]))
                auxPill("OPT", active: isPressed(["options"]))
                auxPill("PAD", active: isPressed(["touchpad"]))
                Spacer(minLength: 1)
                if live.rawR2 > live.r2 + 0.08 {
                    Text(String(format: "⚡%.0f→%.0f", live.rawR2 * 100.0, live.r2 * 100.0))
                        .font(.system(size: 7.4, weight: .bold, design: .monospaced))
                        .monospacedDigit()
                        .foregroundColor(.orange)
                        .lineLimit(1)
                } else if !live.activeKeys.isEmpty {
                    Text(live.activeKeys.sorted().prefix(2).joined(separator: "+"))
                        .font(.system(size: 7.3, weight: .bold, design: .monospaced))
                        .foregroundColor(.mint)
                        .lineLimit(1)
                }
            }
        }
        .padding(fixedCompact ? 6 : 8)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .background(Color(red: 0.062, green: 0.084, blue: 0.132))
        .cornerRadius(8)
        .overlay(RoundedRectangle(cornerRadius: 8).stroke(k6Active ? Color.red.opacity(0.65) : Color.cyan.opacity(0.28), lineWidth: 0.9))
    }

    private func triggerBar(label: String, value: Double, taperRef: Double?, tint: Color) -> some View {
        let clamped = max(0.0, min(1.0, value))
        return VStack(spacing: 2) {
            Text(label)
                .font(.system(size: fixedCompact ? 7.8 : 8.8, weight: .heavy, design: .monospaced))
                .foregroundColor(clamped > 0.04 ? tint : .secondary)

            GeometryReader { g in
                let h = max(12, g.size.height)
                let fillH = CGFloat(clamped) * h
                ZStack(alignment: .bottom) {
                    RoundedRectangle(cornerRadius: 4)
                        .fill(Color(red: 0.032, green: 0.044, blue: 0.072))
                    RoundedRectangle(cornerRadius: 3.5)
                        .fill(
                            LinearGradient(
                                colors: [tint.opacity(0.65), tint],
                                startPoint: .bottom,
                                endPoint: .top
                            )
                        )
                        .frame(height: clamped > 0.01 ? max(3, fillH) : 0)
                        .shadow(color: clamped > 0.15 ? tint.opacity(0.55) : .clear, radius: 4)

                    if let ref = taperRef {
                        let refY = h * CGFloat(1.0 - max(0.0, min(1.0, ref)))
                        Rectangle()
                            .fill(Color.orange)
                            .frame(height: 2)
                            .offset(y: -(h - refY - 1))
                    }
                }
                .overlay(
                    RoundedRectangle(cornerRadius: 4)
                        .stroke(clamped > 0.04 ? tint.opacity(0.65) : Color.white.opacity(0.14), lineWidth: 0.9)
                )
            }
            .frame(width: fixedCompact ? 17 : 24)
            .frame(minHeight: fixedCompact ? 46 : 62, maxHeight: fixedCompact ? 68 : 92)

            Text(String(format: "%.0f%%", clamped * 100.0))
                .font(.system(size: fixedCompact ? 7.4 : 8.2, weight: .bold, design: .monospaced))
                .monospacedDigit()
                .foregroundColor(clamped > 0.04 ? tint : .secondary)
                .frame(width: fixedCompact ? 25 : 30)
        }
    }

    private var dpadCross: some View {
        let sp: CGFloat = fixedCompact ? 2 : 3
        let ctr: CGFloat = fixedCompact ? 11 : 14
        return VStack(spacing: sp) {
            dpadKey("▲", active: isPressed(["dpad_up", "move_forward"]))
            HStack(spacing: sp) {
                dpadKey("◀", active: isPressed(["dpad_left", "move_left"]))
                RoundedRectangle(cornerRadius: 2.5)
                    .fill(Color.white.opacity(0.06))
                    .frame(width: ctr, height: ctr)
                dpadKey("▶", active: isPressed(["dpad_right", "move_right"]))
            }
            dpadKey("▼", active: isPressed(["dpad_down", "move_back"]))
        }
    }

    private func dpadKey(_ symbol: String, active: Bool) -> some View {
        let kw: CGFloat = fixedCompact ? 17 : 22
        let kh: CGFloat = fixedCompact ? 16 : 21
        return Text(symbol)
            .font(.system(size: fixedCompact ? 8.0 : 9.5, weight: .black))
            .frame(width: kw, height: kh)
            .background(active ? Self.cyanL : Color(red: 0.036, green: 0.048, blue: 0.076))
            .foregroundColor(active ? .black : .white.opacity(0.52))
            .cornerRadius(4)
            .overlay(
                RoundedRectangle(cornerRadius: 4)
                    .stroke(active ? Self.cyanL : Color.white.opacity(0.14), lineWidth: active ? 1.2 : 0.8)
            )
            .shadow(color: active ? Self.cyanL.opacity(0.80) : .clear, radius: 5)
    }

    private var concentricStickTarget: some View {
        let targetSide: CGFloat = fixedCompact ? 56 : 74
        return VStack(spacing: 2) {
            Canvas { ctx, size in
                let side = min(size.width, size.height)
                let cx = size.width * 0.5
                let cy = size.height * 0.5
                let rad = max(14, side * 0.45)

                // Outer ring + 50% dashed ring
                let outerRect = CGRect(x: cx - rad, y: cy - rad, width: rad * 2, height: rad * 2)
                ctx.fill(Path(ellipseIn: outerRect), with: .color(Color(red: 0.030, green: 0.042, blue: 0.068)))
                ctx.stroke(Path(ellipseIn: outerRect), with: .color(.white.opacity(0.24)), lineWidth: 1.1)

                let midRad = rad * 0.5
                let midRect = CGRect(x: cx - midRad, y: cy - midRad, width: midRad * 2, height: midRad * 2)
                ctx.stroke(Path(ellipseIn: midRect), with: .color(.white.opacity(0.12)), style: StrokeStyle(lineWidth: 0.7, dash: [3, 3]))

                // Crosshair X / Y axes
                var axes = Path()
                axes.move(to: CGPoint(x: cx - rad, y: cy))
                axes.addLine(to: CGPoint(x: cx + rad, y: cy))
                axes.move(to: CGPoint(x: cx, y: cy - rad))
                axes.addLine(to: CGPoint(x: cx, y: cy + rad))
                ctx.stroke(axes, with: .color(.white.opacity(0.15)), lineWidth: 0.8)

                // Origin dot
                ctx.fill(Path(ellipseIn: CGRect(x: cx - 2, y: cy - 2, width: 4, height: 4)), with: .color(.white.opacity(0.35)))

                func drawStick(x: Double, y: Double, col: Color, dotR: CGFloat) {
                    let mag = hypot(x, y)
                    let scale = mag > 1.0 ? (1.0 / mag) : 1.0
                    let px = cx + CGFloat(x * scale) * rad
                    let py = cy + CGFloat(y * scale) * rad

                    if mag > 0.03 {
                        var vec = Path()
                        vec.move(to: CGPoint(x: cx, y: cy))
                        vec.addLine(to: CGPoint(x: px, y: py))
                        ctx.stroke(vec, with: .color(col.opacity(0.92)), lineWidth: 1.8)
                    }
                    let haloR = dotR + 2.5
                    ctx.fill(
                        Path(ellipseIn: CGRect(x: px - haloR, y: py - haloR, width: haloR * 2, height: haloR * 2)),
                        with: .color(col.opacity(mag > 0.03 ? 0.32 : 0.16))
                    )
                    let dotRect = CGRect(x: px - dotR, y: py - dotR, width: dotR * 2, height: dotR * 2)
                    ctx.fill(Path(ellipseIn: dotRect), with: .color(col))
                    ctx.stroke(Path(ellipseIn: dotRect), with: .color(.white.opacity(0.88)), lineWidth: 0.8)
                }

                // Plot Right Stick (Orange) first, then Left Stick (Cyan) on top
                drawStick(x: live.rx, y: live.ry, col: Self.orangeR, dotR: fixedCompact ? 3.5 : 4.2)
                drawStick(x: live.lx, y: live.ly, col: Self.cyanL, dotR: fixedCompact ? 4.0 : 4.8)
            }
            .frame(width: targetSide, height: targetSide)

            // Crisp numeric coordinates right below target: L (x,y) & R (x,y)
            VStack(spacing: 0.5) {
                Text(String(format: "L%+.1f,%+.1f", live.lx, live.ly))
                    .foregroundColor(Self.cyanL)
                Text(String(format: "R%+.1f,%+.1f", live.rx, live.ry))
                    .foregroundColor(Self.orangeR)
            }
            .font(.system(size: fixedCompact ? 7.3 : 8.0, weight: .bold, design: .monospaced))
            .monospacedDigit()
            .lineLimit(1)
        }
    }

    private var faceButtonCross: some View {
        VStack(spacing: fixedCompact ? 2 : 3) {
            faceKey("△", color: Color(red: 0.13, green: 0.77, blue: 0.37), active: isPressed(["triangle"]))
            HStack(spacing: fixedCompact ? 9 : 14) {
                faceKey("□", color: Color(red: 0.93, green: 0.28, blue: 0.60), active: isPressed(["square"]))
                faceKey("○", color: Color(red: 0.94, green: 0.27, blue: 0.27), active: isPressed(["circle"]))
            }
            faceKey("✕", color: Color(red: 0.23, green: 0.51, blue: 0.96), active: isPressed(["cross"]))
        }
    }

    private func faceKey(_ symbol: String, color: Color, active: Bool) -> some View {
        let side: CGFloat = fixedCompact ? 18 : 23
        return Text(symbol)
            .font(.system(size: fixedCompact ? 9.2 : 11.0, weight: .heavy))
            .frame(width: side, height: side)
            .background(active ? color : Color(red: 0.036, green: 0.048, blue: 0.076))
            .foregroundColor(active ? .white : color.opacity(0.85))
            .clipShape(Circle())
            .overlay(Circle().stroke(color.opacity(active ? 1.0 : 0.65), lineWidth: active ? 1.6 : 1.0))
            .shadow(color: active ? color.opacity(0.88) : .clear, radius: 5)
    }

    private func auxPill(_ label: String, active: Bool) -> some View {
        Text(label)
            .font(.system(size: fixedCompact ? 7.0 : 7.6, weight: .bold, design: .monospaced))
            .padding(.horizontal, fixedCompact ? 3.5 : 5)
            .padding(.vertical, 1.2)
            .background(active ? Color.cyan.opacity(0.32) : Color.white.opacity(0.05))
            .foregroundColor(active ? .white : .secondary.opacity(0.72))
            .cornerRadius(3)
            .overlay(RoundedRectangle(cornerRadius: 3).stroke(active ? Color.cyan : Color.white.opacity(0.10), lineWidth: 0.6))
    }
}

// MARK: - Rich Intermediate Pipeline Artifacts Strip (`🔬 中間產物：感知 × 神經 × 音訊 × 幾何`)

struct V3IntermediateArtifactsStripView: View {
    let previewRelay: V3PreviewLayerRelay
    let out: V3PipelineOutput
    let audio: V3AudioSnapshot
    let activeCallStack: [String]
    let activeEngine: String
    let isHumanTakeover: Bool

    private func top2States() -> [(name: String, prob: Double)] {
        let probs = out.s1.stateProbs13
        let names = V3S1Perception.gameStateNames13
        guard probs.count == names.count else {
            return [(out.s1.state.rawValue, 1.0)]
        }
        let pairs = zip(names, probs).map { (name: $0.0.replacingOccurrences(of: "is_", with: ""), prob: $0.1) }
        return Array(pairs.sorted { $0.prob > $1.prob }.prefix(2))
    }

    var body: some View {
        HStack(spacing: 8) {
            depthAndMinimapModule
                .frame(maxWidth: .infinity, maxHeight: .infinity)
            neuralV41Module
                .frame(maxWidth: .infinity, maxHeight: .infinity)
            audioFFTModule
                .frame(maxWidth: .infinity, maxHeight: .infinity)
            voxelAndFsmModule
                .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
    }

    // Module 1: Live dav2 Depth Thumbnail + Minimap/Route/Water Geometry
    private var depthAndMinimapModule: some View {
        let route = out.s1.route
        let geo = out.s1.minimapGeo
        let bev = out.bev25cm
        let depthTag: String = {
            switch bev.activeDepthEngine {
            case "V2_SHARP": return "V2 SHARP"
            case "V1_SHARP": return "V1 SHARP"
            case "DAV2": return "DAV2"
            default: return bev.modelDepthVersion.lowercased().contains("dav2") ? "DAV2" : "V31"
            }
        }()

        return VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 4) {
                Text("🔬 深度 & 路線幾何")
                    .font(.system(size: 9.3, weight: .bold))
                    .foregroundColor(.cyan)
                    .lineLimit(1)
                Spacer(minLength: 2)
                Text(depthTag)
                    .font(.system(size: 7.4, weight: .black, design: .monospaced))
                    .padding(.horizontal, 4)
                    .padding(.vertical, 0.8)
                    .background(Color.cyan.opacity(0.20))
                    .foregroundColor(.cyan)
                    .cornerRadius(3)
            }

            HStack(spacing: 6) {
                ZStack {
                    RoundedRectangle(cornerRadius: 4.5)
                        .fill(Color(red: 0.030, green: 0.042, blue: 0.068))
                    V3LiveCALayerImageView(relay: previewRelay, channel: .depth, pixelated: false)
                        .clipShape(RoundedRectangle(cornerRadius: 4.5))
                }
                .frame(width: 96)
                .frame(maxHeight: .infinity)
                .overlay(
                    RoundedRectangle(cornerRadius: 4.5)
                        .stroke(out.s1.depthClearanceCenter < 0.22 ? Color.red.opacity(0.8) : Color.cyan.opacity(0.28), lineWidth: 0.8)
                )

                VStack(alignment: .leading, spacing: 2.5) {
                    kvRow("destB/D",
                          route.destInMinimap
                            ? String(format: "%+.2f · %.2f", route.destBearing, route.destDistNorm)
                            : "無目標",
                          tint: route.destInMinimap ? .mint : .secondary)
                    kvRow("gps/mm",
                          String(format: "%.0f%% · %.1f", out.s1.minimapGpsConf * 100.0, out.s1.minimapDiff),
                          tint: out.s1.minimapGpsConf >= 0.35 ? .cyan : .white.opacity(0.78))
                    kvRow("water/land",
                          String(format: "%.0f%% · %+.2f", geo.waterAhead * 100.0, geo.landBearing),
                          tint: geo.waterAhead >= 0.18 ? .blue : .white.opacity(0.78))
                    kvRow("pitch",
                          String(format: "%+.0f°(est %+.0f°)%@", bev.pitchDeg, bev.camPitchEst, bev.topDownActive ? " 俯" : ""),
                          tint: bev.topDownActive ? Color(red: 0.72, green: 0.78, blue: 1.0) : .secondary)
                }
                .frame(maxWidth: .infinity, alignment: .leading)
            }
            .frame(maxHeight: .infinity)
        }
        .padding(7)
        .background(Color(red: 0.062, green: 0.084, blue: 0.132))
        .cornerRadius(8)
        .overlay(RoundedRectangle(cornerRadius: 8).stroke(Color.cyan.opacity(0.22), lineWidth: 0.8))
    }

    // Module 2: Neural WorldModel V4.1 Intermediates
    private var neuralV41Module: some View {
        let top2 = top2States()
        let s0 = out.s0
        let srcLabel: String = isHumanTakeover ? "手把" : (!out.fsmOverride.isEmpty ? "SF 接管" : activeEngine.uppercased())
        let srcTint: Color = isHumanTakeover ? .green : (!out.fsmOverride.isEmpty ? .orange : .purple)

        return VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 4) {
                Text("🧠 V4.1 神經中間量")
                    .font(.system(size: 9.3, weight: .bold))
                    .foregroundColor(.purple)
                    .lineLimit(1)
                Spacer(minLength: 2)
                Text(srcLabel)
                    .font(.system(size: 7.4, weight: .black, design: .monospaced))
                    .padding(.horizontal, 4)
                    .padding(.vertical, 0.8)
                    .background(srcTint.opacity(0.22))
                    .foregroundColor(srcTint)
                    .cornerRadius(3)
            }

            // S1 Top-1 / Top-2
            HStack(spacing: 4) {
                ForEach(Array(top2.enumerated()), id: \.offset) { idx, item in
                    Text(String(format: "%@ %.0f%%", item.name, item.prob * 100.0))
                        .font(.system(size: 7.8, weight: idx == 0 ? .black : .semibold, design: .monospaced))
                        .monospacedDigit()
                        .padding(.horizontal, 4.5)
                        .padding(.vertical, 1.5)
                        .background(idx == 0 ? Color.blue.opacity(0.26) : Color.white.opacity(0.06))
                        .foregroundColor(idx == 0 ? .cyan : .secondary)
                        .cornerRadius(3.5)
                        .lineLimit(1)
                }
                Spacer(minLength: 0)
            }

            // 2×3 Compact Metric Grid
            HStack(spacing: 5) {
                VStack(alignment: .leading, spacing: 2.5) {
                    kvRow("ActConf", String(format: "%.0f%%", s0.actConf * 100.0), tint: s0.actConf >= 0.48 ? .mint : .orange)
                    kvRow("Risk", String(format: "%.0f%%", s0.riskProbCal * 100.0), tint: s0.riskProbCal >= 0.45 ? .red : .green)
                    kvRow("EgoSpd", String(format: "%.2f", s0.egoSpeed), tint: .cyan)
                }
                .frame(maxWidth: .infinity)
                VStack(alignment: .leading, spacing: 2.5) {
                    kvRow("OOD", String(format: "%.0f%%", s0.oodConf * 100.0), tint: s0.oodConf >= 0.35 ? .cyan : .red)
                    kvRow("Surprise", String(format: "%.2f", s0.wmSurprise), tint: s0.wmSurprise >= 0.85 ? .orange : .white.opacity(0.84))
                    kvRow("YawRate", String(format: "%+.2f", s0.flowYawRate), tint: .white.opacity(0.84))
                }
                .frame(maxWidth: .infinity)
            }
        }
        .padding(7)
        .background(Color(red: 0.062, green: 0.084, blue: 0.132))
        .cornerRadius(8)
        .overlay(RoundedRectangle(cornerRadius: 8).stroke(Color.purple.opacity(0.26), lineWidth: 0.8))
    }

    // Module 3: Live Audio FFT Intermediates (`Crash`, `Screech`, `RPM`, `Siren`)
    private var audioFFTModule: some View {
        let crashShown = max(audio.crashImpact, audio.crashImpactPeak500ms)
        let screechShown = max(audio.tireScreech, audio.tireScreechPeak500ms)
        let scrapeShown = max(audio.scrape, audio.scrapePeak500ms)
        let topEvt: String = {
            if !audio.topEvent.isEmpty && audio.topEvent != "none" {
                return audio.topEvent.uppercased()
            }
            if crashShown >= 0.40 { return "CRASH" }
            if scrapeShown >= 0.30 { return "SCRAPE" }
            if screechShown >= 0.35 { return "SCREECH" }
            return String(format: "%.0fdB", audio.rmsDb)
        }()
        let evtAlert = (crashShown >= 0.35 || scrapeShown >= 0.35 || audio.siren >= 0.35)

        return VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 4) {
                Text("🔊 音訊 FFT 特徵")
                    .font(.system(size: 9.3, weight: .bold))
                    .foregroundColor(.orange)
                    .lineLimit(1)
                Spacer(minLength: 2)
                Text(audio.active ? topEvt : "MUTE")
                    .font(.system(size: 7.4, weight: .black, design: .monospaced))
                    .monospacedDigit()
                    .padding(.horizontal, 4)
                    .padding(.vertical, 0.8)
                    .background(evtAlert ? Color.red.opacity(0.28) : Color.white.opacity(0.08))
                    .foregroundColor(evtAlert ? .red : .secondary)
                    .cornerRadius(3)
            }

            VStack(spacing: 3.5) {
                audioMiniBar("Crash", crashShown, tint: .red)
                audioMiniBar("Screech", screechShown, tint: .orange)
                audioMiniBar("RPM", audio.engineRpm, tint: .mint)
                audioMiniBar("Siren", audio.siren, tint: Color(red: 0.35, green: 0.65, blue: 1.0))
            }
            .frame(maxHeight: .infinity)
        }
        .padding(7)
        .background(Color(red: 0.062, green: 0.084, blue: 0.132))
        .cornerRadius(8)
        .overlay(RoundedRectangle(cornerRadius: 8).stroke(evtAlert ? Color.red.opacity(0.55) : Color.orange.opacity(0.24), lineWidth: 0.8))
    }

    // Module 4: Live 3D Voxel & FSM Intermediates
    private var voxelAndFsmModule: some View {
        let bev = out.bev25cm
        let stackText = activeCallStack.isEmpty ? "idle" : activeCallStack.joined(separator: " → ")
        let tagText = out.fsmOverride.isEmpty ? "NEURAL" : out.fsmOverride

        return VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 4) {
                Text("🧊 3D Voxel & FSM")
                    .font(.system(size: 9.3, weight: .bold))
                    .foregroundColor(.mint)
                    .lineLimit(1)
                Spacer(minLength: 2)
                Text(bev.parallaxFusionActive
                     ? String(format: "✨×%d +%.0f%% · %.2fms", bev.parallaxFramesFused, bev.voxelConfidenceGain * 100.0, bev.bevGpuMs)
                     : String(format: "%.2fms · %.0fm", bev.bevGpuMs, bev.dwaHorizonM))
                    .font(.system(size: 7.6, weight: .bold, design: .monospaced))
                    .monospacedDigit()
                    .foregroundColor(.mint)
            }

            HStack(spacing: 5) {
                Text(String(format: "Arc#%d %.1fm %@", bev.cmdArcIdx, bev.cmdArcClearM, bev.cmdArcBlocked ? "阻擋" : "暢通"))
                    .font(.system(size: 8.0, weight: .black, design: .monospaced))
                    .monospacedDigit()
                    .padding(.horizontal, 4.5)
                    .padding(.vertical, 1.5)
                    .background(bev.cmdArcBlocked ? Color.red.opacity(0.25) : Color.green.opacity(0.22))
                    .foregroundColor(bev.cmdArcBlocked ? .red : .green)
                    .cornerRadius(3.5)
                Spacer(minLength: 2)
                Text(String(format: "靜%d 動%d 遠%d 頂%d 緣%d L5:%d",
                            bev.staticCells, bev.dynCells, bev.farCells,
                            bev.overheadCells, bev.lowCurbCells, bev.l5ContactCells))
                    .font(.system(size: 7.5, weight: .semibold, design: .monospaced))
                    .monospacedDigit()
                    .foregroundColor(.white.opacity(0.80))
                    .lineLimit(1)
            }

            VStack(alignment: .leading, spacing: 2) {
                HStack(spacing: 4) {
                    Text("Tag:")
                        .foregroundColor(.secondary)
                    Text(tagText)
                        .foregroundColor(.orange)
                        .lineLimit(1)
                        .truncationMode(.tail)
                }
                HStack(spacing: 4) {
                    Text("Stack:")
                        .foregroundColor(.secondary)
                    Text(stackText)
                        .foregroundColor(.cyan)
                        .lineLimit(1)
                        .truncationMode(.tail)
                }
            }
            .font(.system(size: 7.9, weight: .bold, design: .monospaced))
            .padding(.horizontal, 5)
            .padding(.vertical, 3.5)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(Color(red: 0.036, green: 0.048, blue: 0.076))
            .cornerRadius(4.5)
        }
        .padding(7)
        .background(Color(red: 0.062, green: 0.084, blue: 0.132))
        .cornerRadius(8)
        .overlay(RoundedRectangle(cornerRadius: 8).stroke(Color.mint.opacity(0.24), lineWidth: 0.8))
    }

    private func kvRow(_ k: String, _ v: String, tint: Color) -> some View {
        HStack(spacing: 3) {
            Text(k)
                .font(.system(size: 7.6, weight: .semibold, design: .monospaced))
                .foregroundColor(.secondary)
                .lineLimit(1)
            Spacer(minLength: 1)
            Text(v)
                .font(.system(size: 7.9, weight: .bold, design: .monospaced))
                .monospacedDigit()
                .foregroundColor(tint)
                .lineLimit(1)
        }
    }

    private func audioMiniBar(_ label: String, _ value: Double, tint: Color) -> some View {
        let clamped = max(0.0, min(1.0, value.isFinite ? value : 0.0))
        return HStack(spacing: 5) {
            Text(label)
                .font(.system(size: 7.6, weight: .bold, design: .monospaced))
                .foregroundColor(.secondary)
                .frame(width: 40, alignment: .leading)
            GeometryReader { g in
                ZStack(alignment: .leading) {
                    RoundedRectangle(cornerRadius: 2).fill(Color.white.opacity(0.08))
                    RoundedRectangle(cornerRadius: 2).fill(tint.opacity(0.90))
                        .frame(width: clamped > 0.008 ? max(2, g.size.width * CGFloat(clamped)) : 0)
                }
            }
            .frame(height: 5)
            Text(String(format: "%2.0f%%", clamped * 100.0))
                .font(.system(size: 7.5, weight: .bold, design: .monospaced))
                .monospacedDigit()
                .foregroundColor(clamped >= 0.30 ? tint : .secondary)
                .frame(width: 24, alignment: .trailing)
        }
    }
}

// MARK: - Native GPU Event ROI Feature Registry Card (Shared by Engineering Mode & Training Mode)

struct V3GPUFeatureRegistryCard: View {
    @ObservedObject var model: NativePS5StudioModel
    var compact: Bool = false

    @State private var refreshNonce: Int = 0

    private struct FeatureRow: Identifiable {
        let id: String
        let label: String
        let threshold: Double
        let score: Double
        let enabled: Bool
        let matched: Bool
    }

    private func loadRows() -> [FeatureRow] {
        let status = model.gpuFeatureRegistry.statusDictionary(matcher: model.minimalFSM.matcher)
        let items = (status["features"] as? [[String: Any]]) ?? []
        return items.compactMap { item in
            guard let id = item["id"] as? String else { return nil }
            let label = (item["label"] as? String) ?? id
            let thr = (item["threshold"] as? Double) ?? 0.68
            let score = (item["score"] as? Double) ?? 0.0
            let enabled = (item["enabled"] as? Bool) ?? true
            let matched = (item["matched"] as? Bool) ?? (score >= thr)
            return FeatureRow(id: id, label: label, threshold: thr, score: score, enabled: enabled, matched: matched)
        }
    }

    var body: some View {
        let _ = refreshNonce
        let rows = loadRows()
        VStack(alignment: .leading, spacing: 5) {
            HStack(spacing: 6) {
                Text("🎯 GPU Event ROI 特徵註冊 (\(rows.count))")
                    .font(.system(size: compact ? 10.0 : 10.8, weight: .bold))
                    .foregroundColor(.mint)
                    .lineLimit(1)
                Spacer(minLength: 2)
                Button("🔄") {
                    model.gpuFeatureRegistry.loadFromDisk()
                    refreshNonce &+= 1
                }
                .buttonStyle(.borderless)
                .help("重新載入 config/fsm/gpu_roi_features.json")

                Button {
                    if let url = URL(string: "http://127.0.0.1:8767") {
                        NSWorkspace.shared.open(url)
                    }
                } label: {
                    Text("✏️ 框選註冊")
                        .font(.system(size: 8.8, weight: .bold))
                }
                .buttonStyle(.bordered)
                .tint(.mint)
                .controlSize(.mini)
                .help("開啟網頁控制台 ROI 視覺框選器，即時新增或調整 Metal GPU Event ROI 特徵")
            }

            if rows.isEmpty {
                Text("尚未註冊 Event ROI（0% 額外開銷；點擊「✏️ 框選註冊」可於畫面框選圖示加入 ctx.gpuFeatures）")
                    .font(.system(size: 8.8))
                    .foregroundColor(.secondary)
                    .lineLimit(2)
            } else {
                let displayRows = compact ? Array(rows.prefix(3)) : rows
                VStack(spacing: 3) {
                    ForEach(displayRows) { r in
                        HStack(spacing: 6) {
                            Circle()
                                .fill(r.matched ? Color.green : (r.enabled ? Color.gray.opacity(0.6) : Color.gray.opacity(0.25)))
                                .frame(width: 6, height: 6)
                            Text(r.label)
                                .font(.system(size: 9.2, weight: .bold, design: .monospaced))
                                .foregroundColor(.white.opacity(r.enabled ? 0.92 : 0.45))
                                .lineLimit(1)
                            Spacer(minLength: 2)
                            Text(String(format: "%.0f%% / %.0f%%", r.score * 100.0, r.threshold * 100.0))
                                .font(.system(size: 8.6, weight: .bold, design: .monospaced))
                                .monospacedDigit()
                                .foregroundColor(r.matched ? .green : .secondary)
                            if !compact {
                                Button("🗑️") {
                                    _ = model.gpuFeatureRegistry.deleteFeature(id: r.id)
                                    refreshNonce &+= 1
                                }
                                .buttonStyle(.borderless)
                                .font(.system(size: 9.5))
                            }
                        }
                        .padding(.horizontal, 6)
                        .padding(.vertical, 3)
                        .background(Color(red: 0.036, green: 0.048, blue: 0.076))
                        .cornerRadius(4.5)
                    }
                }
            }
        }
        .padding(compact ? 6 : 8)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color(red: 0.062, green: 0.084, blue: 0.132))
        .cornerRadius(8)
        .overlay(RoundedRectangle(cornerRadius: 8).stroke(Color.mint.opacity(0.28), lineWidth: 0.8))
    }
}

// MARK: - Mode 0: 🚀 駕駛艙 [DEFAULT — Zero-Scroll 1-Page, EXACT 50%/50% Equal 16:9 Video | 3D Voxel]

struct V3CockpitOnePageView<VideoSlot: View>: View {
    @ObservedObject var model: NativePS5StudioModel
    @ObservedObject var scoreboardMonitor: V3LiveScoreboardMonitor
    @Binding var isVideoOverlayOn: Bool
    @Binding var isFullWindowCallGraphOpen: Bool
    let videoSlot: () -> VideoSlot

    @StateObject private var liveBuffer = V3ControlWaveformBuffer()
    @State private var cockpitXpuExpanded: Bool = true
    @State private var isHFSMFlowSheetOpen: Bool = false

    private func detColor(_ cls: Int) -> Color {
        switch cls {
        case 0: return .yellow
        case 1: return Color(red: 1.0, green: 0.35, blue: 0.45)
        default: return .cyan
        }
    }

    private func detShortZh(_ det: V3DetBox) -> String {
        switch det.classIndex {
        case 0: return "車"
        case 1: return "人"
        default: return "物"
        }
    }

    var body: some View {
        let out = model.v3Output
        let latestGridFrame = model.worldModelV3.latestBEVGridFrame
        // Fix #2521 live telemetry bug: fall back to live Metal sensor snapshot whenever `out.bev25cm` is empty!
        let liveBev: V3BEV25cmSnapshot = (out.bev25cm.bevGpuMs > 0.0 || out.bev25cm.staticCells > 0 || out.bev25cm.roadCells > 0)
            ? out.bev25cm
            : latestGridFrame.snapshot
        let plan = out.valid ? out.s2 : model.worldModelV3.planner.snapshot()
        let isTakeover = model.isHumanTakingOver || out.humanTakeover
        let fsm = model.minimalFSM.statusDictionary()
        let activeStack = (fsm["activeCallStack"] as? [String]) ?? []
        let liveHFSM: V3HFSMState? = (model.isAIRunning || (fsm["active"] as? Bool) == true)
            ? (out.hfsm ?? model.minimalFSM.latestHFSM ?? V3HFSMState.parse(from: fsm["hfsm"]))
            : nil

        let useAI = out.valid && !isTakeover
        let finalLX = useAI ? Double(out.lx) / 32767.0 : model.leftStickX
        let finalLY = useAI ? Double(out.ly) / 32767.0 : model.leftStickY
        let finalRX = useAI ? Double(out.rx) / 32767.0 : model.rightStickX
        let finalRY = useAI ? Double(out.ry) / 32767.0 : model.rightStickY
        let finalR2 = max(Double(out.r2) / 255.0, Double(model.lastAppliedR2) / 255.0)
        let finalL2 = max(Double(out.l2) / 255.0, Double(model.lastAppliedL2) / 255.0)
        let mergedKeys: Set<String> = {
            var ks = model.activeKeys
            if useAI { ks.formUnion(out.activeKeys) }
            return ks
        }()
        let meaning = V3MeaningInterpreter.causalExplanation(
            out: out,
            minimalFSMStatus: fsm,
            isAIRunning: model.isAIRunning,
            isHumanTakeover: isTakeover,
            finalLX: finalLX, finalLY: finalLY,
            finalRX: finalRX, finalRY: finalRY,
            finalR2: finalR2, finalL2: finalL2,
            activeKeys: mergedKeys
        )

        GeometryReader { geo in
            let isCompact = (geo.size.width < 1320 || geo.size.height < 820)
            let pad: CGFloat = 6
            let gap: CGFloat = 5
            let innerW = max(860, geo.size.width - pad * 2)
            let innerH = max(560, geo.size.height - pad * 2)

            // ROW 1 — Hero Visuals (~50-52% height, exact 50% / 50% equal width & equal height!)
            let halfCardW = floor((innerW - gap) * 0.5)
            let innerViewportW = max(240, halfCardW - (isCompact ? 12 : 14))
            let cardChromeH: CGFloat = isCompact ? 62 : 68
            let minLowerTotalH: CGFloat = isCompact ? 316 : 362
            let targetTopMaxH = floor(innerH * 0.53) - cardChromeH
            let maxTopViewportH = max(160, min(targetTopMaxH, innerH - gap - minLowerTotalH - cardChromeH))
            let exact16x9H = floor(innerViewportW * 9.0 / 16.0)
            let equalViewportH = min(maxTopViewportH, exact16x9H)
            let topCardH = equalViewportH + cardChromeH
            let lowerH = max(300, innerH - topCardH - gap)

            // ROW 2 (~47% of lowerH): Dense 4-Col Strip — 16:9 Depth | 16:9 Seg | FIXED 258pt DualSense | ⚡ 3-Tier Physics
            // ROW 3 (~53% of lowerH): Dense 3-Col Strip — 🧠 HFSM & Intent (40%) | 🔥 Hotspots & Counters (26%) | xPU Monitor (34%)
            let midRowH = max(144, floor((lowerH - gap) * 0.47))
            let botRowH = max(152, lowerH - midRowH - gap)

            // CONSTANT fixed-width DualSense (`#3031` — never stretches into giant empty box, never squashes!)
            let padW: CGFloat = 258
            let flexRow2W = max(560, innerW - padW - gap * 3)
            let midPreviewH = max(72, midRowH - (isCompact ? 42 : 46))
            let exact16x9CardW = floor(midPreviewH * (16.0 / 9.0)) + 12
            let minPhysW: CGFloat = isCompact ? 290 : 340
            let maxEachPreviewW = max(140, floor((flexRow2W - minPhysW) * 0.5))
            let depthW = max(148, min(exact16x9CardW, maxEachPreviewW))
            let segW = depthW
            let physW = max(minPhysW, flexRow2W - depthW - segW)

            let intentW = floor((innerW - gap * 2) * 0.40)
            let hotW = floor((innerW - gap * 2) * 0.26)
            let xpuW = max(260, innerW - intentW - hotW - gap * 2)

            VStack(spacing: gap) {
                // ROW 1: EXACT 50% / 50% EQUAL 16:9 LEFT PS5 VIDEO | RIGHT 3D OCCUPANCY VOXEL
                HStack(spacing: gap) {
                    VStack(alignment: .leading, spacing: isCompact ? 4 : 5) {
                        HStack(spacing: 4) {
                            Text("📺 PS5 即時畫面")
                                .font(.system(size: isCompact ? 10.0 : 10.6, weight: .bold))
                                .foregroundColor(.white)
                                .lineLimit(1)
                            Text(out.s1.state.displayNameZh)
                                .font(.system(size: 7.8, weight: .black, design: .monospaced))
                                .padding(.horizontal, 4)
                                .padding(.vertical, 0.8)
                                .background(Color.blue.opacity(0.26))
                                .foregroundColor(.cyan)
                                .cornerRadius(3.5)
                            if !model.isPerceptionRunning && !model.isAIRunning {
                                Text("⏹ 感知關 0%ANE")
                                    .font(.system(size: 7.5, weight: .bold, design: .monospaced))
                                    .padding(.horizontal, 4)
                                    .padding(.vertical, 0.8)
                                    .background(Color.white.opacity(0.08))
                                    .foregroundColor(.secondary)
                                    .cornerRadius(3.5)
                            }
                            if model.isRecordingEpisode || model.isV3RolloutRecording {
                                Text("⏺ REC")
                                    .font(.system(size: 7.8, weight: .black, design: .monospaced))
                                    .padding(.horizontal, 4)
                                    .padding(.vertical, 0.8)
                                    .background(Color.red)
                                    .foregroundColor(.white)
                                    .cornerRadius(3.5)
                            }
                            Spacer(minLength: 2)
                            Text("\(model.streamFPS)/\(model.renderFPS) FPS")
                                .font(.system(size: 8.3, weight: .bold, design: .monospaced))
                                .monospacedDigit()
                                .foregroundColor(model.renderFPS >= 50 ? .mint : .yellow)
                            Button {
                                isVideoOverlayOn.toggle()
                            } label: {
                                Text(isVideoOverlayOn ? "🎨 疊加 ON" : "🎨 疊加")
                                    .font(.system(size: 8.4, weight: .bold))
                            }
                            .buttonStyle(.borderedProminent)
                            .tint(isVideoOverlayOn ? .cyan : .blue.opacity(0.65))
                            .controlSize(.mini)
                        }
                        .frame(height: 22)

                        videoSlot()
                            .frame(maxWidth: .infinity)
                            .frame(height: equalViewportH)
                            .background(Color.black)
                            .clipShape(RoundedRectangle(cornerRadius: 6))
                            .overlay(
                                RoundedRectangle(cornerRadius: 6)
                                    .stroke(
                                        (model.isRecordingEpisode || model.isV3RolloutRecording)
                                            ? Color.red
                                            : Color.white.opacity(0.18),
                                        lineWidth: (model.isRecordingEpisode || model.isV3RolloutRecording) ? 2.0 : 0.9
                                    )
                            )

                        HStack(spacing: isCompact ? 4 : 6) {
                            Text(String(
                                format: "🌊 L%.0f/C%.0f/R%.0f%%",
                                out.s1.depthClearanceLeft * 100.0,
                                out.s1.depthClearanceCenter * 100.0,
                                out.s1.depthClearanceRight * 100.0
                            ))
                            .foregroundColor(out.s1.depthClearanceCenter < 0.22 ? .red : .cyan)
                            Text(String(format: "路心%+.2f", out.s1.roadCenterX))
                                .foregroundColor(.white.opacity(0.84))
                            Text(out.s1.hasGpsAux ? String(format: "📍%+.2f", out.s1.navSteerAux) : "📍無GPS")
                                .foregroundColor(out.s1.hasGpsAux ? .mint : .secondary)
                            Spacer(minLength: 2)
                            Text(String(format: "👁️%.1fms · 車%d 人%d",
                                        out.s1.visionMs,
                                        out.s1.detections.filter { $0.classIndex == 0 }.count,
                                        out.s1.detections.filter { $0.classIndex == 1 }.count))
                                .foregroundColor(.secondary)
                        }
                        .font(.system(size: isCompact ? 7.8 : 8.1, weight: .semibold, design: .monospaced))
                        .monospacedDigit()
                        .lineLimit(1)
                        .frame(height: isCompact ? 20 : 22)
                    }
                    .padding(isCompact ? 6 : 7)
                    .frame(width: halfCardW, height: topCardH, alignment: .topLeading)
                    .background(Color(red: 0.062, green: 0.084, blue: 0.132))
                    .cornerRadius(8)
                    .overlay(RoundedRectangle(cornerRadius: 8).stroke(Color.white.opacity(0.14), lineWidth: 1))

                    V3BEVOccupancyViewportCard(
                        previewRelay: model.worldModelV3.previewRelay,
                        initialGridFrame: latestGridFrame,
                        bev: liveBev,
                        style: .heroEqual16x9,
                        fixedViewportHeight: equalViewportH,
                        compactMode: isCompact
                    )
                    .frame(width: halfCardW, height: topCardH, alignment: .topLeading)
                }
                .frame(height: topCardH)

                // ROW 2: 4-Col Dense Strip — 16:9 Depth | 16:9 Seg | FIXED 258pt DualSense | ⚡ 3-Tier Physics & Sensors
                HStack(spacing: gap) {
                    cockpitDepthCard(out: out, bev: liveBev, compact: isCompact)
                        .frame(width: depthW, height: midRowH)

                    cockpitSegmentationCard(out: out, compact: isCompact)
                        .frame(width: segW, height: midRowH)

                    V3DualSenseTelemetryPadCard(
                        live: liveBuffer.live,
                        out: out,
                        activeEngine: model.activeWorldModelEngine,
                        fixedCompact: true
                    )
                    .frame(width: padW, height: midRowH)

                    cockpitThreeTierPhysicsCard(
                        out: out,
                        bev: liveBev,
                        hfsm: liveHFSM,
                        compact: isCompact
                    )
                    .frame(width: physW, height: midRowH)
                }
                .frame(height: midRowH)

                // ROW 3: 3-Col Dense Strip — 🧠 HFSM & Intent (40%) | 🔥 Hotspots & Counters (26%) | xPU Monitor (34%)
                HStack(spacing: gap) {
                    bottomCausalMissionCard(
                        meaning: meaning,
                        activeStack: activeStack,
                        out: out,
                        plan: plan,
                        lockedTarget: liveBev.lockedTarget,
                        hfsm: liveHFSM,
                        compact: isCompact
                    )
                    .frame(width: intentW, height: botRowH)

                    cockpitHotspotsAndCountersCard(
                        hfsm: liveHFSM,
                        compact: isCompact
                    )
                    .frame(width: hotW, height: botRowH)

                    cockpitFullXpuMonitorCard(height: botRowH)
                        .frame(width: xpuW, height: botRowH)
                }
                .frame(height: botRowH)
            }
            .padding(pad)
        }
        .background(Color(red: 0.043, green: 0.059, blue: 0.090))
        .sheet(isPresented: $isHFSMFlowSheetOpen) {
            V3HFSMFlowGraphSheetView(model: model, isPresented: $isHFSMFlowSheetOpen)
        }
        .onAppear {
            liveBuffer.start(model: model)
            model.setMiniTraceExpanded(true)
        }
        .onDisappear { liveBuffer.stop() }
    }

    /// Full 16:9 uncropped Depth preview card (`aspectRatio(16/9, contentMode: .fit)` — ZERO square crop!)
    private func cockpitDepthCard(out: V3PipelineOutput, bev: V3BEV25cmSnapshot, compact: Bool = false) -> some View {
        let activeEng = model.worldModelV3.activeDepthEngineTag
        let depthTag: String = {
            switch activeEng {
            case "V2_SHARP": return "V2 SHARP"
            case "V1_SHARP": return "V1 SHARP"
            case "DAV2": return "DAV2"
            default: return bev.modelDepthVersion.lowercased().contains("dav2") ? "DAV2" : "V31"
            }
        }()
        let isSharpV2 = (activeEng == "V2_SHARP")
        let livePreviewFPS = Int(model.worldModelV3.previewRelay.livePreviewFPS.rounded())
        return VStack(alignment: .leading, spacing: compact ? 3.5 : 4.5) {
            HStack(spacing: 3.5) {
                Text(compact ? "🌊 Depth" : "🌊 Depth 深度圖")
                    .font(.system(size: compact ? 9.3 : 9.8, weight: .bold))
                    .foregroundColor(.cyan)
                    .lineLimit(1)
                Text(depthTag)
                    .font(.system(size: 7.2, weight: .black, design: .monospaced))
                    .padding(.horizontal, 3.5)
                    .padding(.vertical, 0.5)
                    .background(isSharpV2 ? Color.mint.opacity(0.24) : Color.cyan.opacity(0.20))
                    .foregroundColor(isSharpV2 ? .mint : .cyan)
                    .cornerRadius(3)
                if isSharpV2 && bev.sharpDepthV2Active {
                    Text(String(format: "≥%.2f %.0f%%", bev.sharpDepthV2ConfThresh, bev.sharpDepthV2ValidRatio * 100.0))
                        .font(.system(size: 7.1, weight: .bold, design: .monospaced))
                        .monospacedDigit()
                        .foregroundColor(.mint)
                        .lineLimit(1)
                } else if livePreviewFPS > 0 {
                    Text("\(livePreviewFPS)fps")
                        .font(.system(size: 7.4, weight: .bold, design: .monospaced))
                        .monospacedDigit()
                        .foregroundColor(.mint)
                }
                Spacer(minLength: 1)
                Text(String(format: "P%+.0f°", bev.pitchDeg))
                    .font(.system(size: 7.6, weight: .semibold, design: .monospaced))
                    .monospacedDigit()
                    .foregroundColor(.secondary)
            }

            ZStack {
                RoundedRectangle(cornerRadius: 5)
                    .fill(Color(red: 0.028, green: 0.040, blue: 0.068))
                if model.worldModelV3.latestDepthPreview == nil && livePreviewFPS == 0 {
                    Text(model.isPerceptionRunning ? "等待深度圖..." : "感知已停止")
                        .font(.system(size: 8.5))
                        .foregroundColor(.secondary)
                }
                V3LiveCALayerImageView(relay: model.worldModelV3.previewRelay, channel: .depth, pixelated: false)
                    .aspectRatio(16.0 / 9.0, contentMode: .fit)
                    .clipShape(RoundedRectangle(cornerRadius: 5))
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .overlay(
                RoundedRectangle(cornerRadius: 5)
                    .stroke(out.s1.depthClearanceCenter < 0.22 ? Color.red.opacity(0.82) : Color.cyan.opacity(0.26), lineWidth: 0.9)
            )

            HStack(spacing: 3.5) {
                cockpitClearanceMiniBar(tag: "左", value: out.s1.depthClearanceLeft)
                cockpitClearanceMiniBar(tag: "中", value: out.s1.depthClearanceCenter)
                cockpitClearanceMiniBar(tag: "右", value: out.s1.depthClearanceRight)
            }
        }
        .padding(compact ? 5.5 : 6.5)
        .background(Color(red: 0.062, green: 0.084, blue: 0.132))
        .cornerRadius(8)
        .overlay(RoundedRectangle(cornerRadius: 8).stroke(Color.cyan.opacity(0.24), lineWidth: 0.9))
    }

    private func cockpitClearanceMiniBar(tag: String, value: Double) -> some View {
        let clamped = max(0.0, min(1.0, value.isFinite ? value : 0.0))
        let col: Color = clamped < 0.22 ? .red : (clamped < 0.42 ? .orange : .green)
        let pct = Int((clamped * 100.0).rounded())
        return HStack(spacing: 3) {
            Text(tag)
                .font(.system(size: 8.5, weight: .bold))
                .foregroundColor(.secondary)
            GeometryReader { g in
                ZStack(alignment: .leading) {
                    RoundedRectangle(cornerRadius: 2.5).fill(Color.white.opacity(0.09))
                    RoundedRectangle(cornerRadius: 2.5)
                        .fill(col)
                        .frame(width: max(2.0, g.size.width * CGFloat(clamped)))
                }
            }
            .frame(height: 5.5)
            Text("\(pct)%")
                .font(.system(size: 8.0, weight: .bold, design: .monospaced))
                .monospacedDigit()
                .foregroundColor(col)
                .frame(width: 26, alignment: .trailing)
        }
    }

    private func cockpitDetOverlayBox(det: V3DetBox, canvasSize: CGSize) -> some View {
        let w = canvasSize.width
        let h = canvasSize.height
        let bw = max(12.0, CGFloat(det.w) * w)
        let bh = max(10.0, CGFloat(det.h) * h)
        let bx = max(0.0, min(w - bw, CGFloat(det.cx) * w - bw * 0.5))
        let by = max(0.0, min(h - bh, CGFloat(det.cy) * h - bh * 0.5))
        let col = detColor(det.classIndex)
        let pct = Int((det.confidence * 100.0).rounded())
        let label = "\(detShortZh(det))\(pct)"
        return ZStack(alignment: .topLeading) {
            Rectangle()
                .stroke(col, lineWidth: det.classIndex == 0 ? 1.5 : 1.0)
                .background(col.opacity(0.08))
            Text(label)
                .font(.system(size: 7.0, weight: .black, design: .monospaced))
                .padding(.horizontal, 2)
                .background(col.opacity(0.88))
                .foregroundColor(.black)
        }
        .frame(width: bw, height: bh)
        .offset(x: bx, y: by)
    }

    private func cockpitRoadCenterBar(roadCenterX: Double, hasRoad: Bool) -> some View {
        let normX = max(-1.0, min(1.0, roadCenterX.isFinite ? roadCenterX : 0.0))
        let frac = CGFloat((normX + 1.0) * 0.5)
        let col: Color = hasRoad ? (abs(normX) < 0.28 ? .green : .yellow) : .secondary
        return HStack(spacing: 5) {
            Text(hasRoad ? "路中偏移" : "無道路")
                .font(.system(size: 8.2, weight: .bold))
                .foregroundColor(.secondary)
            GeometryReader { g in
                ZStack(alignment: .leading) {
                    RoundedRectangle(cornerRadius: 2.5).fill(Color.white.opacity(0.09))
                    Rectangle()
                        .fill(Color.white.opacity(0.28))
                        .frame(width: 1)
                        .offset(x: g.size.width * 0.5)
                    if hasRoad {
                        Circle()
                            .fill(col)
                            .frame(width: 6.5, height: 6.5)
                            .offset(x: max(0, min(g.size.width - 6.5, g.size.width * frac - 3.25)))
                    }
                }
            }
            .frame(height: 6.5)
            Text(hasRoad ? String(format: "%+.2f", normX) : "--")
                .font(.system(size: 8.0, weight: .bold, design: .monospaced))
                .monospacedDigit()
                .foregroundColor(col)
                .frame(width: 34, alignment: .trailing)
        }
    }

    /// Full 16:9 uncropped 8-Class Segmentation + Live CenterNet Detection preview card!
    private func cockpitSegmentationCard(out: V3PipelineOutput, compact: Bool = false) -> some View {
        let s1 = out.s1
        let vehCnt = s1.detections.filter { $0.classIndex == 0 }.count
        let perCnt = s1.detections.filter { $0.classIndex == 1 }.count
        let propCnt = s1.detections.filter { $0.classIndex == 2 }.count
        let livePreviewFPS = Int(model.worldModelV3.previewRelay.livePreviewFPS.rounded())
        let topDets = Array(s1.detections.prefix(6))
        return VStack(alignment: .leading, spacing: compact ? 3.5 : 4.5) {
            HStack(spacing: 3.5) {
                Text(compact ? "🧩 SemSeg" : "🧩 Segmentation 語意")
                    .font(.system(size: compact ? 9.3 : 9.8, weight: .bold))
                    .foregroundColor(.purple)
                    .lineLimit(1)
                Spacer(minLength: 1)
                Text("車\(vehCnt)人\(perCnt)物\(propCnt)")
                    .font(.system(size: 7.6, weight: .bold, design: .monospaced))
                    .monospacedDigit()
                    .foregroundColor(s1.detections.isEmpty ? .secondary : .yellow)
            }

            ZStack {
                RoundedRectangle(cornerRadius: 5)
                    .fill(Color(red: 0.028, green: 0.040, blue: 0.068))
                ZStack {
                    if model.worldModelV3.latestSemSegPreview == nil && livePreviewFPS == 0 {
                        Text(model.isPerceptionRunning ? "等待語意分割..." : "感知已停止")
                            .font(.system(size: 8.5))
                            .foregroundColor(.secondary)
                    }
                    V3LiveCALayerImageView(relay: model.worldModelV3.previewRelay, channel: .semSeg, pixelated: true)

                    GeometryReader { geo in
                        ForEach(0..<topDets.count, id: \.self) { idx in
                            cockpitDetOverlayBox(det: topDets[idx], canvasSize: geo.size)
                        }
                    }
                }
                .aspectRatio(16.0 / 9.0, contentMode: .fit)
                .clipShape(RoundedRectangle(cornerRadius: 5))
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .overlay(
                RoundedRectangle(cornerRadius: 5)
                    .stroke(Color.purple.opacity(0.26), lineWidth: 0.9)
            )

            cockpitRoadCenterBar(roadCenterX: s1.roadCenterX, hasRoad: s1.hasRoad)
        }
        .padding(compact ? 5.5 : 6.5)
        .background(Color(red: 0.062, green: 0.084, blue: 0.132))
        .cornerRadius(8)
        .overlay(RoundedRectangle(cornerRadius: 8).stroke(Color.purple.opacity(0.24), lineWidth: 0.9))
    }

    /// 🆕 Col 4 of Row 2: Live 3-Tier Physical Truth (`ML → GPU → CPU`) + 2×4 Sensor Grid + Target/GPS/OCR/Watchdog!
    private func cockpitThreeTierPhysicsCard(
        out: V3PipelineOutput,
        bev: V3BEV25cmSnapshot,
        hfsm: V3HFSMState?,
        compact: Bool
    ) -> some View {
        let dt = out.dynamicTruth
        let s1Raw = out.s1.state.rawValue
        let gpuRaw = dt.refinedS1.isEmpty ? s1Raw : dt.refinedS1
        let cpuCode = hfsm?.code ?? (model.isAIRunning ? "RUN" : "IDLE")
        let tierMismatch = out.valid && (s1Raw != gpuRaw)
        let traffic = out.s1.traffic
        let route = out.s1.route
        let wdCount = model.minimalFSM.watchdogTriggerCount
        let ocrPills = Array(model.v3LiveOCRLines.prefix(2))

        // Resolve compact Target Car description from BEV lockedTarget or SemSeg parkedCarTarget
        let targetText: String = {
            if bev.lockedTarget.active && !(!bev.isOnFootMode && bev.lockedTarget.kind == "car") {
                let d = hypot(bev.lockedTarget.fwdM, bev.lockedTarget.latM)
                let lbl = bev.lockedTarget.label.isEmpty ? bev.lockedTarget.kind : bev.lockedTarget.label
                return String(format: "%@ %.1fm", lbl, d)
            }
            let pct = traffic.parkedCarTarget
            if pct.present {
                let flag: String = pct.isOversizedCommercial ? "⛔商車"
                    : (pct.isOwnRedSuvRisk ? "⛔紅SUV" : (pct.isSedanCandidate ? "✓轎車" : "車"))
                return String(format: "%@ d%.2f", flag, pct.dist)
            }
            return "無鎖定車"
        }()
        let targetTint: Color = {
            if bev.lockedTarget.active { return Color(red: 1.0, green: 0.84, blue: 0.16) }
            if traffic.parkedCarTarget.present {
                return (traffic.parkedCarTarget.isOversizedCommercial || traffic.parkedCarTarget.isOwnRedSuvRisk) ? .red : .mint
            }
            return .secondary
        }()

        let gpsText: String = {
            if route.destInMinimap {
                return String(format: "d%.2f %+.2f", route.destDistNorm, out.s1.navSteerAux)
            }
            if out.s1.hasGpsAux {
                return String(format: "線 %+.2f", out.s1.navSteerAux)
            }
            return "無導航"
        }()

        return VStack(alignment: .leading, spacing: compact ? 3.5 : 4.5) {
            // Header + 3-Tier ML -> GPU -> CPU Flow Pill
            HStack(spacing: 4) {
                Text(compact ? "⚡ 三層真相" : "⚡ 三層物理真相 (ML→GPU→CPU)")
                    .font(.system(size: compact ? 9.3 : 9.8, weight: .bold))
                    .foregroundColor(tierMismatch ? .orange : .mint)
                    .lineLimit(1)
                Spacer(minLength: 2)
                HStack(spacing: 2.5) {
                    Text("ML:\(s1Raw)")
                        .foregroundColor(tierMismatch ? .orange : .white.opacity(0.84))
                    Text("→").foregroundColor(.secondary)
                    Text("GPU:\(gpuRaw)")
                        .foregroundColor(tierMismatch ? .yellow : .mint)
                    Text("→").foregroundColor(.secondary)
                    Text("CPU:\(cpuCode)")
                        .foregroundColor(.cyan)
                }
                .font(.system(size: compact ? 7.4 : 7.8, weight: .black, design: .monospaced))
                .padding(.horizontal, 4.5)
                .padding(.vertical, 1.2)
                .background(tierMismatch ? Color.orange.opacity(0.20) : Color(red: 0.036, green: 0.048, blue: 0.076))
                .cornerRadius(3.5)
                .overlay(RoundedRectangle(cornerRadius: 3.5).stroke(tierMismatch ? Color.orange.opacity(0.75) : Color.mint.opacity(0.28), lineWidth: 0.7))
                .lineLimit(1)
                .minimumScaleFactor(0.78)
            }

            // Compact 2×4 Telemetry Chip Grid (Zero empty void!)
            VStack(spacing: compact ? 3 : 4) {
                HStack(spacing: compact ? 3 : 4) {
                    physChip(
                        title: "入座 Seated",
                        value: dt.physSeatedInCar ? "已入座" : "步行",
                        tint: dt.physSeatedInCar ? .green : .cyan,
                        compact: compact
                    )
                    physChip(
                        title: "引擎 Engine",
                        value: dt.physEngineActive ? "運轉中" : (dt.physDeadEngineSec > 0.1 ? String(format: "死%.1fs", dt.physDeadEngineSec) : "熄火"),
                        tint: dt.physEngineActive ? .mint : (dt.physDeadEngineSec >= 2.0 ? .red : .secondary),
                        compact: compact
                    )
                    physChip(
                        title: "車速 m/s",
                        value: String(format: "%.1f m/s", dt.physSpeedMps),
                        tint: dt.physMoving ? .cyan : .white.opacity(0.76),
                        compact: compact
                    )
                    physChip(
                        title: "卡死 / L5",
                        value: dt.physStuckPushing ? String(format: "卡%.1fs", dt.physStuckSec) : (bev.l5ContactLocked ? "L5頂撞" : "暢通"),
                        tint: dt.physStuckPushing ? .red : (bev.l5ContactLocked ? Color(red: 1.0, green: 0.35, blue: 0.88) : .green),
                        compact: compact
                    )
                }
                HStack(spacing: compact ? 3 : 4) {
                    physChip(
                        title: "俯仰 Pitch",
                        value: String(format: "%+.0f°%@", dt.physPitchDeg, bev.topDownActive ? "俯" : ""),
                        tint: bev.topDownActive ? Color(red: 0.72, green: 0.78, blue: 1.0) : .white.opacity(0.84),
                        compact: compact
                    )
                    physChip(
                        title: "水域 Water",
                        value: dt.physInWater ? "🌊落水" : String(format: "%.0f%%", out.s1.minimapGeo.waterAhead * 100.0),
                        tint: dt.physInWater ? .red : (out.s1.minimapGeo.waterAhead >= 0.18 ? .blue : .secondary),
                        compact: compact
                    )
                    physChip(
                        title: "車體 egoCov",
                        value: String(format: "%.0f%%%@", traffic.egoCarCoverage * 100.0, traffic.egoCarVisible ? "✓" : ""),
                        tint: traffic.egoCarVisible ? .mint : .secondary,
                        compact: compact
                    )
                    physChip(
                        title: "圖差 / 光流",
                        value: String(format: "%.1f / %.2f", out.s1.minimapDiff, out.s0.flowMagMean * 100.0),
                        tint: out.s1.minimapDiff >= 0.5 ? .cyan : .secondary,
                        compact: compact
                    )
                }
            }
            .frame(maxHeight: .infinity)

            // Live Target & GPS & Vision OCR & Watchdog Bottom Strip
            HStack(spacing: 4) {
                Text("🚗\(targetText)")
                    .font(.system(size: compact ? 7.5 : 7.9, weight: .bold, design: .monospaced))
                    .foregroundColor(targetTint)
                    .padding(.horizontal, 4)
                    .padding(.vertical, 1.5)
                    .background(Color(red: 0.036, green: 0.048, blue: 0.076))
                    .cornerRadius(3.5)
                    .lineLimit(1)

                Text("📍\(gpsText)")
                    .font(.system(size: compact ? 7.5 : 7.9, weight: .bold, design: .monospaced))
                    .foregroundColor((route.destInMinimap || out.s1.hasGpsAux) ? .mint : .secondary)
                    .padding(.horizontal, 4)
                    .padding(.vertical, 1.5)
                    .background(Color(red: 0.036, green: 0.048, blue: 0.076))
                    .cornerRadius(3.5)
                    .lineLimit(1)

                if ocrPills.isEmpty {
                    Text("👁️OCR 待機")
                        .font(.system(size: compact ? 7.3 : 7.7, weight: .semibold, design: .monospaced))
                        .foregroundColor(.secondary)
                        .lineLimit(1)
                } else {
                    ForEach(Array(ocrPills.enumerated()), id: \.offset) { _, line in
                        Text("👁️\(line)")
                            .font(.system(size: compact ? 7.3 : 7.7, weight: .bold, design: .monospaced))
                            .foregroundColor(.yellow)
                            .padding(.horizontal, 4)
                            .padding(.vertical, 1.5)
                            .background(Color.yellow.opacity(0.14))
                            .cornerRadius(3.5)
                            .lineLimit(1)
                            .truncationMode(.tail)
                    }
                }

                Spacer(minLength: 2)

                let depthBadgeEng = model.worldModelV3.activeDepthEngineTag
                let depthBadgeTxt: String = {
                    if depthBadgeEng == "V2_SHARP" {
                        let hz = Int(model.worldModelV3.sharpDepthV2LiveHz.rounded())
                        let ms = bev.sharpDepthV2Ms
                        return (model.isPerceptionRunning && (hz > 0 || ms > 0.1))
                            ? String(format: "V2S %.0fms/%dHz", ms, hz)
                            : "V2S 0Hz"
                    }
                    return depthBadgeEng
                }()
                Text(depthBadgeTxt)
                    .font(.system(size: compact ? 7.2 : 7.6, weight: .black, design: .monospaced))
                    .monospacedDigit()
                    .padding(.horizontal, 4)
                    .padding(.vertical, 1.5)
                    .background(depthBadgeEng == "V2_SHARP" ? Color.mint.opacity(0.18) : Color.white.opacity(0.08))
                    .foregroundColor(depthBadgeEng == "V2_SHARP" ? .mint : .secondary)
                    .cornerRadius(3.5)
                    .lineLimit(1)

                Text("WD:\(wdCount)")
                    .font(.system(size: compact ? 7.5 : 7.9, weight: .black, design: .monospaced))
                    .monospacedDigit()
                    .padding(.horizontal, 4.5)
                    .padding(.vertical, 1.5)
                    .background(wdCount > 0 ? Color.red.opacity(0.32) : Color.green.opacity(0.20))
                    .foregroundColor(wdCount > 0 ? .white : .green)
                    .cornerRadius(3.5)
                    .lineLimit(1)
            }
        }
        .padding(compact ? 5.5 : 6.5)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .background(Color(red: 0.062, green: 0.084, blue: 0.132))
        .cornerRadius(8)
        .overlay(RoundedRectangle(cornerRadius: 8).stroke(tierMismatch ? Color.orange.opacity(0.55) : Color.mint.opacity(0.26), lineWidth: 0.9))
    }

    private func physChip(title: String, value: String, tint: Color, compact: Bool) -> some View {
        VStack(alignment: .leading, spacing: 1) {
            Text(title)
                .font(.system(size: compact ? 6.9 : 7.3, weight: .semibold))
                .foregroundColor(.secondary)
                .lineLimit(1)
            Text(value)
                .font(.system(size: compact ? 8.3 : 9.0, weight: .black, design: .monospaced))
                .monospacedDigit()
                .foregroundColor(tint)
                .lineLimit(1)
                .minimumScaleFactor(0.75)
        }
        .padding(.horizontal, compact ? 4.5 : 5.5)
        .padding(.vertical, compact ? 2.5 : 3.5)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .leading)
        .background(Color(red: 0.036, green: 0.048, blue: 0.076))
        .cornerRadius(4.5)
        .overlay(RoundedRectangle(cornerRadius: 4.5).stroke(tint.opacity(0.24), lineWidth: 0.7))
    }

    /// 🆕 Col 2 of Row 3: Live Hotspots & Transition Edges & Task Counters!
    private func cockpitHotspotsAndCountersCard(
        hfsm: V3HFSMState?,
        compact: Bool
    ) -> some View {
        let hotspots = model.minimalFSM.hfsmHotspots
        let completedCnt = model.minimalFSM.hfsmCompletedCodes.count
        let wdCount = model.minimalFSM.watchdogTriggerCount
        let loopActive = hfsm?.loopAlert?.active ?? false
        let liveFPS = Int(model.worldModelV3.liveInferenceFPS.rounded())
        let percBadge: String = model.isPerceptionRunning ? "ANE \(liveFPS)Hz" : "ANE 0%"
        let percTint: Color = model.isPerceptionRunning ? .mint : .secondary

        return VStack(alignment: .leading, spacing: compact ? 3.5 : 4.5) {
            // Header
            HStack(spacing: 4) {
                Text("🔥 熱點除錯 & 任務計數")
                    .font(.system(size: compact ? 9.3 : 9.8, weight: .bold))
                    .foregroundColor(.orange)
                    .lineLimit(1)
                Spacer(minLength: 2)
                Text("\(hotspots?.totalTicks ?? 0) ticks")
                    .font(.system(size: 7.7, weight: .bold, design: .monospaced))
                    .monospacedDigit()
                    .foregroundColor(.secondary)
            }

            if let hs = hotspots, (!hs.topStates.isEmpty || !hs.topEdges.isEmpty) {
                // Top 4 Hotspot States with mini percentage bars
                VStack(spacing: 2.5) {
                    ForEach(hs.topStates.prefix(4)) { row in
                        HStack(spacing: 4) {
                            Text(row.code)
                                .font(.system(size: 7.8, weight: .black, design: .monospaced))
                                .foregroundColor(.cyan)
                                .frame(width: 32, alignment: .leading)
                            GeometryReader { g in
                                ZStack(alignment: .leading) {
                                    RoundedRectangle(cornerRadius: 2).fill(Color.white.opacity(0.08))
                                    RoundedRectangle(cornerRadius: 2)
                                        .fill(row.retreats >= 3 ? Color.orange : Color.cyan)
                                        .frame(width: max(3, g.size.width * CGFloat(min(100, row.pct) / 100.0)))
                                }
                            }
                            .frame(height: 5)
                            Text(String(format: "%.1f%%", row.pct))
                                .font(.system(size: 7.5, weight: .bold, design: .monospaced))
                                .monospacedDigit()
                                .foregroundColor(row.retreats >= 3 ? .orange : .mint)
                                .frame(width: 33, alignment: .trailing)
                            if row.retreats > 0 {
                                Text("↩\(row.retreats)")
                                    .font(.system(size: 7.3, weight: .bold, design: .monospaced))
                                    .foregroundColor(.red)
                                    .frame(width: 22, alignment: .trailing)
                            }
                        }
                    }
                }
                .padding(.horizontal, 5)
                .padding(.vertical, 3.5)
                .background(Color(red: 0.036, green: 0.048, blue: 0.076))
                .cornerRadius(5)

                // Top 3 Loop / Transition Edges
                if !hs.topEdges.isEmpty {
                    HStack(spacing: 3.5) {
                        ForEach(hs.topEdges.prefix(3)) { e in
                            HStack(spacing: 2) {
                                Text("\(e.from)\(e.isLoop ? "↔" : "→")\(e.to)")
                                    .foregroundColor(e.isLoop ? .orange : .white.opacity(0.86))
                                Text("×\(e.count)")
                                    .foregroundColor(e.isLoop ? .red : .cyan)
                            }
                            .font(.system(size: 7.4, weight: .black, design: .monospaced))
                            .monospacedDigit()
                            .padding(.horizontal, 4)
                            .padding(.vertical, 2)
                            .frame(maxWidth: .infinity)
                            .background(e.isLoop ? Color.orange.opacity(0.18) : Color(red: 0.036, green: 0.048, blue: 0.076))
                            .cornerRadius(4)
                            .overlay(RoundedRectangle(cornerRadius: 4).stroke(e.isLoop ? Color.orange.opacity(0.65) : Color.white.opacity(0.10), lineWidth: 0.7))
                            .lineLimit(1)
                            .minimumScaleFactor(0.72)
                        }
                    }
                }
            } else {
                // Clean informative summary even when AI/Epoch hasn't accumulated ticks yet
                VStack(alignment: .leading, spacing: 3) {
                    Text(model.isAIRunning ? "正在收集狀態熱點與邊轉移統計..." : "尚無熱點統計（啟動 AI 後即時顯示 Top 4 耗時狀態與高頻循環邊）")
                        .font(.system(size: compact ? 8.0 : 8.5))
                        .foregroundColor(.secondary)
                        .lineLimit(2)
                    if scoreboardMonitor.snapshot.available {
                        let sb = scoreboardMonitor.snapshot
                        HStack(spacing: 5) {
                            Text(String(format: "E#%d S:%.0f", sb.epochId, sb.scoreS)).foregroundColor(.cyan)
                            Text("💰\(sb.sellsCount)").foregroundColor(.green)
                            Text("🚗\(sb.stealsCount)").foregroundColor(.yellow)
                            Text("📍\(sb.gpsCount)").foregroundColor(.mint)
                        }
                        .font(.system(size: 8.0, weight: .bold, design: .monospaced))
                        .monospacedDigit()
                    }
                }
                .padding(5)
                .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
                .background(Color(red: 0.036, green: 0.048, blue: 0.076))
                .cornerRadius(5)
            }

            Spacer(minLength: 0)

            // Compact Footer Counters Strip
            HStack(spacing: 4) {
                counterPill("✓\(completedCnt)", tint: .mint)
                counterPill(loopActive ? "🔴LOOP" : "循環0", tint: loopActive ? .red : .secondary)
                counterPill("WD:\(wdCount)", tint: wdCount > 0 ? .red : .green)
                Spacer(minLength: 1)
                counterPill(percBadge, tint: percTint)
            }
        }
        .padding(compact ? 5.5 : 6.5)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .background(Color(red: 0.062, green: 0.084, blue: 0.132))
        .cornerRadius(8)
        .overlay(RoundedRectangle(cornerRadius: 8).stroke(loopActive ? Color.red.opacity(0.60) : Color.orange.opacity(0.28), lineWidth: 0.9))
    }

    private func counterPill(_ text: String, tint: Color) -> some View {
        Text(text)
            .font(.system(size: 7.4, weight: .black, design: .monospaced))
            .monospacedDigit()
            .padding(.horizontal, 4.5)
            .padding(.vertical, 1.5)
            .background(tint.opacity(0.16))
            .foregroundColor(tint)
            .cornerRadius(3.5)
            .lineLimit(1)
    }

    private func hfsmAccentColor(_ hfsm: V3HFSMState) -> Color {
        if hfsm.isInterrupt { return .red }
        switch hfsm.phase {
        case 1: return .cyan
        case 2: return .yellow
        case 3: return .orange
        case 4: return .purple
        case 5: return .mint
        case 6: return .green
        default: return .cyan
        }
    }

    private func bottomCausalMissionCard(
        meaning: V3CausalMeaningSnapshot,
        activeStack: [String],
        out: V3PipelineOutput,
        plan: V3S2PlanSnapshot,
        lockedTarget: V3BEVLockedTarget,
        hfsm: V3HFSMState?,
        compact: Bool = false
    ) -> some View {
        let effectiveHFSM = hfsm ?? model.minimalFSM.latestHFSM
        let activeCode = effectiveHFSM?.code ?? ""
        let contractNode = activeCode.isEmpty ? nil : V3HFSMCatalog.node(for: activeCode)
        let callStackBreadcrumb: String = {
            if let cs = effectiveHFSM?.callStack, !cs.isEmpty {
                let retSuffix = (effectiveHFSM?.returnTo).flatMap { $0.isEmpty ? nil : " → 返 \($0)" } ?? ""
                return cs.joined(separator: " › ") + retSuffix
            }
            if !activeStack.isEmpty {
                return activeStack.joined(separator: " › ")
            }
            return out.fsmOverride.isEmpty ? "IDLE" : out.fsmOverride
        }()
        let recentTrans = Array(model.minimalFSM.hfsmHistory.suffix(5).reversed())

        return VStack(alignment: .leading, spacing: compact ? 3.5 : 4.5) {
            // Header: Title + Active Sub-State Pill + Call Stack + LOOP_ALERT + 35-Node & Call-Graph buttons
            HStack(spacing: 4) {
                Text(compact ? "🧠 HFSM 狀態機" : "🧠 AI 意圖 & 即時狀態機")
                    .font(.system(size: compact ? 9.4 : 9.9, weight: .bold))
                    .foregroundColor(meaning.accentColor)
                    .lineLimit(1)
                if let hfsm = effectiveHFSM {
                    let hCol = hfsmAccentColor(hfsm)
                    let dirArrow: String = {
                        if hfsm.isInterrupt { return "⚡" }
                        if hfsm.transition == "retreat" { return "↩" }
                        if hfsm.transition == "advance" { return "↗" }
                        return ""
                    }()
                    Button {
                        isHFSMFlowSheetOpen = true
                    } label: {
                        Text("\(dirArrow)\(hfsm.displayBadgeText)")
                            .font(.system(size: 7.7, weight: .black, design: .monospaced))
                            .padding(.horizontal, 4.5)
                            .padding(.vertical, 1)
                            .background(hCol.opacity(hfsm.isInterrupt ? 0.34 : 0.24))
                            .foregroundColor(hfsm.isInterrupt ? .white : hCol)
                            .cornerRadius(3.5)
                            .overlay(RoundedRectangle(cornerRadius: 3.5).stroke(hCol.opacity(0.75), lineWidth: 0.7))
                            .lineLimit(1)
                            .minimumScaleFactor(0.72)
                    }
                    .buttonStyle(.plain)
                    .help("點擊開啟 35 節點即時互動流程圖")
                    if let la = hfsm.loopAlert, la.active {
                        Text("🔴LOOP \(la.pattern)×\(la.count)")
                            .font(.system(size: 7.4, weight: .black, design: .monospaced))
                            .padding(.horizontal, 4)
                            .padding(.vertical, 1)
                            .background(Color.red.opacity(0.36))
                            .foregroundColor(.white)
                            .cornerRadius(3.5)
                            .lineLimit(1)
                    }
                } else {
                    Text(meaning.categoryBadgeZh)
                        .font(.system(size: 7.5, weight: .black))
                        .padding(.horizontal, 4)
                        .padding(.vertical, 1)
                        .background(meaning.accentColor.opacity(0.20))
                        .foregroundColor(meaning.accentColor)
                        .cornerRadius(3.5)
                        .lineLimit(1)
                }
                Spacer(minLength: 2)
                Button {
                    isHFSMFlowSheetOpen = true
                } label: {
                    Text("🧭35節點")
                        .font(.system(size: 7.8, weight: .bold))
                }
                .buttonStyle(.bordered)
                .tint(.mint)
                .controlSize(.mini)
                Button {
                    isFullWindowCallGraphOpen = true
                } label: {
                    Text("呼叫圖")
                        .font(.system(size: 7.8, weight: .bold))
                }
                .buttonStyle(.bordered)
                .tint(.cyan)
                .controlSize(.mini)
            }

            // Active Intent Headline + Call Stack Breadcrumb
            HStack(spacing: 5) {
                Text(meaning.headlineZh)
                    .font(.system(size: compact ? 9.5 : 10.2, weight: .bold))
                    .foregroundColor(.white)
                    .lineLimit(1)
                    .truncationMode(.tail)
                Spacer(minLength: 2)
                Text("📚 \(callStackBreadcrumb)")
                    .font(.system(size: 7.6, weight: .bold, design: .monospaced))
                    .foregroundColor(.cyan)
                    .lineLimit(1)
                    .truncationMode(.middle)
            }
            .padding(.horizontal, 5.5)
            .padding(.vertical, 3)
            .background(Color(red: 0.036, green: 0.048, blue: 0.076))
            .cornerRadius(4.5)

            // Compact 6-Stage Progress Bar (1..6)
            missionChainRow(plan: plan, hfsm: effectiveHFSM)

            // Inline 4-Step Contract Strip (`偵測 | ↩ 退路 | → 前進`)
            if let node = contractNode {
                HStack(spacing: 4) {
                    inlineContractTile(tag: "偵測", text: node.detect, tint: .cyan)
                    inlineContractTile(tag: "↩退路", text: node.retreat, tint: .orange)
                    inlineContractTile(tag: "→前進", text: node.advance, tint: .mint)
                }
            } else {
                Text(meaning.sublineZh)
                    .font(.system(size: compact ? 8.1 : 8.6))
                    .foregroundColor(.white.opacity(0.74))
                    .lineLimit(2)
                    .padding(.horizontal, 5)
                    .padding(.vertical, 3)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(Color(red: 0.036, green: 0.048, blue: 0.076))
                    .cornerRadius(4.5)
            }

            // Inline Last 4-5 Transitions Compact Trace
            HStack(spacing: 3.5) {
                Text("📜轉移:")
                    .font(.system(size: 7.4, weight: .bold))
                    .foregroundColor(.secondary)
                    .lineLimit(1)
                if recentTrans.isEmpty {
                    Text(lockedTarget.active
                         ? String(format: "鎖定目標 %@ %.1fm · 等待狀態機推進", lockedTarget.label.isEmpty ? lockedTarget.kind : lockedTarget.label, hypot(lockedTarget.fwdM, lockedTarget.latM))
                         : "尚無近期切換（啟動 AI 後即時顯示最近 5 步）")
                        .font(.system(size: 7.5, design: .monospaced))
                        .foregroundColor(.secondary)
                        .lineLimit(1)
                } else {
                    ForEach(Array(recentTrans.enumerated()), id: \.offset) { _, tr in
                        let isRet = tr.transition.lowercased() == "retreat"
                        let isInt = tr.transition.lowercased() == "interrupt"
                        let col: Color = isInt ? .orange : (isRet ? .red : .mint)
                        let arrow = tr.from.isEmpty ? tr.to : "\(tr.from)\(isRet ? "↩" : (isInt ? "⚡" : "→"))\(tr.to)"
                        Text(arrow)
                            .font(.system(size: 7.4, weight: .black, design: .monospaced))
                            .padding(.horizontal, 4)
                            .padding(.vertical, 1.5)
                            .background(col.opacity(0.18))
                            .foregroundColor(col)
                            .cornerRadius(3.5)
                            .lineLimit(1)
                            .minimumScaleFactor(0.75)
                    }
                }
                Spacer(minLength: 0)
            }

            Spacer(minLength: 0)
        }
        .padding(compact ? 5.5 : 6.5)
        .background(Color(red: 0.062, green: 0.084, blue: 0.132))
        .cornerRadius(8)
        .overlay(RoundedRectangle(cornerRadius: 8).stroke(meaning.accentColor.opacity(0.32), lineWidth: 0.9))
    }

    private func inlineContractTile(tag: String, text: String, tint: Color) -> some View {
        VStack(alignment: .leading, spacing: 1) {
            Text(tag)
                .font(.system(size: 7.1, weight: .black))
                .foregroundColor(tint)
            Text(text)
                .font(.system(size: 7.4))
                .foregroundColor(.white.opacity(0.82))
                .lineLimit(2)
                .truncationMode(.tail)
        }
        .padding(.horizontal, 4.5)
        .padding(.vertical, 2.5)
        .frame(maxWidth: .infinity, alignment: .topLeading)
        .background(Color(red: 0.036, green: 0.048, blue: 0.076))
        .cornerRadius(4)
        .overlay(RoundedRectangle(cornerRadius: 4).stroke(tint.opacity(0.24), lineWidth: 0.6))
    }

    private func missionChainRow(plan: V3S2PlanSnapshot, hfsm: V3HFSMState?) -> some View {
        let isInterrupt = hfsm?.isInterrupt ?? false
        let effectiveActiveIndex: Int = {
            if let phase = hfsm?.phase, phase >= 1, phase <= plan.chain.count {
                return phase - 1
            }
            return max(0, min(plan.chain.count - 1, plan.activeIndex))
        }()
        let activeHighlightCol: Color = hfsm.map(hfsmAccentColor) ?? .cyan

        return HStack(spacing: 3) {
            if let hfsm, isInterrupt {
                Text("⚡\(hfsm.code)")
                    .font(.system(size: 7.8, weight: .black, design: .monospaced))
                    .lineLimit(1)
                    .padding(.horizontal, 4.5)
                    .padding(.vertical, 3)
                    .background(Color.red.opacity(0.36))
                    .foregroundColor(.white)
                    .cornerRadius(4)
                    .overlay(RoundedRectangle(cornerRadius: 4).stroke(Color.red, lineWidth: 0.9))
            }
            ForEach(Array(plan.chain.enumerated()), id: \.element.id) { idx, node in
                let isDone = idx < effectiveActiveIndex
                let isActive = idx == effectiveActiveIndex
                let bgCol: Color = isActive
                    ? (isInterrupt ? Color.orange.opacity(0.18) : activeHighlightCol.opacity(0.28))
                    : (isDone ? Color.green.opacity(0.20) : Color.white.opacity(0.05))
                let fgCol: Color = isActive
                    ? (isInterrupt ? .orange : .white)
                    : (isDone ? .mint : .secondary)
                let strokeCol: Color = isActive
                    ? (isInterrupt ? Color.orange.opacity(0.70) : activeHighlightCol)
                    : Color.clear
                let tileText: String = {
                    if isActive, !isInterrupt, let code = hfsm?.code, !code.isEmpty {
                        return "\(node.titleZh) · \(code)"
                    }
                    return node.titleZh
                }()
                Text(tileText)
                    .font(.system(size: 8.0, weight: isActive ? .black : .semibold))
                    .lineLimit(1)
                    .minimumScaleFactor(0.68)
                    .padding(.horizontal, 4)
                    .padding(.vertical, 3)
                    .frame(maxWidth: .infinity)
                    .background(bgCol)
                    .foregroundColor(fgCol)
                    .cornerRadius(4)
                    .overlay(RoundedRectangle(cornerRadius: 4).stroke(strokeCol, lineWidth: 0.9))
            }
        }
    }

    /// Full Engineering Mode xPU Hardware & Per-Model Latency Monitor embedded cleanly inside Cockpit!
    private func cockpitFullXpuMonitorCard(height: CGFloat) -> some View {
        VStack(alignment: .leading, spacing: 0) {
            SystemResourceChartPanelView(
                model: model,
                isExpanded: $cockpitXpuExpanded,
                fixedHeight: max(138, height - 8)
            )
        }
        .padding(4)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .background(Color(red: 0.062, green: 0.084, blue: 0.132))
        .cornerRadius(8)
        .overlay(RoundedRectangle(cornerRadius: 8).stroke(Color.mint.opacity(0.28), lineWidth: 0.9))
    }
}

// MARK: - Mode 1: 🔧 工程模式 (Compact 1/4 PS5 Video + Compact 3D Voxel + Wide Uncrowded Full Engineering Panels)

struct V3EngineeringWorkbenchView<VideoSlot: View>: View {
    @ObservedObject var model: NativePS5StudioModel
    @Binding var isVideoOverlayOn: Bool
    @Binding var isResourceChartExpanded: Bool
    @Binding var isFullWindowCallGraphOpen: Bool
    let videoSlot: () -> VideoSlot

    @State private var engTab: Int = 0 // 0 = ⚙️ 核心與安全, 1 = 🌳 呼叫圖與路線, 2 = 🧪 ROI 註冊 / 覆寫 / 錄影
    @State private var customGoalDraft: String = ""
    @State private var showOnlyLitLamps: Bool = false
    @State private var isHFSMFlowSheetOpen: Bool = false

    var body: some View {
        let out = model.v3Output
        let plan = out.valid ? out.s2 : model.worldModelV3.planner.snapshot()
        let isTakeover = model.isHumanTakingOver || out.humanTakeover
        let stageAudit = model.worldModelV3.planner.stageAuditSnapshot()
        let modelVer = !out.modelVersion.isEmpty ? out.modelVersion : model.worldModelV3.modelVersionTag
        let liveFinalR2 = max(Double(out.r2) / 255.0, Double(model.lastAppliedR2) / 255.0)
        let liveFinalL2 = max(Double(out.l2) / 255.0, Double(model.lastAppliedL2) / 255.0)
        let fsmDict = model.minimalFSM.statusDictionary()

        GeometryReader { geo in
            let leftRailW = max(350, min(460, geo.size.width * 0.34))

            HStack(spacing: 0) {
                // LEFT RAIL: Compact 1/4 Video + Compact 3D Voxel + Perception + xPU Chart
                ScrollView(.vertical, showsIndicators: true) {
                    VStack(alignment: .leading, spacing: 8) {
                        // Compact 1/4 PS5 Video
                        ZStack(alignment: .topLeading) {
                            videoSlot()
                                .aspectRatio(16.0 / 9.0, contentMode: .fit)
                                .frame(maxWidth: .infinity)
                                .background(Color.black)
                                .clipShape(RoundedRectangle(cornerRadius: 7))
                                .overlay(
                                    RoundedRectangle(cornerRadius: 7)
                                        .stroke(Color.white.opacity(0.16), lineWidth: 0.9)
                                )
                            HStack(spacing: 4) {
                                Text("📺 工程 1/4 監看 · \(out.s1.state.displayNameZh)")
                                    .font(.system(size: 8.4, weight: .bold))
                                    .padding(.horizontal, 5)
                                    .padding(.vertical, 2)
                                    .background(Color.black.opacity(0.68))
                                    .foregroundColor(.white)
                                    .cornerRadius(4)
                                Spacer()
                                Button {
                                    isVideoOverlayOn.toggle()
                                } label: {
                                    Text(isVideoOverlayOn ? "🎨 疊加 ON" : "🎨 疊加")
                                        .font(.system(size: 8.2, weight: .bold))
                                        .padding(.horizontal, 5)
                                        .padding(.vertical, 2)
                                        .background(isVideoOverlayOn ? Color.cyan.opacity(0.75) : Color.black.opacity(0.62))
                                        .foregroundColor(isVideoOverlayOn ? .black : .white)
                                        .cornerRadius(4)
                                }
                                .buttonStyle(.plain)
                            }
                            .padding(5)
                        }

                        // Compact 3D/2D/Dual BEV Voxel Card
                        V3BEVOccupancyViewportCard(
                            previewRelay: model.worldModelV3.previewRelay,
                            initialGridFrame: model.worldModelV3.latestBEVGridFrame,
                            bev: out.bev25cm,
                            style: .compact
                        )

                        // Depth + SemSeg + Traj5 Perception Strip
                        V3PerceptionStripView(
                            previewRelay: model.worldModelV3.previewRelay,
                            depthImage: model.worldModelV3.latestDepthPreview,
                            semSegImage: model.worldModelV3.latestSemSegPreview,
                            s1: out.s1,
                            traj5: out.s0.traj5
                        )

                        // Hardware xPU Time-Series Chart
                        SystemResourceChartPanelView(
                            model: model,
                            isExpanded: $isResourceChartExpanded,
                            fixedHeight: 168
                        )
                    }
                    .padding(8)
                }
                .frame(width: leftRailW)
                .background(Color(red: 0.048, green: 0.064, blue: 0.102))

                Divider().background(Color.white.opacity(0.12))

                // RIGHT WORKBENCH: Wide, Uncrowded Full Engineering Panels
                VStack(spacing: 0) {
                    HStack(spacing: 8) {
                        ZeroLeakSegmentedPicker(
                            selection: $engTab,
                            options: [
                                .init(value: 0, label: "⚙️ 核心與安全"),
                                .init(value: 1, label: "🌳 呼叫圖與路線"),
                                .init(value: 2, label: "🧪 ROI 註冊 / 覆寫 / 錄影")
                            ],
                            accent: .cyan,
                            fontSize: 10.2,
                            verticalPadding: 3.5
                        )
                        .frame(maxWidth: 440)

                        Spacer(minLength: 4)

                        Button {
                            isHFSMFlowSheetOpen = true
                        } label: {
                            Text("🧭 狀態流程圖")
                                .font(.system(size: 10, weight: .bold))
                        }
                        .buttonStyle(.borderedProminent)
                        .tint(.mint)
                        .controlSize(.small)

                        Button {
                            withAnimation(.easeInOut(duration: 0.16)) {
                                isFullWindowCallGraphOpen = true
                            }
                        } label: {
                            Text("🔍 全畫面呼叫圖")
                                .font(.system(size: 10, weight: .bold))
                        }
                        .buttonStyle(.borderedProminent)
                        .tint(.cyan)
                        .controlSize(.small)
                    }
                    .padding(.horizontal, 10)
                    .padding(.top, 8)
                    .padding(.bottom, 5)
                    .background(Color(red: 0.052, green: 0.070, blue: 0.112))

                    V3LiveXPUStripView(model: model, out: out)
                        .padding(.horizontal, 10)
                        .padding(.bottom, 6)
                        .background(Color(red: 0.052, green: 0.070, blue: 0.112))

                    Divider().background(Color.white.opacity(0.10))

                    ScrollView(.vertical, showsIndicators: true) {
                        VStack(alignment: .leading, spacing: 10) {
                            if engTab == 0 {
                                V3HeaderHardwareBar(
                                    modelVersionTag: modelVer,
                                    isV3Model: model.worldModelV3.isV3ModelLoaded,
                                    isLoaded: model.worldModelV3.isLoaded,
                                    isLoading: model.worldModelV3.isLoading || model.isSwitchingWorldModelEngine,
                                    loadError: model.worldModelV3.loadError,
                                    computeUnitsLabel: model.worldModelV3.computeUnitsLabel,
                                    enginePreference: model.worldModelEnginePreference,
                                    activeEngine: model.activeWorldModelEngine,
                                    v4Available: model.v4ModelAvailable,
                                    v4B3Available: model.v4B3ModelAvailable,
                                    v5Available: model.v5ModelAvailable,
                                    latentSpaceId: model.activeLatentSpaceId,
                                    fallbackReason: model.worldModelFallbackReason,
                                    audioInputEnabled: model.worldModelV3.wmExpectsAudioFeat8,
                                    s0: out.s0,
                                    visionMs: out.s1.visionMs,
                                    wmMs: out.s0.wmMs,
                                    totalAneMs: out.totalAneMs,
                                    actualFPS: model.computeProfiler.blockStat("v3_wm").hz,
                                    streamFPS: model.streamFPS,
                                    s1State: out.s1.state,
                                    motionEma: out.s1.motionEma,
                                    flowMagMean: out.s0.flowMagMean,
                                    finalR2: liveFinalR2,
                                    finalL2: liveFinalL2,
                                    egoSpeed: out.s0.egoSpeed,
                                    closingRateC: out.s0.closingRateC,
                                    stageRegressionCount: stageAudit.regressionCount,
                                    isAIRunning: model.isAIRunning,
                                    isMapSearchRunning: model.mapSearchState.isRunning,
                                    isVLMAssistInFlight: model.v3VLMAssistInFlight,
                                    isHumanTakeover: isTakeover,
                                    statusText: model.v3StatusText,
                                    onSelectEngine: { pref in
                                        model.setWorldModelEngine(pref)
                                    }
                                )

                                HStack(alignment: .top, spacing: 8) {
                                    V3PS5SandboxLeaseBoardCard(
                                        model: model,
                                        isHumanTakeover: isTakeover
                                    )
                                    .frame(maxWidth: .infinity)

                                    V3AICausalDecisionBanner(
                                        model: model,
                                        out: out,
                                        isHumanTakeover: isTakeover
                                    )
                                    .frame(maxWidth: .infinity)
                                }

                                HStack(alignment: .top, spacing: 8) {
                                    V3Top3VerticalS1Card(
                                        s1: out.s1,
                                        needsVLMMenuAssist: out.needsVLMMenuAssist
                                    )
                                    .frame(maxWidth: .infinity)

                                    V3CompactS0SafetyCard(
                                        out: out,
                                        minimalFSMStatus: fsmDict,
                                        isHumanTakeover: isTakeover,
                                        finalR2: liveFinalR2,
                                        finalL2: liveFinalL2
                                    )
                                    .frame(maxWidth: .infinity)
                                }

                                V3LiveSFDecisionAndCorridorSummaryCard(
                                    model: model,
                                    out: out,
                                    isHumanTakeover: isTakeover,
                                    onOpenCallGraphTab: {
                                        withAnimation(.easeInOut(duration: 0.16)) { engTab = 1 }
                                    },
                                    onOpenFullScreenCallGraph: {
                                        withAnimation(.easeInOut(duration: 0.16)) { isFullWindowCallGraphOpen = true }
                                    }
                                )

                                V3LiveVitalityScoreCard(
                                    snapshot: model.v3LiveVitality,
                                    isHumanTakeover: isTakeover
                                )
                            } else if engTab == 1 {
                                V3UnifiedRoadmapAndPerceptionCard(
                                    modelVersionTag: modelVer,
                                    plan: plan,
                                    out: out,
                                    stageRegressionCount: stageAudit.regressionCount,
                                    minimalFSMStatus: fsmDict,
                                    isHumanTakeover: isTakeover,
                                    customGoalDraft: $customGoalDraft,
                                    onlyLitFilter: $showOnlyLitLamps,
                                    onSelectGoal: { goal in
                                        model.setV3Goal(goal)
                                    }
                                )

                                V3MinimalFSMCallGraphCard(
                                    model: model,
                                    out: out,
                                    isHumanTakeover: isTakeover,
                                    onlyLitFilter: showOnlyLitLamps,
                                    onOpenFullScreenDebug: {
                                        withAnimation(.easeInOut(duration: 0.16)) {
                                            isFullWindowCallGraphOpen = true
                                        }
                                    }
                                )
                            } else {
                                // Native GPU Event ROI Feature Registry + Live cv.match + Rule/VLM Overrides + Rollout Recorder
                                V3GPUFeatureRegistryCard(model: model, compact: false)

                                V3CardContainer(accent: .mint.opacity(0.55)) {
                                    V3LiveCVMatchHitCard(
                                        minimalFSMStatus: fsmDict,
                                        lastTag: out.fsmOverride
                                    )
                                }

                                V3CardContainer(accent: .purple.opacity(0.55)) {
                                    V3StatusIndicatorsBar(
                                        v3: out.v3,
                                        k1k5: model.worldModelV3.latestWatchdogK1K5,
                                        stageRegressionCount: stageAudit.regressionCount,
                                        liveInferenceFPS: model.worldModelV3.liveInferenceFPS,
                                        pausePhase: model.v3PausePlanPhase,
                                        invertCameraPitchY: $model.v3InvertCameraPitchY,
                                        vlmAssistEnabled: $model.v3VLMAssistEnabled,
                                        vlmMapAndSellOnly: $model.v3VLMMapAndSellOnly,
                                        intentStageLockEnabled: $model.v3IntentStageLockEnabled
                                    )
                                }

                                V3RolloutRecorderCard(
                                    isRecording: model.isV3RolloutRecording,
                                    recordedFrames: model.worldModelV3.recorder.currentFrameCount,
                                    humanTakeoverFrames: model.worldModelV3.recorder.currentHumanTakeoverFrames,
                                    lowConfFrames: model.worldModelV3.recorder.currentLowConfFrames,
                                    safetyBrakeFrames: model.worldModelV3.recorder.currentSafetyBrakeFrames,
                                    liveRewardProxy: out.rewardProxy,
                                    lastRunPath: model.worldModelV3.lastRolloutSummary?.folderPath ?? "",
                                    lastSummary: model.worldModelV3.lastRolloutSummary,
                                    onToggleRecording: {
                                        model.toggleV3RolloutRecording()
                                    }
                                )

                                V3VLMAndLLMOutputCard(
                                    model: model,
                                    needsVLMMenuAssist: out.needsVLMMenuAssist
                                )
                            }
                        }
                        .padding(10)
                    }
                }
                .frame(maxWidth: .infinity)
                .background(Color(red: 0.043, green: 0.059, blue: 0.090))
            }
        }
        .background(Color(red: 0.043, green: 0.059, blue: 0.090))
        .sheet(isPresented: $isHFSMFlowSheetOpen) {
            V3HFSMFlowGraphSheetView(model: model, isPresented: $isHFSMFlowSheetOpen)
        }
    }
}

// MARK: - BEV V3.8m (#2828/#2831): Native Live 23-Sub-State HFSM Interactive Flow-Graph Sheet (0% Metal GPU)

private struct V3HFSMNodeSpec: Identifiable {
    let code: String
    let phase: Int // 1..6, 0 = INT
    let name: String
    let short: String
    let detect: String
    let retreat: String
    let emit: String
    let advance: String
    let advTargets: [(to: String, why: String)]
    let retTargets: [(to: String, why: String)]
    var id: String { code }
}

private enum V3HFSMCatalog {
    static let stageTitles: [(phase: Int, title: String)] = [
        (1, "1. 找車"),
        (2, "2. 貼近車門"),
        (3, "3. 搶車/勾鎖 🔒"),
        (4, "4. 開圖設點"),
        (5, "5. 敢開赴店"),
        (6, "6. 噴漆賣車")
    ]

    static let allNodes: [V3HFSMNodeSpec] = [
        // Global Interrupts (phase 0)
        V3HFSMNodeSpec(code: "INT-1", phase: 0, name: "落水逃生", short: "swim_to_shore / 棄淹車",
                       detect: "GPU physInWater=true（經 dryLandNotWater OR 嚴格防誤判，僅真海洋/水域觸發）。",
                       retreat: "車已淹毀 → 立即按 △ 棄車浮出水面。",
                       emit: "朝向小地圖陸地最高信心方向游回岸邊並登岸。",
                       advance: "上岸後 physInWater=false → 回到 1b 重新找車。",
                       advTargets: [("1b", "登岸重找車")], retTargets: []),
        V3HFSMNodeSpec(code: "INT-2", phase: 0, name: "警追/投降即逃", short: "evade_police_sf",
                       detect: "OCR 偵測通緝/投降/拘捕警告或警笛音訊事件。",
                       retreat: "若在地面被逼近 → 急跑遠離警員回到 1b。",
                       emit: "車內全油門沿開闊幹道拉開甩警，不原地停車投降。",
                       advance: "脫離警追安全 → 依所在位置恢復 5a 赴店或 1b 找車。",
                       advTargets: [("5a", "車內續赴店"), ("1b", "步行重找")], retTargets: []),
        V3HFSMNodeSpec(code: "INT-3", phase: 0, name: "扭打 □ 掙脫", short: "qte_mash_square",
                       detect: "in_combat 或 OCR 出現「連按 □ 掙脫」/ NPC 拖人。",
                       retreat: "落回地面且敵人在旁 → 跑離退回 1b 找別台車。",
                       emit: "8.7 Hz 穩定連按 □ 掙脫（含 K5 冷卻保護）。",
                       advance: "掙脫並坐穩車內 → 立即切入 4a 開離原車主。",
                       advTargets: [("4a", "坐穩衝離"), ("1b", "脫離重找")], retTargets: []),
        V3HFSMNodeSpec(code: "INT-4", phase: 0, name: "硬底線防卡自癒", short: "系統/存檔頁保護",
                       detect: "偵測誤開手機/儲存遊戲/載入畫面（鐵律 #3 嚴守禁存）或 K2/K5 硬底線保護。",
                       retreat: "無（立即退出異常畫面並恢復可控實機）。",
                       emit: "按 ○ 退出非目標系統頁，絕不觸碰任何存檔列，觸發自癒回位。",
                       advance: "回到實機畫面 → 依入座狀態切回 5a 或 1b。",
                       advTargets: [("5a", "車內續開"), ("1b", "步行續找")], retTargets: []),

        // Stage 1
        V3HFSMNodeSpec(code: "1a", phase: 1, name: "喚回記憶車", short: "查 5 格路過記憶",
                       detect: "GPU 確認 physSeatedInCar=false；檢查 60s 內路過的可賣車記憶。",
                       retreat: "記憶為空、超距或車已消失 → 退至 1b 環視掃描。",
                       emit: "原地轉身 180° 對準記憶車航位方向。",
                       advance: "視野重新抓到記憶車且可達 → 前進 2a 視角對準。",
                       advTargets: [("2a", "找到記憶車")], retTargets: [("1b", "無記憶車")]),
        V3HFSMNodeSpec(code: "1b", phase: 1, name: "環視掃描", short: "水平轉 R 找車",
                       detect: "ML 車輛框＋GPU 水平修正；過濾紅 SUV、聯結車與 30s 黑名單。",
                       retreat: "轉滿一圈仍無可賣車 → 轉 1d 沿路換區探索。",
                       emit: "平穩水平轉動 R 搖桿掃描周圍車流與停車格。",
                       advance: "視野出現 ≥1 台候選車 → 前進 1c 確認擇優。",
                       advTargets: [("1c", "掃到候選車")], retTargets: [("1d", "周圍無車")]),
        V3HFSMNodeSpec(code: "1c", phase: 1, name: "候選確認擇優", short: "驗車型·挑最優",
                       detect: "比對候選車型（排除貨車/摩托/自有紅SUV）、距離與 BEV 通道。",
                       retreat: "候選車全不可達或黑名單 → 退至 1d 換區探索。",
                       emit: "鎖定最近且通道暢通的目標車 3D 世界座標。",
                       advance: "目標鎖定完成 → 前進 2a 視角對準目標車。",
                       advTargets: [("2a", "鎖定最佳車")], retTargets: [("1d", "皆不可達")]),
        V3HFSMNodeSpec(code: "1d", phase: 1, name: "沿路換區探索", short: "跑往開闊路口",
                       detect: "GPU physMoving 驗證前進；第 1 幀發現可賣轎車立刻打斷探索！",
                       retreat: "跑到定點仍沒車 → 退回 1b 再次環視掃描。",
                       emit: "鎖定開闊馬路定點跑步前進；遇柱 0.7s 橫移繞過。",
                       advance: "第 1 幀看到可賣車立刻打斷 → 前進 1c 確認擇優。",
                       advTargets: [("1c", "發現真車打斷")], retTargets: [("1b", "到點再環視")]),

        // Stage 2
        V3HFSMNodeSpec(code: "2a", phase: 2, name: "視角對準車", short: "調鏡頭看目標",
                       detect: "目標車 2D 中心 cx 偏移（|cx-0.5|>0.22）；BEV 鎖定相對座標。",
                       retreat: "目標車開走或完全丟失 → 退回 1b 重新環視找車。",
                       emit: "調整 R 搖桿拉正目標車並邁步前進。",
                       advance: "目標穩定落在中央視野 → 前進 2b 邊走邊測距逼近。",
                       advTargets: [("2b", "鏡頭對準")], retTargets: [("1b", "目標消失")]),
        V3HFSMNodeSpec(code: "2b", phase: 2, name: "測距逼近不遠離", short: "3訊號閉環逼近",
                       detect: "每 0.5s 查 3 訊號：BEV 距離縮 / 車框大 / 深度近＋小地圖位移。",
                       retreat: "3s 沒靠近切繞路；5.5s 仍走不到或紅 SUV → 黑名單退回 1b。",
                       emit: "直奔目標車（不遠離），卡柱 0.7s 橫移繞過。",
                       advance: "距離 ≤2.2m 或亮門鎖提示 → 前進 2c 貼門轉身。",
                       advTargets: [("2c", "≤2.2m 到位")], retTargets: [("1b", "5.5s走不到")]),
        V3HFSMNodeSpec(code: "2c", phase: 2, name: "轉身貼門到位", short: "面向門準備按△",
                       detect: "確認距離 ≤2.2m 或 qteCls=1（門鎖提示）且非拒收車型。",
                       retreat: "車開走或拒收車型 → 黑名單退回 1b。",
                       emit: "面向車門站定並保證移交 3a 至少按 1 次真 △。",
                       advance: "貼門條件滿足 → 前進 3a 按 △ 觸發上車。",
                       advTargets: [("3a", "貼門就緒")], retTargets: [("1b", "目標失效")]),

        // Stage 3
        V3HFSMNodeSpec(code: "3a", phase: 3, name: "按 △ 觸發上車", short: "分流：搶車/勾鎖",
                       detect: "送出實機 △ 後偵測回饋：直接開門 / (R) 鎖環 / 車主扭打 (□)。",
                       retreat: "完全無反應或異常卡住 → 退入 3f 強制清理回 1b。",
                       emit: "送出 △ 上車鍵（不因 0.2s YOLO 閃爍跳過），鎖進唯一分支。",
                       advance: "沒鎖/拉駕駛 → 3b；上鎖出環 → 3c；遭反抗 → 3e。",
                       advTargets: [("3b", "開門/搶車"), ("3c", "上鎖出(R)環"), ("3e", "車主反抗□")], retTargets: [("3f", "按△無反應")]),
        V3HFSMNodeSpec(code: "3b", phase: 3, name: "搶車／進艙入座", short: "確認 GPU 入座",
                       detect: "GPU physSeatedInCar（含 egoCarCoverage≥0.50 防閃爍）與 physEngineActive。",
                       retreat: "遭拉出扭打 → 轉 3e；始終未入座 → 3f 清理回 1b。",
                       emit: "等待坐穩駕駛座（不盲目亂轉 R 鏡頭）。",
                       advance: "已入座且引擎著 → 前進 4a；入座死引擎 → 轉 3d 點火。",
                       advTargets: [("4a", "入座可開"), ("3d", "死引擎點火")], retTargets: [("3e", "被拉出扭打"), ("3f", "未入座失敗")]),
        V3HFSMNodeSpec(code: "3c", phase: 3, name: "硬鎖勾車鎖 🔒", short: "v231b 跑滿(R)環",
                       detect: "qteCls=1/2 或 (R) 環亮起即硬鎖；鏡頭狂轉 ≥0.65s 才中止。",
                       retreat: "完整週期逾時／失敗 → 唯一退路 3f（強制回 1b，禁回 2）。",
                       emit: "等環 ≥2.6s，120°/s 粗掃 → 32°/s 精調鎖住甜蜜點填滿圓環。",
                       advance: "圓環填滿開鎖進車 → 前進 3b 確認入座。",
                       advTargets: [("3b", "解鎖開門")], retTargets: [("3f", "勾鎖失敗")]),
        V3HFSMNodeSpec(code: "3d", phase: 3, name: "艙內 (R) 點火", short: "破窗後掃點火環",
                       detect: "GPU physSeatedInCar=true 且 physEngineActive=false；豁免 -39° 俯視。",
                       retreat: "點火逾時 2 次仍無反應 → 3f / △ 棄車回 1b。",
                       emit: "執行 (R) 點火環掃描與鎖定峰值發動引擎。",
                       advance: "引擎發動 → 前進 4a 開離現場。",
                       advTargets: [("4a", "引擎發動")], retTargets: [("3f", "點火失敗")]),
        V3HFSMNodeSpec(code: "3e", phase: 3, name: "搶車 □ QTE 掙脫", short: "8.7Hz 連按 □",
                       detect: "偵測 in_combat 或 OCR「連按 □ 掙脫」；GPU 判斷車內/車外。",
                       retreat: "掙脫後落回地面 → 逃離拉開退回 1b 找別台車。",
                       emit: "8.7 Hz 節奏連按 □ 掙脫（含 K5 冷卻保護）。",
                       advance: "掙脫成功且已入座 → 立刻前進 4a 衝離原車主。",
                       advTargets: [("4a", "掙脫坐穩")], retTargets: [("1b", "下車逃離")]),
        V3HFSMNodeSpec(code: "3f", phase: 3, name: "失敗清理 → 回 1", short: "○取消+黑名單30s",
                       detect: "檢查鎖具畫面是否殘留；記錄失敗車世界座標。",
                       retreat: "無（Stage 3 唯一強制清理回 1 通道）。",
                       emit: "○ 取消鎖具（僅開鎖後）→ 黑名單 30s → 拉開走遠 1.2s。",
                       advance: "清理完畢 → 強制回到 1b 找新車（禁回 2）。",
                       advTargets: [("1b", "強制回找新車")], retTargets: []),

        // Stage 4
        V3HFSMNodeSpec(code: "4a", phase: 4, name: "開離原車主", short: "r2=0.42~0.65衝離",
                       detect: "GPU physSeatedInCar=true、physMoving、physBestOpenSteer。",
                       retreat: "死引擎原地不動 → 退 3d 點火；遭拉下車 → 退 1b。",
                       emit: "pos:bold_steal_getaway 果斷踩油門拉開現場 1–2s。",
                       advance: "已拉開安全車距 → 前進 4b 開暫停選單。",
                       advTargets: [("4b", "脫離原車主")], retTargets: [("3d", "死引擎"), ("1b", "被拖下車")]),
        V3HFSMNodeSpec(code: "4b", phase: 4, name: "開暫停選單→地圖", short: "OPTIONS→第0列✕",
                       detect: "s1=menu、OCR 確認「地圖」；硬守鐵律 #3 禁入儲存/載入。",
                       retreat: "誤入儲存/載入或手機 → 按 ○ 退出退回 4a 重試。",
                       emit: "等 0.36s 確認選中「地圖」後按 ✕ 進地圖頁。",
                       advance: "畫面切為地圖（s1=map）→ 前進 4c 讀車卡驗可賣。",
                       advTargets: [("4c", "進入地圖頁")], retTargets: [("4a", "誤選單退出")]),
        V3HFSMNodeSpec(code: "4c", phase: 4, name: "讀車卡驗可賣", short: "鐵律 #1 確認售價",
                       detect: "讀取地圖右上角車輛資訊卡 OCR（出售價值 $X / 有興趣 vs 沒興趣）。",
                       retreat: "顯示「沒有興趣」或不可賣車 → 關圖 △ 棄車退回 1b。",
                       emit: "標記 liveConfirmedSellableCar=true，防重複開圖。",
                       advance: "確認為可賣車 → 前進 4d 游標鎖噴漆店。",
                       advTargets: [("4d", "確認可賣")], retTargets: [("1b", "拒收棄車")]),
        V3HFSMNodeSpec(code: "4d", phase: 4, name: "游標鎖噴漆店設點", short: "找最近噴漆店按✕",
                       detect: "展開左側清單比對高亮列 OCR「給點顏色噴漆店」。",
                       retreat: "清單錯位或退回選單 → 退回 4b 重新進地圖。",
                       emit: "移動游標至最近噴漆店並按 ✕ 設下藍線 GPS 導航。",
                       advance: "偵測到「移除目的地 ✕」→ 前進 4e 關閉地圖。",
                       advTargets: [("4e", "GPS設點完成")], retTargets: [("4b", "選單錯位")]),
        V3HFSMNodeSpec(code: "4e", phase: 4, name: "關圖回到駕駛", short: "收地圖驗證藍線",
                       detect: "s1 回歸 in_vehicle、GPU 0.45s 過場保護防抖動。",
                       retreat: "退回後發現人已在車外 → 退回 1b 找車。",
                       emit: "按 OPTIONS/○ 乾淨關閉地圖回到實機駕駛。",
                       advance: "GPU physSeatedInCar=true → 前進 5a 馬路巡航。",
                       advTargets: [("5a", "上路跟導航")], retTargets: [("1b", "不在車內")]),

        // Stage 5 (10 nodes: 5a, 5b, 5c-0 Diagnostic Router -> 5c-1..5c-6 Escalating Playbooks, 5d)
        V3HFSMNodeSpec(code: "5a", phase: 5, name: "馬路巡航(連續控制)", short: "0.34~0.68 敢開繞車",
                       detect: "GPU physMoving / physSpeedMps / physBestOpenSteer / physBestClearM。",
                       retreat: "physStuckPushing 1.1s → Push 5c-0 診斷脫困；死引擎 4.5s → 退 5d。",
                       emit: "方向=0.60導航+0.40開闊；油門隨淨空與前車連續滑動 0.34↔0.68。",
                       advance: "進入噴漆店 ≤20m（destInMinimap）→ 前進 6a 連滾進庫。",
                       advTargets: [("6a", "距噴漆店≤20m")], retTargets: [("5c-0", "物理卡住進診斷"), ("5d", "死引擎4.5s")]),
        V3HFSMNodeSpec(code: "5b", phase: 5, name: "先上馬路", short: "v231c 無視穿牆GPS",
                       detect: "停車場連撞欄杆 ≥2 次觸發；監控 roadFrac≥0.38、clearM≥6m、速≥4m/s。",
                       retreat: "開出過程再度卡住 1.1s → Push 5c-0 診斷升級換招。",
                       emit: "暫將穿欄杆 navSteer 歸零，100% 沿開闊道路出口上大馬路。",
                       advance: "GPU 確認已上開闊馬路穩定 1.5s → 回到 5a 接回藍線導航。",
                       advTargets: [("5a", "已上大馬路")], retTargets: [("5c-0", "出口受阻")]),
        V3HFSMNodeSpec(code: "5c-0", phase: 5, name: "脫困診斷中樞", short: "分類卡況·換招路由",
                       detect: "檢視 1.5s 轉向歷史、側牆 L/R、黃色車輛佔比、四面空曠底盤架空與車身翻滾角。",
                       retreat: "連試 ≥3 招仍無位移或確認死底盤/不可翻正 → 退 5d 棄車回 1b；連撞欄杆 → 轉 5b。",
                       emit: "記錄 triedPlaybooks，挑選未試過的最佳劇本 Push 進入 5c-1..5c-6。",
                       advance: "派發對應脫困劇本（5c-1..5c-6），成功即 Pop 返回 5a。",
                       advTargets: [("5c-1", "擦牆"), ("5c-2", "車陣"), ("5c-3", "內角"), ("5c-4", "三點調頭"), ("5c-5", "卡底盤"), ("5c-6", "翻車")],
                       retTargets: [("5b", "連撞欄杆上路"), ("5d", "3輪失敗棄車")]),
        V3HFSMNodeSpec(code: "5c-1", phase: 5, name: "擦牆滑離", short: "Side-Scrape 反打",
                       detect: "一側貼牆摩擦且前方仍有斜向開口；呼叫來源 5c-0。",
                       retreat: "1.4s 無位移 → 標記已試並 ↩ 退回 5c-0 換招。",
                       emit: "短倒拉開貼牆角度（primReverseClear）→ 朝開闊側反打滑離（primCutSteerArc）。",
                       advance: "GPU 位移 ≥1.5m 且速度 ≥3m/s → 清空已試並 Pop 返回 5a。",
                       advTargets: [("5a", "脫困返航")], retTargets: [("5c-0", "沒效退回換招")]),
        V3HFSMNodeSpec(code: "5c-2", phase: 5, name: "車陣切道", short: "Traffic Box-In",
                       detect: "前後左右被多台車輛包夾（黃色車體主導）；呼叫來源 5c-0。",
                       retreat: "切道受阻無進度 → 標記已試並 ↩ 退回 5c-0 換招。",
                       emit: "往空隙側短倒讓角 → 滿舵切出鄰道空隙超車（不原地頂前車）。",
                       advance: "成功切出車陣且車速恢復 → Pop 返回 5a。",
                       advTargets: [("5a", "切道脫困")], retTargets: [("5c-0", "沒效退回換招")]),
        V3HFSMNodeSpec(code: "5c-3", phase: 5, name: "內角脫鉤", short: "Inside-Corner Clip",
                       detect: "轉彎時車尾/車頭勾住內側轉角柱/花壇（lastSteerDir 同側卡死）。",
                       retreat: "脫鉤失敗 → 標記已試並 ↩ 退回 5c-0 換招。",
                       emit: "同向倒車脫鉤 → 先直推過轉角（primStraightPushPastCorner）再緩轉。",
                       advance: "過角且位移 ≥1.5m → Pop 返回 5a。",
                       advTargets: [("5a", "過角脫困")], retTargets: [("5c-0", "沒效退回換招")]),
        V3HFSMNodeSpec(code: "5c-4", phase: 5, name: "三點調頭", short: "Outside-Wall Understeer",
                       detect: "高速轉彎推頭撞上外側實牆/護欄（E331 c02 牆面頂死型）。",
                       retreat: "單輪三點仍未解套 → 標記已試並 ↩ 退回 5c-0 升級（或轉 5b 先上馬路）。",
                       emit: "單向升級長倒車 1.5→2.2s（l2=0.50, r2=0）→ 反向滿舵前打調頭轉出。",
                       advance: "調頭完成且車速 ≥3m/s → Pop 返回 5a。",
                       advTargets: [("5a", "調頭脫困")], retTargets: [("5c-0", "沒效退回換招")]),
        V3HFSMNodeSpec(code: "5c-5", phase: 5, name: "卡底盤猛搖", short: "Chassis / High-Center",
                       detect: "四面 BEV 開闊但車輪懸空/卡矮墩（R2 推空零位移）。",
                       retreat: "猛搖仍卡死底盤 → 標記已試並 ↩ 退回 5c-0（連敗升級 5d 棄車）。",
                       emit: "執行 primRockChassis：左右滿舵前後節奏猛搖把底盤震離矮墩。",
                       advance: "輪胎重新抓地移動 ≥1.5m → Pop 返回 5a。",
                       advTargets: [("5a", "震離脫困")], retTargets: [("5c-0", "沒效退回換招")]),
        V3HFSMNodeSpec(code: "5c-6", phase: 5, name: "翻車翻正/棄車", short: "Flipped / Rollover",
                       detect: "地平線翻轉或側躺卡死無法行駛。",
                       retreat: "翻正失敗 → 立即 ↩ 退回 5c-0 / 5d 按 △ 棄車重找。",
                       emit: "執行 primRollFlipRecover 左右滿舵搖正；逾時即安全退入棄車。",
                       advance: "翻正恢復四輪著地行駛 → Pop 返回 5a。",
                       advTargets: [("5a", "翻正續開")], retTargets: [("5c-0", "翻正失敗")]),
        V3HFSMNodeSpec(code: "5d", phase: 5, name: "死引擎點火/棄車", short: "4.5s→(R)·棄車回1",
                       detect: "GPU physEngineActive=false 且 physDeadEngineSec≥4.5s，或 5c-0 三輪脫困皆敗。",
                       retreat: "連續 2 次點火失敗、車淹毀或 3 輪脫困皆敗 → △ 棄車退回 1b 找新車。",
                       emit: "呼叫 3d 艙內 (R) 點火並給 2.5s 起步緩衝；不可救即 △ 棄車。",
                       advance: "引擎發動開始移動 → 回到 5a 赴店巡航。",
                       advTargets: [("5a", "點火起步成功")], retTargets: [("1b", "失敗棄車回1")]),

        // Stage 6
        V3HFSMNodeSpec(code: "6a", phase: 6, name: "對準店門連滾進庫", short: "鎖nav方向·r2進庫",
                       detect: "destInMinimap 且距紅燈車庫門 ≤20m；嚴守 navSteer 方向不因街道反轉！",
                       retreat: "車頭卡死門柱 1.1s → Push 5c-0 短倒重新對正。",
                       emit: "停用 R3 回頭看與 5b 改道，鎖定店門方向穩踩 r2 直衝進庫。",
                       advance: "畫面跳出噴漆店選單 → 前進 6b 操作賣車選單。",
                       advTargets: [("6b", "進店觸發選單")], retTargets: [("5c-0", "門柱卡住重對")]),
        V3HFSMNodeSpec(code: "6b", phase: 6, name: "噴漆店選單出售", short: "下按3格→✕出售",
                       detect: "讀取店內選單 OCR（修理 / 重新噴漆 / 登記 / 出售 / 確定）。",
                       retreat: "選單意外關閉仍在車內 → 退回 6a 再進門。",
                       emit: "固定按「下鍵 3 格（出售）→ ✕ 出售 → ✕ 確認」。",
                       advance: "偵測到現金入帳 OCR「已轉交您 $X」→ 前進 6c 結算。",
                       advTargets: [("6c", "現金入帳成交")], retTargets: [("6a", "選單關閉重進")]),
        V3HFSMNodeSpec(code: "6c", phase: 6, name: "成交結算 → 衝雙賣", short: "清記憶回 1 找下車",
                       detect: "人已回到店外步行畫面（physSeatedInCar=false），賣車入帳。",
                       retreat: "無（本輪已完美成交）。",
                       emit: "清空黑名單、車輛記憶與計時器，立刻啟動下一輪。",
                       advance: "直接前進回到 1b 環視找第二台車（衝雙賣）。",
                       advTargets: [("1b", "開始下一台車")], retTargets: [])
    ]

    static func node(for code: String) -> V3HFSMNodeSpec {
        let norm = V3HFSMState.normalizeCode(code)
        return allNodes.first(where: { $0.code.caseInsensitiveCompare(norm) == .orderedSame }) ?? allNodes[5] // 1b default
    }

    static func nodes(forPhase p: Int) -> [V3HFSMNodeSpec] {
        allNodes.filter { $0.phase == p }
    }

    static let stuckPlaybookCodes: [String] = ["5c-1", "5c-2", "5c-3", "5c-4", "5c-5", "5c-6"]
}

private struct V3HFSMFlowGraphSheetView: View {
    @ObservedObject var model: NativePS5StudioModel
    @Binding var isPresented: Bool

    @State private var followLive: Bool = true
    @State private var pinnedCode: String = "1b"

    var body: some View {
        let out = model.v3Output
        let fsm = model.minimalFSM.statusDictionary()
        let isLiveActive = model.isAIRunning || (fsm["active"] as? Bool) == true
        let liveHFSM: V3HFSMState? = isLiveActive
            ? (out.hfsm ?? model.minimalFSM.latestHFSM ?? V3HFSMState.parse(from: fsm["hfsm"]))
            : (model.minimalFSM.latestHFSM ?? V3HFSMState.parse(from: fsm["hfsm"]))
        let activeCode = liveHFSM?.code ?? ""
        let completedSet = Set(model.minimalFSM.hfsmCompletedCodes)
        let triedSet = Set(liveHFSM?.triedPlaybooks ?? [])
        let history = model.minimalFSM.hfsmHistory
        let hotspots = model.minimalFSM.hfsmHotspots
        let callStack = liveHFSM?.callStack ?? []
        let returnTo = liveHFSM?.returnTo
        let loopAlert = liveHFSM?.loopAlert
        let inspectedCode = (followLive && !activeCode.isEmpty) ? activeCode : pinnedCode
        let inspected = V3HFSMCatalog.node(for: inspectedCode)
        let activeSpec = activeCode.isEmpty ? inspected : V3HFSMCatalog.node(for: activeCode)
        let nextAdvSet = Set(activeSpec.advTargets.map(\.to))
        let nextRetSet = Set(activeSpec.retTargets.map(\.to))

        VStack(alignment: .leading, spacing: 8) {
            // Top Bar
            HStack(spacing: 8) {
                Text("🧭 偷車賣車深層狀態機即時流程圖（35 節點 · 5c-0 換招脫困 · 熱點追蹤）")
                    .font(.system(size: 13.5, weight: .bold))
                    .foregroundColor(.white)
                if let liveHFSM {
                    let badgeCol: Color = isLiveActive ? (liveHFSM.isInterrupt ? .red : .mint) : .orange
                    let prefix = isLiveActive ? "● LIVE" : "⏸ 上輪終態"
                    Text("\(prefix) \(liveHFSM.displayBadgeText)")
                        .font(.system(size: 10.5, weight: .black, design: .monospaced))
                        .padding(.horizontal, 8)
                        .padding(.vertical, 3)
                        .background(badgeCol.opacity(0.25))
                        .foregroundColor((isLiveActive && liveHFSM.isInterrupt) ? .white : badgeCol)
                        .cornerRadius(5)
                        .overlay(RoundedRectangle(cornerRadius: 5).stroke(badgeCol, lineWidth: 1))
                } else {
                    Text("⚪ 待命中（啟動 AI 後即時亮燈）")
                        .font(.system(size: 10.0, weight: .semibold))
                        .padding(.horizontal, 7)
                        .padding(.vertical, 3)
                        .background(Color.white.opacity(0.08))
                        .foregroundColor(.secondary)
                        .cornerRadius(5)
                }
                Spacer(minLength: 8)
                Button {
                    followLive.toggle()
                    if followLive && !activeCode.isEmpty { pinnedCode = activeCode }
                } label: {
                    Text(followLive ? "📡 跟隨即時狀態: ON" : "📌 手動檢視中（點回跟隨）")
                        .font(.system(size: 10.5, weight: .bold))
                }
                .buttonStyle(.borderedProminent)
                .tint(followLive ? .mint : .orange)
                .controlSize(.small)

                Button("✕ 關閉") {
                    isPresented = false
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
            }

            // Live Call-Stack Breadcrumb + LOOP_ALERT Banner
            HStack(spacing: 8) {
                HStack(spacing: 4) {
                    Text("📚 Call Stack:")
                        .font(.system(size: 9.5, weight: .bold))
                        .foregroundColor(.cyan)
                    if callStack.isEmpty {
                        Text(activeCode.isEmpty ? "—" : activeCode)
                            .font(.system(size: 9.8, weight: .bold, design: .monospaced))
                            .foregroundColor(.white.opacity(0.85))
                    } else {
                        ForEach(Array(callStack.enumerated()), id: \.offset) { idx, c in
                            if idx > 0 {
                                Text("›").font(.system(size: 10, weight: .black)).foregroundColor(.secondary)
                            }
                            Button {
                                followLive = false
                                pinnedCode = c
                            } label: {
                                Text(c)
                                    .font(.system(size: 9.6, weight: .black, design: .monospaced))
                                    .padding(.horizontal, 5)
                                    .padding(.vertical, 1.5)
                                    .background(idx == callStack.count - 1 ? Color.cyan.opacity(0.32) : Color.white.opacity(0.08))
                                    .foregroundColor(idx == callStack.count - 1 ? .cyan : .white)
                                    .cornerRadius(4)
                            }
                            .buttonStyle(.plain)
                        }
                    }
                    if let returnTo, !returnTo.isEmpty {
                        Text("→ 返 \(returnTo)")
                            .font(.system(size: 9.5, weight: .black, design: .monospaced))
                            .padding(.horizontal, 5)
                            .padding(.vertical, 1.5)
                            .background(Color.green.opacity(0.20))
                            .foregroundColor(.mint)
                            .cornerRadius(4)
                    }
                    if !triedSet.isEmpty {
                        Text("· 已試無效: \(triedSet.sorted().joined(separator: ", "))")
                            .font(.system(size: 9.2, weight: .bold, design: .monospaced))
                            .foregroundColor(.orange)
                    }
                }
                .padding(.horizontal, 8)
                .padding(.vertical, 4)
                .background(Color(red: 0.056, green: 0.078, blue: 0.125))
                .cornerRadius(6)
                .overlay(RoundedRectangle(cornerRadius: 6).stroke(Color.cyan.opacity(0.28), lineWidth: 0.8))

                Spacer(minLength: 4)

                if let la = loopAlert, la.active {
                    Text(String(format: "🔴 LOOP_ALERT: %@ ×%d (%.1fs)", la.pattern, la.count, la.windowSec))
                        .font(.system(size: 10.0, weight: .black, design: .monospaced))
                        .padding(.horizontal, 8)
                        .padding(.vertical, 4)
                        .background(Color.red.opacity(0.38))
                        .foregroundColor(.white)
                        .cornerRadius(6)
                        .overlay(RoundedRectangle(cornerRadius: 6).stroke(Color.red, lineWidth: 1.2))
                }
            }

            // Legend + Global Interrupts Strip
            HStack(spacing: 8) {
                Text("⚡ 全域中斷:")
                    .font(.system(size: 9.5, weight: .bold))
                    .foregroundColor(.orange)
                ForEach(V3HFSMCatalog.nodes(forPhase: 0)) { intNode in
                    let isCurInt = (activeCode == intNode.code)
                    let isSelInt = (inspectedCode == intNode.code)
                    Button {
                        followLive = false
                        pinnedCode = intNode.code
                    } label: {
                        HStack(spacing: 4) {
                            Text(intNode.code)
                                .font(.system(size: 9.2, weight: .black, design: .monospaced))
                            Text(intNode.name)
                                .font(.system(size: 9.5, weight: .semibold))
                        }
                        .padding(.horizontal, 7)
                        .padding(.vertical, 3)
                        .background(isCurInt ? Color.red.opacity(0.42) : (isSelInt ? Color.orange.opacity(0.24) : Color.white.opacity(0.06)))
                        .foregroundColor(isCurInt ? .white : (isSelInt ? .orange : .white.opacity(0.82)))
                        .cornerRadius(5)
                        .overlay(RoundedRectangle(cornerRadius: 5).stroke(isCurInt ? Color.red : (isSelInt ? Color.orange : Color.white.opacity(0.15)), lineWidth: isCurInt ? 1.5 : 0.8))
                    }
                    .buttonStyle(.plain)
                }
                Spacer(minLength: 4)
                HStack(spacing: 9) {
                    Text("● 執行中").foregroundColor(.cyan)
                    Text("✓ 已完成").foregroundColor(.green)
                    Text("→ 可前進").foregroundColor(.mint)
                    Text("↩ 退回點").foregroundColor(.red)
                    Text("⊘ 已試換招").foregroundColor(.orange)
                }
                .font(.system(size: 9.2, weight: .bold))
            }

            // 6-Column Stage x 35-Node Interactive Flow Grid (Stage 5 expands 5c-0 -> 5c-1..5c-6!)
            HStack(alignment: .top, spacing: 7) {
                ForEach(V3HFSMCatalog.stageTitles, id: \.phase) { st in
                    let isCurPhase = (liveHFSM?.phase == st.phase)
                    let phaseNodes = V3HFSMCatalog.nodes(forPhase: st.phase)
                    let phaseDone = !isCurPhase && phaseNodes.contains(where: { completedSet.contains($0.code) })
                    let primaryNodes = (st.phase == 5)
                        ? phaseNodes.filter { !V3HFSMCatalog.stuckPlaybookCodes.contains($0.code) }
                        : phaseNodes

                    VStack(alignment: .leading, spacing: 5) {
                        HStack(spacing: 4) {
                            Text(isCurPhase ? "● \(st.title)" : (phaseDone ? "✓ \(st.title)" : st.title))
                                .font(.system(size: 10.2, weight: .black))
                                .foregroundColor(isCurPhase ? .cyan : (phaseDone ? .green : .white.opacity(0.82)))
                                .lineLimit(1)
                            Spacer(minLength: 0)
                        }
                        .padding(.horizontal, 6)
                        .padding(.vertical, 3.5)
                        .background(isCurPhase ? Color.cyan.opacity(0.20) : (phaseDone ? Color.green.opacity(0.14) : Color.white.opacity(0.05)))
                        .cornerRadius(5)

                        ForEach(primaryNodes) { node in
                            hfsmStandardNodeTile(
                                node: node,
                                activeCode: activeCode,
                                inspectedCode: inspectedCode,
                                completedSet: completedSet,
                                nextAdvSet: nextAdvSet,
                                nextRetSet: nextRetSet
                            )
                            // Right under `5c-0 脫困診斷中樞`, render the 2x3 `5c-1..5c-6` Escalating Playbooks sub-box!
                            if node.code == "5c-0" {
                                VStack(alignment: .leading, spacing: 4) {
                                    HStack(spacing: 3) {
                                        Text("↳ 6 招脫困劇本")
                                            .font(.system(size: 8.2, weight: .black))
                                            .foregroundColor(.orange)
                                        Spacer(minLength: 2)
                                        Text("↩ 沒效退回 5c-0 換招")
                                            .font(.system(size: 7.6, weight: .bold))
                                            .foregroundColor(.red.opacity(0.9))
                                    }
                                    LazyVGrid(columns: [GridItem(.flexible(), spacing: 4), GridItem(.flexible(), spacing: 4)], spacing: 4) {
                                        ForEach(V3HFSMCatalog.stuckPlaybookCodes, id: \.self) { pbCode in
                                            let pbNode = V3HFSMCatalog.node(for: pbCode)
                                            let isCurPb = (activeCode == pbCode)
                                            let isTriedPb = !isCurPb && triedSet.contains(pbCode)
                                            let isDonePb = !isCurPb && !isTriedPb && completedSet.contains(pbCode)
                                            let isSelPb = (inspectedCode == pbCode)
                                            let pbBorder: Color = isCurPb ? .cyan
                                                : (isTriedPb ? .orange.opacity(0.55)
                                                : (isDonePb ? .green
                                                : (isSelPb ? .yellow : Color.white.opacity(0.16))))
                                            let pbBg: Color = isCurPb ? Color.cyan.opacity(0.26)
                                                : (isTriedPb ? Color.orange.opacity(0.10)
                                                : (isDonePb ? Color.green.opacity(0.14) : Color(red: 0.052, green: 0.070, blue: 0.115)))
                                            Button {
                                                followLive = false
                                                pinnedCode = pbCode
                                            } label: {
                                                VStack(alignment: .leading, spacing: 1) {
                                                    HStack(spacing: 2) {
                                                        Text(pbCode)
                                                            .font(.system(size: 8.2, weight: .black, design: .monospaced))
                                                            .foregroundColor(isCurPb ? .cyan : (isTriedPb ? .orange : .white))
                                                        Spacer(minLength: 1)
                                                        if isCurPb {
                                                            Text("●").font(.system(size: 8)).foregroundColor(.cyan)
                                                        } else if isTriedPb {
                                                            Text("⊘").font(.system(size: 8)).foregroundColor(.orange)
                                                        } else if isDonePb {
                                                            Text("✓").font(.system(size: 8)).foregroundColor(.green)
                                                        }
                                                    }
                                                    Text(pbNode.name)
                                                        .font(.system(size: 8.4, weight: .bold))
                                                        .strikethrough(isTriedPb, color: .orange)
                                                        .foregroundColor(isTriedPb ? .white.opacity(0.45) : .white.opacity(0.90))
                                                        .lineLimit(1)
                                                        .minimumScaleFactor(0.75)
                                                }
                                                .padding(.horizontal, 4.5)
                                                .padding(.vertical, 3.5)
                                                .frame(maxWidth: .infinity, alignment: .leading)
                                                .background(pbBg)
                                                .cornerRadius(4.5)
                                                .overlay(RoundedRectangle(cornerRadius: 4.5).stroke(pbBorder, lineWidth: isCurPb ? 1.6 : 0.9))
                                            }
                                            .buttonStyle(.plain)
                                        }
                                    }
                                }
                                .padding(5)
                                .background(Color(red: 0.036, green: 0.049, blue: 0.082))
                                .cornerRadius(6)
                                .overlay(RoundedRectangle(cornerRadius: 6).stroke(Color.orange.opacity(0.38), lineWidth: 0.9))
                            }
                        }
                        Spacer(minLength: 0)
                    }
                    .padding(5.5)
                    .frame(maxWidth: st.phase == 5 ? 235 : .infinity, maxHeight: .infinity, alignment: .topLeading)
                    .background(Color(red: 0.048, green: 0.064, blue: 0.104))
                    .cornerRadius(8)
                    .overlay(RoundedRectangle(cornerRadius: 8).stroke(isCurPhase ? Color.cyan.opacity(0.75) : Color.white.opacity(0.10), lineWidth: isCurPhase ? 1.4 : 0.8))
                }
            }
            .frame(minHeight: 355)

            // Bottom 3-Column Row: 4-Step Contract Inspector | 🔥 Hotspot Profiler | 📜 64-Step History
            HStack(alignment: .top, spacing: 8) {
                // 1. 4-Step Contract Inspector
                VStack(alignment: .leading, spacing: 6) {
                    HStack(spacing: 6) {
                        Text(inspected.code)
                            .font(.system(size: 10.5, weight: .black, design: .monospaced))
                            .padding(.horizontal, 6)
                            .padding(.vertical, 2)
                            .background(Color.cyan)
                            .foregroundColor(.black)
                            .cornerRadius(4)
                        Text(inspected.name)
                            .font(.system(size: 12, weight: .bold))
                            .foregroundColor(.white)
                        if inspected.code == activeCode, let rsn = liveHFSM?.reason, !rsn.isEmpty {
                            Text("· \(rsn)")
                                .font(.system(size: 9.5, weight: .semibold))
                                .foregroundColor(.mint)
                                .lineLimit(1)
                        }
                        Spacer(minLength: 4)
                        ForEach(inspected.advTargets.prefix(3), id: \.to) { a in
                            Button {
                                followLive = false
                                pinnedCode = a.to
                            } label: {
                                Text("→\(a.to)")
                                    .font(.system(size: 8.8, weight: .bold, design: .monospaced))
                                    .padding(.horizontal, 5)
                                    .padding(.vertical, 1.5)
                                    .background(Color.green.opacity(0.18))
                                    .foregroundColor(.mint)
                                    .cornerRadius(4)
                            }
                            .buttonStyle(.plain)
                        }
                        ForEach(inspected.retTargets.prefix(2), id: \.to) { r in
                            Button {
                                followLive = false
                                pinnedCode = r.to
                            } label: {
                                Text("↩\(r.to)")
                                    .font(.system(size: 8.8, weight: .bold, design: .monospaced))
                                    .padding(.horizontal, 5)
                                    .padding(.vertical, 1.5)
                                    .background(Color.red.opacity(0.18))
                                    .foregroundColor(.red)
                                    .cornerRadius(4)
                            }
                            .buttonStyle(.plain)
                        }
                    }

                    HStack(spacing: 6) {
                        hfsmContractBox(title: "① 偵測現況（ML → GPU）", bodyText: inspected.detect, tint: .cyan)
                        hfsmContractBox(title: "② 異常退回（Retreat）", bodyText: inspected.retreat, tint: .red)
                    }
                    HStack(spacing: 6) {
                        hfsmContractBox(title: "③ 動作輸出（CPU）", bodyText: inspected.emit, tint: .blue)
                        hfsmContractBox(title: "④ 前進檢測（Advance）", bodyText: inspected.advance, tint: .green)
                    }
                }
                .padding(9)
                .frame(maxWidth: .infinity, alignment: .topLeading)
                .background(Color(red: 0.056, green: 0.075, blue: 0.118))
                .cornerRadius(9)
                .overlay(RoundedRectangle(cornerRadius: 9).stroke(Color.cyan.opacity(0.35), lineWidth: 1))

                // 2. 🔥 Hotspot Profiler Panel (Top States + Top Loop Edges)
                VStack(alignment: .leading, spacing: 5) {
                    HStack {
                        Text("🔥 熱點除錯面板 (Hotspots)")
                            .font(.system(size: 10.5, weight: .bold))
                            .foregroundColor(.orange)
                        Spacer()
                        Text("\(hotspots?.totalTicks ?? 0) ticks")
                            .font(.system(size: 9.0, weight: .bold, design: .monospaced))
                            .foregroundColor(.secondary)
                    }
                    if let hs = hotspots, (!hs.topStates.isEmpty || !hs.topEdges.isEmpty) {
                        ScrollView(.vertical, showsIndicators: true) {
                            VStack(alignment: .leading, spacing: 4) {
                                ForEach(hs.topStates.prefix(6)) { row in
                                    Button {
                                        followLive = false
                                        pinnedCode = row.code
                                    } label: {
                                        VStack(alignment: .leading, spacing: 2) {
                                            HStack(spacing: 4) {
                                                Text(row.code)
                                                    .font(.system(size: 9.0, weight: .black, design: .monospaced))
                                                    .foregroundColor(.cyan)
                                                Text(row.label.isEmpty ? V3HFSMCatalog.node(for: row.code).name : row.label)
                                                    .font(.system(size: 9.0, weight: .semibold))
                                                    .foregroundColor(.white)
                                                    .lineLimit(1)
                                                Spacer(minLength: 2)
                                                Text(String(format: "%.1f%% · %d次 · ↩%d", row.pct, row.hits, row.retreats))
                                                    .font(.system(size: 8.4, weight: .bold, design: .monospaced))
                                                    .foregroundColor(row.retreats >= 3 ? .red : .mint)
                                            }
                                            GeometryReader { g in
                                                ZStack(alignment: .leading) {
                                                    RoundedRectangle(cornerRadius: 2).fill(Color.white.opacity(0.08))
                                                    RoundedRectangle(cornerRadius: 2)
                                                        .fill(row.retreats >= 3 ? Color.orange : Color.cyan)
                                                        .frame(width: max(3, g.size.width * CGFloat(min(100, row.pct) / 100.0)))
                                                }
                                            }
                                            .frame(height: 3.5)
                                        }
                                        .padding(4.5)
                                        .background(Color(red: 0.038, green: 0.052, blue: 0.084))
                                        .cornerRadius(4.5)
                                    }
                                    .buttonStyle(.plain)
                                }
                                if !hs.topEdges.isEmpty {
                                    Text("🔁 高頻轉移邊 (Top Edges)")
                                        .font(.system(size: 8.8, weight: .bold))
                                        .foregroundColor(.secondary)
                                        .padding(.top, 2)
                                    ForEach(hs.topEdges.prefix(5)) { e in
                                        HStack(spacing: 4) {
                                            Text("\(e.from) → \(e.to)")
                                                .font(.system(size: 9.0, weight: .bold, design: .monospaced))
                                                .foregroundColor(e.isLoop ? .red : .white.opacity(0.85))
                                            Spacer()
                                            if e.isLoop {
                                                Text("LOOP")
                                                    .font(.system(size: 7.5, weight: .black, design: .monospaced))
                                                    .padding(.horizontal, 4)
                                                    .padding(.vertical, 0.5)
                                                    .background(Color.red.opacity(0.32))
                                                    .foregroundColor(.white)
                                                    .cornerRadius(3)
                                            }
                                            Text("×\(e.count)")
                                                .font(.system(size: 8.8, weight: .black, design: .monospaced))
                                                .foregroundColor(e.isLoop ? .red : .cyan)
                                        }
                                        .padding(.horizontal, 5)
                                        .padding(.vertical, 2.5)
                                        .background(Color(red: 0.038, green: 0.052, blue: 0.084))
                                        .cornerRadius(4)
                                    }
                                }
                            }
                        }
                    } else {
                        Text("尚無熱點統計。執行 AI 後，系統會即時彙整最耗時狀態、退回次數與循環邊（Top Loop Edges）。")
                            .font(.system(size: 9.5))
                            .foregroundColor(.secondary)
                            .padding(.top, 6)
                        Spacer(minLength: 0)
                    }
                }
                .padding(9)
                .frame(width: 265, alignment: .topLeading)
                .frame(maxHeight: 205)
                .background(Color(red: 0.056, green: 0.075, blue: 0.118))
                .cornerRadius(9)
                .overlay(RoundedRectangle(cornerRadius: 9).stroke(Color.orange.opacity(0.32), lineWidth: 0.9))

                // 3. Live 64-Entry Transition History Panel
                VStack(alignment: .leading, spacing: 5) {
                    HStack {
                        Text("📜 即時切換紀錄（最近 64 步）")
                            .font(.system(size: 10.5, weight: .bold))
                            .foregroundColor(.white)
                        Spacer()
                        Text("\(history.count) 步 · ✓\(completedSet.count)")
                            .font(.system(size: 9.0, weight: .bold, design: .monospaced))
                            .foregroundColor(.mint)
                    }
                    if history.isEmpty {
                        Text("尚無狀態切換紀錄。啟動 AI 後，每次子狀態推進 / 退回 / 中斷將即時逐條顯示於此。")
                            .font(.system(size: 9.5))
                            .foregroundColor(.secondary)
                            .padding(.top, 6)
                        Spacer(minLength: 0)
                    } else {
                        ScrollView(.vertical, showsIndicators: true) {
                            VStack(alignment: .leading, spacing: 4) {
                                ForEach(Array(history.enumerated().reversed()), id: \.offset) { idx, item in
                                    let isRet = item.transition.lowercased() == "retreat"
                                    let isInt = item.transition.lowercased() == "interrupt"
                                    let tagCol: Color = isInt ? .orange : (isRet ? .red : .green)
                                    let arrow = item.from.isEmpty ? "起點 \(item.to)" : "\(item.from) \(isRet ? "↩" : (isInt ? "⚡" : "→")) \(item.to)"
                                    VStack(alignment: .leading, spacing: 1.5) {
                                        HStack(spacing: 4) {
                                            Text("#\(idx + 1) \(arrow)")
                                                .font(.system(size: 9.4, weight: .black, design: .monospaced))
                                                .foregroundColor(.white)
                                            Spacer()
                                            Text(isInt ? "中斷" : (isRet ? "退回" : "前進"))
                                                .font(.system(size: 8.2, weight: .bold))
                                                .padding(.horizontal, 4)
                                                .padding(.vertical, 0.8)
                                                .background(tagCol.opacity(0.22))
                                                .foregroundColor(tagCol)
                                                .cornerRadius(3.5)
                                        }
                                        if !item.reason.isEmpty {
                                            Text(item.reason)
                                                .font(.system(size: 8.8))
                                                .foregroundColor(.white.opacity(0.75))
                                                .lineLimit(2)
                                        }
                                    }
                                    .padding(5)
                                    .background(Color(red: 0.038, green: 0.052, blue: 0.084))
                                    .cornerRadius(5)
                                    .overlay(RoundedRectangle(cornerRadius: 5).stroke(tagCol.opacity(0.32), lineWidth: 0.7))
                                }
                            }
                        }
                    }
                }
                .padding(9)
                .frame(width: 265, alignment: .topLeading)
                .frame(maxHeight: 205)
                .background(Color(red: 0.056, green: 0.075, blue: 0.118))
                .cornerRadius(9)
                .overlay(RoundedRectangle(cornerRadius: 9).stroke(Color.white.opacity(0.14), lineWidth: 0.9))
            }
        }
        .padding(12)
        .frame(minWidth: 1220, minHeight: 710)
        .background(Color(red: 0.034, green: 0.047, blue: 0.076))
    }

    private func hfsmStandardNodeTile(
        node: V3HFSMNodeSpec,
        activeCode: String,
        inspectedCode: String,
        completedSet: Set<String>,
        nextAdvSet: Set<String>,
        nextRetSet: Set<String>
    ) -> some View {
        let isCur = (activeCode == node.code)
        let isDone = !isCur && completedSet.contains(node.code)
        let isInspected = (inspectedCode == node.code)
        let isNextAdv = !isCur && nextAdvSet.contains(node.code)
        let isNextRet = !isCur && nextRetSet.contains(node.code)
        let borderCol: Color = isCur ? .cyan
            : (isDone ? .green
            : (isNextAdv ? .mint.opacity(0.85)
            : (isNextRet ? .red.opacity(0.85)
            : (isInspected ? .yellow : Color.white.opacity(0.14)))))
        let bgCol: Color = isCur ? Color.cyan.opacity(0.22)
            : (isDone ? Color.green.opacity(0.14)
            : (isInspected ? Color.yellow.opacity(0.12) : Color(red: 0.068, green: 0.090, blue: 0.142)))

        return Button {
            followLive = false
            pinnedCode = node.code
        } label: {
            VStack(alignment: .leading, spacing: 2) {
                HStack(spacing: 4) {
                    Text(node.code)
                        .font(.system(size: 9.2, weight: .black, design: .monospaced))
                        .padding(.horizontal, 4)
                        .padding(.vertical, 0.8)
                        .background(isCur ? Color.cyan : (isDone ? Color.green : Color.white.opacity(0.12)))
                        .foregroundColor((isCur || isDone) ? .black : .white)
                        .cornerRadius(3.5)
                    Text(node.name)
                        .font(.system(size: 9.8, weight: .bold))
                        .foregroundColor(.white)
                        .lineLimit(1)
                        .minimumScaleFactor(0.78)
                    Spacer(minLength: 2)
                    if isCur {
                        Text("●").font(.system(size: 9.5, weight: .black)).foregroundColor(.cyan)
                    } else if isDone {
                        Text("✓").font(.system(size: 9.5, weight: .black)).foregroundColor(.green)
                    } else if isNextAdv {
                        Text("→").font(.system(size: 9.5, weight: .black)).foregroundColor(.mint)
                    } else if isNextRet {
                        Text("↩").font(.system(size: 9.5, weight: .black)).foregroundColor(.red)
                    }
                }
                Text(node.short)
                    .font(.system(size: 8.5))
                    .foregroundColor(.white.opacity(0.68))
                    .lineLimit(1)
            }
            .padding(.horizontal, 5.5)
            .padding(.vertical, 4.5)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(bgCol)
            .cornerRadius(6)
            .overlay(
                RoundedRectangle(cornerRadius: 6)
                    .stroke(borderCol, lineWidth: isCur ? 2.0 : (isInspected || isDone || isNextAdv || isNextRet ? 1.3 : 0.8))
            )
        }
        .buttonStyle(.plain)
    }

    private func hfsmContractBox(title: String, bodyText: String, tint: Color) -> some View {
        VStack(alignment: .leading, spacing: 2.5) {
            Text(title)
                .font(.system(size: 9.4, weight: .bold))
                .foregroundColor(tint)
            Text(bodyText)
                .font(.system(size: 9.6))
                .foregroundColor(.white.opacity(0.88))
                .fixedSize(horizontal: false, vertical: true)
        }
        .padding(6.5)
        .frame(maxWidth: .infinity, minHeight: 58, alignment: .topLeading)
        .background(Color(red: 0.036, green: 0.049, blue: 0.080))
        .cornerRadius(6)
        .overlay(RoundedRectangle(cornerRadius: 6).stroke(tint.opacity(0.38), lineWidth: 0.8))
    }
}
