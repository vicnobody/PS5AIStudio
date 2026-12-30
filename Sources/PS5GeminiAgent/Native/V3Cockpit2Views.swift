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
        bev.modelDepthVersion.lowercased().contains("dav2") ? "DAV2" : "V31"
    }

    private var borderAccent: Color {
        if bev.l5ContactLocked { return Color(red: 1.0, green: 0.25, blue: 0.85) }
        if bev.corroboratedAebFlag || bev.cmdArcBlocked || bev.minTtcSec < 1.5 { return .red }
        return .cyan
    }

    var body: some View {
        let isHero = (style == .heroEqual16x9)
        VStack(alignment: .leading, spacing: 5) {
            // Slim Header Row (`24px` height — matches Left Video header height identically in hero mode!)
            HStack(spacing: 5) {
                Text(style == .compact ? "🧊 3D Voxel 32m" : "🧊 3D Occupancy Voxel (64×112×8 · 32m)")
                    .font(.system(size: isHero ? 10.8 : 10.2, weight: .bold))
                    .foregroundColor(.cyan)
                    .lineLimit(1)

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
                    badge(String(format: "%@%@ %.0fm", tgtIcon, tgtTitle, tgtDist), fg: tgtCol, bg: tgtCol.opacity(0.22))
                }

                if bev.l5ContactLocked {
                    badge("L5 碰撞", fg: Color(red: 1.0, green: 0.35, blue: 0.88), bg: Color.pink.opacity(0.28))
                }
                if bev.topDownActive {
                    badge(String(format: "俯瞰 %.0f°", bev.pitchDeg), fg: Color(red: 0.72, green: 0.78, blue: 1.0), bg: Color.indigo.opacity(0.32))
                }
                if bev.parallaxCells > 0 {
                    let pDist = bev.parallaxFrontMinM < 90.0 ? String(format: " %.1fm", bev.parallaxFrontMinM) : ""
                    badge("⚡視差牆\(bev.parallaxCells)\(pDist)", fg: Color(red: 0.25, green: 0.95, blue: 1.0), bg: Color.purple.opacity(0.32))
                } else if bev.orbitalParallaxActive {
                    badge("🌀軌道視差", fg: .mint, bg: Color.mint.opacity(0.22))
                } else if bev.parallaxFusionActive {
                    badge(String(format: "✨視差×%d +%.0f%%", bev.parallaxFramesFused, bev.voxelConfidenceGain * 100.0), fg: .mint, bg: Color.mint.opacity(0.22))
                }
                if bev.corroboratedAebFlag {
                    badge("AEB", fg: .red, bg: Color.red.opacity(0.28))
                }
                if bev.flashOccActive {
                    badge(String(format: "ANE %.1fms", bev.flashOccAneMs), fg: Color(red: 0.96, green: 0.98, blue: 1.0), bg: Color.white.opacity(0.18))
                }
                badge(ttcLabel, fg: ttcColor, bg: ttcColor.opacity(0.20))

                Spacer(minLength: 2)

                Text(String(format: "%.2fms", bev.bevGpuMs))
                    .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                    .monospacedDigit()
                    .foregroundColor(bev.bevGpuMs <= 1.25 ? .mint : .orange)
                    .lineLimit(1)

                if activeMode != .radar2D {
                    Button {
                        isManualOrbit = false
                        cameraResetToken &+= 1
                    } label: {
                        Text(isManualOrbit ? "↺ 重置跟隨" : "↺ 重置視角")
                            .font(.system(size: 8.6, weight: .bold))
                            .lineLimit(1)
                    }
                    .buttonStyle(.borderedProminent)
                    .tint(isManualOrbit ? .orange : .cyan.opacity(0.75))
                    .controlSize(.mini)
                    .help("重置 3D 攝影機並恢復即時高低+左右跟隨（亦可在畫面中雙擊重置）")
                }

                ZeroLeakSegmentedPicker(
                    selection: viewModeBinding,
                    options: [
                        .init(value: .voxel3D, label: "3D 立體"),
                        .init(value: .radar2D, label: "2D 測距"),
                        .init(value: .dual, label: "雙視圖")
                    ],
                    accent: .cyan,
                    fontSize: style == .compact ? 8.3 : 8.9,
                    verticalPadding: 1.8
                )
                .frame(width: style == .compact ? 142 : 168)
            }
            .frame(height: 24)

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
            .clipShape(RoundedRectangle(cornerRadius: 7))
            .overlay(
                RoundedRectangle(cornerRadius: 7)
                    .stroke(borderAccent.opacity(0.55), lineWidth: bev.l5ContactLocked || bev.cmdArcBlocked ? 1.5 : 0.9)
            )

            // Slim Compact Footer Bar (`24px` height — matches Left Video footer height identically in hero mode!)
            if isHero {
                HStack(spacing: 6) {
                    inlineMetric("指令#\(bev.cmdArcIdx)", String(format: "%.1fm%@", bev.cmdArcClearM, bev.cmdArcBlocked ? "⛔" : "✓"), tint: bev.cmdArcBlocked ? .red : .green)
                    inlineMetric("最佳#\(bev.bestFwdArcIdx)", String(format: "%.1fm", bev.bestFwdClearM), tint: bev.bestFwdClearM >= 3.0 ? .cyan : .yellow)
                    inlineMetric("倒\(revDirLabel)", String(format: "%.1fm", bev.bestRevClearM), tint: .mint)
                    inlineMetric("左右", String(format: "%.1f/%.1fm", bev.leftClearM, bev.rightClearM), tint: .white.opacity(0.9))
                    Spacer(minLength: 2)
                    HStack(spacing: 5) {
                        Text("■牆\(bev.staticCells)").foregroundColor(Color(red: 0.96, green: 0.30, blue: 0.34))
                        if bev.parallaxCells > 0 {
                            Text("■視差\(bev.parallaxCells)").foregroundColor(Color(red: 0.32, green: 0.94, blue: 1.0))
                        }
                        Text("■車\(bev.dynCells)").foregroundColor(.orange)
                        Text("■路\(bev.roadCells)").foregroundColor(.green)
                        if bev.lowCurbCells > 0 {
                            Text("■緣\(bev.lowCurbCells)").foregroundColor(Color(red: 0.16, green: 0.90, blue: 0.82))
                        }
                        if bev.overheadCells > 0 {
                            Text("■頂\(bev.overheadCells)").foregroundColor(Color(red: 0.35, green: 0.88, blue: 1.0))
                        }
                        Text(String(format: "P%+.0f° %@", bev.pitchDeg, depthShortBadge)).foregroundColor(.secondary)
                    }
                    .font(.system(size: 8.1, weight: .semibold, design: .monospaced))
                    .monospacedDigit()
                    .lineLimit(1)
                }
                .frame(height: 24)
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
        .padding(8)
        .frame(maxWidth: .infinity, alignment: .topLeading)
        .background(Color(red: 0.062, green: 0.084, blue: 0.132))
        .cornerRadius(9)
        .overlay(
            RoundedRectangle(cornerRadius: 9)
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
            if style == .heroEqual16x9 {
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
        let sourceLabel: String = live.isHumanTakeover
            ? "🎮 手把接管"
            : (!out.fsmOverride.isEmpty ? "⚡ SF" : "🧠 \(activeEngine.uppercased())")
        let sourceTint: Color = live.isHumanTakeover
            ? .green
            : (!out.fsmOverride.isEmpty ? .orange : .cyan)

        VStack(alignment: .leading, spacing: 5) {
            // Header
            HStack(spacing: 5) {
                Text("🎮 DualSense 即時遙測")
                    .font(.system(size: 10.2, weight: .bold))
                    .foregroundColor(.cyan)
                    .lineLimit(1)
                Text(sourceLabel)
                    .font(.system(size: 7.8, weight: .black, design: .monospaced))
                    .padding(.horizontal, 4.5)
                    .padding(.vertical, 1)
                    .background(sourceTint.opacity(0.22))
                    .foregroundColor(sourceTint)
                    .cornerRadius(3.5)
                Spacer(minLength: 2)
                Text(speedInfo.shortBadgeZh)
                    .font(.system(size: 8.3, weight: .bold, design: .monospaced))
                    .foregroundColor(speedInfo.color)
                    .lineLimit(1)
            }

            // Main 5-Zone Telemetry Pad: [L2] [D-Pad] [Concentric L/R Target] [△○✕□] [R2]
            HStack(alignment: .center, spacing: 8) {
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

            // Bottom Aux Shoulder / Utility Pills (`L1 / R1 / L3 / R3 / OPT / PAD`)
            HStack(spacing: 4) {
                auxPill("L1", active: isPressed(["l1"]))
                auxPill("R1", active: isPressed(["r1"]))
                auxPill("L3", active: isPressed(["l3", "focus"]))
                auxPill("R3", active: isPressed(["r3", "focus"]))
                auxPill("OPT", active: isPressed(["options"]))
                auxPill("PAD", active: isPressed(["touchpad"]))
                Spacer(minLength: 2)
                if live.rawR2 > live.r2 + 0.08 {
                    Text(String(format: "⚡限速 %.0f→%.0f%%", live.rawR2 * 100.0, live.r2 * 100.0))
                        .font(.system(size: 7.8, weight: .bold, design: .monospaced))
                        .monospacedDigit()
                        .foregroundColor(.orange)
                        .lineLimit(1)
                }
            }
        }
        .padding(8)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .background(Color(red: 0.062, green: 0.084, blue: 0.132))
        .cornerRadius(9)
        .overlay(RoundedRectangle(cornerRadius: 9).stroke(Color.cyan.opacity(0.28), lineWidth: 0.9))
    }

    private func triggerBar(label: String, value: Double, taperRef: Double?, tint: Color) -> some View {
        let clamped = max(0.0, min(1.0, value))
        return VStack(spacing: 3) {
            Text(label)
                .font(.system(size: 8.8, weight: .heavy, design: .monospaced))
                .foregroundColor(clamped > 0.04 ? tint : .secondary)

            GeometryReader { g in
                let h = max(12, g.size.height)
                let fillH = CGFloat(clamped) * h
                ZStack(alignment: .bottom) {
                    RoundedRectangle(cornerRadius: 5)
                        .fill(Color(red: 0.032, green: 0.044, blue: 0.072))
                    RoundedRectangle(cornerRadius: 4)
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
                    RoundedRectangle(cornerRadius: 5)
                        .stroke(clamped > 0.04 ? tint.opacity(0.65) : Color.white.opacity(0.14), lineWidth: 0.9)
                )
            }
            .frame(width: 24)
            .frame(minHeight: 62, maxHeight: 92)

            Text(String(format: "%.0f%%", clamped * 100.0))
                .font(.system(size: 8.2, weight: .bold, design: .monospaced))
                .monospacedDigit()
                .foregroundColor(clamped > 0.04 ? tint : .secondary)
                .frame(width: 30)
        }
    }

    private var dpadCross: some View {
        VStack(spacing: 3) {
            dpadKey("▲", active: isPressed(["dpad_up", "move_forward"]))
            HStack(spacing: 3) {
                dpadKey("◀", active: isPressed(["dpad_left", "move_left"]))
                RoundedRectangle(cornerRadius: 3)
                    .fill(Color.white.opacity(0.06))
                    .frame(width: 14, height: 14)
                dpadKey("▶", active: isPressed(["dpad_right", "move_right"]))
            }
            dpadKey("▼", active: isPressed(["dpad_down", "move_back"]))
        }
    }

    private func dpadKey(_ symbol: String, active: Bool) -> some View {
        Text(symbol)
            .font(.system(size: 9.5, weight: .black))
            .frame(width: 22, height: 21)
            .background(active ? Self.cyanL : Color(red: 0.036, green: 0.048, blue: 0.076))
            .foregroundColor(active ? .black : .white.opacity(0.52))
            .cornerRadius(4.5)
            .overlay(
                RoundedRectangle(cornerRadius: 4.5)
                    .stroke(active ? Self.cyanL : Color.white.opacity(0.14), lineWidth: active ? 1.2 : 0.8)
            )
            .shadow(color: active ? Self.cyanL.opacity(0.80) : .clear, radius: 5)
    }

    private var concentricStickTarget: some View {
        VStack(spacing: 3) {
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
                        ctx.stroke(vec, with: .color(col.opacity(0.92)), lineWidth: 2.0)
                    }
                    // Soft glow halo
                    let haloR = dotR + 3.0
                    ctx.fill(
                        Path(ellipseIn: CGRect(x: px - haloR, y: py - haloR, width: haloR * 2, height: haloR * 2)),
                        with: .color(col.opacity(mag > 0.03 ? 0.32 : 0.16))
                    )
                    // Solid stick dot
                    let dotRect = CGRect(x: px - dotR, y: py - dotR, width: dotR * 2, height: dotR * 2)
                    ctx.fill(Path(ellipseIn: dotRect), with: .color(col))
                    ctx.stroke(Path(ellipseIn: dotRect), with: .color(.white.opacity(0.88)), lineWidth: 0.9)
                }

                // Plot Right Stick (Orange) first, then Left Stick (Cyan) on top
                drawStick(x: live.rx, y: live.ry, col: Self.orangeR, dotR: 4.2)
                drawStick(x: live.lx, y: live.ly, col: Self.cyanL, dotR: 4.8)
            }
            .frame(width: 74, height: 74)

            // Crisp numeric coordinates right below target: L (x,y) & R (x,y)
            VStack(spacing: 1) {
                Text(String(format: "L (%+.2f,%+.2f)", live.lx, live.ly))
                    .foregroundColor(Self.cyanL)
                Text(String(format: "R (%+.2f,%+.2f)", live.rx, live.ry))
                    .foregroundColor(Self.orangeR)
            }
            .font(.system(size: 8.0, weight: .bold, design: .monospaced))
            .monospacedDigit()
            .lineLimit(1)
        }
    }

    private var faceButtonCross: some View {
        VStack(spacing: 3) {
            faceKey("△", color: Color(red: 0.13, green: 0.77, blue: 0.37), active: isPressed(["triangle"]))
            HStack(spacing: 14) {
                faceKey("□", color: Color(red: 0.93, green: 0.28, blue: 0.60), active: isPressed(["square"]))
                faceKey("○", color: Color(red: 0.94, green: 0.27, blue: 0.27), active: isPressed(["circle"]))
            }
            faceKey("✕", color: Color(red: 0.23, green: 0.51, blue: 0.96), active: isPressed(["cross"]))
        }
    }

    private func faceKey(_ symbol: String, color: Color, active: Bool) -> some View {
        Text(symbol)
            .font(.system(size: 11.0, weight: .heavy))
            .frame(width: 23, height: 23)
            .background(active ? color : Color(red: 0.036, green: 0.048, blue: 0.076))
            .foregroundColor(active ? .white : color.opacity(0.85))
            .clipShape(Circle())
            .overlay(Circle().stroke(color.opacity(active ? 1.0 : 0.65), lineWidth: active ? 1.8 : 1.1))
            .shadow(color: active ? color.opacity(0.88) : .clear, radius: 6)
    }

    private func auxPill(_ label: String, active: Bool) -> some View {
        Text(label)
            .font(.system(size: 7.6, weight: .bold, design: .monospaced))
            .padding(.horizontal, 5)
            .padding(.vertical, 1.5)
            .background(active ? Color.cyan.opacity(0.32) : Color.white.opacity(0.05))
            .foregroundColor(active ? .white : .secondary.opacity(0.72))
            .cornerRadius(3.5)
            .overlay(RoundedRectangle(cornerRadius: 3.5).stroke(active ? Color.cyan : Color.white.opacity(0.10), lineWidth: 0.7))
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
        let depthTag = bev.modelDepthVersion.lowercased().contains("dav2") ? "DAV2" : "V31"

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
            let pad: CGFloat = 8
            let gap: CGFloat = 8
            let innerW = max(680, geo.size.width - pad * 2)
            let innerH = max(560, geo.size.height - pad * 2)

            // TOP ROW: EXACT 50% / 50% EQUAL WIDTH & EQUAL HEIGHT (`16:9` box!) for PS5 Live Stream | 3D BEV
            let halfCardW = floor((innerW - gap) * 0.5)
            let innerViewportW = max(240, halfCardW - 16)
            let cardChromeH: CGFloat = 74
            // Reserve clean dense height for ONLY Vic's 5 requested lower panels (Depth 16:9, Seg 16:9, Gamepad, AI Intent, Full xPU Monitor)
            let minBottomHalfH: CGFloat = 340
            let maxTopViewportH = max(180, innerH - gap - minBottomHalfH - cardChromeH)
            let exact16x9H = floor(innerViewportW * 9.0 / 16.0)
            let equalViewportH = min(maxTopViewportH, exact16x9H)
            let topCardH = equalViewportH + cardChromeH
            let botHalfH = max(320, innerH - topCardH - gap)
            // Dense 2-row lower grid (ZERO black voids & ZERO 16:9 pillarbox waste on 256x144 Depth/Seg!):
            //   Row 2 (~50%): Exact-16:9 fit Depth | Exact-16:9 fit Segmentation | DualSense Gamepad
            //   Row 3 (~50%): Compact AI Intent & Mission (38%) | Full Engineering Mode xPU Monitor (62%)
            let midRowH = max(164, floor((botHalfH - gap) * 0.50))
            let botRowH = max(156, botHalfH - midRowH - gap)
            let midPreviewH = max(92, midRowH - 44)
            let ideal16x9CardW = floor(midPreviewH * (16.0 / 9.0)) + 14
            let depthW = min(floor((innerW - gap * 2) * 0.31), max(210, ideal16x9CardW))
            let segW = depthW
            let padW = max(260, innerW - depthW - segW - gap * 2)
            let intentW = floor((innerW - gap) * 0.38)
            let xpuW = max(320, innerW - intentW - gap)

            VStack(spacing: gap) {
                // TOP ROW: EXACT 50% / 50% EQUAL 16:9 LEFT PS5 VIDEO | RIGHT 3D OCCUPANCY VOXEL
                HStack(spacing: gap) {
                    VStack(alignment: .leading, spacing: 5) {
                        HStack(spacing: 5) {
                            Text("📺 PS5 即時畫面")
                                .font(.system(size: 10.8, weight: .bold))
                                .foregroundColor(.white)
                                .lineLimit(1)
                            Text(out.s1.state.displayNameZh)
                                .font(.system(size: 8.0, weight: .black, design: .monospaced))
                                .padding(.horizontal, 4.5)
                                .padding(.vertical, 1)
                                .background(Color.blue.opacity(0.26))
                                .foregroundColor(.cyan)
                                .cornerRadius(3.5)
                            if model.isRecordingEpisode || model.isV3RolloutRecording {
                                Text("⏺ REC")
                                    .font(.system(size: 8.0, weight: .black, design: .monospaced))
                                    .padding(.horizontal, 4.5)
                                    .padding(.vertical, 1)
                                    .background(Color.red)
                                    .foregroundColor(.white)
                                    .cornerRadius(3.5)
                            }
                            Spacer(minLength: 2)
                            Text("\(model.streamFPS)/\(model.renderFPS) FPS")
                                .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                                .monospacedDigit()
                                .foregroundColor(model.renderFPS >= 50 ? .mint : .yellow)
                            Button {
                                isVideoOverlayOn.toggle()
                            } label: {
                                Text(isVideoOverlayOn ? "🎨 疊加 ON" : "🎨 疊加")
                                    .font(.system(size: 8.8, weight: .bold))
                            }
                            .buttonStyle(.borderedProminent)
                            .tint(isVideoOverlayOn ? .cyan : .blue.opacity(0.65))
                            .controlSize(.mini)
                        }
                        .frame(height: 24)

                        videoSlot()
                            .frame(maxWidth: .infinity)
                            .frame(height: equalViewportH)
                            .background(Color.black)
                            .clipShape(RoundedRectangle(cornerRadius: 7))
                            .overlay(
                                RoundedRectangle(cornerRadius: 7)
                                    .stroke(
                                        (model.isRecordingEpisode || model.isV3RolloutRecording)
                                            ? Color.red
                                            : Color.white.opacity(0.18),
                                        lineWidth: (model.isRecordingEpisode || model.isV3RolloutRecording) ? 2.0 : 0.9
                                    )
                            )

                        HStack(spacing: 6) {
                            Text(String(
                                format: "🌊 淨空 L%.0f%% / C%.0f%% / R%.0f%%",
                                out.s1.depthClearanceLeft * 100.0,
                                out.s1.depthClearanceCenter * 100.0,
                                out.s1.depthClearanceRight * 100.0
                            ))
                            .foregroundColor(out.s1.depthClearanceCenter < 0.22 ? .red : .cyan)
                            Text(String(format: "路心 %+.2f", out.s1.roadCenterX))
                                .foregroundColor(.white.opacity(0.84))
                            Text(out.s1.hasGpsAux ? String(format: "📍GPS %+.2f", out.s1.navSteerAux) : "📍GPS 無")
                                .foregroundColor(out.s1.hasGpsAux ? .mint : .secondary)
                            Spacer(minLength: 2)
                            Text(String(format: "👁️ %.1fms · 車%d 人%d",
                                        out.s1.visionMs,
                                        out.s1.detections.filter { $0.classIndex == 0 }.count,
                                        out.s1.detections.filter { $0.classIndex == 1 }.count))
                                .foregroundColor(.secondary)
                        }
                        .font(.system(size: 8.3, weight: .semibold, design: .monospaced))
                        .monospacedDigit()
                        .lineLimit(1)
                        .frame(height: 24)
                    }
                    .padding(8)
                    .frame(width: halfCardW, height: topCardH, alignment: .topLeading)
                    .background(Color(red: 0.062, green: 0.084, blue: 0.132))
                    .cornerRadius(9)
                    .overlay(RoundedRectangle(cornerRadius: 9).stroke(Color.white.opacity(0.14), lineWidth: 1))

                    V3BEVOccupancyViewportCard(
                        previewRelay: model.worldModelV3.previewRelay,
                        initialGridFrame: latestGridFrame,
                        bev: liveBev,
                        style: .heroEqual16x9,
                        fixedViewportHeight: equalViewportH
                    )
                    .frame(width: halfCardW, height: topCardH, alignment: .topLeading)
                }
                .frame(height: topCardH)

                // MIDDLE ROW: Full 16:9 Depth (Uncropped!) | Full 16:9 Segmentation (Uncropped!) | DualSense Gamepad
                HStack(spacing: gap) {
                    cockpitDepthCard(out: out, bev: liveBev)
                        .frame(width: depthW, height: midRowH)

                    cockpitSegmentationCard(out: out)
                        .frame(width: segW, height: midRowH)

                    V3DualSenseTelemetryPadCard(
                        live: liveBuffer.live,
                        out: out,
                        activeEngine: model.activeWorldModelEngine
                    )
                    .frame(width: padW, height: midRowH)
                }
                .frame(height: midRowH)

                // BOTTOM ROW: Compact AI Intent & Mission | Full Engineering Mode xPU Hardware & Model Monitor
                HStack(spacing: gap) {
                    bottomCausalMissionCard(
                        meaning: meaning,
                        activeStack: activeStack,
                        out: out,
                        plan: plan,
                        lockedTarget: liveBev.lockedTarget
                    )
                    .frame(width: intentW, height: botRowH)

                    cockpitFullXpuMonitorCard(height: botRowH)
                        .frame(width: xpuW, height: botRowH)
                }
                .frame(height: botRowH)
            }
            .padding(pad)
        }
        .background(Color(red: 0.043, green: 0.059, blue: 0.090))
        .onAppear {
            liveBuffer.start(model: model)
            model.setMiniTraceExpanded(true)
        }
        .onDisappear { liveBuffer.stop() }
    }

    /// Full 16:9 uncropped Depth preview card (`aspectRatio(16/9, contentMode: .fit)` — ZERO square crop!)
    private func cockpitDepthCard(out: V3PipelineOutput, bev: V3BEV25cmSnapshot) -> some View {
        let depthTag = bev.modelDepthVersion.lowercased().contains("dav2") ? "DAV2" : "V31"
        let livePreviewFPS = Int(model.worldModelV3.previewRelay.livePreviewFPS.rounded())
        return VStack(alignment: .leading, spacing: 5) {
            HStack(spacing: 4) {
                Text("🌊 Depth 深度圖")
                    .font(.system(size: 10.0, weight: .bold))
                    .foregroundColor(.cyan)
                    .lineLimit(1)
                Text(depthTag)
                    .font(.system(size: 7.6, weight: .black, design: .monospaced))
                    .padding(.horizontal, 4)
                    .padding(.vertical, 0.8)
                    .background(Color.cyan.opacity(0.20))
                    .foregroundColor(.cyan)
                    .cornerRadius(3)
                if livePreviewFPS > 0 {
                    Text("\(livePreviewFPS)fps")
                        .font(.system(size: 7.8, weight: .bold, design: .monospaced))
                        .monospacedDigit()
                        .foregroundColor(.mint)
                }
                Spacer(minLength: 2)
                Text(String(format: "P%+.0f° · %.1fms", bev.pitchDeg, out.s1.visionMs))
                    .font(.system(size: 8.2, weight: .semibold, design: .monospaced))
                    .monospacedDigit()
                    .foregroundColor(.secondary)
            }

            ZStack {
                RoundedRectangle(cornerRadius: 5)
                    .fill(Color(red: 0.028, green: 0.040, blue: 0.068))
                if model.worldModelV3.latestDepthPreview == nil && livePreviewFPS == 0 {
                    Text("等待深度圖...")
                        .font(.system(size: 9))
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

            HStack(spacing: 4) {
                cockpitClearanceMiniBar(tag: "左", value: out.s1.depthClearanceLeft)
                cockpitClearanceMiniBar(tag: "中", value: out.s1.depthClearanceCenter)
                cockpitClearanceMiniBar(tag: "右", value: out.s1.depthClearanceRight)
            }
        }
        .padding(7)
        .background(Color(red: 0.062, green: 0.084, blue: 0.132))
        .cornerRadius(9)
        .overlay(RoundedRectangle(cornerRadius: 9).stroke(Color.cyan.opacity(0.24), lineWidth: 0.9))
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
    private func cockpitSegmentationCard(out: V3PipelineOutput) -> some View {
        let s1 = out.s1
        let vehCnt = s1.detections.filter { $0.classIndex == 0 }.count
        let perCnt = s1.detections.filter { $0.classIndex == 1 }.count
        let propCnt = s1.detections.filter { $0.classIndex == 2 }.count
        let livePreviewFPS = Int(model.worldModelV3.previewRelay.livePreviewFPS.rounded())
        let topDets = Array(s1.detections.prefix(6))
        return VStack(alignment: .leading, spacing: 5) {
            HStack(spacing: 4) {
                Text("🧩 Segmentation 語意分割")
                    .font(.system(size: 10.0, weight: .bold))
                    .foregroundColor(.purple)
                    .lineLimit(1)
                Spacer(minLength: 2)
                Text("車\(vehCnt) 人\(perCnt) 物\(propCnt)")
                    .font(.system(size: 8.2, weight: .bold, design: .monospaced))
                    .monospacedDigit()
                    .foregroundColor(s1.detections.isEmpty ? .secondary : .yellow)
            }

            ZStack {
                RoundedRectangle(cornerRadius: 5)
                    .fill(Color(red: 0.028, green: 0.040, blue: 0.068))
                ZStack {
                    if model.worldModelV3.latestSemSegPreview == nil && livePreviewFPS == 0 {
                        Text("等待語意分割...")
                            .font(.system(size: 9))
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
        .padding(7)
        .background(Color(red: 0.062, green: 0.084, blue: 0.132))
        .cornerRadius(9)
        .overlay(RoundedRectangle(cornerRadius: 9).stroke(Color.purple.opacity(0.24), lineWidth: 0.9))
    }

    private func bottomCausalMissionCard(
        meaning: V3CausalMeaningSnapshot,
        activeStack: [String],
        out: V3PipelineOutput,
        plan: V3S2PlanSnapshot,
        lockedTarget: V3BEVLockedTarget
    ) -> some View {
        let sfDisplay: String = activeStack.isEmpty
            ? (out.fsmOverride.isEmpty ? "NEURAL / IDLE" : out.fsmOverride)
            : activeStack.joined(separator: " → ")

        return VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 5) {
                Text("🧠 AI 意圖 & 任務鏈")
                    .font(.system(size: 10.2, weight: .bold))
                    .foregroundColor(meaning.accentColor)
                Text(meaning.categoryBadgeZh)
                    .font(.system(size: 7.8, weight: .black))
                    .padding(.horizontal, 4.5)
                    .padding(.vertical, 1)
                    .background(meaning.accentColor.opacity(0.22))
                    .foregroundColor(meaning.accentColor)
                    .cornerRadius(3.5)
                    .lineLimit(1)
                Spacer(minLength: 2)
                Button {
                    isFullWindowCallGraphOpen = true
                } label: {
                    Text("🔍 呼叫圖")
                        .font(.system(size: 8.6, weight: .bold))
                }
                .buttonStyle(.bordered)
                .tint(.cyan)
                .controlSize(.mini)
            }

            VStack(alignment: .leading, spacing: 3) {
                Text(meaning.headlineZh)
                    .font(.system(size: 11.2, weight: .bold))
                    .foregroundColor(.white)
                    .lineLimit(2)
                    .fixedSize(horizontal: false, vertical: true)
                Text(meaning.sublineZh)
                    .font(.system(size: 9.0))
                    .foregroundColor(.white.opacity(0.78))
                    .lineLimit(2)
            }
            .padding(6)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(Color(red: 0.036, green: 0.048, blue: 0.076))
            .cornerRadius(6)

            HStack(spacing: 5) {
                Text("SF:")
                    .font(.system(size: 8.4, weight: .bold, design: .monospaced))
                    .foregroundColor(.secondary)
                Text(sfDisplay)
                    .font(.system(size: 8.6, weight: .bold, design: .monospaced))
                    .foregroundColor(.cyan)
                    .lineLimit(1)
                    .truncationMode(.tail)
                Spacer(minLength: 4)
                if lockedTarget.active && !(out.s1.state == .inVehicle && lockedTarget.kind == "car") {
                    let dist = hypot(lockedTarget.fwdM, lockedTarget.latM)
                    let tCol: Color = (lockedTarget.kind == "car") ? Color(red: 1.0, green: 0.84, blue: 0.16)
                        : (lockedTarget.kind == "paynspray" ? Color(red: 1.0, green: 0.36, blue: 0.90) : .cyan)
                    Text(String(format: "🎯 %@ %.1fm", lockedTarget.label.isEmpty ? lockedTarget.kind : lockedTarget.label, dist))
                        .font(.system(size: 8.2, weight: .black, design: .monospaced))
                        .padding(.horizontal, 4.5)
                        .padding(.vertical, 1.5)
                        .background(tCol.opacity(0.20))
                        .foregroundColor(tCol)
                        .cornerRadius(3.5)
                        .lineLimit(1)
                }
            }

            missionChainRow(plan: plan)

            Spacer(minLength: 0)
        }
        .padding(8)
        .background(Color(red: 0.062, green: 0.084, blue: 0.132))
        .cornerRadius(9)
        .overlay(RoundedRectangle(cornerRadius: 9).stroke(meaning.accentColor.opacity(0.32), lineWidth: 0.9))
    }

    private func missionChainRow(plan: V3S2PlanSnapshot) -> some View {
        HStack(spacing: 3) {
            ForEach(Array(plan.chain.enumerated()), id: \.element.id) { idx, node in
                let isDone = idx < plan.activeIndex
                let isActive = idx == plan.activeIndex
                let bgCol: Color = isActive ? Color.cyan.opacity(0.28) : (isDone ? Color.green.opacity(0.20) : Color.white.opacity(0.05))
                let fgCol: Color = isActive ? .white : (isDone ? .mint : .secondary)
                let strokeCol: Color = isActive ? Color.cyan : Color.clear
                Text(node.titleZh)
                    .font(.system(size: 8.0, weight: isActive ? .black : .semibold))
                    .lineLimit(1)
                    .minimumScaleFactor(0.72)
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
                fixedHeight: max(148, height - 10)
            )
        }
        .padding(5)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .background(Color(red: 0.062, green: 0.084, blue: 0.132))
        .cornerRadius(9)
        .overlay(RoundedRectangle(cornerRadius: 9).stroke(Color.mint.opacity(0.28), lineWidth: 0.9))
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
    }
}
