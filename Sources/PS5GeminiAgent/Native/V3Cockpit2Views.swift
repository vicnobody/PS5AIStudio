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
    case voxel3D = 0      // 3D 立體 (Metal 48×64×8 Voxel)
    case radar2D = 1      // 2D 測距 (Top-Down Dual-Res 16m)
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
                Text(style == .compact ? "🧊 3D Voxel 16m" : "🧊 3D Occupancy Voxel (48×64×8 · 16m)")
                    .font(.system(size: isHero ? 10.8 : 10.2, weight: .bold))
                    .foregroundColor(.cyan)
                    .lineLimit(1)

                if bev.l5ContactLocked {
                    badge("L5 碰撞", fg: Color(red: 1.0, green: 0.35, blue: 0.88), bg: Color.pink.opacity(0.28))
                }
                if bev.corroboratedAebFlag {
                    badge("AEB", fg: .red, bg: Color.red.opacity(0.28))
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
                        cameraResetToken &+= 1
                    } label: {
                        Text("⟲")
                            .font(.system(size: 9.5, weight: .bold))
                    }
                    .buttonStyle(.bordered)
                    .tint(.cyan)
                    .controlSize(.mini)
                    .help("重置 3D 攝影機至 35° 追尾等距視角（亦可在畫面中雙擊重置）")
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
            ZStack(alignment: .bottomLeading) {
                V3MetalBEVVoxel3DView(
                    previewRelay: previewRelay,
                    initialFrame: initialGridFrame,
                    resetToken: cameraResetToken
                )
                voxel3DOverlayLegend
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
                    ZStack(alignment: .bottomLeading) {
                        V3MetalBEVVoxel3DView(
                            previewRelay: previewRelay,
                            initialFrame: initialGridFrame,
                            resetToken: cameraResetToken
                        )
                        voxel3DOverlayLegend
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

    private var voxel3DOverlayLegend: some View {
        HStack(spacing: 6) {
            Text("35° 3D-Voxel").foregroundColor(.cyan)
            Text("■牆").foregroundColor(Color(red: 0.96, green: 0.30, blue: 0.34))
            Text("■車").foregroundColor(.orange)
            Text("■緣").foregroundColor(Color(red: 0.16, green: 0.90, blue: 0.82))
            Text("■橋>2.1m").foregroundColor(Color(red: 0.36, green: 0.90, blue: 1.0))
            if style == .heroEqual16x9 {
                Text("• 拖曳旋轉 / 雙擊重置").foregroundColor(.white.opacity(0.62))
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

// MARK: - Live R2 / L2 / LX Control Waveform Oscilloscope Card (Zero-Bloat 10Hz Ring Buffer, Live Model-Read)

@MainActor
final class V3ControlWaveformBuffer: ObservableObject {
    struct Sample {
        let r2: Double
        let l2: Double
        let lx: Double // [-1, +1]
    }

    @Published private(set) var samples: [Sample] = []
    private var timer: Timer?
    private static let maxSamples = 80

    func start(model: NativePS5StudioModel) {
        stop()
        let t = Timer(timeInterval: 0.10, repeats: true) { [weak self, weak model] _ in
            Task { @MainActor [weak self, weak model] in
                guard let self, let model else { return }
                let curOut = model.v3Output
                let curTakeover = model.isHumanTakingOver || curOut.humanTakeover
                let curR2 = max(0.0, min(1.0, max(Double(curOut.r2) / 255.0, Double(model.lastAppliedR2) / 255.0)))
                let curL2 = max(0.0, min(1.0, max(Double(curOut.l2) / 255.0, Double(model.lastAppliedL2) / 255.0)))
                let curLX: Double
                if curTakeover {
                    curLX = max(-1.0, min(1.0, model.leftStickX))
                } else {
                    let applied = Double(model.lastAppliedLX) / 32767.0
                    let raw = Double(curOut.lx) / 32767.0
                    curLX = max(-1.0, min(1.0, abs(applied) > 0.01 ? applied : raw))
                }
                self.samples.append(Sample(r2: curR2, l2: curL2, lx: curLX))
                if self.samples.count > Self.maxSamples {
                    self.samples.removeFirst(self.samples.count - Self.maxSamples)
                }
            }
        }
        RunLoop.main.add(t, forMode: .common)
        timer = t
    }

    func stop() {
        timer?.invalidate()
        timer = nil
    }

    deinit {
        timer?.invalidate()
    }
}

struct V3ControlWaveformCard: View {
    @ObservedObject var model: NativePS5StudioModel
    let out: V3PipelineOutput
    let isHumanTakeover: Bool

    @StateObject private var buffer = V3ControlWaveformBuffer()
    private static let maxSamples = 80

    private var liveR2: Double {
        max(0.0, min(1.0, max(Double(out.r2) / 255.0, Double(model.lastAppliedR2) / 255.0)))
    }

    private var liveL2: Double {
        max(0.0, min(1.0, max(Double(out.l2) / 255.0, Double(model.lastAppliedL2) / 255.0)))
    }

    private var liveLX: Double {
        if isHumanTakeover {
            return max(-1.0, min(1.0, model.leftStickX))
        }
        let applied = Double(model.lastAppliedLX) / 32767.0
        let raw = Double(out.lx) / 32767.0
        return max(-1.0, min(1.0, abs(applied) > 0.01 ? applied : raw))
    }

    var body: some View {
        let r2Now = liveR2
        let l2Now = liveL2
        let lxNow = liveLX
        let speedInfo = V3MeaningInterpreter.calibratedSpeedInfo(
            s1State: out.s1.state,
            motionEma: out.s1.motionEma,
            egoSpeed: out.s0.egoSpeed,
            flowMagMean: out.s0.flowMagMean,
            finalR2: r2Now,
            finalL2: l2Now
        )

        VStack(alignment: .leading, spacing: 5) {
            HStack(spacing: 5) {
                Text("🎛️ 即時控制波形 (R2 / L2 / LX)")
                    .font(.system(size: 10.2, weight: .bold))
                    .foregroundColor(.cyan)
                    .lineLimit(1)
                Spacer(minLength: 2)
                Text(speedInfo.shortBadgeZh)
                    .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                    .foregroundColor(speedInfo.color)
                    .lineLimit(1)
            }

            HStack(spacing: 5) {
                controlReadout("R2 油門", String(format: "%3.0f%%", r2Now * 100.0), tint: .green)
                controlReadout("L2 煞/倒", String(format: "%3.0f%%", l2Now * 100.0), tint: .red)
                controlReadout("LX 轉向", String(format: "%+.2f", lxNow), tint: .cyan)
            }

            Canvas { ctx, size in
                let w = size.width
                let h = size.height
                guard w > 8, h > 8 else { return }

                let midY = h * 0.5
                var midPath = Path()
                midPath.move(to: CGPoint(x: 0, y: midY))
                midPath.addLine(to: CGPoint(x: w, y: midY))
                ctx.stroke(midPath, with: .color(.white.opacity(0.14)), style: StrokeStyle(lineWidth: 0.8, dash: [4, 4]))

                let pts = buffer.samples.isEmpty
                    ? [V3ControlWaveformBuffer.Sample(r2: r2Now, l2: l2Now, lx: lxNow)]
                    : buffer.samples
                let n = pts.count
                let stepX = w / CGFloat(max(1, Self.maxSamples - 1))
                let xOff = w - CGFloat(max(0, n - 1)) * stepX

                func buildPath(_ valueAt: (V3ControlWaveformBuffer.Sample) -> Double) -> Path {
                    var p = Path()
                    for (idx, s) in pts.enumerated() {
                        let x = xOff + CGFloat(idx) * stepX
                        let yNorm = max(0.0, min(1.0, valueAt(s)))
                        let y = h - CGFloat(yNorm) * (h - 6.0) - 3.0
                        if idx == 0 { p.move(to: CGPoint(x: x, y: y)) }
                        else { p.addLine(to: CGPoint(x: x, y: y)) }
                    }
                    return p
                }

                let r2Line = buildPath { $0.r2 }
                var r2Fill = r2Line
                if n >= 1 {
                    let lastX = xOff + CGFloat(n - 1) * stepX
                    r2Fill.addLine(to: CGPoint(x: lastX, y: h))
                    r2Fill.addLine(to: CGPoint(x: xOff, y: h))
                    r2Fill.closeSubpath()
                    ctx.fill(r2Fill, with: .color(.green.opacity(0.16)))
                }
                ctx.stroke(r2Line, with: .color(.green.opacity(0.92)), lineWidth: 1.6)

                let l2Line = buildPath { $0.l2 }
                var l2Fill = l2Line
                if n >= 1 {
                    let lastX = xOff + CGFloat(n - 1) * stepX
                    l2Fill.addLine(to: CGPoint(x: lastX, y: h))
                    l2Fill.addLine(to: CGPoint(x: xOff, y: h))
                    l2Fill.closeSubpath()
                    ctx.fill(l2Fill, with: .color(.red.opacity(0.18)))
                }
                ctx.stroke(l2Line, with: .color(.red.opacity(0.92)), lineWidth: 1.5)

                let lxLine = buildPath { 0.5 + $0.lx * 0.46 }
                ctx.stroke(lxLine, with: .color(.cyan.opacity(0.96)), lineWidth: 1.7)
            }
            .frame(maxWidth: .infinity, minHeight: 50, maxHeight: .infinity)
            .background(Color(red: 0.032, green: 0.044, blue: 0.072))
            .cornerRadius(6)
            .overlay(RoundedRectangle(cornerRadius: 6).stroke(Color.white.opacity(0.10), lineWidth: 0.7))

            HStack(spacing: 6) {
                miniBar("actConf", out.s0.actConf, tint: out.s0.actConf >= 0.48 ? .mint : .orange)
                miniBar("oodConf", out.s0.oodConf, tint: out.s0.oodConf >= 0.35 ? .cyan : .red)
                miniBar("stuck", out.s0.stuckProb, tint: out.s0.stuckProb >= 0.50 ? .red : .green)
            }
        }
        .padding(8)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .background(Color(red: 0.062, green: 0.084, blue: 0.132))
        .cornerRadius(9)
        .overlay(RoundedRectangle(cornerRadius: 9).stroke(Color.cyan.opacity(0.24), lineWidth: 0.9))
        .onAppear { buffer.start(model: model) }
        .onDisappear { buffer.stop() }
    }

    private func controlReadout(_ label: String, _ val: String, tint: Color) -> some View {
        HStack(spacing: 4) {
            Text(label)
                .font(.system(size: 8.0, weight: .semibold))
                .foregroundColor(.secondary)
            Spacer(minLength: 1)
            Text(val)
                .font(.system(size: 9.8, weight: .heavy, design: .monospaced))
                .monospacedDigit()
                .foregroundColor(tint)
        }
        .padding(.horizontal, 6)
        .padding(.vertical, 3)
        .frame(maxWidth: .infinity)
        .background(Color(red: 0.036, green: 0.048, blue: 0.076))
        .cornerRadius(5)
        .overlay(RoundedRectangle(cornerRadius: 5).stroke(tint.opacity(0.22), lineWidth: 0.7))
    }

    private func miniBar(_ label: String, _ val: Double, tint: Color) -> some View {
        let clamped = max(0.0, min(1.0, val.isFinite ? val : 0.0))
        return VStack(alignment: .leading, spacing: 2) {
            HStack(spacing: 2) {
                Text(label)
                    .font(.system(size: 7.6, weight: .semibold, design: .monospaced))
                    .foregroundColor(.secondary)
                Spacer(minLength: 1)
                Text(String(format: "%.0f%%", clamped * 100.0))
                    .font(.system(size: 7.8, weight: .bold, design: .monospaced))
                    .monospacedDigit()
                    .foregroundColor(tint)
            }
            GeometryReader { g in
                ZStack(alignment: .leading) {
                    RoundedRectangle(cornerRadius: 1.5).fill(Color.white.opacity(0.08))
                    RoundedRectangle(cornerRadius: 1.5).fill(tint.opacity(0.88))
                        .frame(width: clamped > 0.005 ? max(2, g.size.width * CGFloat(clamped)) : 0)
                }
            }
            .frame(height: 3)
        }
        .frame(maxWidth: .infinity)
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

    var body: some View {
        let out = model.v3Output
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
            let innerW = max(600, geo.size.width - pad * 2)
            let innerH = max(500, geo.size.height - pad * 2)

            // EXACT 50% / 50% EQUAL WIDTH & EQUAL HEIGHT (`16:9` box!) for Left PS5 Video & Right 3D Occupancy Voxel
            let halfCardW = floor((innerW - gap) * 0.5)
            let innerViewportW = max(240, halfCardW - 16)
            // Card chrome = 24px header + 24px footer + 10px spacing + 16px vertical padding = 74px
            let cardChromeH: CGFloat = 74
            let minBottomRowH: CGFloat = 215
            let maxTopViewportH = max(180, innerH - gap - minBottomRowH - cardChromeH)
            let exact16x9H = floor(innerViewportW * 9.0 / 16.0)
            let equalViewportH = min(maxTopViewportH, exact16x9H)
            let topCardH = equalViewportH + cardChromeH
            let botRowH = max(180, innerH - topCardH - gap)

            VStack(spacing: gap) {
                // TOP HALF: EXACT 50% / 50% EQUAL 16:9 LEFT PS5 VIDEO | RIGHT 3D OCCUPANCY VOXEL
                HStack(spacing: gap) {
                    // LEFT 50%: Live PS5 Video Card (IDENTICAL width, height, header, footer alignment as Right 3D Voxel!)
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

                        // Exact `16:9` Live PS5 Video Viewport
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

                        // Slim Footer matching Right Voxel Card's 24px footer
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

                    // RIGHT 50%: Live 3D Occupancy Voxel Card (EXACT SAME `halfCardW × topCardH` & `equalViewportH`!)
                    V3BEVOccupancyViewportCard(
                        previewRelay: model.worldModelV3.previewRelay,
                        initialGridFrame: model.worldModelV3.latestBEVGridFrame,
                        bev: out.bev25cm,
                        style: .heroEqual16x9,
                        fixedViewportHeight: equalViewportH
                    )
                    .frame(width: halfCardW, height: topCardH, alignment: .topLeading)
                }
                .frame(height: topCardH)

                // BOTTOM HALF: Zero-Scroll Compact AI Brain / Mission / R2-L2-LX Waveforms / V2 Score + xPU Bars
                HStack(spacing: gap) {
                    bottomCausalMissionCard(
                        meaning: meaning,
                        activeStack: activeStack,
                        out: out,
                        plan: plan
                    )
                    .frame(width: floor(innerW * 0.35), height: botRowH)

                    // Col 2 (34%): Live R2 / L2 / LX Control Waveform + S0 Safety
                    V3ControlWaveformCard(
                        model: model,
                        out: out,
                        isHumanTakeover: isTakeover
                    )
                    .frame(width: floor(innerW * 0.34), height: botRowH)

                    // Col 3 (31%): V2 Score / Sells Summary + Compact CPU/GPU/ANE xPU Bars
                    bottomScoreAndXpuCard(out: out, isTakeover: isTakeover)
                        .frame(maxWidth: .infinity, minHeight: botRowH, maxHeight: botRowH, alignment: .topLeading)
                }
                .frame(height: botRowH)
            }
            .padding(pad)
        }
        .background(Color(red: 0.043, green: 0.059, blue: 0.090))
    }

    private func bottomCausalMissionCard(
        meaning: V3CausalMeaningSnapshot,
        activeStack: [String],
        out: V3PipelineOutput,
        plan: V3S2PlanSnapshot
    ) -> some View {
        let sfDisplay: String = activeStack.isEmpty
            ? (out.fsmOverride.isEmpty ? "NEURAL / IDLE" : out.fsmOverride)
            : activeStack.joined(separator: " → ")

        return VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 5) {
                Text("🧠 AI 決策大腦 & 任務鏈")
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
                    .foregroundColor(.white.opacity(0.76))
                    .lineLimit(2)
            }
            .padding(6)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(Color(red: 0.036, green: 0.048, blue: 0.076))
            .cornerRadius(6)

            HStack(spacing: 4) {
                Text("SF:")
                    .font(.system(size: 8.4, weight: .bold, design: .monospaced))
                    .foregroundColor(.secondary)
                Text(sfDisplay)
                    .font(.system(size: 8.6, weight: .bold, design: .monospaced))
                    .foregroundColor(.cyan)
                    .lineLimit(1)
                    .truncationMode(.tail)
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

    private func bottomScoreAndXpuCard(out: V3PipelineOutput, isTakeover: Bool) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            V3CompactScoreboardV2Card(
                scoreboard: scoreboardMonitor.snapshot,
                vitality: model.v3LiveVitality,
                isHumanTakeover: isTakeover
            )

            Spacer(minLength: 0)

            VStack(alignment: .leading, spacing: 3) {
                Text("⚡ M4 xPU 硬體負載 (CPU / Metal GPU / ANE)")
                    .font(.system(size: 8.6, weight: .bold))
                    .foregroundColor(.secondary)
                V3LiveXPUStripView(model: model, out: out)
            }
        }
        .padding(8)
        .background(Color(red: 0.062, green: 0.084, blue: 0.132))
        .cornerRadius(9)
        .overlay(RoundedRectangle(cornerRadius: 9).stroke(Color.cyan.opacity(0.24), lineWidth: 0.9))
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
