import Foundation

/// Pure snapshot builder that translates raw perception (`ANEPerceptionResult`, `DirectCVFrame`,
/// `IntentTargetLock`) into a decoupled, UI-ready `BEVRenderSnapshot`.
/// All pinhole projection (`1.20 * (distM + 5.0)`), nav-route curve math, and menu suppression
/// live here — keeping SwiftUI views (`ModelOutputsAndLayersPanel`) 100% pure rendering!
public enum BEVSnapshotBuilder {
    public static func build(
        ane: ANEPerceptionResult,
        cv: DirectCVFrame,
        target: IntentTargetLock,
        leftStickX: Double,
        isMenuSuppressed: Bool
    ) -> BEVRenderSnapshot {
        let cfg = BEVTuningStore.shared.current
        let fsd = ane.fsd
        let hasFSD = fsd.available && !fsd.lane.ysNorm.isEmpty
        let laneW = max(cfg.laneWidthMinM, min(cfg.laneWidthMaxM, hasFSD ? fsd.lane.laneWidthM : 3.6))
        let halfLane = laneW * 0.5
        let liveAimShiftM = (cv.laneDetected ? cv.laneAimOffset : (hasFSD ? fsd.lane.laneAimOffset : 0.0)) * 3.2

        var laneBands: [BEVLaneBandPoint] = []
        if !isMenuSuppressed {
            if hasFSD && fsd.lane.ysNorm.count >= 3 && fsd.lane.leftX.count == fsd.lane.ysNorm.count && fsd.lane.rightX.count == fsd.lane.ysNorm.count {
                for i in 0..<fsd.lane.ysNorm.count {
                    let yN = fsd.lane.ysNorm[i]
                    let dy = max(0.032, yN - fsd.lane.yHorizon)
                    let distM = max(2.0, min(26.0, (2.35 / dy) - 1.2))
                    let leftLatM = (fsd.lane.leftX[i] - 0.50) * cfg.pinholeScale * (distM + cfg.cameraOffsetM)
                    let rightLatM = (fsd.lane.rightX[i] - 0.50) * cfg.pinholeScale * (distM + cfg.cameraOffsetM)
                    let centerLatM = 0.5 * (leftLatM + rightLatM)
                    laneBands.append(BEVLaneBandPoint(
                        leftLatM: leftLatM,
                        rightLatM: rightLatM,
                        centerLatM: centerLatM,
                        distM: distM
                    ))
                }
            } else {
                for st in 0...8 {
                    let t = Double(st) / 8.0
                    let distM = t * 26.0
                    let cLat = liveAimShiftM * t * t
                    laneBands.append(BEVLaneBandPoint(
                        leftLatM: cLat - halfLane,
                        rightLatM: cLat + halfLane,
                        centerLatM: cLat,
                        distM: distM
                    ))
                }
            }
        }

        // Pre-compute 60 Hz GPS Navigation Route points in BEV meters
        var navPts: [BEVMetricPoint] = []
        let hasNav = !isMenuSuppressed && (cv.purePursuitDetected || cv.gpsDetected)
        if hasNav {
            let startLat = cv.purePursuitDetected ? max(-8.0, min(8.0, cv.purePursuitCteM)) : (cv.nearOffset * 4.5)
            let tanRad = (cv.purePursuitDetected ? cv.purePursuitTangentDeg : (cv.farOffset * 35.0)) * Double.pi / 180.0
            let curvRad = (cv.purePursuitDetected ? cv.purePursuitCurvatureDeg : (cv.curvature * 30.0)) * Double.pi / 180.0
            let navDist = cv.purePursuitDetected ? max(10.0, min(26.0, cv.purePursuitLookaheadM)) : 20.0
            for st in 0...10 {
                let t = Double(st) / 10.0
                let ang = tanRad + curvRad * t * t * 0.65
                let s = navDist * t
                navPts.append(BEVMetricPoint(latM: startLat + sin(ang) * s, distM: cos(ang) * s))
            }
        }

        let mem = fsd.bevMemory
        let trail = isMenuSuppressed ? [] : mem.egoTrail.compactMap { pt -> BEVMetricPoint? in
            guard pt.count >= 2 else { return nil }
            return BEVMetricPoint(latM: pt[0], distM: pt[1])
        }

        let obstacles: [BEVObstacleItem]
        if isMenuSuppressed || !hasFSD {
            obstacles = []
        } else if !mem.obstacles.isEmpty {
            obstacles = mem.obstacles.map { o in
                BEVObstacleItem(
                    lateralM: o.lateralM, distM: o.distM, widthM: o.widthM,
                    source: o.source, threat: o.threat, isMemoryGhost: o.isMemoryGhost,
                    fadeAlpha: o.fadeAlpha, vxMps: o.vxMps, vzMps: o.vzMps, ttcSeconds: o.ttcSeconds
                )
            }
        } else {
            obstacles = fsd.obstacles.map { o in
                BEVObstacleItem(
                    lateralM: o.lateralM, distM: o.distM, widthM: o.widthM,
                    source: o.source, threat: o.threat, isMemoryGhost: false,
                    fadeAlpha: 1.0, vxMps: 0, vzMps: 0, ttcSeconds: o.ttcSeconds
                )
            }
        }

        let wmItems = isMenuSuppressed ? [] : ane.worldMemory.map { e in
            BEVWorldMemoryItem(
                trackId: e.trackId, label: e.yoloLabel, fineLabelZh: e.fineLabelZh,
                xRightM: e.xRightM, zForwardM: e.zForwardM, visible: e.visible
            )
        }

        let steer = hasFSD ? (fsd.s0.s0Steer * 0.55 + leftStickX * 0.45) : leftStickX
        let avoidShift = hasFSD ? fsd.s0.obsAvoidShift : cv.obstacleAvoidShift
        let ghostCount = isMenuSuppressed ? 0 : mem.obstacles.filter(\.isMemoryGhost).count
        let hAim = ane.horizonAim

        return BEVRenderSnapshot(
            snapshotTimestamp: ane.timestamp,
            isMenuSuppressed: isMenuSuppressed,
            hasFSD: hasFSD,
            laneWidthM: laneW,
            laneLeftType: fsd.lane.leftType,
            laneRightType: fsd.lane.rightType,
            laneBands: laneBands,
            navRoutePoints: navPts,
            hasNavRoute: hasNav,
            egoTrail: trail,
            obstacles: obstacles,
            memoryGhostCount: ghostCount,
            worldMemory: wmItems,
            headingDeg: mem.headingDeg,
            steer: steer,
            avoidShift: avoidShift,
            targetActive: !isMenuSuppressed && target.active,
            targetLateralM: target.lateralM,
            targetDistM: target.distM,
            horizonAimActive: !isMenuSuppressed && hAim.available,
            horizonAimLatM: hAim.aimTargetLatM,
            horizonAimDistM: hAim.aimTargetDistM,
            horizonEvadingVehicle: hAim.evadingVehicle,
            horizonNavAligned: hAim.navAligned
        )
    }
}
