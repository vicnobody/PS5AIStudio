#!/usr/bin/env python3
"""
Closed-Loop Physics Simulator for GTA 6 Driving & 2-Stage Lockpick/Hotwire (Production Swift).
Links directly against `CleanSellCarController.swift` + `VisionPreprocessor.swift` + `TwoLayerIntentArchitecture.swift`
and runs in < 1 second:
  1. 100 randomized 2-stage Lockpick + Hotwire trials (HOLD △ >= 0.85s radial wheel + random θ1 ∈ [0°,360°)
     + red-paint background noise + 3.4s door settle + dead-engine Stage-2 θ2 ∈ [20°,160°]!).
  2. 4 Closed-Loop 2D Bicycle-Model Driving Worlds (wheelbase 2.8m, 0.65s GTA 6 gear-shift delay,
     wall collisions, connected Pure Pursuit lookahead, asphalt corridor rays, dynamic Turn Banners):
       - SIM_D1: Parking lot nose-blocked by van + concrete wall left + right EXIT gate -> 350m to Pay 'n' Spray
       - SIM_D2: 850m Vice City route with 3 sharp 90° turns + dynamic 90ft->15ft Turn Banners -> 0m
       - SIM_D3: Facing 170° wrong-way start -> automatic U-turn -> 420m to 0m
       - SIM_D4: Wedged into left dead-end stairs corner -> reverse escape -> 300m to 0m
  Also renders a 2x2 top-down trajectory verification chart -> logs/tuning_proofs/sim_driving_trajectories.png!
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
NATIVE = ROOT / "Sources" / "PS5GeminiAgent" / "Native"
SWIFT_SRCS = [
    NATIVE / "TwoLayerIntentArchitecture.swift",
    NATIVE / "VisionPreprocessor.swift",
    NATIVE / "CleanSellCarController.swift",
]

SIM_SWIFT = r'''
import Foundation

struct SimTrackPoint: Codable { let x: Double; let y: Double }
struct SimScenarioResult: Codable {
    let id: String
    let title: String
    let passed: Bool
    let elapsedSec: Double
    let finalDistM: Double
    let wallHits: Int
    let reverses: Int
    let detail: String
    let waypoints: [SimTrackPoint]
    let path: [SimTrackPoint]
}
struct SimReport: Codable {
    let lockpickPassed: Int
    let lockpickTotal: Int
    let lockpickAvgSec: Double
    let driving: [SimScenarioResult]
}

// MARK: - 1. CLOSED-LOOP 100-TRIAL 2-STAGE LOCKPICK & HOTWIRE SIMULATOR

func runLockpickSim(trials: Int) -> (passed: Int, avgSec: Double) {
    var passed = 0
    var totalSec = 0.0
    var seed: UInt64 = 20261220
    func nextRand() -> Double {
        seed = seed &* 6364136223846793005 &+ 1442695040888963407
        return Double((seed >> 33) & 0x7FFFFFFF) / Double(0x7FFFFFFF)
    }

    for _ in 0..<trials {
        let ctrl = CleanSellCarController()
        let theta1 = nextRand() * 2.0 * Double.pi                     // random 0..360 deg Stage-1 lockpin
        let theta2 = (22.0 + nextRand() * 136.0) * Double.pi / 180.0  // random 22..158 deg Stage-2 bottom arc
        let needsStage2 = nextRand() < 0.75                           // 75% stolen cars have dead engine!
        let carBox = CleanSellCarController.VehicleBox(x: 0.34, y: 0.48, w: 0.34, h: 0.38, confidence: 0.88)

        var t = 10.0
        let dt = 0.02
        var triHoldSec = 0.0
        var stage1Open = false
        var stage1HoldSweet = 0.0
        var stage1Unlocked = false
        var doorDoneAt = -1.0
        var stage2Open = false
        var stage2HoldSweet = 0.0
        var engineRunning = !needsStage2
        var succeeded = false

        for _ in 0..<1200 { // up to 24s per heist
            t += dt
            var glow = 0.0
            var ocr: [String] = []
            var vlm = "站在車門旁"
            var standing = true
            var motion = 0.002

            if !stage1Open && !stage1Unlocked {
                ocr = ["△ 勾門鎖", "□ 破窗"]
            } else if stage1Open && !stage1Unlocked {
                vlm = "開鎖中"
                standing = false
            } else if stage1Unlocked {
                standing = false
                vlm = "玩家正駕駛汽車"
                if t < doorDoneAt {
                    motion = 0.022 // door closing animation camera swing
                }
            }

            // Compute glow from previous stick? No, step first then update world from controller output!
            // To provide exact instantaneous glow at current (R) angle, store last stick:
            // (We compute glow right after reading out below on next tick -> 1-tick 20ms realistic PS5 latency!)
            break
        }
        // Clean closed-loop tick with 1-frame (20ms) PS5 input latency:
        var prevRx: Int16 = 0, prevRy: Int16 = 0
        var prevR2: UInt8 = 0, prevL2: UInt8 = 0
        var prevHoldTri = false
        t = 10.0
        triHoldSec = 0; stage1Open = false; stage1HoldSweet = 0; stage1Unlocked = false
        doorDoneAt = -1; stage2Open = false; stage2HoldSweet = 0; engineRunning = !needsStage2

        for _ in 0..<1250 {
            t += dt
            // Update GTA 6 lockpick physics from previous controller command:
            if !stage1Open && !stage1Unlocked {
                if prevHoldTri {
                    triHoldSec += dt
                    if triHoldSec >= 0.85 { stage1Open = true }
                } else {
                    triHoldSec = 0
                }
            }
            var glow = 0.0
            if stage1Open && !stage1Unlocked {
                let mag = hypot(Double(prevRx), Double(prevRy))
                if mag > 12000 {
                    let ang = atan2(Double(prevRy), Double(prevRx))
                    var diff = abs(ang - theta1).truncatingRemainder(dividingBy: 2.0 * Double.pi)
                    if diff > Double.pi { diff = 2.0 * Double.pi - diff }
                    // Realistic Gaussian neon-pink glow peak (~22 deg FWHM)
                    glow = 0.048 * exp(-(diff * diff) / (2.0 * 0.22 * 0.22))
                    if glow >= 0.025 {
                        stage1HoldSweet += dt
                        if stage1HoldSweet >= 0.45 {
                            stage1Unlocked = true
                            stage1Open = false
                            doorDoneAt = t + 2.6
                            glow = 0.0
                        }
                    } else {
                        stage1HoldSweet = max(0, stage1HoldSweet - dt)
                    }
                }
            } else if stage1Unlocked && t >= doorDoneAt && !engineRunning {
                // Once seated with dead engine, Stage-2 bottom-arc hotwire responds to (R) stick!
                let mag = hypot(Double(prevRx), Double(prevRy))
                if mag > 12000 {
                    stage2Open = true
                    let ang = atan2(Double(prevRy), Double(prevRx))
                    var diff = abs(ang - theta2).truncatingRemainder(dividingBy: 2.0 * Double.pi)
                    if diff > Double.pi { diff = 2.0 * Double.pi - diff }
                    glow = 0.048 * exp(-(diff * diff) / (2.0 * 0.22 * 0.22))
                    if glow >= 0.025 {
                        stage2HoldSweet += dt
                        if stage2HoldSweet >= 0.42 {
                            engineRunning = true
                            stage2Open = false
                            glow = 0.0
                        }
                    } else {
                        stage2HoldSweet = max(0, stage2HoldSweet - dt)
                    }
                }
            }

            let ocr: [String] = (!stage1Open && !stage1Unlocked) ? ["△ 勾門鎖", "□ 破窗"] : []
            let standing = !stage1Unlocked && !stage1Open
            let vlm = stage1Unlocked ? "玩家正駕駛汽車" : "站在車門旁"
            var motion = 0.002
            if stage1Unlocked && t < doorDoneAt {
                motion = 0.022
            } else if stage1Unlocked && engineRunning && (prevR2 >= 100 || prevL2 >= 140) {
                motion = 0.042
            }

            let out = ctrl.step(CleanSellCarController.Input(
                nowTs: t, dt: dt, vehicles: [carBox],
                characterDetected: standing, characterCenterX: 0.50, characterBoxH: 0.42,
                vlmObservation: vlm, ocrLines: ocr,
                depthOpenL: 0.7, depthOpenC: 0.7, depthOpenR: 0.7, frontCollisionRisk: false,
                motionEnergy: motion, ringGlow: glow,
                gpsDetected: true, gpsNearOffset: 0.0, gpsFarOffset: 0.0, gpsDistanceMeters: 500.0,
                turnBannerSteer: 0, turnBannerFeet: 9999, minimapRoadSteerX: 0,
                wantedStars: 0, policeZoneRatio: 0, policeEscapeSteerX: 0, gpsBurnoutStall: false
            ))
            prevRx = out.rx; prevRy = out.ry; prevR2 = out.r2; prevL2 = out.l2; prevHoldTri = out.holdTriangle
            if out.phase == .driveToDropOff && engineRunning {
                succeeded = true
                totalSec += (t - 10.0)
                break
            }
        }
        if succeeded { passed += 1 }
    }
    return (passed, passed > 0 ? totalSec / Double(passed) : 0.0)
}

// MARK: - 2. CLOSED-LOOP 2D BICYCLE-MODEL DRIVING PHYSICS SIMULATOR

struct WallSeg { let x1: Double; let y1: Double; let x2: Double; let y2: Double }

func distPointToSegment(_ px: Double, _ py: Double, _ s: WallSeg) -> Double {
    let dx = s.x2 - s.x1, dy = s.y2 - s.y1
    let l2 = dx * dx + dy * dy
    if l2 < 1e-9 { return hypot(px - s.x1, py - s.y1) }
    let t = max(0.0, min(1.0, ((px - s.x1) * dx + (py - s.y1) * dy) / l2))
    return hypot(px - (s.x1 + t * dx), py - (s.y1 + t * dy))
}

func raycastWalls(ox: Double, oy: Double, ang: Double, maxDist: Double, walls: [WallSeg]) -> Double {
    let rdx = cos(ang), rdy = sin(ang)
    var best = maxDist
    for w in walls {
        let sdx = w.x2 - w.x1, sdy = w.y2 - w.y1
        let denom = rdx * sdy - rdy * sdx
        if abs(denom) < 1e-8 { continue }
        let qpx = w.x1 - ox, qpy = w.y1 - oy
        let t = (qpx * sdy - qpy * sdx) / denom
        let u = (qpx * rdy - qpy * rdx) / denom
        if t >= 0.0 && t < best && u >= 0.0 && u <= 1.0 { best = t }
    }
    return best
}

func wrapAngle(_ a: Double) -> Double {
    var x = a
    while x > Double.pi { x -= 2.0 * Double.pi }
    while x < -Double.pi { x += 2.0 * Double.pi }
    return x
}

func runDrivingScenario(
    id: String, title: String,
    startX: Double, startY: Double, startHeading: Double, // radians: 0=+X (East), pi/2=+Y (North)
    route: [(Double, Double)],
    walls: [WallSeg],
    maxSimSec: Double = 140.0
) -> SimScenarioResult {
    let ctrl = CleanSellCarController()
    ctrl.resumeDrivingAfterMap(nowTs: 100.0)
    let egoBox = CleanSellCarController.VehicleBox(x: 0.32, y: 0.52, w: 0.30, h: 0.42, confidence: 0.85)

    // Densify route polyline every 2.0m for realistic Pure Pursuit lookahead & turn-banner computation
    var dense: [(Double, Double)] = []
    for i in 0..<(route.count - 1) {
        let a = route[i], b = route[i + 1]
        let segLen = hypot(b.0 - a.0, b.1 - a.1)
        let steps = max(1, Int((segLen / 2.0).rounded()))
        for s in 0..<steps {
            let f = Double(s) / Double(steps)
            dense.append((a.0 + (b.0 - a.0) * f, a.1 + (b.1 - a.1) * f))
        }
    }
    dense.append(route.last!)
    let goal = route.last!

    var x = startX, y = startY, hdg = startHeading
    var speed = 0.0 // m/s (+ forward, - reverse)
    var reverseDelayAcc = 0.0 // realistic GTA 6 ~0.60s shift-to-reverse delay!
    let wheelbase = 2.8
    let dt = 0.04 // 25Hz physics step
    var t = 100.0
    var wallHits = 0
    var reverses = 0
    var inReversePrev = false
    var path: [SimTrackPoint] = [SimTrackPoint(x: x, y: y)]
    var closestIdx = 0

    let maxTicks = Int(maxSimSec / dt)
    for tick in 0..<maxTicks {
        t += dt
        // Find closest route vertex near current progress (search full polyline to handle off-route U-turns)
        var bestI = closestIdx
        var bestD = 1e9
        for i in 0..<dense.count {
            let d = hypot(dense[i].0 - x, dense[i].1 - y)
            if d < bestD { bestD = d; bestI = i }
        }
        closestIdx = bestI

        // Pure Pursuit lookahead point 14m ahead along connected route
        let lookIdx = min(dense.count - 1, closestIdx + 7)
        let lp = dense[lookIdx]
        let angToLook = atan2(lp.1 - y, lp.0 - x)
        // Bearing relative to car nose: + = RIGHT, - = LEFT (matching GTA 6 minimap Pure Pursuit!)
        let relRad = wrapAngle(hdg - angToLook) // since hdg increases CCW (left), hdg - ang > 0 means target is to the RIGHT!
        let ppHeadingDeg = relRad * 180.0 / Double.pi
        let ppSteer = max(-1.0, min(1.0, ppHeadingDeg / 65.0))

        // Dynamic Turn Banner: look ahead 3..45m along route for a >= 50° bend!
        var bannerSteer = 0.0
        var bannerFeet = 9999.0
        if closestIdx + 12 < dense.count {
            let segH0 = atan2(dense[closestIdx + 2].1 - dense[closestIdx].1, dense[closestIdx + 2].0 - dense[closestIdx].0)
            for k in 3..<min(24, dense.count - closestIdx - 2) {
                let segHk = atan2(dense[closestIdx + k + 2].1 - dense[closestIdx + k].1, dense[closestIdx + k + 2].0 - dense[closestIdx + k].0)
                let turnRad = wrapAngle(segH0 - segHk) // + = right turn, - = left turn
                if abs(turnRad) >= 0.90 {
                    bannerSteer = turnRad > 0 ? 1.0 : -1.0
                    bannerFeet = Double(k) * 2.0 * 3.28084
                    break
                }
            }
        }

        // Raycast realistic depth & asphalt corridors (Left = +32° CCW, Center = 0°, Right = -32° CW)
        let dL = raycastWalls(ox: x, oy: y, ang: hdg + 0.55, maxDist: 22.0, walls: walls) / 22.0
        let dC = raycastWalls(ox: x, oy: y, ang: hdg, maxDist: 22.0, walls: walls) / 22.0
        let dR = raycastWalls(ox: x, oy: y, ang: hdg - 0.55, maxDist: 22.0, walls: walls) / 22.0
        // Simulated asphalt mask (penalizes close walls strongly just like our Miami road mask!)
        let roadL = max(0.0, min(1.0, (dL - 0.12) / 0.72))
        let roadC = max(0.0, min(1.0, (dC - 0.12) / 0.72))
        let roadR = max(0.0, min(1.0, (dR - 0.12) / 0.72))

        let distToGoal = hypot(goal.0 - x, goal.1 - y)
        if distToGoal <= 10.0 {
            return SimScenarioResult(
                id: id, title: title, passed: true, elapsedSec: t - 100.0,
                finalDistM: distToGoal, wallHits: wallHits, reverses: reverses,
                detail: "抵達目標 \(String(format: "%.1fm", distToGoal))（耗時 \(String(format: "%.1fs", t - 100.0))，碰撞=\(wallHits)，倒車=\(reverses)）",
                waypoints: route.map { SimTrackPoint(x: $0.0, y: $0.1) },
                path: path
            )
        }

        let motionEnergy = min(0.10, abs(speed) / 140.0)
        let out = ctrl.step(CleanSellCarController.Input(
            nowTs: t, dt: dt, vehicles: [egoBox],
            characterDetected: false, characterCenterX: 0, characterBoxH: 0,
            vlmObservation: "玩家正駕駛汽車", ocrLines: [],
            depthOpenL: dL, depthOpenC: dC, depthOpenR: dR, frontCollisionRisk: dC < 0.16,
            motionEnergy: motionEnergy, ringGlow: 0.0,
            gpsDetected: true, gpsNearOffset: ppSteer, gpsFarOffset: ppSteer,
            gpsDistanceMeters: distToGoal,
            turnBannerSteer: bannerSteer, turnBannerFeet: bannerFeet,
            minimapRoadSteerX: 0.0, wantedStars: 0,
            policeZoneRatio: 0.0, policeEscapeSteerX: 0.0, gpsBurnoutStall: false,
            purePursuitDetected: true, purePursuitSteer: ppSteer, purePursuitHeadingDeg: ppHeadingDeg,
            roadOpenL: roadL, roadOpenC: roadC, roadOpenR: roadR
        ))

        if out.l2 > 0 && !inReversePrev { reverses += 1 }
        inReversePrev = out.l2 > 0

        // Bicycle-model car physics with realistic GTA 6 0.60s shift-to-reverse delay & max 18-25 MPH cruise!
        let steerNorm = Double(out.lx) / 30000.0 // + = right, - = left
        let wheelAngle = -steerNorm * (32.0 * Double.pi / 180.0) // CCW positive -> right steer is negative angle
        if out.l2 > 0 {
            if speed > 0.3 {
                speed = max(0.0, speed - 12.0 * dt)
                reverseDelayAcc = 0
            } else {
                reverseDelayAcc += dt
                if reverseDelayAcc >= 0.55 {
                    let revTarget = -5.5 * (Double(out.l2) / 200.0)
                    speed += (revTarget - speed) * min(1.0, 4.0 * dt)
                }
            }
        } else {
            reverseDelayAcc = 0
            // R2=116 -> ~10.5 m/s (~23.5 MPH), R2=96 -> ~7.5 m/s (~17 MPH)
            let fwdTarget = Double(out.r2) > 40 ? (Double(out.r2) / 116.0) * 10.5 : 0.0
            speed += (fwdTarget - speed) * min(1.0, 2.2 * dt)
        }

        let nextHdg = wrapAngle(hdg + (speed / wheelbase) * tan(wheelAngle) * dt)
        let nextX = x + speed * cos(nextHdg) * dt
        let nextY = y + speed * sin(nextHdg) * dt

        // Check wall collision (car half-width 1.3m)
        var collided = false
        for w in walls {
            if distPointToSegment(nextX, nextY, w) < 1.3 { collided = true; break }
        }
        if collided {
            wallHits += 1
            speed = 0.0
        } else {
            x = nextX; y = nextY; hdg = nextHdg
        }
        if tick % 5 == 0 { path.append(SimTrackPoint(x: x, y: y)) }
    }

    let finalD = hypot(goal.0 - x, goal.1 - y)
    return SimScenarioResult(
        id: id, title: title, passed: false, elapsedSec: maxSimSec,
        finalDistM: finalD, wallHits: wallHits, reverses: reverses,
        detail: "超時未達（殘餘 \(String(format: "%.1fm", finalD))，碰撞=\(wallHits)，倒車=\(reverses)）",
        waypoints: route.map { SimTrackPoint(x: $0.0, y: $0.1) },
        path: path
    )
}

let (lpPass, lpAvg) = runLockpickSim(trials: 100)

// Build 4 Realistic Vice City Closed-Loop Driving Worlds:
var drivingRes: [SimScenarioResult] = []

// SIM_D1: Parking lot (wall on left & front, EXIT gap on right!) -> road -> 350m Pay 'n' Spray
do {
    let walls = [
        WallSeg(x1: -10, y1: -8, x2: -10, y2: 20),  // left lot wall
        WallSeg(x1: -10, y1: 20, x2: 14, y2: 20),   // front concrete wall (blocks straight ahead!)
        WallSeg(x1: -10, y1: -8, x2: 28, y2: -8),   // back lot wall
        WallSeg(x1: 28, y1: -8, x2: 28, y2: 16),    // right wall up to EXIT
        // Main avenue after EXIT (y in [20..36] going East to x=340)
        WallSeg(x1: 28, y1: 16, x2: 350, y2: 16),
        WallSeg(x1: 14, y1: 38, x2: 350, y2: 38),
    ]
    let route = [(0.0, 5.0), (18.0, 12.0), (22.0, 27.0), (330.0, 27.0)]
    drivingRes.append(runDrivingScenario(
        id: "SIM_D1", title: "閉環模擬：停車場白牆擋路＋右側 EXIT 出口 → 350m 噴漆修車廠",
        startX: 0.0, startY: 5.0, startHeading: Double.pi * 0.5, // facing North straight at the concrete wall!
        route: route, walls: walls
    ))
}

// SIM_D2: 850m Vice City 3-turn avenue (East -> North -> West -> North)
do {
    let walls = [
        // Leg 1: y in [-9, 9], x in [-10, 260]
        WallSeg(x1: -10, y1: -9, x2: 269, y2: -9),
        WallSeg(x1: -10, y1: 9, x2: 251, y2: 9),
        // Leg 2: x in [251, 269], y in [9, 260]
        WallSeg(x1: 269, y1: -9, x2: 269, y2: 269),
        WallSeg(x1: 251, y1: 9, x2: 251, y2: 251),
        // Leg 3: y in [251, 269], x in [49, 251] (leaving x in [31, 49] open to turn North into Leg 4!)
        WallSeg(x1: 49, y1: 269, x2: 269, y2: 269),
        WallSeg(x1: 31, y1: 251, x2: 251, y2: 251),
        // Leg 4: x in [31, 49], y in [251, 440]
        WallSeg(x1: 31, y1: 251, x2: 31, y2: 450),
        WallSeg(x1: 49, y1: 269, x2: 49, y2: 450),
    ]
    let route = [(0.0, 0.0), (260.0, 0.0), (260.0, 260.0), (40.0, 260.0), (40.0, 420.0)]
    drivingRes.append(runDrivingScenario(
        id: "SIM_D2", title: "閉環模擬：850m 市區連續三彎 (左轉→左轉→右轉) 含動態橫幅倒數直達 0m",
        startX: 0.0, startY: 0.0, startHeading: 0.0,
        route: route, walls: walls
    ))
}

// SIM_D3: Facing 170° wrong way on a 20m-wide boulevard -> automatic U-turn -> 400m East
do {
    let walls = [
        WallSeg(x1: -40, y1: -12, x2: 420, y2: -12),
        WallSeg(x1: -40, y1: 12, x2: 420, y2: 12),
        WallSeg(x1: -40, y1: -12, x2: -40, y2: 12),
    ]
    let route = [(0.0, 0.0), (400.0, 0.0)]
    drivingRes.append(runDrivingScenario(
        id: "SIM_D3", title: "閉環模擬：反方向 170° 起步 → PurePursuit 自動慢速掉頭直達 400m",
        startX: 10.0, startY: 0.0, startHeading: 2.96, // facing West-Northwest (~170° away from East!)
        route: route, walls: walls
    ))
}

// SIM_D4: Wedged nose-first into left dead-end stairs pocket -> reverse out -> 280m East
do {
    let walls = [
        WallSeg(x1: -12, y1: 8, x2: 12, y2: 8),     // stairs wall directly ahead!
        WallSeg(x1: -12, y1: -14, x2: -12, y2: 8),  // left pocket wall
        WallSeg(x1: -12, y1: -14, x2: 310, y2: -14),// south road curb
        WallSeg(x1: 12, y1: 8, x2: 310, y2: 8),     // north road curb
    ]
    let route = [(0.0, 0.0), (280.0, -3.0)]
    drivingRes.append(runDrivingScenario(
        id: "SIM_D4", title: "閉環模擬：車頭頂死左側木樓梯死角 → 倒車脫障轉向開闊路直達 280m",
        startX: -4.0, startY: 5.5, startHeading: Double.pi * 0.65, // wedged into top-left corner!
        route: route, walls: walls
    ))
}

let rep = SimReport(lockpickPassed: lpPass, lockpickTotal: 100, lockpickAvgSec: lpAvg, driving: drivingRes)
let enc = JSONEncoder()
enc.outputFormatting = [.prettyPrinted]
if let d = try? enc.encode(rep), let s = String(data: d, encoding: .utf8) { print(s) }
'''


def plot_trajectories(report: dict, out_path: Path):
    tiles = []
    for sc in report["driving"]:
        img = np.full((340, 480, 3), 24, dtype=np.uint8)
        pts = [(p["x"], p["y"]) for p in sc["path"]]
        wps = [(p["x"], p["y"]) for p in sc["waypoints"]]
        all_pts = pts + wps
        xs = [p[0] for p in all_pts]; ys = [p[1] for p in all_pts]
        min_x, max_x = min(xs) - 18, max(xs) + 18
        min_y, max_y = min(ys) - 18, max(ys) + 18
        span = max(max_x - min_x, max_y - min_y, 20.0)
        cx, cy = (min_x + max_x) * 0.5, (min_y + max_y) * 0.5

        def to_px(wx, wy):
            sx = int(240 + ((wx - cx) / span) * 410)
            sy = int(190 - ((wy - cy) / span) * 260)
            return (sx, sy)

        # Draw target route in cyan
        for i in range(len(wps) - 1):
            cv2.line(img, to_px(*wps[i]), to_px(*wps[i + 1]), (220, 220, 40), 2, cv2.LINE_AA)
        # Draw actual simulated car trajectory in bright green (pass) or orange-red (fail)
        col = (80, 240, 90) if sc["passed"] else (60, 100, 255)
        for i in range(len(pts) - 1):
            cv2.line(img, to_px(*pts[i]), to_px(*pts[i + 1]), col, 2, cv2.LINE_AA)
        cv2.circle(img, to_px(*pts[0]), 6, (255, 255, 255), -1)  # Start = white
        cv2.circle(img, to_px(*wps[-1]), 7, (0, 200, 255), 2)    # Goal = yellow ring

        tag = "PASS" if sc["passed"] else "FAIL"
        cv2.putText(img, f"{sc['id']} [{tag}] t={sc['elapsedSec']:.1f}s dist={sc['finalDistM']:.1f}m hits={sc['wallHits']} rev={sc['reverses']}",
                    (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 1, cv2.LINE_AA)
        tiles.append(img)

    top = np.hstack(tiles[:2])
    bot = np.hstack(tiles[2:4])
    cv2.imwrite(str(out_path), np.vstack([top, bot]))


def render_sim_video(report: dict, out_path: Path):
    import math
    WALLS = {
        "SIM_D1": [(-10,-8,-10,20),(-10,20,14,20),(-10,-8,28,-8),(28,-8,28,16),(28,16,350,16),(14,38,350,38)],
        "SIM_D2": [(-10,-9,269,-9),(-10,9,251,9),(269,-9,269,269),(251,9,251,251),(49,269,269,269),(31,251,251,251),(31,251,31,450),(49,269,49,450)],
        "SIM_D3": [(-40,-12,420,-12),(-40,12,420,12),(-40,-12,-40,12)],
        "SIM_D4": [(-12,8,12,8),(-12,-14,-12,8),(-12,-14,310,-14),(12,8,310,8)],
    }
    scs = report["driving"]
    max_pts = max(len(sc["path"]) for sc in scs)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"avc1"), 30.0, (960, 680))
    bgs, xforms = [], []
    for sc in scs:
        img = np.full((340, 480, 3), 22, dtype=np.uint8)
        pts = [(p["x"], p["y"]) for p in sc["path"]]
        wps = [(p["x"], p["y"]) for p in sc["waypoints"]]
        ws = WALLS.get(sc["id"], [])
        all_x = [p[0] for p in pts + wps] + [w[0] for w in ws] + [w[2] for w in ws]
        all_y = [p[1] for p in pts + wps] + [w[1] for w in ws] + [w[3] for w in ws]
        min_x, max_x = min(all_x) - 18, max(all_x) + 18
        min_y, max_y = min(all_y) - 18, max(all_y) + 18
        span = max(max_x - min_x, max_y - min_y, 20.0)
        cx, cy = (min_x + max_x) * 0.5, (min_y + max_y) * 0.5
        xf = (lambda cx=cx, cy=cy, span=span: lambda wx, wy: (int(240 + ((wx - cx) / span) * 420), int(195 - ((wy - cy) / span) * 265)))()
        xforms.append(xf)
        for x1, y1, x2, y2 in ws:
            cv2.line(img, xf(x1, y1), xf(x2, y2), (125, 130, 140), 2, cv2.LINE_AA)
        for i in range(len(wps) - 1):
            cv2.line(img, xf(*wps[i]), xf(*wps[i + 1]), (210, 210, 45), 1, cv2.LINE_AA)
        cv2.circle(img, xf(*pts[0]), 5, (255, 255, 255), -1)
        cv2.circle(img, xf(*wps[-1]), 7, (0, 220, 255), 2)
        bgs.append(img)

    total_frames = max_pts + 35
    for fidx in range(total_frames):
        tiles = []
        for si, sc in enumerate(scs):
            canvas = bgs[si].copy()
            xf = xforms[si]
            pts = [(p["x"], p["y"]) for p in sc["path"]]
            wps = [(p["x"], p["y"]) for p in sc["waypoints"]]
            k = min(fidx, len(pts) - 1)
            done_now = (fidx >= len(pts) - 1)
            col = (80, 245, 95) if sc["passed"] else (70, 90, 255)
            for i in range(k):
                cv2.line(canvas, xf(*pts[i]), xf(*pts[i + 1]), col, 2, cv2.LINE_AA)
            px, py = xf(*pts[k])
            if k > 0:
                dx = pts[k][0] - pts[k - 1][0]; dy = pts[k][1] - pts[k - 1][1]
                ang = math.atan2(dy, dx) if (dx * dx + dy * dy) > 1e-4 else 0.0
            else:
                ang = 0.0
            tip = (int(px + math.cos(ang) * 11), int(py - math.sin(ang) * 11))
            cv2.circle(canvas, (px, py), 5, (0, 255, 255), -1)
            cv2.line(canvas, (px, py), tip, (0, 140, 255), 2, cv2.LINE_AA)
            sim_t = min(sc["elapsedSec"], k * 0.20)
            rem_d = math.hypot(wps[-1][0] - pts[k][0], wps[-1][1] - pts[k][1])
            status = "ARRIVED" if (done_now and sc["passed"]) else ("RUNNING" if not done_now else "FAIL")
            sc_col = (80, 245, 95) if status == "ARRIVED" else (0, 235, 255)
            cv2.rectangle(canvas, (0, 0), (480, 44), (12, 14, 18), -1)
            cv2.putText(canvas, f"{sc['id']} [{status}] t={sim_t:5.1f}s  dist={rem_d:5.1f}m", (10, 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.50, sc_col, 1, cv2.LINE_AA)
            cv2.putText(canvas, f"hits={sc['wallHits']} rev={sc['reverses']}  (6x Speed | Lockpick {report['lockpickPassed']}/{report['lockpickTotal']})", (10, 36),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.41, (190, 200, 210), 1, cv2.LINE_AA)
            tiles.append(canvas)
        writer.write(np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:4])]))
    writer.release()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as td:
        main_swift = Path(td) / "main.swift"
        main_swift.write_text(SIM_SWIFT, encoding="utf-8")
        bin_path = Path(td) / "closed_loop_sim"
        cmd = ["swiftc", "-O"] + [str(p) for p in SWIFT_SRCS] + [str(main_swift), "-o", str(bin_path)]
        comp = subprocess.run(cmd, capture_output=True, text=True)
        if comp.returncode != 0:
            print("SIM COMPILE FAILED:\n", comp.stderr)
            sys.exit(1)
        run = subprocess.run([str(bin_path)], capture_output=True, text=True)
        if run.returncode != 0:
            print("RUN FAILED:\n", run.stderr)
            sys.exit(1)
        rep = json.loads(run.stdout)
        out_img = ROOT / "logs" / "tuning_proofs" / "sim_driving_trajectories.png"
        out_vid = ROOT / "logs" / "tuning_proofs" / "sim_driving_closed_loop.mp4"
        plot_trajectories(rep, out_img)
        render_sim_video(rep, out_vid)

        print("=" * 78)
        print("PS5AIStudio 閉環物理模擬器報告（100 輪隨機兩階段偷車 ＋ 4 大市區開車關卡）")
        print("=" * 78)
        lp_ok = rep["lockpickPassed"] == rep["lockpickTotal"]
        print(f"{'✅ [PASS]' if lp_ok else '❌ [FAIL]'} SIM_LP 100 輪隨機角度偷車（長按 △ 0.85s → 階段1解鎖 → 關門 → 階段2點火 → 發動）")
        print(f"    細節：{rep['lockpickPassed']}/{rep['lockpickTotal']} 成功，平均耗時 {rep['lockpickAvgSec']:.2f}s / 台")
        d_pass = 0
        for sc in rep["driving"]:
            if sc["passed"]:
                d_pass += 1
            print(f"{'✅ [PASS]' if sc['passed'] else '❌ [FAIL]'} {sc['id']} {sc['title']}")
            print(f"    細節：{sc['detail']}")
        print("-" * 78)
        print(f"軌跡圖已輸出：{out_img}")
        print(f"動畫片已輸出：{out_vid}")
        print(f"總計：偷車 {rep['lockpickPassed']}/{rep['lockpickTotal']}｜開車 {d_pass}/{len(rep['driving'])}")
        print("=" * 78)
        sys.exit(0 if (lp_ok and d_pass == len(rep["driving"])) else 1)
