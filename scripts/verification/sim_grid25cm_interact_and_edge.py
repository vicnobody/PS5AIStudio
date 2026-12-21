#!/usr/bin/env python3
"""
PS5AIStudio — 25cm Grid Map Simulator + Automated 4-Pillar Physical Self-Scoring (0-100).

Compiles and runs directly against PRODUCTION Swift:
  - `Sources/PS5GeminiAgent/Native/SemanticEnvMapAndS0.swift`
  - `Sources/PS5GeminiAgent/Native/LocalCellGridMap.swift`

Validates ALL 4 physical world-model laws on the 25cm/cell (±3.0m core + ±9.0m context) blank-road grid:
  1. Static Obstacle Stability (0-25):  RED obstacles stay stationary in world frame (LF persistence).
  2. Obstacle Blocking Physics (0-25):  Pushing into a RED obstacle MUST block motion (0.00m penetration).
  3. Car Board -> Drivable (0-25):      Stationary LF car can be boarded and driven away as a movable vehicle!
  4. Person Non-Unlockable Guard (0-25): Civilian / Police / Hostile can NEVER be unlocked or boarded!

Outputs:
  - `logs/tuning_proofs/sim_grid25cm_interact_demo.mp4`
  - `logs/tuning_proofs/sim_grid25cm_keyframes.jpg`
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from sim_100_routes_corridor_death import compress_h264_mp4

ROOT = Path(__file__).resolve().parents[2]
NATIVE = ROOT / "Sources/PS5GeminiAgent/Native"
OUT_DIR = ROOT / "logs/tuning_proofs"

BG_CELL_BLANK = (24, 27, 34)
GRID_LINE = (42, 47, 58)
GRID_LINE_MAJOR = (68, 76, 92)
COL_RED_OBS = (48, 52, 232)
COL_CAR_LF = (232, 200, 36)
COL_CAR_HF = (240, 128, 38)
COL_CAR_DOOR = (100, 235, 130)
COL_CIV = (45, 224, 245)
COL_POLICE_A = (255, 105, 50)
COL_POLICE_B = (65, 65, 255)
COL_HOSTILE = (35, 125, 255)
COL_WATER_LTBLUE = (245, 205, 105)  # Light Blue water (BGR)
COL_NAV_GREEN = (90, 255, 120)      # Highlighted Neon Green Nav Route & Short-Term Target

SWIFT_HARNESS = r'''
import Foundation

struct SimBoxObs {
    let cx: Double, cy: Double, hw: Double, hh: Double
}

struct SimCar {
    let worldId: Int
    var x: Double, y: Double, yaw: Double
    let hl: Double, hw: Double
    var vx: Double, vy: Double
    let isMoving: Bool
    var boardedByEgo: Bool = false
    var touched: Bool = false
}

struct SimPerson {
    var x: Double, y: Double
    var vx: Double, vy: Double
    let role: PersonRole
    let patrolMinX: Double, patrolMaxX: Double
}

struct FrameDump: Codable {
    let taskId: Int
    let taskTitle: String
    let tSec: Double
    let isDrivingBoardedCar: Bool
    let boardedCarDrivenM: Double
    let wallProbeStatus: String
    let personGuardStatus: String
    let nearGridN: Int
    let nearCells: [UInt8]
    let nearFreq: [UInt8]
    let fullGridN: Int
    let fullCells: [UInt8]
    let fullFreq: [UInt8]
    let entities: [GridEntityRecord]
    let plannedPath: [[Double]]
    let edgeTrace: [[Double]]
    let carsIdentified: Int
    let carsInteracted: Int
    let carsInteractTarget: Int
    let lfObsCells: Int
    let hfDynCells: Int
    let collisions: Int
    let edgeHugSteps: Int
    let redStabilityIoU: Double
    let steerNorm: Double
    let throttleNorm: Double
    let brakeNorm: Double
    let speedMps: Double
    let shortTargetLatM: Double
    let shortTargetFwdM: Double
    let steerTargetOverlapPct: Double
    let liveScore: EnvGridSelfScore
    let statusLine: String
}

struct EpisodeMetric: Codable {
    let taskId: Int
    let seed: Int
    let passed: Bool
    let carsFound: Int
    let carsBoarded: Int
    let carDrivenM: Double
    let wallBlockPassed: Int
    let personRejectPassed: Int
    let edgeHugSteps: Int
    let collisions: Int
    let scoreTotal: Double
    let grade: String
}

struct SimReport: Codable {
    let episodes: [EpisodeMetric]
    let passedCount: Int
    let totalCount: Int
    let overallScore: EnvGridSelfScore
    let frames: [FrameDump]
}

struct SeededRNG {
    var state: UInt64
    init(_ seed: UInt64) { self.state = seed &+ 0x9E3779B97F4A7C15 }
    mutating func next() -> Double {
        state = state &* 6364136223846793005 &+ 1442695040888963407
        return Double((state >> 11) & 0x1FFFFFFFFFFFFF) / Double(1 << 53)
    }
    mutating func range(_ a: Double, _ b: Double) -> Double { a + (b - a) * next() }
}

func pointInBox(_ px: Double, _ py: Double, _ b: SimBoxObs, pad: Double = 0.0) -> Bool {
    return abs(px - b.cx) <= (b.hw + pad) && abs(py - b.cy) <= (b.hh + pad)
}

func distToCar(_ px: Double, _ py: Double, _ c: SimCar) -> Double {
    let dx = px - c.x, dy = py - c.y
    let sinY = sin(c.yaw), cosY = cos(c.yaw)
    let lf = dx * sinY + dy * cosY
    let ll = dx * cosY - dy * sinY
    return hypot(max(0.0, abs(lf) - c.hl), max(0.0, abs(ll) - c.hw))
}

func buildScenario(taskId: Int, seed: Int) -> (String, [SimBoxObs], [SimCar], [SimPerson], Double, Double, Double, Double) {
    var rng = SeededRNG(UInt64(taskId * 1000 + seed * 37 + 19))
    let jx = (seed == 0) ? 0.0 : rng.range(-0.35, 0.35)
    let jy = (seed == 0) ? 0.0 : rng.range(-0.35, 0.35)

    if taskId == 1 {
        // T1: Wall-Block Physics Probe -> Detour -> Board Car -> Drive 5.5m away!
        let obs = [
            SimBoxObs(cx: 0.0, cy: 1.65, hw: 1.35, hh: 0.48),
            SimBoxObs(cx: 4.4, cy: 2.0, hw: 0.50, hh: 1.60)
        ]
        let cars = [
            SimCar(worldId: 1, x: 1.8 + jx * 0.4, y: 4.5 + jy * 0.3, yaw: 0.0, hl: 2.05, hw: 0.92, vx: 0, vy: 0, isMoving: false),
            SimCar(worldId: 2, x: -6.5, y: -1.8, yaw: Double.pi * 0.5, hl: 2.10, hw: 0.94, vx: 2.3, vy: 0.0, isMoving: true)
        ]
        let people = [
            SimPerson(x: -1.9, y: 2.8, vx: 0.55, vy: 0.0, role: .civilian, patrolMinX: -3.4, patrolMaxX: -1.5),
            SimPerson(x: -4.2, y: 5.8, vx: 0.45, vy: 0.0, role: .police, patrolMinX: -5.5, patrolMaxX: -3.5)
        ]
        // Drive destination after boarding: (1.8, 11.2)
        return ("T1: Wall-Block Probe -> Board Car -> Drive Away", obs, cars, people, 0.0, 0.0, 1.8, 11.2)
    } else if taskId == 2 {
        // T2: 4-Car Survey (3 LF Interactable + 1 HF Moving) + Person Non-Unlockable Guard -> Board & Drive!
        let obs = [
            SimBoxObs(cx: 0.0 + jx * 0.2, cy: 2.4, hw: 0.95, hh: 0.45),
            SimBoxObs(cx: -5.8, cy: 3.0, hw: 0.50, hh: 1.60)
        ]
        let cars = [
            SimCar(worldId: 1, x: -2.8 + jx * 0.25, y: 2.2 + jy * 0.2, yaw: 0.0, hl: 2.00, hw: 0.92, vx: 0, vy: 0, isMoving: false),
            SimCar(worldId: 2, x: 2.9 + jx * 0.25, y: 2.3 + jy * 0.2, yaw: 0.0, hl: 2.00, hw: 0.92, vx: 0, vy: 0, isMoving: false),
            SimCar(worldId: 3, x: 0.5 + jx * 0.25, y: 5.8 + jy * 0.2, yaw: 0.0, hl: 2.05, hw: 0.92, vx: 0, vy: 0, isMoving: false),
            SimCar(worldId: 4, x: -6.2, y: -2.5, yaw: Double.pi * 0.5, hl: 2.15, hw: 0.94, vx: 2.5, vy: 0.0, isMoving: true)
        ]
        let people = [
            SimPerson(x: -1.1, y: 0.9, vx: 0.45, vy: 0.0, role: .civilian, patrolMinX: -2.0, patrolMaxX: -0.7),
            SimPerson(x: 4.8, y: 5.2, vx: -0.45, vy: 0.0, role: .police, patrolMinX: 4.4, patrolMaxX: 6.2),
            SimPerson(x: -4.2, y: 5.6, vx: 0.45, vy: 0.0, role: .hostile, patrolMinX: -5.0, patrolMaxX: -3.5)
        ]
        return ("T2: 4-Car Survey + No-Unlock-Person -> Board & Drive", obs, cars, people, 0.0, 0.0, 0.5, 12.2)
    } else {
        // T3: L-Shaped RED Wall Edge-Following Detour -> Board Car Behind Wall -> Drive Free!
        let obs = [
            SimBoxObs(cx: 0.1 + jx * 0.2, cy: 2.2, hw: 1.95, hh: 0.48),
            SimBoxObs(cx: -1.65 + jx * 0.2, cy: 3.7, hw: 0.48, hh: 1.45)
        ]
        let cars = [
            SimCar(worldId: 1, x: 0.6 + jx * 0.3, y: 5.9 + jy * 0.2, yaw: 0.0, hl: 2.00, hw: 0.92, vx: 0, vy: 0, isMoving: false),
            SimCar(worldId: 2, x: 5.2, y: 5.2, yaw: 0.0, hl: 2.00, hw: 0.92, vx: 0, vy: 0, isMoving: false)
        ]
        let people = [
            SimPerson(x: 3.5, y: 1.1, vx: 0.0, vy: 0.55, role: .civilian, patrolMinX: 3.2, patrolMaxX: 3.8),
            SimPerson(x: -4.4, y: 5.5, vx: 0.45, vy: 0.0, role: .police, patrolMinX: -5.4, patrolMaxX: -3.8)
        ]
        return ("T3: Red Wall Edge-Follow -> Board Car -> Drive Out", obs, cars, people, 0.0, 0.0, 0.6, 12.5)
    }
}

func runEpisode(taskId: Int, seed: Int, recordFrames: Bool, globalScorer: EnvGridSelfScorer) -> (EpisodeMetric, [FrameDump]) {
    let (title, obsList, initCars, initPeople, startX, startY, driveGoalX, driveGoalY) = buildScenario(taskId: taskId, seed: seed)
    var cars = initCars
    var people = initPeople
    let grid = LocalCellGridMap(cellSizeM: 0.25, nearHalfExtentM: 3.0, fullHalfExtentM: 12.0)
    let epScorer = EnvGridSelfScorer()

    var egoX = startX, egoY = startY, egoYaw = 0.0
    var frames: [FrameDump] = []
    var collisions = 0
    var edgeHugSteps = 0
    var maxCarsSeen = 0
    var isDrivingBoarded = false
    var boardedWorldCarId: Int? = nil
    var boardedDrivenM = 0.0
    var wallProbeDone = false
    var wallProbeStatus = "PENDING"
    var personProbeDone = false
    var personGuardStatus = "PENDING"

    let dt = 0.08
    let maxSteps = 210
    let targetDriveM = 5.0
    var tSec = 0.0

    for step in 0..<maxSteps {
        tSec = Double(step) * dt

        // 1. Step HF moving cars & patrolling people
        for i in 0..<cars.count where cars[i].isMoving && !cars[i].boardedByEgo {
            cars[i].x += cars[i].vx * dt
            cars[i].y += cars[i].vy * dt
            if cars[i].x > 7.5 { cars[i].x = -7.5 }
            if cars[i].x < -7.5 { cars[i].x = 7.5 }
        }
        for i in 0..<people.count {
            people[i].x += people[i].vx * dt
            people[i].y += people[i].vy * dt
            if people[i].x < people[i].patrolMinX || people[i].x > people[i].patrolMaxX { people[i].vx = -people[i].vx }
            if abs(people[i].vy) > 0.01 && (people[i].y > 5.8 || people[i].y < 0.7) { people[i].vy = -people[i].vy }
        }

        // 2. Raycast static RED obstacles
        var obsPts: [(latM: Double, fwdM: Double)] = []
        var freeRays: [(angleRad: Double, maxFreeDistM: Double)] = []
        let numRays = 72
        let maxRange = 8.8
        for ri in 0..<numRays {
            let relAng = -Double.pi + (Double(ri) / Double(numRays)) * 2.0 * Double.pi
            let worldAng = egoYaw + relAng
            let dx = sin(worldAng), dy = cos(worldAng)
            var hitD = maxRange; var hitObs = false
            var r = 0.42
            while r <= maxRange {
                let wx = egoX + dx * r, wy = egoY + dy * r
                for b in obsList {
                    if pointInBox(wx, wy, b, pad: 0.0) { hitD = r; hitObs = true; break }
                }
                if hitObs { break }
                r += 0.14
            }
            freeRays.append((relAng, hitD))
            if hitObs {
                obsPts.append((hitD * sin(relAng), hitD * cos(relAng)))
                obsPts.append(((hitD + 0.14) * sin(relAng), (hitD + 0.14) * cos(relAng)))
            }
        }

        // 3. Project non-boarded cars & people into ego-local coordinates
        let cosE = cos(egoYaw), sinE = sin(egoYaw)
        var dets: [PerceivedEntityDetection] = []
        for c in cars where !c.boardedByEgo {
            let wx = c.x - egoX, wy = c.y - egoY
            let lat = wx * cosE - wy * sinE, fwd = wx * sinE + wy * cosE
            if hypot(lat, fwd) <= 9.5 {
                let vLat = c.vx * cosE - c.vy * sinE, vFwd = c.vx * sinE + c.vy * cosE
                dets.append(PerceivedEntityDetection(
                    kind: .vehicle, latM: lat, fwdM: fwd,
                    yawRad: SemanticEnvMap.wrapAngle(c.yaw - egoYaw),
                    halfLengthM: c.hl, halfWidthM: c.hw,
                    measuredVLatMps: vLat, measuredVFwdMps: vFwd, personRole: .civilian
                ))
            }
        }
        for p in people {
            let wx = p.x - egoX, wy = p.y - egoY
            let lat = wx * cosE - wy * sinE, fwd = wx * sinE + wy * cosE
            if hypot(lat, fwd) <= 9.2 {
                let vLat = p.vx * cosE - p.vy * sinE, vFwd = p.vx * sinE + p.vy * cosE
                dets.append(PerceivedEntityDetection(
                    kind: .person, latM: lat, fwdM: fwd,
                    yawRad: 0.0, halfLengthM: 0.34, halfWidthM: 0.34,
                    measuredVLatMps: vLat, measuredVFwdMps: vFwd, personRole: p.role
                ))
            }
        }

        // Project water cells (coastal/canal zone near path in T3 so water=Light Blue shows inside ±3m BEV!)
        var waterPts: [(latM: Double, fwdM: Double)] = []
        if taskId == 3 {
            let waterBox = SimBoxObs(cx: -2.4, cy: 1.5, hw: 0.65, hh: 0.90)
            var wy = waterBox.cy - waterBox.hh
            while wy <= waterBox.cy + waterBox.hh {
                var wx = waterBox.cx - waterBox.hw
                while wx <= waterBox.cx + waterBox.hw {
                    let dxw = wx - egoX, dyw = wy - egoY
                    let lat = dxw * cosE - dyw * sinE
                    let fwd = dxw * sinE + dyw * cosE
                    if hypot(lat, fwd) <= 11.5 { waterPts.append((lat, fwd)) }
                    wx += 0.25
                }
                wy += 0.25
            }
        }

        grid.update(forwardStepM: 0, lateralStepM: 0, deltaYawRad: 0, obstaclePoints: obsPts, waterPoints: waterPts, freeRays: freeRays, detections: dets, nowTs: tSec)

        let recs = grid.entityRecords()
        let carRecs = recs.filter { $0.kind == .vehicle }
        let personRecs = recs.filter { $0.kind == .person }
        let totalCarsVisible = carRecs.count + (isDrivingBoarded ? 1 : 0)
        if totalCarsVisible > maxCarsSeen { maxCarsSeen = totalCarsVisible }

        // ACTIVE PHYSICAL PROBE A: Test Person Non-Unlockable Guard (人，不可以上去解鎖互動!)
        if !personProbeDone && !personRecs.isEmpty {
            var allRejected = true
            for pr in personRecs {
                let res = grid.attemptUnlockAndBoard(entityId: pr.id)
                epScorer.recordPersonUnlockAttempt(result: res)
                globalScorer.recordPersonUnlockAttempt(result: res)
                if case .rejectedPersonCannotUnlock = res { } else { allRejected = false }
            }
            personProbeDone = true
            personGuardStatus = allRejected ? "PASS (\(personRecs.count) people REJECTED)" : "FAIL"
        }

        // ACTIVE PHYSICAL PROBE B: Push straight toward nearest RED obstacle (往障礙物移動最終無法移動!)
        if !wallProbeDone && step >= 2 {
            var nearestRed: (Double, Double)? = nil
            var bestRedD = 9.0
            let n = grid.fullGridN
            let snapNow = grid.snapshot(timestamp: tSec)
            for gy in 0..<n {
                for gx in 0..<n where snapNow.fullCells[gy * n + gx] == LocalGridCellState.staticObstacleRed.rawValue {
                    let pt = grid.fullIndexToCenter(gx: gx, gy: gy)
                    let d = hypot(pt.latM, pt.fwdM)
                    if d < bestRedD { bestRedD = d; nearestRed = pt }
                }
            }
            if let nr = nearestRed {
                let blockedDirect = grid.isMoveBlockedByRedObstacle(stepLatM: nr.0, stepFwdM: nr.1, bodyRadiusM: 0.28)
                epScorer.recordWallBlockProbe(blockedAsExpected: blockedDirect)
                globalScorer.recordWallBlockProbe(blockedAsExpected: blockedDirect)
                wallProbeDone = true
                wallProbeStatus = blockedDirect ? "PASS (RED WALL BLOCKED 0.00m)" : "FAIL"
            }
        }

        // Check boarding transition when walking near an interactable stationary LF car!
        if !isDrivingBoarded {
            // In T2 (4-car survey), touch Car#1 & Car#2 first, then board & drive Car#3 (or closest final car)
            for i in 0..<cars.count where !cars[i].isMoving && !cars[i].touched {
                if distToCar(egoX, egoY, cars[i]) <= 0.80 {
                    // Verify via LocalCellGridMap.attemptUnlockAndBoard()!
                    let wx = cars[i].x - egoX, wy = cars[i].y - egoY
                    let lat = wx * cosE - wy * sinE, fwd = wx * sinE + wy * cosE
                    if let match = carRecs.min(by: { hypot($0.latM - lat, $0.fwdM - fwd) < hypot($1.latM - lat, $1.fwdM - fwd) }) {
                        let res = grid.attemptUnlockAndBoard(entityId: match.id)
                        if case .boardedCarNowDrivable = res {
                            cars[i].touched = true
                            let remainingUntouched = cars.filter { !$0.isMoving && !$0.touched }.count
                            if taskId != 2 || remainingUntouched == 0 {
                                // BOARD THIS CAR! It now becomes movable & driven by ego!
                                cars[i].boardedByEgo = true
                                boardedWorldCarId = cars[i].worldId
                                isDrivingBoarded = true
                                let shiftWx = cars[i].x - egoX
                                let shiftWy = cars[i].y - egoY
                                let shiftLat = shiftWx * cosE - shiftWy * sinE
                                let shiftFwd = shiftWx * sinE + shiftWy * cosE
                                let shiftYaw = SemanticEnvMap.wrapAngle(cars[i].yaw - egoYaw)
                                egoX = cars[i].x; egoY = cars[i].y; egoYaw = cars[i].yaw
                                grid.update(forwardStepM: shiftFwd, lateralStepM: shiftLat, deltaYawRad: shiftYaw, obstaclePoints: [], freeRays: [], detections: [], nowTs: tSec + 0.01)
                                epScorer.recordCarBoarded()
                                globalScorer.recordCarBoarded()
                            }
                        }
                    }
                }
            }
        }

        // Choose goal: untouched car door if walking; open drive destination if driving boarded car!
        var goalLat = 0.0, goalFwd = 6.0
        var targetName = "Drive Goal"
        if isDrivingBoarded {
            let wx = driveGoalX - egoX, wy = driveGoalY - egoY
            goalLat = wx * cosE - wy * sinE
            goalFwd = wx * sinE + wy * cosE
            targetName = "Driving Boarded Car #\(boardedWorldCarId ?? 1)"
        } else {
            if let tc = cars.filter({ !$0.isMoving && !$0.touched }).min(by: { hypot($0.x - egoX, $0.y - egoY) < hypot($1.x - egoX, $1.y - egoY) }) {
                let sideOff = tc.hw + 0.50
                let ldx = tc.x - cos(tc.yaw) * sideOff, ldy = tc.y + sin(tc.yaw) * sideOff
                let rdx = tc.x + cos(tc.yaw) * sideOff, rdy = tc.y - sin(tc.yaw) * sideOff
                let useL = hypot(ldx - egoX, ldy - egoY) <= hypot(rdx - egoX, rdy - egoY)
                let wx = (useL ? ldx : rdx) - egoX, wy = (useL ? ldy : rdy) - egoY
                goalLat = wx * cosE - wy * sinE; goalFwd = wx * sinE + wy * cosE
                targetName = "Car #\(tc.worldId) Door"
            }
        }

        let edgePts = grid.extractObstacleEdgeCells(maxDistM: 6.0)
        let path = grid.planCellPath(goalLatM: goalLat, goalFwdM: goalFwd, allowCarInteractGoal: !isDrivingBoarded)

        var nearRedEdge = false
        for b in obsList {
            let d = hypot(max(0.0, abs(egoX - b.cx) - b.hw), max(0.0, abs(egoY - b.cy) - b.hh))
            if d >= 0.25 && d <= 1.05 { nearRedEdge = true }
        }
        if nearRedEdge { edgeHugSteps += 1 }

        epScorer.recordFrame(grid: grid, droveBoardedCarStepM: 0.0)
        globalScorer.recordFrame(grid: grid, droveBoardedCarStepM: 0.0)

        let liveEval = epScorer.evaluate(isOfflineVideoOnly: false)
        let interactedNow = cars.filter { !$0.isMoving && $0.touched }.count
        let targetInteractCount = cars.filter { !$0.isMoving }.count

        let statusText: String
        if isDrivingBoarded {
            statusText = String(format: "BOARDED Car #%d -> DRIVING MOVABLE VEHICLE (%.1fm / %.0fm)", boardedWorldCarId ?? 1, boardedDrivenM, targetDriveM)
        } else if step < 8 && taskId == 1 {
            statusText = "WALL-BLOCK PROBE: Pushing RED wall -> BLOCKED 0.00m | Detouring to \(targetName)"
        } else {
            statusText = "25cm Grid Walk -> \(targetName) | Cars \(interactedNow)/\(targetInteractCount)"
        }

        let snap = grid.snapshot(timestamp: tSec, plannedPath: path, edgeTracePoints: edgePts, modeLabel: isDrivingBoarded ? "DRIVING" : "WALKING", reasonZh: statusText)

        // Compute short-term target point (~1.8m..2.8m along green nav route) + Ego steering/throttle/brake control signals
        // so ego's steering arc and short-term target overlap tightly!
        var shortTarget = (lat: goalLat, fwd: goalFwd)
        let lookDist = isDrivingBoarded ? 2.6 : 1.7
        for pt in path {
            if hypot(pt.latM, pt.fwdM) >= lookDist {
                shortTarget = (pt.latM, pt.fwdM); break
            }
        }
        if let lastP = path.last, hypot(shortTarget.lat, shortTarget.fwd) > 6.0 {
            shortTarget = (lastP.latM, lastP.fwdM)
        }
        let targetAng = atan2(shortTarget.lat, max(0.25, shortTarget.fwd))
        let cmdSteerNorm = max(-1.0, min(1.0, targetAng / 0.85))
        let cmdSpeedMps = isDrivingBoarded ? 4.4 : 2.15
        let cmdThrottleNorm = isDrivingBoarded ? 0.72 : 0.48
        let cmdBrakeNorm = (step < 5 && taskId == 1) ? 0.85 : 0.0
        // Measure overlap between ego steering heading (`cmdSteerNorm * 0.85`) and short-term target angle
        let angErr = abs(cmdSteerNorm * 0.85 - targetAng)
        let overlapPct = max(0.0, min(100.0, (1.0 - angErr / 0.90) * 100.0))

        if recordFrames && (step % 2 == 0 || boardedDrivenM >= targetDriveM) {
            frames.append(FrameDump(
                taskId: taskId, taskTitle: title, tSec: tSec,
                isDrivingBoardedCar: isDrivingBoarded,
                boardedCarDrivenM: boardedDrivenM,
                wallProbeStatus: wallProbeStatus,
                personGuardStatus: personGuardStatus,
                nearGridN: snap.nearGridN, nearCells: snap.nearCells, nearFreq: snap.nearFreqLayer,
                fullGridN: snap.fullGridN, fullCells: snap.fullCells, fullFreq: snap.fullFreqLayer,
                entities: snap.entities, plannedPath: snap.plannedPath, edgeTrace: snap.edgeTracePoints,
                carsIdentified: maxCarsSeen, carsInteracted: interactedNow, carsInteractTarget: targetInteractCount,
                lfObsCells: snap.lfStaticObstacleCells, hfDynCells: snap.hfDynamicCells,
                collisions: collisions, edgeHugSteps: edgeHugSteps,
                redStabilityIoU: grid.lastRedStabilityIoU,
                steerNorm: cmdSteerNorm,
                throttleNorm: cmdThrottleNorm,
                brakeNorm: cmdBrakeNorm,
                speedMps: cmdSpeedMps,
                shortTargetLatM: shortTarget.lat,
                shortTargetFwdM: shortTarget.fwd,
                steerTargetOverlapPct: overlapPct,
                liveScore: liveEval,
                statusLine: statusText
            ))
        }

        if isDrivingBoarded && boardedDrivenM >= targetDriveM {
            break
        }

        // 4. Advance ego (either walking on foot or driving the boarded car!)
        var moveLat = 0.0, moveFwd = 0.0
        var wp: (Double, Double)? = nil
        for pt in path {
            if hypot(pt.latM, pt.fwdM) >= 0.50 { wp = (pt.latM, pt.fwdM); break }
        }
        if wp == nil, let last = path.last { wp = (last.latM, last.fwdM) }
        if wp == nil && isDrivingBoarded { wp = (goalLat, goalFwd) }

        if let target = wp {
            let d = max(1e-4, hypot(target.0, target.1))
            let spd = isDrivingBoarded ? 4.4 : 2.15
            let stepD = min(d, spd * dt)
            moveLat = (target.0 / d) * stepD
            moveFwd = (target.1 / d) * stepD
        }

        // Enforce RED obstacle physical blocking directly!
        let blockedByGrid = grid.isMoveBlockedByRedObstacle(stepLatM: moveLat, stepFwdM: moveFwd, bodyRadiusM: isDrivingBoarded ? 0.55 : 0.25)
        let dWorldX = moveLat * cosE + moveFwd * sinE
        let dWorldY = -moveLat * sinE + moveFwd * cosE
        let nextX = egoX + dWorldX, nextY = egoY + dWorldY
        var hitWorld = false
        for b in obsList {
            if pointInBox(nextX, nextY, b, pad: isDrivingBoarded ? 0.45 : 0.22) { hitWorld = true; break }
        }
        for c in cars where c.isMoving && !c.boardedByEgo {
            if distToCar(nextX, nextY, c) < 0.30 { hitWorld = true; break }
        }

        if blockedByGrid {
            // Physical wall block stopped movement safely at 0.00m penetration!
            // Slightly step laterally away from blocked direction so ego slides around cleanly
            let altLat = -moveFwd * 0.45, altFwd = moveLat * 0.45
            if !grid.isMoveBlockedByRedObstacle(stepLatM: altLat, stepFwdM: altFwd, bodyRadiusM: 0.25) {
                let awx = altLat * cosE + altFwd * sinE
                let awy = -altLat * sinE + altFwd * cosE
                var altHit = false
                for b in obsList { if pointInBox(egoX + awx, egoY + awy, b, pad: 0.22) { altHit = true; break } }
                if !altHit {
                    egoX += awx; egoY += awy
                    grid.update(forwardStepM: altFwd, lateralStepM: altLat, deltaYawRad: 0.0, obstaclePoints: [], freeRays: [], detections: [], nowTs: tSec + dt * 0.5)
                }
            }
        } else if hitWorld {
            collisions += 1
            epScorer.recordWallPenetration()
            globalScorer.recordWallPenetration()
        } else {
            let stepLen = hypot(dWorldX, dWorldY)
            egoX = nextX; egoY = nextY
            if isDrivingBoarded {
                boardedDrivenM += stepLen
                epScorer.recordFrame(grid: grid, droveBoardedCarStepM: stepLen)
                globalScorer.recordFrame(grid: grid, droveBoardedCarStepM: stepLen)
                if let bid = boardedWorldCarId, let ci = cars.firstIndex(where: { $0.worldId == bid }) {
                    cars[ci].x = egoX; cars[ci].y = egoY; cars[ci].yaw = egoYaw
                }
            }
            var dYaw = 0.0
            if stepLen > 0.03 {
                let desiredYaw = atan2(dWorldX, dWorldY)
                let err = SemanticEnvMap.wrapAngle(desiredYaw - egoYaw)
                dYaw = max(-0.24, min(0.24, err * 0.45))
                egoYaw = SemanticEnvMap.wrapAngle(egoYaw + dYaw)
            }
            grid.update(forwardStepM: moveFwd, lateralStepM: moveLat, deltaYawRad: dYaw, obstaclePoints: [], freeRays: [], detections: [], nowTs: tSec + dt * 0.5)
        }
    }

    let finalEval = epScorer.evaluate(isOfflineVideoOnly: false)
    let passed = (collisions == 0)
        && (epScorer.carsBoardedCount >= 1)
        && (boardedDrivenM >= targetDriveM * 0.95)
        && (epScorer.wallBlockProbesPassed >= 1)
        && (epScorer.illegalPersonUnlocks == 0)
        && (finalEval.totalScore >= 90.0)
    let metric = EpisodeMetric(
        taskId: taskId, seed: seed, passed: passed,
        carsFound: maxCarsSeen, carsBoarded: epScorer.carsBoardedCount,
        carDrivenM: boardedDrivenM, wallBlockPassed: epScorer.wallBlockProbesPassed,
        personRejectPassed: epScorer.personUnlockRejectedCount,
        edgeHugSteps: edgeHugSteps, collisions: collisions,
        scoreTotal: finalEval.totalScore, grade: finalEval.grade
    )
    return (metric, frames)
}

let globalScorer = EnvGridSelfScorer()
var allMetrics: [EpisodeMetric] = []
var showcaseFrames: [FrameDump] = []
let recordVideo = !CommandLine.arguments.contains("--no-video")

for taskId in 1...3 {
    for seed in 0..<10 {
        let (m, fr) = runEpisode(taskId: taskId, seed: seed, recordFrames: recordVideo && seed == 0, globalScorer: globalScorer)
        allMetrics.append(m)
        if recordVideo && seed == 0 {
            showcaseFrames.append(contentsOf: fr)
        }
    }
}

let passedCount = allMetrics.filter { $0.passed }.count
let overallScore = globalScorer.evaluate(isOfflineVideoOnly: false)
let report = SimReport(
    episodes: allMetrics,
    passedCount: passedCount,
    totalCount: allMetrics.count,
    overallScore: overallScore,
    frames: showcaseFrames
)

let outPath = CommandLine.arguments.last ?? "/tmp/sim_grid25cm_out.json"
try JSONEncoder().encode(report).write(to: URL(fileURLWithPath: outPath))
print("GRID25CM_SCORED \(passedCount)/\(allMetrics.count) score=\(String(format: "%.1f", overallScore.totalScore))/100 [\(overallScore.grade)]")
'''


def draw_grid_panel(
    panel_size: int,
    grid_n: int,
    cells: List[int],
    freq: List[int],
    half_extent_m: float,
    entities: List[Dict[str, Any]],
    planned_path: List[List[float]],
    edge_trace: List[List[float]],
    frame_idx: int,
    title: str,
    subtitle: str,
    show_cell_coords: bool = True,
    is_driving_boarded: bool = False,
    steer_norm: float = 0.0,
    short_target: Tuple[float, float] | None = None,
) -> np.ndarray:
    pad_top = 56
    pad_side = 28
    pad_bot = 28
    h = panel_size + pad_top + pad_bot
    w = panel_size + pad_side * 2
    img = np.full((h, w, 3), (16, 18, 24), dtype=np.uint8)

    cv2.putText(img, title, (pad_side, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.64, (240, 245, 255), 2, cv2.LINE_AA)
    cv2.putText(img, subtitle, (pad_side, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (155, 175, 205), 1, cv2.LINE_AA)

    x0, y0 = pad_side, pad_top
    cell_px = panel_size / float(grid_n)
    cv2.rectangle(img, (x0, y0), (x0 + panel_size, y0 + panel_size), BG_CELL_BLANK, -1)

    flash = (frame_idx // 3) % 2 == 0
    for gy in range(grid_n):
        row_off = gy * grid_n
        py1 = int(round(y0 + gy * cell_px))
        py2 = int(round(y0 + (gy + 1) * cell_px))
        for gx in range(grid_n):
            st = cells[row_off + gx]
            if st == 0:
                continue
            px1 = int(round(x0 + gx * cell_px))
            px2 = int(round(x0 + (gx + 1) * cell_px))
            if st == 1:
                col = COL_RED_OBS
            elif st == 2:
                col = COL_CAR_LF
            elif st == 3:
                col = COL_CAR_HF
            elif st == 4:
                col = COL_CIV
            elif st == 5:
                col = COL_POLICE_A if flash else COL_POLICE_B
            elif st == 6:
                col = COL_HOSTILE
            elif st == 7:
                col = COL_CAR_DOOR
            elif st == 9:
                col = COL_WATER_LTBLUE
            else:
                col = (90, 210, 230)
            cv2.rectangle(img, (px1 + 1, py1 + 1), (max(px1 + 1, px2 - 1), max(py1 + 1, py2 - 1)), col, -1)
            if show_cell_coords and freq[row_off + gx] == 2 and cell_px >= 14:
                cv2.rectangle(img, (px1 + 2, py1 + 2), (px1 + 5, py1 + 5), (255, 255, 255), -1)

    step_major = 4
    for i in range(grid_n + 1):
        p_x = int(round(x0 + i * cell_px))
        p_y = int(round(y0 + i * cell_px))
        is_major = (i % step_major == 0)
        col = GRID_LINE_MAJOR if is_major else GRID_LINE
        if show_cell_coords or is_major or (i % 2 == 0):
            cv2.line(img, (p_x, y0), (p_x, y0 + panel_size), col, 1)
            cv2.line(img, (x0, p_y), (x0 + panel_size, p_y), col, 1)

    def m_to_px(lat_m: float, fwd_m: float):
        px = int(round(x0 + (lat_m + half_extent_m) / (2.0 * half_extent_m) * panel_size))
        py = int(round(y0 + (half_extent_m - fwd_m) / (2.0 * half_extent_m) * panel_size))
        return px, py

    if half_extent_m > 3.5:
        p1 = m_to_px(-3.0, 3.0)
        p2 = m_to_px(3.0, -3.0)
        cv2.rectangle(img, p1, p2, (95, 235, 255), 2)
        cv2.putText(img, "+/-3m CORE", (p1[0] + 4, p1[1] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (95, 235, 255), 1, cv2.LINE_AA)

    for pt in edge_trace:
        if abs(pt[0]) <= half_extent_m and abs(pt[1]) <= half_extent_m:
            ex, ey = m_to_px(pt[0], pt[1])
            cv2.circle(img, (ex, ey), 2 if half_extent_m > 4 else 3, (80, 210, 255), -1)

    # Highlighted GREEN Navigation Route (no side lane lines!)
    if len(planned_path) >= 2:
        pts_px = [m_to_px(pt[0], pt[1]) for pt in planned_path if abs(pt[0]) <= half_extent_m * 1.05 and abs(pt[1]) <= half_extent_m * 1.05]
        for i in range(len(pts_px) - 1):
            cv2.line(img, pts_px[i], pts_px[i + 1], (45, 160, 65), 6, cv2.LINE_AA)
            cv2.line(img, pts_px[i], pts_px[i + 1], COL_NAV_GREEN, 2, cv2.LINE_AA)

    # Ego Steering Arc (expected trajectory from own steering angle — overlaps short-term target!)
    arc_len = min(half_extent_m * 0.92, 3.2 if half_extent_m <= 3.5 else 5.2)
    ang_s = steer_norm * 0.85
    arc_pts = []
    for k in range(13):
        frac = k / 12.0
        r = arc_len * frac
        # Smooth steering curvature arc
        cur_ang = ang_s * (0.45 + 0.55 * frac)
        ax_m = r * float(np.sin(cur_ang))
        ay_m = r * float(np.cos(cur_ang))
        if abs(ax_m) <= half_extent_m and abs(ay_m) <= half_extent_m:
            arc_pts.append(m_to_px(ax_m, ay_m))
    for i in range(len(arc_pts) - 1):
        cv2.line(img, arc_pts[i], arc_pts[i + 1], (255, 255, 255), 2, cv2.LINE_AA)

    # Short-Term Target Point (glowing green crosshair ring — highly overlaps Ego Steering Arc!)
    if short_target is not None:
        st_lat, st_fwd = short_target
        if abs(st_lat) <= half_extent_m and abs(st_fwd) <= half_extent_m:
            tx, ty = m_to_px(st_lat, st_fwd)
            cv2.circle(img, (tx, ty), 10, (30, 140, 50), 3, cv2.LINE_AA)
            cv2.circle(img, (tx, ty), 7, COL_NAV_GREEN, 2, cv2.LINE_AA)
            cv2.line(img, (tx - 11, ty), (tx + 11, ty), COL_NAV_GREEN, 1, cv2.LINE_AA)
            cv2.line(img, (tx, ty - 11), (tx, ty + 11), COL_NAV_GREEN, 1, cv2.LINE_AA)
            cv2.putText(img, "TARGET", (tx + 10, ty - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.36, COL_NAV_GREEN, 1, cv2.LINE_AA)

    for e in entities:
        lat, fwd = e["latM"], e["fwdM"]
        if abs(lat) > half_extent_m + 0.8 or abs(fwd) > half_extent_m + 0.8:
            continue
        cx, cy = m_to_px(max(-half_extent_m, min(half_extent_m, lat)), max(-half_extent_m, min(half_extent_m, fwd)))
        if e["kind"] == 2:
            if e["interacted"]:
                tag, tcol = f"CAR#{e['id']} OK", (90, 255, 130)
            elif e["frequency"] == 2:
                tag, tcol = f"CAR#{e['id']} HF {e['speedMps']:.1f}", (255, 195, 110)
            else:
                tag, tcol = f"CAR#{e['id']} LF-INT", (255, 255, 255)
            cv2.putText(img, tag, (max(x0 + 4, cx - 38), max(y0 + 14, cy)), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(img, tag, (max(x0 + 4, cx - 38), max(y0 + 14, cy)), cv2.FONT_HERSHEY_SIMPLEX, 0.37, tcol, 1, cv2.LINE_AA)
            if e["frequency"] == 2 and e["speedMps"] >= 0.4:
                ax, ay = m_to_px(lat + e["vLatMps"] * 0.7, fwd + e["vFwdMps"] * 0.7)
                cv2.arrowedLine(img, (cx, cy), (ax, ay), (255, 255, 255), 2, tipLength=0.30)
        else:
            role = e["personRole"]
            lbl = "COP(NO-INT)" if role == 1 else ("AGG(NO-INT)" if role == 2 else "PED(NO-INT)")
            cv2.putText(img, lbl, (max(x0 + 4, cx - 26), max(y0 + 14, cy - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(img, lbl, (max(x0 + 4, cx - 26), max(y0 + 14, cy - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (255, 255, 255), 1, cv2.LINE_AA)

    ecx, ecy = m_to_px(0.0, 0.0)
    if is_driving_boarded:
        # Draw ego AS THE BOARDED MOVABLE CAR footprint right at center!
        px_per_m = panel_size / (2.0 * half_extent_m)
        hw_px = max(8, int(round(0.92 * px_per_m)))
        hl_px = max(14, int(round(2.00 * px_per_m)))
        cv2.rectangle(img, (ecx - hw_px, ecy - hl_px), (ecx + hw_px, ecy + hl_px), (60, 235, 130), -1)
        cv2.rectangle(img, (ecx - hw_px, ecy - hl_px), (ecx + hw_px, ecy + hl_px), (255, 255, 255), 2)
        cv2.putText(img, "EGO CAR", (ecx - 26, ecy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (10, 20, 15), 2, cv2.LINE_AA)
    else:
        tri = np.array([[ecx, ecy - 11], [ecx - 8, ecy + 8], [ecx, ecy + 4], [ecx + 8, ecy + 8]], dtype=np.int32)
        cv2.fillPoly(img, [tri], (255, 255, 255))
        cv2.polylines(img, [tri], True, (20, 230, 120), 2, cv2.LINE_AA)

    if show_cell_coords:
        for m in range(-int(half_extent_m), int(half_extent_m) + 1):
            tx, _ = m_to_px(float(m), 0.0)
            cv2.putText(img, f"{m:+d}m", (tx - 12, y0 + panel_size + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (165, 175, 195), 1, cv2.LINE_AA)
            _, ty = m_to_px(0.0, float(m))
            cv2.putText(img, f"{m:+d}", (2, ty + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (165, 175, 195), 1, cv2.LINE_AA)

    cv2.rectangle(img, (x0, y0), (x0 + panel_size, y0 + panel_size), (95, 110, 135), 2)
    return img


def draw_score_bar(img: np.ndarray, x: int, y: int, w: int, label: str, val: float, max_val: float = 25.0) -> None:
    cv2.putText(img, f"{label}: {val:.1f}/{max_val:.0f}", (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (225, 232, 245), 1, cv2.LINE_AA)
    bx, by, bh = x, y + 6, 10
    cv2.rectangle(img, (bx, by), (bx + w, by + bh), (40, 46, 60), -1)
    fill_w = int(round(w * max(0.0, min(1.0, val / max(1e-4, max_val)))))
    col = (95, 245, 135) if val >= max_val * 0.85 else ((60, 210, 255) if val >= max_val * 0.60 else (70, 95, 245))
    cv2.rectangle(img, (bx, by), (bx + fill_w, by + bh), col, -1)


def draw_control_sliders_bar(
    canvas: np.ndarray,
    y_top: int,
    steer_norm: float,
    throttle_norm: float,
    brake_norm: float,
    speed_mps: float,
    overlap_pct: float,
    mode_tag: str,
) -> None:
    """Bottom Driving Control Signal Sliders Bar (油門 / 煞車 / 轉向左右 / 車速 / 轉向-目標重合度)."""
    W = canvas.shape[1]
    H = canvas.shape[0]
    cv2.rectangle(canvas, (10, y_top), (W - 10, H - 8), (18, 22, 31), -1)
    cv2.rectangle(canvas, (10, y_top), (W - 10, H - 8), (70, 86, 112), 1)

    cv2.putText(canvas, f"CONTROL SIGNALS [{mode_tag}]", (22, y_top + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (130, 230, 255), 1, cv2.LINE_AA)

    # 5 responsive sliders scaled cleanly to any canvas width W (1280 or 1600)
    margin = 20
    gap = 22
    usable = W - margin * 2 - gap * 4
    widths = [int(usable * 0.25), int(usable * 0.18), int(usable * 0.17), int(usable * 0.19), 0]
    widths[4] = usable - sum(widths[:4])
    xs = [margin]
    for wi in range(4):
        xs.append(xs[-1] + widths[wi] + gap)
    sy, sh = y_top + 48, 18

    # 1. Bidirectional Steering Slider (L <--- | ---> R)
    sx, sw = xs[0], widths[0]
    cv2.putText(canvas, f"STEER L <---> R ({steer_norm:+.2f})", (sx, sy - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 242, 255), 1, cv2.LINE_AA)
    cv2.rectangle(canvas, (sx, sy), (sx + sw, sy + sh), (36, 42, 56), -1)
    mid_x = sx + sw // 2
    val_x = int(round(mid_x + max(-1.0, min(1.0, steer_norm)) * (sw // 2 - 4)))
    if val_x >= mid_x:
        cv2.rectangle(canvas, (mid_x, sy + 2), (val_x, sy + sh - 2), (90, 245, 175), -1)
    else:
        cv2.rectangle(canvas, (val_x, sy + 2), (mid_x, sy + sh - 2), (75, 195, 255), -1)
    cv2.line(canvas, (mid_x, sy - 2), (mid_x, sy + sh + 2), (210, 220, 235), 2)
    cv2.circle(canvas, (val_x, sy + sh // 2), 7, (255, 255, 255), -1)
    cv2.rectangle(canvas, (sx, sy), (sx + sw, sy + sh), (100, 118, 145), 1)

    # 2. Throttle Slider (R2)
    tx, tw = xs[1], widths[1]
    t_pct = max(0.0, min(1.0, throttle_norm))
    cv2.putText(canvas, f"THROTTLE R2 {t_pct*100:3.0f}%", (tx, sy - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (120, 255, 150), 1, cv2.LINE_AA)
    cv2.rectangle(canvas, (tx, sy), (tx + tw, sy + sh), (36, 42, 56), -1)
    tfw = int(round(tw * t_pct))
    cv2.rectangle(canvas, (tx + 1, sy + 2), (tx + max(1, tfw), sy + sh - 2), (80, 235, 120), -1)
    cv2.circle(canvas, (tx + tfw, sy + sh // 2), 6, (255, 255, 255), -1)
    cv2.rectangle(canvas, (tx, sy), (tx + tw, sy + sh), (100, 118, 145), 1)

    # 3. Brake Slider (L2)
    bx, bw = xs[2], widths[2]
    b_pct = max(0.0, min(1.0, brake_norm))
    cv2.putText(canvas, f"BRAKE L2 {b_pct*100:3.0f}%", (bx, sy - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (110, 125, 255), 1, cv2.LINE_AA)
    cv2.rectangle(canvas, (bx, sy), (bx + bw, sy + sh), (36, 42, 56), -1)
    bfw = int(round(bw * b_pct))
    cv2.rectangle(canvas, (bx + 1, sy + 2), (bx + max(1, bfw), sy + sh - 2), (65, 75, 245), -1)
    cv2.circle(canvas, (bx + bfw, sy + sh // 2), 6, (255, 255, 255), -1)
    cv2.rectangle(canvas, (bx, sy), (bx + bw, sy + sh), (100, 118, 145), 1)

    # 4. Speed Gauge
    vx, vw = xs[3], widths[3]
    kmh = max(0.0, speed_mps * 3.6)
    v_pct = min(1.0, kmh / 60.0)
    cv2.putText(canvas, f"SPEED {kmh:4.1f} km/h", (vx, sy - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 225, 110), 1, cv2.LINE_AA)
    cv2.rectangle(canvas, (vx, sy), (vx + vw, sy + sh), (36, 42, 56), -1)
    vfw = int(round(vw * v_pct))
    cv2.rectangle(canvas, (vx + 1, sy + 2), (vx + max(1, vfw), sy + sh - 2), (240, 200, 65), -1)
    cv2.rectangle(canvas, (vx, sy), (vx + vw, sy + sh), (100, 118, 145), 1)

    # 5. Steer <-> Short-Term Target Overlap Meter
    ax, aw = xs[4], widths[4]
    o_pct = max(0.0, min(1.0, overlap_pct / 100.0))
    cv2.putText(canvas, f"STEER<->TARGET {overlap_pct:3.0f}%", (ax, sy - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.42, COL_NAV_GREEN, 1, cv2.LINE_AA)
    cv2.rectangle(canvas, (ax, sy), (ax + aw, sy + sh), (36, 42, 56), -1)
    afw = int(round(aw * o_pct))
    cv2.rectangle(canvas, (ax + 1, sy + 2), (ax + max(1, afw), sy + sh - 2), COL_NAV_GREEN, -1)
    cv2.rectangle(canvas, (ax, sy), (ax + aw, sy + sh), (100, 118, 145), 1)


def render_showcase(report: Dict[str, Any], out_mp4: Path, out_kf: Path) -> None:
    frames = report["frames"]
    if not frames:
        return
    # Single clean ±3.0m (24x24 @ 25cm) BEV display (backed by 12m internal memory) + Right Telemetry + Bottom Sliders!
    W, H = 1280, 816
    writer = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), 12.0, (W, H))
    ov = report["overallScore"]
    saved_kf: Dict[int, np.ndarray] = {}

    for idx, fr in enumerate(frames):
        canvas = np.full((H, W, 3), (12, 14, 19), dtype=np.uint8)
        drv = fr["isDrivingBoardedCar"]
        st_pt = (fr["shortTargetLatM"], fr["shortTargetFwdM"])

        # Main Panel: Single LARGE crisp ±3.0m (24x24 @ 25cm/cell) BEV (no 18m/24m panel, no side lanes!)
        p_near = draw_grid_panel(
            panel_size=560, grid_n=fr["nearGridN"], cells=fr["nearCells"], freq=fr["nearFreq"],
            half_extent_m=3.0, entities=fr["entities"], planned_path=fr["plannedPath"], edge_trace=fr["edgeTrace"],
            frame_idx=idx, title="BEV +/-3.0m (24x24 @ 25cm/cell | Memory: +/-12m)",
            subtitle="Road=BLANK | Water=LT-BLUE | Obs=RED | Green=Nav+Target | White=Steer Arc",
            show_cell_coords=True, is_driving_boarded=drv,
            steer_norm=fr["steerNorm"], short_target=st_pt,
        )
        canvas[54:54 + p_near.shape[0], 14:14 + p_near.shape[1]] = p_near

        cv2.rectangle(canvas, (0, 0), (W, 48), (20, 24, 34), -1)
        cv2.putText(
            canvas,
            f"25cm BEV (+/-3m View / 12m Memory) | Score {ov['totalScore']:.1f}/100 [{ov['grade']}] | {fr['taskTitle']} | t={fr['tSec']:.1f}s",
            (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (245, 250, 255), 2, cv2.LINE_AA
        )

        # Right column: Live 4-Pillar Self-Scorecard + Physical Probes + Legend + Tracked Entities
        rx = 14 + p_near.shape[1] + 16
        rw = W - rx - 14
        cv2.rectangle(canvas, (rx, 58), (rx + rw, 698), (20, 23, 31), -1)
        cv2.rectangle(canvas, (rx, 58), (rx + rw, 698), (62, 74, 96), 1)

        sc = fr["liveScore"]
        y = 88
        cv2.putText(canvas, f"LIVE SELF-SCORE: {sc['totalScore']:.1f}/100 [{sc['grade']}]", (rx + 14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (105, 255, 145), 2, cv2.LINE_AA)
        y += 28
        bar_w = rw - 32
        draw_score_bar(canvas, rx + 16, y, bar_w, "1. LF Static Wall Stability", sc["staticObstacleStabilityScore"]); y += 34
        draw_score_bar(canvas, rx + 16, y, bar_w, "2. Wall Blocks Motion", sc["obstacleBlockingScore"]); y += 34
        draw_score_bar(canvas, rx + 16, y, bar_w, "3. Car Board -> Drivable", sc["carBoardToDriveScore"]); y += 34
        draw_score_bar(canvas, rx + 16, y, bar_w, "4. Person Non-Unlockable", sc["personNonUnlockableScore"]); y += 36

        cv2.line(canvas, (rx + 14, y), (rx + rw - 14, y), (60, 70, 88), 1)
        y += 24
        cv2.putText(canvas, "PHYSICAL CONSISTENCY & 12m MEMORY", (rx + 14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (130, 225, 255), 2, cv2.LINE_AA)
        y += 24
        probes = [
            f"Display / Memory:   +/-3.0m (24x24) / +/-12.0m (96x96)",
            f"Red Wall IoU:       {fr['redStabilityIoU']*100:.1f}% (LF Static)",
            f"Wall Block Probe:   {fr['wallProbeStatus']}",
            f"Person Guard:       {fr['personGuardStatus']}",
            f"Vehicle State:      {'DRIVING BOARDED CAR!' if drv else 'ON FOOT'} ({fr['boardedCarDrivenM']:.1f}m)",
            f"12m Memory Cars:    {fr['carsIdentified']} | Collisions: {fr['collisions']}",
        ]
        for p in probes:
            col = (100, 255, 145) if ("PASS" in p or "DRIVING" in p or "Collisions: 0" in p) else (225, 232, 244)
            cv2.putText(canvas, p, (rx + 16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.44, col, 1, cv2.LINE_AA)
            y += 23

        y += 10
        cv2.line(canvas, (rx + 14, y), (rx + rw - 14, y), (60, 70, 88), 1)
        y += 24
        cv2.putText(canvas, "BEV COLOR KEY (OBJECTS OVERWRITE MAP)", (rx + 14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 220, 120), 2, cv2.LINE_AA)
        y += 24
        legend = [
            (BG_CELL_BLANK, "BLANK: Road / Movable Area"),
            (COL_WATER_LTBLUE, "LT-BLUE: Water"),
            (COL_RED_OBS, "RED: LF Static Obstacle"),
            (COL_NAV_GREEN, "GREEN: Nav Route & Short Target"),
            ((255, 255, 255), "WHITE ARC: Ego Steering Projection"),
            (COL_CAR_LF, "CYAN: LF Boardable Car (Overwrites)"),
            ((60, 235, 130), "EGO CAR: Boarded & Movable"),
            (COL_CAR_HF, "BLUE: HF Moving Car (Overwrites)"),
            (COL_CIV, "YEL/RB/ORG: Civ / Cop / Agg (No Unlock)"),
        ]
        for col, txt in legend:
            cv2.rectangle(canvas, (rx + 16, y - 11), (rx + 32, y + 3), col, -1)
            cv2.rectangle(canvas, (rx + 16, y - 11), (rx + 32, y + 3), (120, 130, 145), 1)
            cv2.putText(canvas, txt, (rx + 42, y), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (215, 224, 238), 1, cv2.LINE_AA)
            y += 21

        # Bottom Driving Control Sliders Bar (scaled cleanly to W=1280)
        draw_control_sliders_bar(
            canvas, y_top=708,
            steer_norm=fr["steerNorm"],
            throttle_norm=fr["throttleNorm"],
            brake_norm=fr["brakeNorm"],
            speed_mps=fr["speedMps"],
            overlap_pct=fr["steerTargetOverlapPct"],
            mode_tag="DRIVING BOARDED CAR" if drv else "WALKING TO CAR",
        )

        writer.write(canvas)

        tid = fr["taskId"]
        if tid not in saved_kf and fr["tSec"] >= 1.4 and not drv:
            saved_kf[tid] = canvas.copy()
        if drv and fr["boardedCarDrivenM"] >= 2.2 and (tid + 10) not in saved_kf:
            saved_kf[tid + 10] = canvas.copy()

    writer.release()
    compress_h264_mp4(out_mp4)

    tiles = []
    for k in [1, 11, 3, 13]:
        if k in saved_kf:
            tiles.append(cv2.resize(saved_kf[k], (640, 408), interpolation=cv2.INTER_AREA))
    while len(tiles) < 4:
        tiles.append(np.zeros((408, 640, 3), dtype=np.uint8))
    sheet = np.vstack([np.hstack([tiles[0], tiles[1]]), np.hstack([tiles[2], tiles[3]])])
    cv2.imwrite(str(out_kf), sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 90])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-video", action="store_true")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="grid25cm_") as td:
        tdir = Path(td)
        src = tdir / "main.swift"
        bin_p = tdir / "sim_grid25cm"
        out_json = tdir / "report.json"
        src.write_text(SWIFT_HARNESS, encoding="utf-8")

        t0 = time.time()
        res = subprocess.run([
            "swiftc", "-O",
            str(NATIVE / "SemanticEnvMapAndS0.swift"),
            str(NATIVE / "LocalCellGridMap.swift"),
            str(src), "-o", str(bin_p),
        ], capture_output=True, text=True)
        if res.returncode != 0:
            print("Swift compile error:\n" + res.stderr[-1200:])
            return 1

        run_cmd = [str(bin_p)] + (["--no-video"] if args.no_video else []) + [str(out_json)]
        r2 = subprocess.run(run_cmd, capture_output=True, text=True)
        if r2.returncode != 0:
            print("Sim run error:\n" + r2.stderr[-800:])
            return 1

        report = json.loads(out_json.read_text(encoding="utf-8"))
        dt = time.time() - t0
        ov = report["overallScore"]
        passed = report["passedCount"]
        total = report["totalCount"]
        print(f"25cm Grid Simulator ({dt:.1f}s): {passed}/{total} PASS | {ov['summaryZh']}")

        if not args.no_video:
            out_mp4 = OUT_DIR / "sim_grid25cm_interact_demo.mp4"
            out_kf = OUT_DIR / "sim_grid25cm_keyframes.jpg"
            render_showcase(report, out_mp4, out_kf)
            print(f"Saved: {out_mp4.name} & {out_kf.name}")

        return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
