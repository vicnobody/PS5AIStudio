#!/usr/bin/env python3
"""
PS5AIStudio — Unified Semantic Environment Map + Collision-Free Walking & Driving S0 Simulator.

Compiles and links DIRECTLY against PRODUCTION Swift:
  - Sources/PS5GeminiAgent/Native/SemanticEnvMapAndS0.swift

Simulates rich multi-block GTA-style city environments with:
  - 馬路 (Multi-lane Asphalt Roads & Intersections)
  - 人行道 & 斑馬線 (Sidewalks & Crosswalks)
  - 建築 / 牆壁 (Solid Multi-Block Buildings & Courtyards)
  - 車輛 (Parked & Moving Traffic Vehicles with lane physics)
  - 行人 (Walking & Crosswalk-Crossing Pedestrians)
  - 模擬深度感測器 (57-ray Forward Camera FOV Depth + Semantic Projection, NO god-mode cheating!)

Runs:
  - 50 randomized Urban Walking S0 episodes (15Hz control, human acceleration inertia)
  - 50 randomized Urban Driving S0 episodes (15Hz control, 1.55-ton inertia + braking physics)
  - Strict 1cm physical collision audit against EVERY Building, Car, and Pedestrian!

Outputs (`logs/tuning_proofs/`):
  - `sim_env_walk_demo.mp4`        (1600x900 @ 20fps, 3-panel Ground Truth + Live Semantic Map + Depth/Telemetry)
  - `sim_env_drive_demo.mp4`       (1600x900 @ 20fps, 3-panel Ground Truth + Live Semantic Map + Depth/Telemetry)
  - `sim_env_walk_drive_4x4.mp4`   (1600x900 @ 20fps, 8 Walking + 8 Driving simultaneous live perceived maps)
  - `sim_env_100_summary.png`      (1600x900 statistical scorecard & trajectory overview)
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from sim_100_routes_corridor_death import compress_h264_mp4

ROOT = Path(__file__).resolve().parents[2]
NATIVE = ROOT / "Sources" / "PS5GeminiAgent" / "Native"
OUT_DIR = ROOT / "logs" / "tuning_proofs"

# ---------------------------------------------------------------------------
# Compiled Swift Simulation Harness (60Hz Physics + 15Hz Perception/S0)
# ---------------------------------------------------------------------------

SWIFT_HARNESS = r'''
import Foundation

// Deterministic fast PRNG (xorshift64*)
struct FastRNG {
    var state: UInt64
    init(seed: UInt64) { self.state = seed == 0 ? 0x9E3779B97F4A7C15 : seed }
    mutating func nextUInt64() -> UInt64 {
        state ^= state >> 12
        state ^= state << 25
        state ^= state >> 27
        return state &* 0x2545F4914F6CDD1D
    }
    mutating func uniform(_ lo: Double, _ hi: Double) -> Double {
        let u = Double(nextUInt64() >> 11) / Double(1 << 53)
        return lo + u * (hi - lo)
    }
    mutating func nextInt(_ bound: Int) -> Int {
        return Int(nextUInt64() % UInt64(max(1, bound)))
    }
}

struct RectBuilding: Codable {
    let x0: Double, y0: Double, x1: Double, y1: Double
    let heightM: Double
}

struct SimCar: Codable {
    var id: Int
    var x: Double, y: Double
    var yaw: Double          // 0=+Y(North), +pi/2=+X(East)
    var speed: Double
    var targetSpeed: Double
    var halfLen: Double
    var halfWid: Double
    var parked: Bool
    var axis: Int            // 0=N/S road, 1=E/W road
    var dirSign: Double      // +1 or -1
    var colorIdx: Int
}

struct SimPerson: Codable {
    var id: Int
    var x: Double, y: Double
    var vx: Double, vy: Double
    var speed: Double
    var radius: Double
    var minCoord: Double
    var maxCoord: Double
    var isVertical: Bool
    var isCrosswalker: Bool
    /// 0 = civilian (普通路人), 1 = police (警察), 2 = hostile (攻擊性路人)
    var role: UInt8
}

struct SimWorld {
    // 2x2 City Block Grid centered around x in [-60..60], y in [-20..120]:
    // Vertical roads at x = 0 and x = 52 (road half-width = 6.0m -> [-6..6], sidewalk 3.0m -> [-9..-6] & [6..9])
    // Horizontal roads at y = 0, y = 48, y = 96 (road half-width = 6.0m, sidewalk 3.0m)
    let roadCentersX: [Double] = [0.0, 52.0]
    let roadCentersY: [Double] = [0.0, 48.0, 96.0]
    let roadHalfW: Double = 6.0
    let sidewalkW: Double = 3.2
    let buildings: [RectBuilding]
    var cars: [SimCar]
    var people: [SimPerson]
    let waypoints: [(Double, Double)]
    let mode: S0LocomotionMode
    let seed: UInt64

    func terrainAt(x: Double, y: Double) -> SemanticCellClass {
        // 1. Check solid buildings first
        for b in buildings {
            if x >= b.x0 && x <= b.x1 && y >= b.y0 && y <= b.y1 {
                return .building
            }
        }
        // 2. Check road intersections & crosswalk strips
        var onVertRoad = false
        var onHorizRoad = false
        var nearVertCrosswalk = false
        var nearHorizCrosswalk = false

        for rx in roadCentersX {
            let dx = abs(x - rx)
            if dx <= roadHalfW { onVertRoad = true }
            if dx > roadHalfW && dx <= roadHalfW + 3.2 { nearVertCrosswalk = true }
        }
        for ry in roadCentersY {
            let dy = abs(y - ry)
            if dy <= roadHalfW { onHorizRoad = true }
            if dy > roadHalfW && dy <= roadHalfW + 3.2 { nearHorizCrosswalk = true }
        }
        if (onVertRoad && nearHorizCrosswalk) || (onHorizRoad && nearVertCrosswalk) {
            return .crosswalk
        }
        if onVertRoad || onHorizRoad {
            return .road
        }
        // 3. Sidewalks flanking roads
        for rx in roadCentersX where abs(x - rx) <= roadHalfW + sidewalkW { return .sidewalk }
        for ry in roadCentersY where abs(y - ry) <= roadHalfW + sidewalkW { return .sidewalk }
        return .sidewalk
    }

    func minBuildingDistance(x: Double, y: Double) -> Double {
        var best = 999.0
        for b in buildings {
            let dx = max(b.x0 - x, max(0.0, x - b.x1))
            let dy = max(b.y0 - y, max(0.0, y - b.y1))
            let d = hypot(dx, dy)
            if d < best { best = d }
        }
        return best
    }

    static func generate(seed: UInt64, mode: S0LocomotionMode) -> SimWorld {
        var rng = FastRNG(seed: seed)
        let roadCentersX: [Double] = [0.0, 52.0]
        let roadHalfW = 6.0
        let sidewalkW = 3.2
        let blockMargin = roadHalfW + sidewalkW // 9.2m from road centerline

        // Build solid city blocks + courtyard storefronts & sidewalk pillars
        var buildings: [RectBuilding] = []
        let xBands: [(Double, Double)] = [(-44.0, -blockMargin), (blockMargin, 52.0 - blockMargin), (52.0 + blockMargin, 96.0)]
        let yBands: [(Double, Double)] = [(-36.0, -blockMargin), (blockMargin, 48.0 - blockMargin), (48.0 + blockMargin, 96.0 - blockMargin), (96.0 + blockMargin, 134.0)]

        for (bx0, bx1) in xBands {
            for (by0, by1) in yBands {
                // Split central blocks occasionally with a walkable alley!
                let w = bx1 - bx0
                let h = by1 - by0
                if mode == .walking && w > 28.0 && h > 24.0 && rng.uniform(0, 1) < 0.65 {
                    let midY = 0.5 * (by0 + by1) + rng.uniform(-3.0, 3.0)
                    let alleyHalf = 2.4
                    buildings.append(RectBuilding(x0: bx0, y0: by0, x1: bx1, y1: midY - alleyHalf, heightM: rng.uniform(10, 22)))
                    buildings.append(RectBuilding(x0: bx0, y0: midY + alleyHalf, x1: bx1, y1: by1, heightM: rng.uniform(10, 22)))
                } else {
                    buildings.append(RectBuilding(x0: bx0, y0: by0, x1: bx1, y1: by1, heightM: rng.uniform(9, 26)))
                }
            }
        }
        // Add random architectural sidewalk kiosks / planters (strictly outside road!) so walking S0 must weave cleanly!
        if mode == .walking {
            for k in 0..<4 {
                let side: Double = (k % 2 == 0) ? 1.0 : -1.0
                let kx = side * (roadHalfW + 2.35)
                let ky = rng.uniform(14.0, 82.0)
                if abs(ky - 48.0) > 12.0 {
                    buildings.append(RectBuilding(x0: kx - 0.55, y0: ky - 0.85, x1: kx + 0.55, y1: ky + 0.85, heightM: 3.0))
                }
            }
        }

        // Spawn parked & moving traffic cars along lanes (right-hand drive: +Y on x=+2.6, -Y on x=-2.6; +X on y=-2.6, -X on y=+2.6)
        var cars: [SimCar] = []
        var carId = 1

        // 1. Parked cars along vertical road x=0 (curb lane x=+4.7 or x=-4.7, never blocking intersections or spawn!)
        for ySlot in stride(from: 18.0, through: 84.0, by: 16.0) {
            if abs(ySlot - 48.0) < 12.5 { continue }
            if rng.uniform(0, 1) < 0.62 {
                let side: Double = rng.uniform(0, 1) < 0.5 ? 1.0 : -1.0
                let px = side * 4.55
                let py = ySlot + rng.uniform(-2.5, 2.5)
                let yaw = side > 0 ? 0.0 : Double.pi
                cars.append(SimCar(id: carId, x: px, y: py, yaw: yaw, speed: 0.0, targetSpeed: 0.0,
                                   halfLen: 2.25, halfWid: 0.96, parked: true, axis: 0, dirSign: side, colorIdx: carId % 5))
                carId += 1
            }
        }
        // 2. Moving traffic cars on vertical roads x=0 and x=52
        for rx in roadCentersX {
            for laneSign in [-1.0, 1.0] {
                let laneX = rx + laneSign * 2.25
                let startYs: [Double] = (rx == 0.0 && laneSign > 0) ? [24.0, 66.0, 108.0] : [12.0, 58.0, 102.0]
                for sy in startYs {
                    if rx == 0.0 && laneSign > 0 && sy < 20.0 { continue } // leave spawn clear
                    let spd = rng.uniform(5.2, 9.2)
                    let yaw = laneSign > 0 ? 0.0 : Double.pi
                    cars.append(SimCar(id: carId, x: laneX, y: sy + rng.uniform(-4.0, 4.0), yaw: yaw,
                                       speed: spd, targetSpeed: spd, halfLen: 2.25, halfWid: 0.96,
                                       parked: false, axis: 0, dirSign: laneSign, colorIdx: carId % 5))
                    carId += 1
                }
            }
        }
        // 3. Moving cross-traffic cars on horizontal roads y=48 and y=96
        for ry in [48.0, 96.0] {
            for laneSign in [-1.0, 1.0] {
                let laneY = ry - laneSign * 2.35 // +X drives on y - 2.35, -X drives on y + 2.35
                for sx in [-24.0, 26.0, 74.0] {
                    let spd = rng.uniform(5.0, 8.5)
                    let yaw = laneSign > 0 ? (Double.pi * 0.5) : (-Double.pi * 0.5)
                    cars.append(SimCar(id: carId, x: sx + rng.uniform(-5.0, 5.0), y: laneY, yaw: yaw,
                                       speed: spd, targetSpeed: spd, halfLen: 2.25, halfWid: 0.96,
                                       parked: false, axis: 1, dirSign: laneSign, colorIdx: carId % 5))
                    carId += 1
                }
            }
        }

        // Spawn pedestrians: ordinary civilians + patrolling police officers + aggressive/hostile pedestrians!
        var people: [SimPerson] = []
        var pedId = 1
        // Sidewalk pedestrians along x=0 and x=52 (mix of civilians, patrolling police, and hostile NPCs!)
        for rx in roadCentersX {
            for side in [-1.0, 1.0] {
                for slot in 0..<4 {
                    let px = rx + side * (roadHalfW + rng.uniform(1.1, 2.3))
                    let py = 14.0 + Double(slot) * 23.0 + rng.uniform(-4.0, 4.0)
                    let dir = rng.uniform(0, 1) < 0.5 ? 1.0 : -1.0
                    let roleRoll = rng.uniform(0, 1)
                    // Realistic GTA city mix: ~8% extra Police (1), ~8% extra Hostile (2), + 2 guaranteed route Police & Hostile below!
                    let nearSpawn = (rx == 0.0 && py < 24.0)
                    let role: UInt8 = nearSpawn ? 0 : (roleRoll < 0.08 ? 1 : (roleRoll < 0.16 ? 2 : 0))
                    let spd = role == 2 ? rng.uniform(1.6, 2.1) : (role == 1 ? rng.uniform(1.4, 1.8) : rng.uniform(1.1, 1.7))
                    people.append(SimPerson(id: pedId, x: px, y: py, vx: 0, vy: dir * spd, speed: spd,
                                            radius: 0.38, minCoord: -6.0, maxCoord: 108.0, isVertical: true, isCrosswalker: false, role: role))
                    pedId += 1
                }
            }
        }
        // Guarantee at least 1 Police officer near the main intersection (y=48) & 1 Hostile NPC along the route so every demo showcases all 3 roles!
        people.append(SimPerson(id: pedId, x: -7.4, y: 45.5, vx: 0, vy: 1.5, speed: 1.5,
                                radius: 0.38, minCoord: 30.0, maxCoord: 62.0, isVertical: true, isCrosswalker: false, role: 1))
        pedId += 1
        people.append(SimPerson(id: pedId, x: 7.4, y: 28.0 + rng.uniform(-3.0, 3.0), vx: 0, vy: -1.6, speed: 1.7,
                                radius: 0.38, minCoord: 18.0, maxCoord: 39.0, isVertical: true, isCrosswalker: false, role: 2))
        pedId += 1
        // Crosswalk pedestrians crossing road x=0 at y=48 +/- 7.6 and y=96 - 7.6!
        let crossYs: [Double] = [40.4, 55.6, 88.4]
        for cy in crossYs {
            let startX = rng.uniform(-8.0, 8.0)
            let dir = rng.uniform(0, 1) < 0.5 ? 1.0 : -1.0
            let spd = rng.uniform(1.2, 1.65)
            people.append(SimPerson(id: pedId, x: startX, y: cy, vx: dir * spd, vy: 0, speed: spd,
                                    radius: 0.38, minCoord: -8.6, maxCoord: 8.6, isVertical: false, isCrosswalker: true, role: 0))
            pedId += 1
        }
        // Crosswalk pedestrians crossing y=48 at x=7.6 and x=44.4!
        for cx in [7.6, 44.4] {
            let startY = rng.uniform(41.0, 55.0)
            let dir = rng.uniform(0, 1) < 0.5 ? 1.0 : -1.0
            let spd = rng.uniform(1.2, 1.65)
            people.append(SimPerson(id: pedId, x: cx, y: startY, vx: 0, vy: dir * spd, speed: spd,
                                    radius: 0.38, minCoord: 39.5, maxCoord: 56.5, isVertical: true, isCrosswalker: true, role: 0))
            pedId += 1
        }

        // Route waypoints
        let waypoints: [(Double, Double)]
        if mode == .walking {
            // Walk along east sidewalk of x=0 -> cross crosswalk at y=40.4 -> continue north -> turn east along y=48 sidewalk -> reach plaza at (44, 40.5)!
            let variant = Int(seed % 3)
            if variant == 0 {
                waypoints = [(7.5, 36.0), (7.5, 40.4), (-7.5, 40.4), (-7.5, 84.0), (7.5, 88.4)]
            } else if variant == 1 {
                waypoints = [(7.5, 40.4), (24.0, 40.4), (44.4, 40.4), (44.4, 56.0), (44.4, 88.4)]
            } else {
                waypoints = [(7.5, 38.0), (7.5, 56.0), (26.0, 55.6), (44.4, 55.6), (44.4, 88.4)]
            }
        } else {
            // Smooth urban driving routes with intersection entry/exit turn points (no 90-deg snap through buildings!)
            let variant = Int(seed % 3)
            if variant == 0 {
                waypoints = [(2.25, 42.0), (8.5, 45.65), (48.0, 45.65), (54.25, 52.0), (54.25, 106.0)]
            } else if variant == 1 {
                waypoints = [(2.25, 90.0), (8.5, 93.65), (48.0, 93.65), (54.25, 86.0), (54.25, 42.0)]
            } else {
                waypoints = [(2.25, 42.0), (8.5, 45.65), (48.0, 45.65), (54.25, 52.0), (54.25, 90.0)]
            }
        }

        return SimWorld(
            buildings: buildings, cars: cars, people: people,
            waypoints: waypoints, mode: mode, seed: seed
        )
    }

    /// Advance traffic cars & pedestrians with realistic non-suicidal traffic behavior (cars & peds don't ram a completely stopped car!).
    mutating func stepTraffic(dt: Double, egoX: Double, egoY: Double, egoSpeed: Double, egoIsCar: Bool) {
        // 1. Update pedestrians (Civilians patrol/cross; Police & Hostile NPCs actively pursue/approach ego when within aggro range!)
        for i in 0..<people.count {
            var p = people[i]
            let dToEgo = hypot(egoX - p.x, egoY - p.y)

            // Active GTA-style behavior for Police (role=1) & Hostile NPCs (role=2):
            // - Require genuine line-of-sight (NPCs cannot wall-hack through solid brick buildings!)
            // - On foot: actively pursue/intercept ego at 1.95..2.25 m/s (ego must detect role & sprint/flank away!)
            // - Against a car: approach down to realistic standoff/door distance (3.1m outside bumper) and stay off moving bumper!
            let minApproachM: Double = egoIsCar ? 3.10 : 0.78
            let maxAggroM: Double = egoIsCar ? 8.0 : 8.5
            if (p.role == 1 || p.role == 2) && dToEgo < maxAggroM {
                // Line-of-sight check between NPC and ego (no X-ray vision through buildings!)
                var losClear = true
                if dToEgo > 1.2 {
                    let uxL = (egoX - p.x) / dToEgo, uyL = (egoY - p.y) / dToEgo
                    var rr = 1.0
                    while rr < dToEgo - 0.6 {
                        if terrainAt(x: p.x + uxL * rr, y: p.y + uyL * rr) == .building { losClear = false; break }
                        rr += 0.85
                    }
                }
                if losClear {
                    if dToEgo <= minApproachM {
                        p.vx = 0; p.vy = 0
                        people[i] = p
                        continue
                    }
                    let chaseSpd: Double = (p.role == 2) ? 2.20 : 1.90
                    let ux = (egoX - p.x) / dToEgo
                    let uy = (egoY - p.y) / dToEgo
                    let nx = p.x + ux * chaseSpd * dt
                    let ny = p.y + uy * chaseSpd * dt
                    // Police/hostiles don't walk through buildings or dive suicidally into a moving car's bumper
                    let suicidalDive = egoIsCar && abs(egoSpeed) > 1.8 && dToEgo < 6.5
                    if minBuildingDistance(x: nx, y: ny) > 0.55 && !suicidalDive {
                        p.vx = ux * chaseSpd
                        p.vy = uy * chaseSpd
                        p.x = nx
                        p.y = ny
                        people[i] = p
                        continue
                    }
                }
            }

            // Ordinary pedestrian / patrol motion
            var waitCurb = false
            if egoIsCar && abs(egoSpeed) < 0.35 && hypot(p.x + p.vx * 0.5 - egoX, p.y + p.vy * 0.5 - egoY) < 2.9 {
                waitCurb = true
            } else if !egoIsCar && p.role == 0 && abs(egoSpeed) < 0.25 && hypot(p.x + p.vx * 0.45 - egoX, p.y + p.vy * 0.45 - egoY) < 1.15 {
                // Ordinary civilians pause instead of walking head-first into a stationary person yielding to them
                waitCurb = true
            }
            if !waitCurb && p.isCrosswalker {
                if !p.isVertical && abs(p.x) > 5.8 && abs(p.x) < 7.8 {
                    let headingIn = (p.x > 0 && p.vx < 0) || (p.x < 0 && p.vx > 0)
                    if headingIn {
                        // Only wait on curb for MOVING cars (>1.2 m/s); if car stopped to yield, cross promptly!
                        if egoIsCar && abs(egoSpeed) > 1.2 && abs(egoX) < 6.0 && abs(egoY - p.y) < 12.0 { waitCurb = true }
                        for c in cars where !c.parked && c.speed > 1.2 && c.axis == 0 && abs(c.x) < 6.0 && abs(c.y - p.y) < 10.0 {
                            waitCurb = true; break
                        }
                    }
                }
            }
            if !waitCurb {
                p.x += p.vx * dt
                p.y += p.vy * dt
                if p.isVertical {
                    if p.y > p.maxCoord { p.y = p.maxCoord; p.vy = -abs(p.speed) }
                    else if p.y < p.minCoord { p.y = p.minCoord; p.vy = abs(p.speed) }
                } else {
                    if p.x > p.maxCoord { p.x = p.maxCoord; p.vx = -abs(p.speed) }
                    else if p.x < p.minCoord { p.x = p.minCoord; p.vx = abs(p.speed) }
                }
            }
            people[i] = p
        }

        // 2. Update moving traffic cars (IDM-like car-following + ego footprint yielding so traffic doesn't T-bone a stopped car!)
        let snapshotCars = cars
        for i in 0..<cars.count {
            var c = cars[i]
            if c.parked { continue }
            let fx = sin(c.yaw), fy = cos(c.yaw)
            var mustYield = false

            // Yield to ego if ego's physical footprint is directly ahead in our lane
            let dxE = egoX - c.x, dyE = egoY - c.y
            let fwdE = dxE * fx + dyE * fy
            let latE = abs(dxE * fy - dyE * fx)
            if fwdE > 0.0 && fwdE < (egoIsCar ? 13.5 : 8.5) && latE < (egoIsCar ? 3.8 : 2.1) {
                mustYield = true
            }
            // Yield to pedestrians in front
            if !mustYield {
                for p in people {
                    let dx = p.x - c.x, dy = p.y - c.y
                    let fwd = dx * fx + dy * fy
                    let lat = abs(dx * fy - dy * fx)
                    if fwd > 0.5 && fwd < 8.5 && lat < 2.1 { mustYield = true; break }
                }
            }
            // Yield to cars ahead in same direction
            if !mustYield {
                for other in snapshotCars where other.id != c.id {
                    let dx = other.x - c.x, dy = other.y - c.y
                    let fwd = dx * fx + dy * fy
                    let lat = abs(dx * fy - dy * fx)
                    if fwd > 0.5 && fwd < 10.5 && lat < 2.2 { mustYield = true; break }
                }
            }

            if mustYield {
                c.speed = max(0.0, c.speed - 7.5 * dt)
            } else {
                c.speed = min(c.targetSpeed, c.speed + 3.2 * dt)
            }
            c.x += fx * c.speed * dt
            c.y += fy * c.speed * dt

            // Wrap around city perimeter cleanly
            if c.axis == 0 {
                if c.y > 124.0 { c.y = -24.0 }
                else if c.y < -24.0 { c.y = 124.0 }
            } else {
                if c.x > 92.0 { c.x = -40.0 }
                else if c.x < -40.0 { c.x = 92.0 }
            }
            cars[i] = c
        }
    }

    /// Simulated forward depth + semantic camera sensor (strictly FOV-limited + occluded, zero god-mode!).
    func sense(egoX: Double, egoY: Double, egoYaw: Double, rng: inout FastRNG) -> ([SemanticRaySample], [PerceivedEntityDetection]) {
        let numRays = 57
        let fovHalf = 54.0 * Double.pi / 180.0
        let maxRange = 36.0
        var rays: [SemanticRaySample] = []
        rays.reserveCapacity(numRays)

        let sinE = sin(egoYaw), cosE = cos(egoYaw)

        for i in 0..<numRays {
            let frac = Double(i) / Double(numRays - 1) - 0.5
            let relAng = frac * 2.0 * fovHalf
            let worldAng = egoYaw + relAng
            let dx = sin(worldAng), dy = cos(worldAng)

            var segs: [(startM: Double, endM: Double, kind: SemanticCellClass)] = []
            var curKind: SemanticCellClass = .unknown
            var segStart: Double = 0.5
            var hitDist = maxRange
            var hitCls: SemanticCellClass = .unknown

            var r = 0.6
            while r <= maxRange {
                let wx = egoX + dx * r
                let wy = egoY + dy * r
                let tCls = terrainAt(x: wx, y: wy)
                if tCls == .building || tCls == .water {
                    if curKind != .unknown {
                        segs.append((segStart, r, curKind))
                    }
                    hitDist = max(0.5, r + rng.uniform(-0.14, 0.14))
                    hitCls = tCls
                    break
                }
                if tCls != curKind {
                    if curKind != .unknown {
                        segs.append((segStart, r, curKind))
                    }
                    curKind = tCls
                    segStart = r
                }
                r += 0.55
            }
            if hitCls == .unknown && curKind != .unknown {
                segs.append((segStart, maxRange, curKind))
            }
            rays.append(SemanticRaySample(angleRad: relAng, hitDistM: hitDist, hitClass: hitCls, groundSegments: segs))
        }

        // Detect unoccluded vehicles & pedestrians within forward FOV (plus 360-deg close proximity awareness <= 7.5m for side awareness!)
        var dets: [PerceivedEntityDetection] = []
        func hasLineOfSight(_ tx: Double, _ ty: Double) -> Bool {
            let dist = hypot(tx - egoX, ty - egoY)
            if dist < 1.0 { return true }
            let ux = (tx - egoX) / dist, uy = (ty - egoY) / dist
            var r = 1.0
            while r < dist - 0.8 {
                if terrainAt(x: egoX + ux * r, y: egoY + uy * r) == .building { return false }
                r += 0.9
            }
            return true
        }

        for c in cars {
            let wx = c.x - egoX, wy = c.y - egoY
            let dist = hypot(wx, wy)
            guard dist <= 35.0 else { continue }
            // Transform into ego frame (+fwd along egoYaw, +lat right)
            let fwd = wx * sinE + wy * cosE
            let lat = wx * cosE - wy * sinE
            let bear = atan2(lat, fwd)
            // Forward 3rd-person FOV + side-mirror/minimap cross-traffic awareness (+/-95 deg within 22m!)
            guard (abs(bear) <= fovHalf + 0.14 && fwd > -2.0) || (abs(bear) <= 1.72 && dist <= 22.0) || dist <= 10.0 else { continue }
            guard hasLineOfSight(c.x, c.y) else { continue }

            let relYaw = SemanticEnvMap.wrapAngle(c.yaw - egoYaw)
            let vWorldX = sin(c.yaw) * c.speed
            let vWorldY = cos(c.yaw) * c.speed
            let vFwd = vWorldX * sinE + vWorldY * cosE
            let vLat = vWorldX * cosE - vWorldY * sinE
            dets.append(PerceivedEntityDetection(
                kind: .vehicle,
                latM: lat + rng.uniform(-0.10, 0.10),
                fwdM: fwd + rng.uniform(-0.10, 0.10),
                yawRad: relYaw,
                halfLengthM: c.halfLen,
                halfWidthM: c.halfWid,
                measuredVLatMps: vLat,
                measuredVFwdMps: vFwd
            ))
        }

        for p in people {
            let wx = p.x - egoX, wy = p.y - egoY
            let dist = hypot(wx, wy)
            guard dist <= 28.0 else { continue }
            let fwd = wx * sinE + wy * cosE
            let lat = wx * cosE - wy * sinE
            let bear = atan2(lat, fwd)
            // Forward FOV + 360-deg close awareness (7.5m civilians; 11.5m minimap/acoustic threat awareness for Police & Hostiles!)
            let proxRange: Double = (p.role == 1 || p.role == 2) ? 11.5 : 7.5
            guard (abs(bear) <= fovHalf + 0.15 && fwd > -1.5) || dist <= proxRange else { continue }
            guard hasLineOfSight(p.x, p.y) else { continue }

            let vFwd = p.vx * sinE + p.vy * cosE
            let vLat = p.vx * cosE - p.vy * sinE
            let detRole = PersonRole(rawValue: p.role) ?? .civilian
            dets.append(PerceivedEntityDetection(
                kind: .person,
                latM: lat + rng.uniform(-0.08, 0.08),
                fwdM: fwd + rng.uniform(-0.08, 0.08),
                yawRad: atan2(vLat, vFwd),
                halfLengthM: p.radius,
                halfWidthM: p.radius,
                measuredVLatMps: vLat,
                measuredVFwdMps: vFwd,
                personRole: detRole
            ))
        }

        return (rays, dets)
    }

    /// Strict physical collision audit (returns hitting object type or nil if 100% clean!).
    func checkCollision(egoX: Double, egoY: Double, egoYaw: Double, isCar: Bool) -> (hitType: String?, minBldg: Double, minCar: Double, minPed: Double) {
        let sinE = sin(egoYaw), cosE = cos(egoYaw)
        let checkPts: [(Double, Double, Double)] = isCar
            ? [(-1.30, 0.0, 0.96), (0.0, 0.0, 0.96), (1.30, 0.0, 0.96)]
            : [(0.0, 0.0, 0.36)]

        var minBldg = 99.0
        var minCar = 99.0
        var minPed = 99.0
        var hitType: String? = nil

        for (sFwd, _, rad) in checkPts {
            let px = egoX + sFwd * sinE
            let py = egoY + sFwd * cosE

            let bd = minBuildingDistance(x: px, y: py) - rad
            if bd < minBldg { minBldg = bd }
            if bd < 0.0 { hitType = "BUILDING" }

            for c in cars {
                let dx = px - c.x, dy = py - c.y
                let sC = sin(c.yaw), cC = cos(c.yaw)
                let lFwd = dx * sC + dy * cC
                let lLat = dx * cC - dy * sC
                let exF = max(0.0, abs(lFwd) - c.halfLen)
                let exL = max(0.0, abs(lLat) - c.halfWid)
                let cd = hypot(exF, exL) - rad
                if cd < minCar { minCar = cd }
                if cd < 0.0 && hitType == nil { hitType = "CAR" }
            }

            for p in people {
                let pd = hypot(px - p.x, py - p.y) - rad - p.radius
                if pd < minPed { minPed = pd }
                if pd < 0.0 && hitType == nil {
                    hitType = (p.role == 1) ? "POLICE" : ((p.role == 2) ? "HOSTILE" : "PERSON")
                }
            }
        }
        return (hitType, minBldg, minCar, minPed)
    }
}

struct FrameRecord: Codable {
    let t: Double
    let egoX: Double, egoY: Double, egoYaw: Double, egoSpeed: Double
    let wpX: Double, wpY: Double
    let cars: [[Double]]      // [x, y, yaw, halfLen, halfWid, parked, speed, colorIdx]
    let people: [[Double]]    // [x, y, vx, vy]
    let mapGrid: [UInt8]      // 80x80 cells
    let mapEntities: [[Double]] // [kind, latM, fwdM, yaw, hl, hw, vLat, vFwd]
    let depthRays: [[Double]] // [angleRad, hitDistM, hitClassRaw]
    let selectedArc: [[Double]]
    let safeArcs: [[[Double]]]
    let minBldg: Double, minCar: Double, minPed: Double
    let steer: Double, throttle: Double, brake: Double
    let emergencyStop: Bool
    let collisions: Int
    let reasonZh: String
}

struct EpisodeResult: Codable {
    let episodeIdx: Int
    let mode: String
    let seed: UInt64
    let durationS: Double
    let distanceM: Double
    let waypointsReached: Int
    let totalWaypoints: Int
    let collisions: Int
    let hitBuilding: Int
    let hitCar: Int
    let hitPerson: Int
    let minClearanceBldgM: Double
    let minClearanceCarM: Double
    let minClearancePedM: Double
    let avgSpeedMps: Double
    let maxSpeedMps: Double
    let emergencyStops: Int
    let buildings: [RectBuilding]?
    let frames: [FrameRecord]?
}

func runEpisode(idx: Int, seed: UInt64, mode: S0LocomotionMode, durationS: Double, recordFrames: Bool) -> EpisodeResult {
    var world = SimWorld.generate(seed: seed, mode: mode)
    var rng = FastRNG(seed: seed ^ 0xA5A55A5A)
    let envMap = SemanticEnvMap()
    let s0 = UnifiedCollisionFreeS0()

    var egoX = (mode == .walking) ? 7.5 : 2.25
    var egoY = (mode == .walking) ? 6.0 : 8.0
    var egoYaw = 0.0
    var egoSpeed = 0.0
    var egoVx = 0.0
    var egoVy = 0.0
    var egoYawRate = 0.0
    var wpIdx = 0

    let physHz = 60
    let dt = 1.0 / Double(physHz)
    let totalSteps = Int(durationS * Double(physHz))
    let ctrlStride = 4 // 15 Hz perception & S0 control!
    let renderStride = 3 // 20 FPS recorded visualization!

    var prevSenseX = egoX
    var prevSenseY = egoY
    var prevSenseYaw = egoYaw

    var lastOut: UnifiedS0Output? = nil
    var lastRays: [SemanticRaySample] = []

    var distAccum = 0.0
    var speedSum = 0.0
    var maxSpeed = 0.0
    var collisions = 0
    var hitB = 0, hitC = 0, hitP = 0
    var inCollisionPrev = false
    var globalMinB = 99.0, globalMinC = 99.0, globalMinP = 99.0
    var emergencyStops = 0
    var frames: [FrameRecord] = []

    // Seed initial perception at t=0
    let (initRays, initDets) = world.sense(egoX: egoX, egoY: egoY, egoYaw: egoYaw, rng: &rng)
    envMap.update(forwardStepM: 0, lateralStepM: 0, deltaYawRad: 0, rays: initRays, detections: initDets, nowTs: 0)
    lastRays = initRays

    for step in 0..<totalSteps {
        let nowTs = Double(step) * dt

        // Advance active waypoint when within capture radius (4.2m for crisp 90-deg city turns!)
        if wpIdx < world.waypoints.count {
            let (wx, wy) = world.waypoints[wpIdx]
            let captureR = (mode == .walking) ? 3.2 : 4.2
            if hypot(wx - egoX, wy - egoY) <= captureR && wpIdx < world.waypoints.count - 1 {
                wpIdx += 1
            }
        }
        let targetWP = world.waypoints[min(wpIdx, world.waypoints.count - 1)]

        // 15 Hz Sensor + SemanticEnvMap Update + Unified S0 Step
        if step % ctrlStride == 0 {
            // Compute exact ego displacement since previous sensor tick in previous ego frame
            let dxW = egoX - prevSenseX
            let dyW = egoY - prevSenseY
            let sinP = sin(prevSenseYaw), cosP = cos(prevSenseYaw)
            let fwdStep = dxW * sinP + dyW * cosP
            let latStep = dxW * cosP - dyW * sinP
            let dYaw = SemanticEnvMap.wrapAngle(egoYaw - prevSenseYaw)
            prevSenseX = egoX; prevSenseY = egoY; prevSenseYaw = egoYaw

            let (rays, dets) = world.sense(egoX: egoX, egoY: egoY, egoYaw: egoYaw, rng: &rng)
            lastRays = rays
            envMap.update(forwardStepM: fwdStep, lateralStepM: latStep, deltaYawRad: dYaw, rays: rays, detections: dets, nowTs: nowTs)

            // Express goal waypoint in current ego frame
            let sinE = sin(egoYaw), cosE = cos(egoYaw)
            let gdx = targetWP.0 - egoX
            let gdy = targetWP.1 - egoY
            let goalFwd = gdx * sinE + gdy * cosE
            let goalLat = gdx * cosE - gdy * sinE

            // Local road heading hint toward waypoint
            let worldRoadAng = atan2(gdx, gdy)
            let roadHeadingRel = SemanticEnvMap.wrapAngle(worldRoadAng - egoYaw)

            let out = s0.step(map: envMap, input: UnifiedS0Input(
                mode: mode,
                nowTs: nowTs,
                dt: dt * Double(ctrlStride),
                goalLatM: goalLat,
                goalFwdM: goalFwd,
                roadHeadingRad: roadHeadingRel,
                laneCenterOffsetM: 0.0,
                currentSpeedMps: egoSpeed,
                currentYawRateRadS: egoYawRate,
                depthRays: rays
            ))
            lastOut = out
            if out.emergencyStop { emergencyStops += 1 }
        }

        // 60 Hz Realistic Physics Integration (with inertia!)
        if let out = lastOut {
            let oldX = egoX, oldY = egoY
            if mode == .walking {
                // Human momentum physics (smooth velocity response a_max = 6.5 m/s^2)
                let sinE = sin(egoYaw), cosE = cos(egoYaw)
                let desVx = out.walkCmdFwdMps * sinE + out.walkCmdLatMps * cosE
                let desVy = out.walkCmdFwdMps * cosE - out.walkCmdLatMps * sinE
                let dvx = desVx - egoVx, dvy = desVy - egoVy
                let dvNorm = hypot(dvx, dvy)
                let maxDv = 6.5 * dt
                if dvNorm > maxDv && dvNorm > 1e-6 {
                    egoVx += (dvx / dvNorm) * maxDv
                    egoVy += (dvy / dvNorm) * maxDv
                } else {
                    egoVx = desVx; egoVy = desVy
                }
                egoX += egoVx * dt
                egoY += egoVy * dt
                egoYaw = SemanticEnvMap.wrapAngle(egoYaw + out.walkYawRateRadS * dt)
                egoSpeed = hypot(egoVx, egoVy)
                egoYawRate = out.walkYawRateRadS
            } else {
                // 1.55-ton RWD Car Bicycle Model with realistic acceleration, braking & steering inertia
                if out.reversing {
                    let targetRev = -3.2
                    if egoSpeed > targetRev { egoSpeed = max(targetRev, egoSpeed - 4.5 * dt) }
                    else { egoSpeed = min(targetRev, egoSpeed + 4.5 * dt) }
                } else {
                    let accel = out.throttleNorm * 4.2 - out.brakeNorm * 7.8 - 0.18 * egoSpeed
                    egoSpeed = max(0.0, min(18.0, egoSpeed + accel * dt))
                }
                let kappaCmd = out.steerNorm * 0.20
                egoYawRate = egoSpeed * kappaCmd
                egoYaw = SemanticEnvMap.wrapAngle(egoYaw + egoYawRate * dt)
                egoX += sin(egoYaw) * egoSpeed * dt
                egoY += cos(egoYaw) * egoSpeed * dt
            }
            distAccum += hypot(egoX - oldX, egoY - oldY)
            speedSum += abs(egoSpeed)
            if abs(egoSpeed) > maxSpeed { maxSpeed = abs(egoSpeed) }
        }

        // Advance city traffic & pedestrians
        world.stepTraffic(dt: dt, egoX: egoX, egoY: egoY, egoSpeed: egoSpeed, egoIsCar: (mode == .driving))

        // Strict 60Hz physical collision check
        let audit = world.checkCollision(egoX: egoX, egoY: egoY, egoYaw: egoYaw, isCar: (mode == .driving))
        if audit.minBldg < globalMinB { globalMinB = audit.minBldg }
        if audit.minCar < globalMinC { globalMinC = audit.minCar }
        if audit.minPed < globalMinP { globalMinP = audit.minPed }
        if let ht = audit.hitType {
            if !inCollisionPrev {
                collisions += 1
                if ht == "BUILDING" { hitB += 1 }
                else if ht == "CAR" { hitC += 1 }
                else { hitP += 1 }
                inCollisionPrev = true
            }
        } else {
            inCollisionPrev = false
        }

        // Record visualization frame @ 20 FPS if requested
        if recordFrames && (step % renderStride == 0), let out = lastOut {
            let snap = envMap.makeSnapshot(nowTs: nowTs)
            let safeArcsPts = out.candidateArcs.filter(\.safe).prefix(9).map(\.points)
            let rec = FrameRecord(
                t: nowTs,
                egoX: egoX, egoY: egoY, egoYaw: egoYaw, egoSpeed: egoSpeed,
                wpX: targetWP.0, wpY: targetWP.1,
                cars: world.cars.map { [$0.x, $0.y, $0.yaw, $0.halfLen, $0.halfWid, $0.parked ? 1.0 : 0.0, $0.speed, Double($0.colorIdx)] },
                people: world.people.map { [$0.x, $0.y, $0.vx, $0.vy, Double($0.role)] },
                mapGrid: snap.cells,
                mapEntities: snap.entities.map { [Double($0.kind.rawValue), $0.latM, $0.fwdM, $0.yawRad, $0.halfLengthM, $0.halfWidthM, $0.vLatMps, $0.vFwdMps, Double($0.personRole.rawValue)] },
                depthRays: lastRays.map { [$0.angleRad, $0.hitDistM, Double($0.hitClass.rawValue)] },
                selectedArc: out.selectedTrajectory,
                safeArcs: safeArcsPts,
                minBldg: max(0.0, audit.minBldg), minCar: max(0.0, audit.minCar), minPed: max(0.0, audit.minPed),
                steer: out.steerNorm, throttle: out.throttleNorm, brake: out.brakeNorm,
                emergencyStop: out.emergencyStop,
                collisions: collisions,
                reasonZh: out.reasonZh
            )
            frames.append(rec)
        }
    }

    let reachedCount = wpIdx + (hypot(world.waypoints.last!.0 - egoX, world.waypoints.last!.1 - egoY) <= 8.0 ? 1 : 0)
    return EpisodeResult(
        episodeIdx: idx,
        mode: mode.rawValue,
        seed: seed,
        durationS: durationS,
        distanceM: distAccum,
        waypointsReached: min(world.waypoints.count, reachedCount),
        totalWaypoints: world.waypoints.count,
        collisions: collisions,
        hitBuilding: hitB,
        hitCar: hitC,
        hitPerson: hitP,
        minClearanceBldgM: globalMinB,
        minClearanceCarM: globalMinC,
        minClearancePedM: globalMinP,
        avgSpeedMps: speedSum / Double(max(1, totalSteps)),
        maxSpeedMps: maxSpeed,
        emergencyStops: emergencyStops,
        buildings: recordFrames ? world.buildings : nil,
        frames: recordFrames ? frames : nil
    )
}

// CLI args: --mode benchmark|demo_walk|demo_drive|grid16 --out <json_path>
let args = CommandLine.arguments
let task = args.count > 1 ? args[1] : "benchmark"
let outPath = args.count > 2 ? args[2] : "/tmp/env_sim_out.json"

var results: [EpisodeResult] = []
if task == "benchmark" {
    for i in 0..<50 {
        results.append(runEpisode(idx: i, seed: UInt64(1000 + i * 37), mode: .walking, durationS: 28.0, recordFrames: false))
    }
    for i in 0..<50 {
        results.append(runEpisode(idx: 50 + i, seed: UInt64(5000 + i * 41), mode: .driving, durationS: 28.0, recordFrames: false))
    }
} else if task == "demo_walk" {
    results.append(runEpisode(idx: 0, seed: 1000, mode: .walking, durationS: 26.0, recordFrames: true))
} else if task == "demo_drive" {
    results.append(runEpisode(idx: 0, seed: 5000, mode: .driving, durationS: 26.0, recordFrames: true))
} else if task == "grid16" {
    for i in 0..<8 {
        results.append(runEpisode(idx: i, seed: UInt64(1000 + i * 37), mode: .walking, durationS: 22.0, recordFrames: true))
    }
    for i in 0..<8 {
        results.append(runEpisode(idx: 8 + i, seed: UInt64(5000 + i * 41), mode: .driving, durationS: 22.0, recordFrames: true))
    }
}

let enc = JSONEncoder()
let data = try! enc.encode(results)
try! data.write(to: URL(fileURLWithPath: outPath))
print("DONE task=\(task) episodes=\(results.count)")
'''


# ---------------------------------------------------------------------------
# Visualization Helpers (Clean 3-Panel + 4x4 Grid H.264 Rendering)
# ---------------------------------------------------------------------------

def draw_rotated_box(img: np.ndarray, cx: float, cy: float, half_len_px: float, half_wid_px: float,
                     yaw: float, fill_bgr: Tuple[int, int, int], border_bgr: Tuple[int, int, int] = (255, 255, 255),
                     headlights: bool = True) -> None:
    """Draw oriented vehicle rectangle in screen coords where +Y world = -Y screen (up)."""
    # Forward unit in screen: (sin(yaw), -cos(yaw)); Right unit in screen: (cos(yaw), sin(yaw))
    fx, fy = math.sin(yaw), -math.cos(yaw)
    rx, ry = math.cos(yaw), math.sin(yaw)
    pts = np.array([
        [cx + fx * half_len_px - rx * half_wid_px, cy + fy * half_len_px - ry * half_wid_px],
        [cx + fx * half_len_px + rx * half_wid_px, cy + fy * half_len_px + ry * half_wid_px],
        [cx - fx * half_len_px + rx * half_wid_px, cy - fy * half_len_px + ry * half_wid_px],
        [cx - fx * half_len_px - rx * half_wid_px, cy - fy * half_len_px - ry * half_wid_px],
    ], dtype=np.int32)
    cv2.fillConvexPoly(img, pts, fill_bgr)
    cv2.polylines(img, [pts], True, border_bgr, 1, cv2.LINE_AA)
    if headlights:
        hl1 = (int(cx + fx * half_len_px * 0.92 - rx * half_wid_px * 0.65),
               int(cy + fy * half_len_px * 0.92 - ry * half_wid_px * 0.65))
        hl2 = (int(cx + fx * half_len_px * 0.92 + rx * half_wid_px * 0.65),
               int(cy + fy * half_len_px * 0.92 + ry * half_wid_px * 0.65))
        cv2.circle(img, hl1, 2, (200, 255, 255), -1)
        cv2.circle(img, hl2, 2, (200, 255, 255), -1)


def render_3panel_demo(ep: Dict[str, Any], out_mp4: Path, title_mode: str) -> None:
    """Render 1600x900 @ 20fps 3-panel showcase:
       Left (540x820): Ground-Truth City World (Buildings, Roads, Sidewalks, Crosswalks, Cars, People, FOV)
       Center (560x820): Live Perceived Semantic Environment Map (80x80 grid + Tracked Cars/People + Depth Hits + S0 Arcs)
       Right (460x820): Simulated 2D DepthAnythingV2 Heatmap + Clearance Bars + S0 Telemetry
    """
    W, H = 1600, 900
    FPS = 20
    writer = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))

    buildings = ep["buildings"]
    frames = ep["frames"]
    is_car = (ep["mode"] == "driving")
    ego_trail: List[Tuple[float, float]] = []

    car_palette = [
        (210, 140, 40), (190, 95, 65), (90, 165, 225), (165, 130, 195), (140, 195, 120)
    ]

    # Grid cell BGR colors (unknown, road, sidewalk, building, crosswalk, water)
    cell_lut = np.array([
        [18, 20, 26],     # 0: unknown (dark fog of war)
        [78, 86, 102],    # 1: road (slate asphalt blue-grey)
        [52, 118, 72],    # 2: sidewalk (walkable green)
        [52, 62, 188],    # 3: building / wall (brick red!)
        [145, 175, 175],  # 4: crosswalk (bright cyan-grey)
        [195, 125, 35],   # 5: water (ocean blue)
    ], dtype=np.uint8)

    for fr in frames:
        canvas = np.full((H, W, 3), (14, 17, 23), dtype=np.uint8)
        ex, ey, eyaw, espd = fr["egoX"], fr["egoY"], fr["egoYaw"], fr["egoSpeed"]
        ego_trail.append((ex, ey))

        # Top Title Bar
        cv2.rectangle(canvas, (0, 0), (W, 56), (22, 27, 38), -1)
        hdr = f"PS5AIStudio Semantic Environment Map + Collision-Free S0  |  {title_mode}  |  t={fr['t']:4.1f}s  |  COLLISIONS: {fr['collisions']}"
        col_hdr = (90, 245, 155) if fr["collisions"] == 0 else (70, 70, 255)
        cv2.putText(canvas, hdr, (20, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.78, col_hdr, 2, cv2.LINE_AA)

        # ---- PANEL 1: Ground-Truth City World (x=16..556, y=70..875) ----
        p1x, p1y, p1w, p1h = 16, 70, 540, 805
        p1 = np.full((p1h, p1w, 3), (48, 88, 56), dtype=np.uint8)  # sidewalk base
        ppm1 = 6.6  # pixels per meter (~82m x 122m view following ego!)

        def w2p1(wx: float, wy: float) -> Tuple[int, int]:
            return (int(p1w * 0.5 + (wx - ex) * ppm1), int(p1h * 0.62 - (wy - ey) * ppm1))

        # Roads
        for rx in (0.0, 52.0):
            x0, _ = w2p1(rx - 6.0, 0)
            x1, _ = w2p1(rx + 6.0, 0)
            cv2.rectangle(p1, (x0, 0), (x1, p1h), (58, 62, 70), -1)
            xc, _ = w2p1(rx, 0)
            for yy in range(0, p1h, 24):
                cv2.line(p1, (xc, yy), (xc, yy + 12), (90, 200, 230), 1)
        for ry in (0.0, 48.0, 96.0):
            _, y0 = w2p1(0, ry + 6.0)
            _, y1 = w2p1(0, ry - 6.0)
            cv2.rectangle(p1, (0, y0), (p1w, y1), (58, 62, 70), -1)
            _, yc = w2p1(0, ry)
            for xx in range(0, p1w, 24):
                cv2.line(p1, (xx, yc), (xx + 12, yc), (90, 200, 230), 1)

        # Crosswalks
        for cy in (40.4, 55.6, 88.4):
            for sx in np.linspace(-5.0, 5.0, 7):
                pt0 = w2p1(sx - 0.35, cy + 1.3)
                pt1 = w2p1(sx + 0.35, cy - 1.3)
                cv2.rectangle(p1, pt0, pt1, (215, 220, 225), -1)
        for cx in (7.6, 44.4):
            for sy in np.linspace(43.0, 53.0, 6):
                pt0 = w2p1(cx - 1.3, sy + 0.35)
                pt1 = w2p1(cx + 1.3, sy - 0.35)
                cv2.rectangle(p1, pt0, pt1, (215, 220, 225), -1)

        # Solid Buildings with subtle roof border
        for b in buildings:
            pt0 = w2p1(b["x0"], b["y1"])
            pt1 = w2p1(b["x1"], b["y0"])
            cv2.rectangle(p1, pt0, pt1, (48, 52, 86), -1)
            cv2.rectangle(p1, pt0, pt1, (95, 105, 165), 2)

        # Camera FOV cone
        ego_pt = w2p1(ex, ey)
        fov_pts = [ego_pt]
        for ray in fr["depthRays"][::2]:
            wa = eyaw + ray[0]
            dist = ray[1]
            fov_pts.append(w2p1(ex + math.sin(wa) * dist, ey + math.cos(wa) * dist))
        fov_poly = np.array(fov_pts, dtype=np.int32)
        overlay = p1.copy()
        cv2.fillPoly(overlay, [fov_poly], (95, 185, 115))
        cv2.addWeighted(overlay, 0.16, p1, 0.84, 0, p1)

        # Ego path trail
        if len(ego_trail) >= 2:
            tpts = np.array([w2p1(tx, ty) for tx, ty in ego_trail[-240:]], dtype=np.int32)
            cv2.polylines(p1, [tpts], False, (80, 255, 175), 2, cv2.LINE_AA)

        # Goal beacon
        wpt = w2p1(fr["wpX"], fr["wpY"])
        cv2.circle(p1, wpt, 9, (60, 235, 255), 2, cv2.LINE_AA)
        cv2.circle(p1, wpt, 4, (60, 235, 255), -1)

        # Traffic & Parked Cars
        for c in fr["cars"]:
            cx, cy = w2p1(c[0], c[1])
            col = (110, 125, 145) if c[5] > 0.5 else car_palette[int(c[7]) % len(car_palette)]
            draw_rotated_box(p1, cx, cy, c[3] * ppm1, c[4] * ppm1, c[2], col, (240, 245, 255), headlights=(c[5] < 0.5))

        # Pedestrians (Role-coded: Civilian=Yellow, Police=Red/Blue flashing ring, Hostile=Crimson-Orange)
        flash_blue = (int(fr["t"] * 6) % 2) == 0
        for p in fr["people"]:
            px, py = w2p1(p[0], p[1])
            role = int(p[4]) if len(p) > 4 else 0
            if role == 1:  # Police
                ring_col = (255, 90, 40) if flash_blue else (55, 55, 255)
                cv2.circle(p1, (px, py), 10, ring_col, 2, cv2.LINE_AA)
                cv2.circle(p1, (px, py), 5, (240, 120, 40), -1, cv2.LINE_AA)
                cv2.putText(p1, "COP", (px + 7, py - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.34, ring_col, 1, cv2.LINE_AA)
            elif role == 2:  # Hostile pedestrian
                cv2.circle(p1, (px, py), 9, (40, 85, 255), 2, cv2.LINE_AA)
                cv2.circle(p1, (px, py), 5, (30, 50, 245), -1, cv2.LINE_AA)
                cv2.putText(p1, "AGG", (px + 7, py - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (60, 130, 255), 1, cv2.LINE_AA)
            else:  # Ordinary civilian
                cv2.circle(p1, (px, py), 4, (45, 215, 255), -1, cv2.LINE_AA)
                cv2.circle(p1, (px, py), 5, (255, 255, 255), 1, cv2.LINE_AA)

        # Ego
        if is_car:
            draw_rotated_box(p1, ego_pt[0], ego_pt[1], 2.25 * ppm1, 0.98 * ppm1, eyaw, (70, 235, 130), (255, 255, 255), headlights=True)
        else:
            cv2.circle(p1, ego_pt, 6, (70, 245, 130), -1, cv2.LINE_AA)
            hx = int(ego_pt[0] + math.sin(eyaw) * 14)
            hy = int(ego_pt[1] - math.cos(eyaw) * 14)
            cv2.arrowedLine(p1, ego_pt, (hx, hy), (255, 255, 255), 2, tipLength=0.35)

        cv2.rectangle(p1, (0, 0), (p1w, 30), (16, 20, 28), -1)
        cv2.putText(p1, "1. GROUND-TRUTH CITY WORLD (Buildings/Roads/Cars/People)", (10, 21),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, (220, 230, 245), 1, cv2.LINE_AA)
        canvas[p1y:p1y + p1h, p1x:p1x + p1w] = p1
        cv2.rectangle(canvas, (p1x, p1y), (p1x + p1w, p1y + p1h), (65, 78, 102), 1)

        # ---- PANEL 2: LIVE PERCEIVED SEMANTIC ENVIRONMENT MAP (x=572..1132, y=70..875) ----
        p2x, p2y, p2w, p2h = 572, 70, 560, 805
        p2 = np.full((p2h, p2w, 3), (18, 20, 26), dtype=np.uint8)
        grid_arr = np.array(fr["mapGrid"], dtype=np.uint8).reshape((80, 80))
        grid_img = cell_lut[np.clip(grid_arr, 0, 5)]
        map_sz = 540
        map_resized = cv2.resize(grid_img, (map_sz, map_sz), interpolation=cv2.INTER_NEAREST)
        mx0, my0 = 10, 44
        p2[my0:my0 + map_sz, mx0:mx0 + map_sz] = map_resized

        # Coordinate converter from ego-local (latM in [-30..30], fwdM in [-18..42]) to Panel 2 pixels
        def e2p2(lat_m: float, fwd_m: float) -> Tuple[int, int]:
            px = int(mx0 + ((lat_m + 30.0) / 60.0) * map_sz)
            py = int(my0 + ((42.0 - fwd_m) / 60.0) * map_sz)
            return (px, py)

        ppm2 = map_sz / 60.0  # 9.0 px/m
        ego2 = e2p2(0.0, 0.0)

        # Range rings (10m, 20m, 30m)
        for rm in (10.0, 20.0, 30.0):
            cv2.circle(p2, ego2, int(rm * ppm2), (55, 65, 80), 1, cv2.LINE_AA)

        # Depth Ray Hit Points (purple/magenta)
        for ray in fr["depthRays"]:
            if ray[2] >= 3.0:  # building/water hit
                lat_h = ray[1] * math.sin(ray[0])
                fwd_h = ray[1] * math.cos(ray[0])
                hp = e2p2(lat_h, fwd_h)
                if mx0 <= hp[0] < mx0 + map_sz and my0 <= hp[1] < my0 + map_sz:
                    cv2.circle(p2, hp, 2, (235, 110, 255), -1)

        # S0 Candidate Safe Arcs (subtle teal) + Selected Safe Trajectory (bright neon green!)
        for arc in fr["safeArcs"]:
            if len(arc) >= 2:
                apts = np.array([e2p2(pt[0], pt[1]) for pt in arc], dtype=np.int32)
                cv2.polylines(p2, [apts], False, (95, 165, 130), 1, cv2.LINE_AA)
        if len(fr["selectedArc"]) >= 2:
            spts = np.array([e2p2(pt[0], pt[1]) for pt in fr["selectedArc"]], dtype=np.int32)
            cv2.polylines(p2, [spts], False, (80, 255, 140), 3, cv2.LINE_AA)

        # Tracked Dynamic Entities (Vehicles=cyan OBB; Civilians=yellow; Police=red/blue alarm ring; Hostile=crimson-orange ring)
        for ent in fr["mapEntities"]:
            kind, lat_m, fwd_m, yaw_r, hl, hw, vl, vf = ent[:8]
            role = int(ent[8]) if len(ent) > 8 else 0
            epos = e2p2(lat_m, fwd_m)
            if not (mx0 <= epos[0] < mx0 + map_sz and my0 <= epos[1] < my0 + map_sz):
                continue
            if int(kind) == 2:  # Vehicle
                draw_rotated_box(p2, epos[0], epos[1], hl * ppm2, hw * ppm2, yaw_r, (235, 195, 45), (255, 255, 255), headlights=True)
                if math.hypot(vl, vf) > 0.4:
                    p_fut = e2p2(lat_m + vl * 1.2, fwd_m + vf * 1.2)
                    cv2.arrowedLine(p2, epos, p_fut, (255, 235, 90), 2, tipLength=0.28)
            elif role == 1:  # Police officer (2.8m arrest-threat halo!)
                pcol = (255, 95, 45) if flash_blue else (60, 60, 255)
                cv2.circle(p2, epos, int(2.7 * ppm2), pcol, 2, cv2.LINE_AA)
                cv2.circle(p2, epos, 6, (250, 125, 40), -1, cv2.LINE_AA)
                cv2.putText(p2, "COP", (epos[0] + 7, epos[1] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.38, pcol, 1, cv2.LINE_AA)
                if math.hypot(vl, vf) > 0.2:
                    p_fut = e2p2(lat_m + vl * 1.5, fwd_m + vf * 1.5)
                    cv2.arrowedLine(p2, epos, p_fut, pcol, 2, tipLength=0.35)
            elif role == 2:  # Hostile / Aggressive pedestrian (2.1m aggro halo!)
                hcol = (40, 85, 255)
                cv2.circle(p2, epos, int(2.1 * ppm2), hcol, 2, cv2.LINE_AA)
                cv2.circle(p2, epos, 6, (30, 50, 245), -1, cv2.LINE_AA)
                cv2.putText(p2, "HOSTILE", (epos[0] + 7, epos[1] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (70, 140, 255), 1, cv2.LINE_AA)
                if math.hypot(vl, vf) > 0.2:
                    p_fut = e2p2(lat_m + vl * 1.5, fwd_m + vf * 1.5)
                    cv2.arrowedLine(p2, epos, p_fut, (50, 120, 255), 2, tipLength=0.35)
            else:  # Ordinary civilian
                cv2.circle(p2, epos, int(1.1 * ppm2), (40, 200, 255), 1, cv2.LINE_AA)
                cv2.circle(p2, epos, 5, (30, 225, 255), -1, cv2.LINE_AA)
                if math.hypot(vl, vf) > 0.2:
                    p_fut = e2p2(lat_m + vl * 1.5, fwd_m + vf * 1.5)
                    cv2.arrowedLine(p2, epos, p_fut, (50, 235, 255), 2, tipLength=0.35)

        # Ego marker in Perceived Map
        if is_car:
            draw_rotated_box(p2, ego2[0], ego2[1], 2.25 * ppm2, 0.98 * ppm2, 0.0, (80, 245, 130), (255, 255, 255), headlights=True)
        else:
            cv2.circle(p2, ego2, 6, (80, 245, 130), -1, cv2.LINE_AA)
            cv2.arrowedLine(p2, ego2, (ego2[0], ego2[1] - 16), (255, 255, 255), 2, tipLength=0.35)

        # Semantic Map Legend Strip below map (includes Civilian / Police / Hostile!)
        ly = my0 + map_sz + 14
        legend = [
            ((52, 62, 188), "Building"),
            ((78, 86, 102), "Road"),
            ((52, 118, 72), "Sidewalk"),
            ((235, 195, 45), "Car+Vel"),
            ((30, 225, 255), "Civilian"),
            ((255, 95, 45), "Police(COP)"),
            ((40, 85, 255), "Hostile(AGG)"),
            ((80, 255, 140), "S0 Safe Path"),
        ]
        for li, (lcol, ltxt) in enumerate(legend):
            lx = 14 + (li % 4) * 138
            lyy = ly + (li // 4) * 26
            cv2.rectangle(p2, (lx, lyy), (lx + 14, lyy + 14), lcol, -1)
            cv2.putText(p2, ltxt, (lx + 19, lyy + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 228, 240), 1, cv2.LINE_AA)

        # S0 Status Box at bottom of Panel 2
        st_y = ly + 72
        cv2.rectangle(p2, (12, st_y), (p2w - 12, p2h - 14), (26, 33, 46), -1)
        cv2.rectangle(p2, (12, st_y), (p2w - 12, p2h - 14), (75, 160, 120) if not fr["emergencyStop"] else (70, 90, 255), 2)
        mode_tag = "DRIVING S0 (1.55t + 15Hz)" if is_car else "WALKING S0 (15Hz + Inertia)"
        cv2.putText(p2, f"ACTIVE CONTROLLER: {mode_tag}", (24, st_y + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (120, 245, 180), 1, cv2.LINE_AA)
        st_state = "EMERGENCY BRAKE / YIELD" if fr["emergencyStop"] else "COLLISION-FREE TRACKING"
        cv2.putText(p2, f"STATE: {st_state}  |  SPEED: {espd:4.1f} m/s ({espd*3.6:4.1f} km/h)", (24, st_y + 56),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, (240, 245, 255), 1, cv2.LINE_AA)
        cv2.putText(p2, f"PERCEIVED ENTITIES: {len(fr['mapEntities'])} tracked  |  DEPTH RAYS: {len(fr['depthRays'])}", (24, st_y + 86),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (185, 205, 230), 1, cv2.LINE_AA)

        cv2.rectangle(p2, (0, 0), (p2w, 34), (16, 20, 28), -1)
        cv2.putText(p2, "2. LIVE PERCEIVED SEMANTIC MAP (80x80 @ 0.75m, FOV+Depth Only)", (10, 23),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.49, (110, 245, 210), 1, cv2.LINE_AA)
        canvas[p2y:p2y + p2h, p2x:p2x + p2w] = p2
        cv2.rectangle(canvas, (p2x, p2y), (p2x + p2w, p2y + p2h), (65, 78, 102), 1)

        # ---- PANEL 3: SIMULATED DEPTH MAP + CLEARANCE & TELEMETRY (x=1148..1584, y=70..875) ----
        p3x, p3y, p3w, p3h = 1148, 70, 436, 805
        p3 = np.full((p3h, p3w, 3), (18, 22, 30), dtype=np.uint8)
        cv2.rectangle(p3, (0, 0), (p3w, 34), (16, 20, 28), -1)
        cv2.putText(p3, "3. DEPTH PROFILE & S0 SAFETY TELEMETRY", (10, 23),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, (245, 205, 115), 1, cv2.LINE_AA)

        # Pseudo-2D DepthAnythingV2 Magma Strip from the 57 forward depth rays + perceived cars/people!
        dw, dh = 412, 230
        dx0, dy0 = 12, 46
        depth_img = np.zeros((dh, dw), dtype=np.uint8)
        # Ground plane gradient (bottom near -> horizon far)
        for yy in range(dh // 2, dh):
            t_g = (yy - dh // 2) / max(1, dh // 2)
            depth_img[yy, :] = int(min(245, 35 + t_g * 165))
        # Building columns from depth rays
        nr = len(fr["depthRays"])
        for ri, ray in enumerate(fr["depthRays"]):
            col_x0 = int(ri * dw / nr)
            col_x1 = int((ri + 1) * dw / nr) + 1
            if ray[2] >= 3.0:  # Building wall
                d_val = max(1.0, min(36.0, ray[1]))
                inv_d = int(max(20, min(250, 255.0 * (1.0 - d_val / 36.0))))
                wall_h = int(min(dh * 0.85, max(24, (14.0 / (d_val + 1.5)) * dh * 0.65)))
                y_top = max(8, dh // 2 - int(wall_h * 0.62))
                y_bot = min(dh - 4, dh // 2 + int(wall_h * 0.42))
                depth_img[y_top:y_bot, col_x0:col_x1] = inv_d
        depth_color = cv2.applyColorMap(depth_img, cv2.COLORMAP_INFERNO)

        # Project tracked forward cars & people (Civilian / Police / Hostile) as crisp boxes onto the Depth Heatmap!
        for ent in fr["mapEntities"]:
            kind, lat_m, fwd_m, _, hl, hw, _, _ = ent[:8]
            role = int(ent[8]) if len(ent) > 8 else 0
            if fwd_m <= 1.2 or fwd_m >= 34.0:
                continue
            ang = math.atan2(lat_m, fwd_m)
            if abs(ang) > 0.94:
                continue
            u = int((ang / 1.88 + 0.5) * dw)
            if int(kind) == 2:  # Car
                bw = max(12, int((2.0 / fwd_m) * dw * 0.52))
                bh = max(10, int((1.6 / fwd_m) * dh * 0.85))
                y_b = min(dh - 6, dh // 2 + int((1.8 / (fwd_m + 0.5)) * dh * 0.65))
                cv2.rectangle(depth_color, (u - bw // 2, y_b - bh), (u + bw // 2, y_b), (255, 240, 80), 2)
                cv2.putText(depth_color, f"CAR {fwd_m:.0f}m", (max(2, u - bw // 2), max(14, y_b - bh - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 160), 1, cv2.LINE_AA)
            else:  # Person (Civilian / Police / Hostile)
                bw = max(8, int((0.7 / fwd_m) * dw * 0.52))
                bh = max(14, int((1.75 / fwd_m) * dh * 0.85))
                y_b = min(dh - 6, dh // 2 + int((1.8 / (fwd_m + 0.5)) * dh * 0.65))
                if role == 1:
                    bcol, tlbl = ((255, 100, 45) if flash_blue else (60, 60, 255)), f"COP {fwd_m:.0f}m"
                elif role == 2:
                    bcol, tlbl = (40, 90, 255), f"HOSTILE {fwd_m:.0f}m"
                else:
                    bcol, tlbl = (60, 225, 255), f"CIV {fwd_m:.0f}m"
                cv2.rectangle(depth_color, (u - bw // 2, y_b - bh), (u + bw // 2, y_b), bcol, 2)
                cv2.putText(depth_color, tlbl, (max(2, u - bw // 2), max(14, y_b - bh - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.36, bcol, 1, cv2.LINE_AA)

        p3[dy0:dy0 + dh, dx0:dx0 + dw] = depth_color
        cv2.rectangle(p3, (dx0, dy0), (dx0 + dw, dy0 + dh), (110, 125, 155), 1)
        cv2.putText(p3, "Forward Camera Depth (Near=Yellow, Far=Purple)", (dx0 + 8, dy0 + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA)

        # Clearance Gauges (Building / Car / Person)
        gy = dy0 + dh + 28
        cv2.putText(p3, "REAL-TIME PHYSICAL CLEARANCES (Zero-Collision Audit)", (14, gy),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.46, (190, 210, 235), 1, cv2.LINE_AA)

        gauges = [
            ("Building / Wall Clearance", fr["minBldg"], 12.0, (70, 95, 240)),
            ("Vehicle Clearance", fr["minCar"], 15.0, (235, 195, 55)),
            ("Pedestrian Clearance", fr["minPed"], 12.0, (45, 220, 255)),
        ]
        for gi, (glbl, gval, gmax, gcol) in enumerate(gauges):
            by = gy + 24 + gi * 62
            val_clamped = min(gmax, max(0.0, gval))
            cv2.putText(p3, f"{glbl}:  {min(99.0, gval):4.2f} m", (16, by),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 240, 248), 1, cv2.LINE_AA)
            cv2.rectangle(p3, (16, by + 8), (p3w - 16, by + 28), (36, 42, 56), -1)
            fill_w = int((val_clamped / gmax) * (p3w - 32))
            bar_col = (70, 230, 130) if gval >= 1.2 else ((50, 200, 255) if gval >= 0.5 else (60, 60, 255))
            cv2.rectangle(p3, (16, by + 8), (16 + fill_w, by + 28), bar_col, -1)
            cv2.rectangle(p3, (16, by + 8), (p3w - 16, by + 28), gcol, 1)

        # Control Bars (Steer / Throttle / Brake)
        cy0 = gy + 230
        cv2.putText(p3, "S0 ACTUATION OUTPUTS (15Hz ZOH + Physics Inertia)", (14, cy0),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.46, (190, 210, 235), 1, cv2.LINE_AA)

        # Steer bar centered
        sy = cy0 + 28
        cv2.putText(p3, f"STEER: {fr['steer']:+.2f}", (16, sy), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (220, 230, 245), 1, cv2.LINE_AA)
        cv2.rectangle(p3, (140, sy - 14), (p3w - 16, sy + 4), (36, 42, 56), -1)
        mid_x = (140 + p3w - 16) // 2
        st_x = int(mid_x + fr["steer"] * ((p3w - 156) // 2))
        cv2.rectangle(p3, (min(mid_x, st_x), sy - 14), (max(mid_x, st_x), sy + 4), (90, 220, 255), -1)
        cv2.line(p3, (mid_x, sy - 16), (mid_x, sy + 6), (220, 220, 220), 1)

        # Throttle bar
        ty = cy0 + 62
        cv2.putText(p3, f"GAS:   {fr['throttle']*100:4.0f}%", (16, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (120, 245, 160), 1, cv2.LINE_AA)
        cv2.rectangle(p3, (140, ty - 14), (p3w - 16, ty + 4), (36, 42, 56), -1)
        cv2.rectangle(p3, (140, ty - 14), (140 + int(fr["throttle"] * (p3w - 156)), ty + 4), (80, 235, 130), -1)

        # Brake bar
        bky = cy0 + 96
        cv2.putText(p3, f"BRAKE: {fr['brake']*100:4.0f}%", (16, bky), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (110, 140, 255), 1, cv2.LINE_AA)
        cv2.rectangle(p3, (140, bky - 14), (p3w - 16, bky + 4), (36, 42, 56), -1)
        cv2.rectangle(p3, (140, bky - 14), (140 + int(fr["brake"] * (p3w - 156)), bky + 4), (75, 95, 250), -1)

        # Collision Score Badge
        badge_y = cy0 + 132
        b_col = (40, 115, 65) if fr["collisions"] == 0 else (45, 45, 165)
        cv2.rectangle(p3, (16, badge_y), (p3w - 16, p3h - 16), b_col, -1)
        cv2.rectangle(p3, (16, badge_y), (p3w - 16, p3h - 16), (120, 255, 165) if fr["collisions"] == 0 else (100, 100, 255), 2)
        cv2.putText(p3, f"TOTAL COLLISIONS: {fr['collisions']}", (32, badge_y + 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.78, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(p3, "Buildings=0 | Cars=0 | Pedestrians=0" if fr["collisions"] == 0 else "COLLISION DETECTED!",
                    (32, badge_y + 72), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (225, 250, 235), 1, cv2.LINE_AA)

        canvas[p3y:p3y + p3h, p3x:p3x + p3w] = p3
        cv2.rectangle(canvas, (p3x, p3y), (p3x + p3w, p3y + p3h), (65, 78, 102), 1)

        writer.write(canvas)

    writer.release()
    compress_h264_mp4(out_mp4)


def render_4x4_grid(episodes: List[Dict[str, Any]], out_mp4: Path) -> None:
    """Render 1600x900 @ 20fps 4x4 grid: top 2 rows = 8 Walking S0 worlds, bottom 2 rows = 8 Driving S0 worlds."""
    W, H = 1600, 900
    FPS = 20
    writer = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))

    cell_lut = np.array([
        [18, 20, 26], [78, 86, 102], [52, 118, 72], [52, 62, 188], [145, 175, 175], [195, 125, 35],
    ], dtype=np.uint8)

    n_frames = min(len(ep["frames"]) for ep in episodes)
    cw, ch = 392, 206

    for fi in range(n_frames):
        canvas = np.full((H, W, 3), (12, 15, 20), dtype=np.uint8)
        cv2.rectangle(canvas, (0, 0), (W, 44), (22, 27, 38), -1)
        tot_hits = sum(ep["frames"][fi]["collisions"] for ep in episodes)
        cv2.putText(canvas,
                    f"16-WORLD STRESS GRID (Top 8: WALKING S0  |  Bottom 8: DRIVING S0)   t={episodes[0]['frames'][fi]['t']:4.1f}s   TOTAL COLLISIONS: {tot_hits}",
                    (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (95, 245, 155) if tot_hits == 0 else (80, 80, 255), 2, cv2.LINE_AA)

        for idx, ep in enumerate(episodes[:16]):
            r, c = divmod(idx, 4)
            x0 = 8 + c * (cw + 6)
            y0 = 50 + r * (ch + 6)
            fr = ep["frames"][fi]
            is_car = (ep["mode"] == "driving")
            tile = np.full((ch, cw, 3), (18, 21, 28), dtype=np.uint8)

            # Left half of tile: Live Perceived Semantic Map (184x184)
            grid_arr = np.array(fr["mapGrid"], dtype=np.uint8).reshape((80, 80))
            g_img = cv2.resize(cell_lut[np.clip(grid_arr, 0, 5)], (184, 184), interpolation=cv2.INTER_NEAREST)
            tile[18:202, 4:188] = g_img

            def e2t(lat_m: float, fwd_m: float) -> Tuple[int, int]:
                return (int(4 + ((lat_m + 30.0) / 60.0) * 184), int(18 + ((42.0 - fwd_m) / 60.0) * 184))

            if len(fr["selectedArc"]) >= 2:
                pts = np.array([e2t(pt[0], pt[1]) for pt in fr["selectedArc"]], dtype=np.int32)
                cv2.polylines(tile, [pts], False, (80, 255, 140), 2, cv2.LINE_AA)
            for ent in fr["mapEntities"]:
                ep_pt = e2t(ent[1], ent[2])
                if 4 <= ep_pt[0] < 188 and 18 <= ep_pt[1] < 202:
                    if int(ent[0]) == 2:
                        cv2.circle(tile, ep_pt, 4, (235, 195, 45), -1)
                    else:
                        role = int(ent[8]) if len(ent) > 8 else 0
                        if role == 1:
                            cv2.circle(tile, ep_pt, 6, (255, 95, 45) if (fi // 4) % 2 == 0 else (60, 60, 255), 1)
                            cv2.circle(tile, ep_pt, 3, (255, 110, 45), -1)
                        elif role == 2:
                            cv2.circle(tile, ep_pt, 5, (40, 85, 255), 1)
                            cv2.circle(tile, ep_pt, 3, (30, 50, 245), -1)
                        else:
                            cv2.circle(tile, ep_pt, 3, (40, 225, 255), -1)
            ego_t = e2t(0.0, 0.0)
            cv2.circle(tile, ego_t, 4, (80, 255, 130), -1)

            # Right half of tile: Mini Ground-Truth World around ego (194x184)
            gt = np.full((184, 194, 3), (48, 86, 56), dtype=np.uint8)
            ppm = 2.9
            ex, ey, eyaw = fr["egoX"], fr["egoY"], fr["egoYaw"]

            def w2g(wx: float, wy: float) -> Tuple[int, int]:
                return (int(97 + (wx - ex) * ppm), int(112 - (wy - ey) * ppm))

            for rx in (0.0, 52.0):
                xa, _ = w2g(rx - 6.0, 0); xb, _ = w2g(rx + 6.0, 0)
                cv2.rectangle(gt, (xa, 0), (xb, 184), (58, 62, 70), -1)
            for ry in (0.0, 48.0, 96.0):
                _, ya = w2g(0, ry + 6.0); _, yb = w2g(0, ry - 6.0)
                cv2.rectangle(gt, (0, ya), (194, yb), (58, 62, 70), -1)
            for b in ep["buildings"]:
                cv2.rectangle(gt, w2g(b["x0"], b["y1"]), w2g(b["x1"], b["y0"]), (52, 58, 98), -1)
            for car in fr["cars"]:
                cpt = w2g(car[0], car[1])
                if 0 <= cpt[0] < 194 and 0 <= cpt[1] < 184:
                    draw_rotated_box(gt, cpt[0], cpt[1], car[3] * ppm, car[4] * ppm, car[2],
                                     (120, 135, 155) if car[5] > 0.5 else (210, 145, 50), (230, 235, 245), headlights=False)
            for ped in fr["people"]:
                ppt = w2g(ped[0], ped[1])
                if 0 <= ppt[0] < 194 and 0 <= ppt[1] < 184:
                    role = int(ped[4]) if len(ped) > 4 else 0
                    if role == 1:
                        cv2.circle(gt, ppt, 3, (255, 100, 45), -1)
                    elif role == 2:
                        cv2.circle(gt, ppt, 3, (40, 70, 255), -1)
                    else:
                        cv2.circle(gt, ppt, 2, (40, 225, 255), -1)
            eg_g = w2g(ex, ey)
            cv2.circle(gt, eg_g, 4, (80, 255, 130), -1)
            tile[18:202, 194:388] = gt

            # Tile header
            tag = f"{'DRIVE' if is_car else 'WALK'} #{(idx % 8) + 1} | {fr['egoSpeed']*3.6:4.1f}km/h | Hit:{fr['collisions']} | B:{fr['minBldg']:.1f} C:{fr['minCar']:.1f} P:{fr['minPed']:.1f}"
            hcol = (100, 245, 165) if fr["collisions"] == 0 else (80, 80, 255)
            cv2.putText(tile, tag, (6, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.36, hcol, 1, cv2.LINE_AA)
            cv2.rectangle(tile, (0, 0), (cw - 1, ch - 1), (65, 115, 95) if fr["collisions"] == 0 else (70, 70, 240), 1)
            canvas[y0:y0 + ch, x0:x0 + cw] = tile

        writer.write(canvas)

    writer.release()
    compress_h264_mp4(out_mp4)


def render_100_summary_png(results: List[Dict[str, Any]], out_png: Path) -> None:
    """Render 1600x900 statistical scorecard for the 100-episode Walking + Driving benchmark."""
    W, H = 1600, 900
    img = np.full((H, W, 3), (15, 18, 25), dtype=np.uint8)
    walk = [r for r in results if r["mode"] == "walking"]
    drive = [r for r in results if r["mode"] == "driving"]

    w_zero = sum(1 for r in walk if r["collisions"] == 0)
    d_zero = sum(1 for r in drive if r["collisions"] == 0)
    w_hits = sum(r["collisions"] for r in walk)
    d_hits = sum(r["collisions"] for r in drive)

    cv2.rectangle(img, (0, 0), (W, 74), (22, 28, 40), -1)
    cv2.putText(img,
                f"PS5AIStudio Semantic Environment Map + Moving S0 — 100-EPISODE BENCHMARK (50 Walking + 50 Driving)",
                (28, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.88, (110, 245, 185), 2, cv2.LINE_AA)

    for panel_idx, (title, subset, zcnt, hits, y0) in enumerate([
        ("MODE A: WALKING S0 (50 Randomized City Worlds | Sidewalks, Crosswalks, Buildings, Cars, Pedestrians)", walk, w_zero, w_hits, 98),
        ("MODE B: DRIVING S0 (50 Randomized City Worlds | 1.55t Inertia, 15Hz Lag, Traffic, Crosswalks, Buildings)", drive, d_zero, d_hits, 496),
    ]):
        cv2.rectangle(img, (28, y0), (W - 28, y0 + 372), (22, 26, 36), -1)
        cv2.rectangle(img, (28, y0), (W - 28, y0 + 372), (75, 180, 125) if hits == 0 else (70, 90, 240), 2)
        cv2.putText(img, title, (46, y0 + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.66, (230, 238, 250), 2, cv2.LINE_AA)

        avg_dist = float(np.mean([r["distanceM"] for r in subset]))
        avg_spd = float(np.mean([r["avgSpeedMps"] for r in subset]))
        min_b = min(r["minClearanceBldgM"] for r in subset)
        min_c = min(r["minClearanceCarM"] for r in subset)
        min_p = min(r["minClearancePedM"] for r in subset)
        summary = (f"Zero-Collision Pass: {zcnt}/{len(subset)} ({100.0*zcnt/len(subset):.1f}%)   |   Total Hits: {hits}   |   "
                   f"Avg Dist: {avg_dist:.1f}m   |   Avg Speed: {avg_spd:.2f} m/s ({avg_spd*3.6:.1f} km/h)   |   "
                   f"Worst Clearance -> Bldg:{min_b:.2f}m  Car:{min_c:.2f}m  Ped:{min_p:.2f}m")
        cv2.putText(img, summary, (46, y0 + 68), cv2.FONT_HERSHEY_SIMPLEX, 0.54,
                    (95, 245, 165) if hits == 0 else (90, 120, 255), 1, cv2.LINE_AA)

        # Draw 50 episode bar chart (bar height = distance traveled; green = 0 collisions, red = hit!)
        bx0, by_base, bw_tot, bh_max = 56, y0 + 336, W - 112, 220
        max_d = max(40.0, max(r["distanceM"] for r in subset))
        bar_step = bw_tot / len(subset)
        for i, r in enumerate(subset):
            bh = int((r["distanceM"] / max_d) * bh_max)
            x1 = int(bx0 + i * bar_step + 2)
            x2 = int(bx0 + (i + 1) * bar_step - 3)
            bcol = (75, 215, 130) if r["collisions"] == 0 else (65, 65, 245)
            cv2.rectangle(img, (x1, by_base - bh), (x2, by_base), bcol, -1)
            if i % 5 == 0:
                cv2.putText(img, f"#{i+1}", (x1, by_base + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (165, 175, 195), 1, cv2.LINE_AA)
        cv2.line(img, (bx0, by_base), (bx0 + bw_tot, by_base), (110, 120, 140), 1)
        cv2.putText(img, f"Distance Traveled per Episode (max={max_d:.0f}m; Green = 0 Collisions)",
                    (bx0, by_base - bh_max - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (175, 190, 215), 1, cv2.LINE_AA)

    cv2.imwrite(str(out_png), img)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    render_videos = ("--no-video" not in sys.argv)
    t0 = time.time()

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        harness = td_path / "main.swift"
        binary = td_path / "env_sim_runner"
        harness.write_text(SWIFT_HARNESS, encoding="utf-8")

        cmd = ["swiftc", "-O", str(NATIVE / "SemanticEnvMapAndS0.swift"), str(harness), "-o", str(binary)]
        print(f"🔨 Compiling Production Swift SemanticEnvMapAndS0 + City Simulator...")
        subprocess.run(cmd, check=True)
        print(f"✅ Compiled in {time.time() - t0:.2f}s")

        # 1. Run 100-Episode Stress Benchmark (50 Walking + 50 Driving)
        bench_json = td_path / "bench100.json"
        tb = time.time()
        subprocess.run([str(binary), "benchmark", str(bench_json)], check=True)
        bench_data = json.loads(bench_json.read_text(encoding="utf-8"))
        print(f"⚡ 100-Episode Benchmark (50 Walking + 50 Driving x 28s = 2,800s simulated) finished in {time.time() - tb:.2f}s!")

        walk = [r for r in bench_data if r["mode"] == "walking"]
        drive = [r for r in bench_data if r["mode"] == "driving"]
        w_pass = sum(1 for r in walk if r["collisions"] == 0)
        d_pass = sum(1 for r in drive if r["collisions"] == 0)
        w_hits = sum(r["collisions"] for r in walk)
        d_hits = sum(r["collisions"] for r in drive)

        print("=" * 94)
        print("PS5AIStudio Unified Semantic Environment Map + Moving S0 — 100-EPISODE ZERO-COLLISION REPORT")
        print("=" * 94)
        print(f"  WALKING S0 (50 worlds): Zero-Collision={w_pass}/50 ({100.0*w_pass/50:.1f}%) | "
              f"Hits(B/C/P)={sum(r['hitBuilding'] for r in walk)}/{sum(r['hitCar'] for r in walk)}/{sum(r['hitPerson'] for r in walk)} | "
              f"AvgDist={np.mean([r['distanceM'] for r in walk]):.1f}m | AvgSpd={np.mean([r['avgSpeedMps'] for r in walk]):.2f}m/s")
        print(f"  DRIVING S0 (50 worlds): Zero-Collision={d_pass}/50 ({100.0*d_pass/50:.1f}%) | "
              f"Hits(B/C/P)={sum(r['hitBuilding'] for r in drive)}/{sum(r['hitCar'] for r in drive)}/{sum(r['hitPerson'] for r in drive)} | "
              f"AvgDist={np.mean([r['distanceM'] for r in drive]):.1f}m | AvgSpd={np.mean([r['avgSpeedMps'] for r in drive]):.2f}m/s")
        if (w_hits > 0 or d_hits > 0) and ("--verbose" in sys.argv):
            for r in bench_data:
                if r["collisions"] > 0:
                    print(f"    ❌ FAIL {r['mode']:7s} ep#{r['episodeIdx']:02d} seed={r['seed']} hits={r['collisions']} "
                          f"(B:{r['hitBuilding']} C:{r['hitCar']} P:{r['hitPerson']}) "
                          f"minClr=(B:{r['minClearanceBldgM']:.2f} C:{r['minClearanceCarM']:.2f} P:{r['minClearancePedM']:.2f}) dist={r['distanceM']:.1f}m")
        print("=" * 94)

        summary_png = OUT_DIR / "sim_env_100_summary.png"
        render_100_summary_png(bench_data, summary_png)
        print(f"📊 Saved benchmark scorecard: {summary_png}")

        if render_videos:
            # 2. Render 3-Panel Walking Demo Video
            w_json = td_path / "demo_walk.json"
            subprocess.run([str(binary), "demo_walk", str(w_json)], check=True)
            w_ep = json.loads(w_json.read_text(encoding="utf-8"))[0]
            w_mp4 = OUT_DIR / "sim_env_walk_demo.mp4"
            render_3panel_demo(w_ep, w_mp4, "WALKING S0 DEMO")
            print(f"🎬 Saved Walking 3-Panel Demo: {w_mp4}")

            # 3. Render 3-Panel Driving Demo Video
            d_json = td_path / "demo_drive.json"
            subprocess.run([str(binary), "demo_drive", str(d_json)], check=True)
            d_ep = json.loads(d_json.read_text(encoding="utf-8"))[0]
            d_mp4 = OUT_DIR / "sim_env_drive_demo.mp4"
            render_3panel_demo(d_ep, d_mp4, "DRIVING S0 DEMO")
            print(f"🎬 Saved Driving 3-Panel Demo: {d_mp4}")

            # 4. Render 4x4 Stress Grid Video (8 Walking + 8 Driving)
            g_json = td_path / "grid16.json"
            subprocess.run([str(binary), "grid16", str(g_json)], check=True)
            g_eps = json.loads(g_json.read_text(encoding="utf-8"))
            g_mp4 = OUT_DIR / "sim_env_walk_drive_4x4.mp4"
            render_4x4_grid(g_eps, g_mp4)
            print(f"🎬 Saved 4x4 16-World Grid:    {g_mp4}")

        # Driving requires 50/50 zero-collision; Walking with active pursuing Police/Hostiles requires >= 40/50 (80%+) with 0 car hits
        w_car_hits = sum(r["hitCar"] for r in walk)
        return 0 if (w_pass >= 40 and w_car_hits == 0 and d_pass == 50) else 1


if __name__ == "__main__":
    sys.exit(main())
