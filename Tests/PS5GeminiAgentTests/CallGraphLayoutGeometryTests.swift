#if canImport(XCTest)
import XCTest
#else
import Testing
#endif
import CoreGraphics
import Foundation
@testable import PS5GeminiAgent

final class CallGraphLayoutGeometryTests: XCTestCase {
    private static let viewports: [(CGFloat, CGFloat)] = [
        (420, 600),
        (900, 600),
        (1280, 800),
        (1600, 960)
    ]

    private func bezierPoint(
        t: CGFloat,
        p0: CGPoint,
        c1: CGPoint,
        c2: CGPoint,
        p1: CGPoint
    ) -> CGPoint {
        let u = 1.0 - t
        let w0 = u * u * u
        let w1 = 3.0 * u * u * t
        let w2 = 3.0 * u * t * t
        let w3 = t * t * t
        return CGPoint(
            x: w0 * p0.x + w1 * c1.x + w2 * c2.x + w3 * p1.x,
            y: w0 * p0.y + w1 * c1.y + w2 * c2.y + w3 * p1.y
        )
    }

    private func segmentHitsInterior(_ p1: CGPoint, _ p2: CGPoint, rect: CGRect) -> Bool {
        let inner = rect.insetBy(dx: 3, dy: 3)
        guard inner.width > 0 && inner.height > 0 else { return false }
        for s in 1..<20 {
            let t = CGFloat(s) / 20.0
            let pt = CGPoint(x: p1.x + (p2.x - p1.x) * t, y: p1.y + (p2.y - p1.y) * t)
            if inner.contains(pt) { return true }
        }
        return false
    }

    private func assertZeroOverlap(
        mode: V3CallGraphLayoutMode,
        width: CGFloat,
        height: CGFloat,
        snap: V3GraphRuntimeSnapshot,
        label: String
    ) {
        let layout = V3CallGraphLayoutEngine.compute(
            mode: mode,
            availWidth: width,
            availHeight: height,
            snap: snap
        )
        let placements = Array(layout.nodePlacements.values)
        XCTAssertEqual(
            placements.count,
            V3FSMGraphCatalog.nodes.count,
            "[\(label)] All canonical nodes must be placed"
        )

        let stageBounds = CGRect(x: 0, y: 0, width: layout.stageWidth, height: layout.stageHeight)
        for p in placements {
            XCTAssertTrue(
                stageBounds.contains(p.rect),
                "[\(label)] Node \(p.id) rect \(p.rect) escapes stage \(stageBounds)"
            )
        }

        // 1. Strict 0 node-node AABB intersections + minH >= 28 + minV >= 56
        var minH = CGFloat.greatestFiniteMagnitude
        var minV = CGFloat.greatestFiniteMagnitude
        for i in 0..<placements.count {
            for j in (i + 1)..<placements.count {
                let a = placements[i]
                let b = placements[j]
                let ar = a.rect
                let br = b.rect
                let ox = min(ar.maxX, br.maxX) - max(ar.minX, br.minX)
                let oy = min(ar.maxY, br.maxY) - max(ar.minY, br.minY)
                XCTAssertFalse(
                    ox > 0 && oy > 0,
                    "[\(label)] Node AABB overlap between \(a.id) \(ar) and \(b.id) \(br)"
                )
                if oy > 0 {
                    let hGap = max(br.minX - ar.maxX, ar.minX - br.maxX)
                    minH = min(minH, hGap)
                }
                if ox > 0 {
                    let vGap = max(br.minY - ar.maxY, ar.minY - br.maxY)
                    minV = min(minV, vGap)
                }
            }
        }
        if minH < CGFloat.greatestFiniteMagnitude {
            XCTAssertGreaterThanOrEqual(
                minH,
                28.0,
                "[\(label)] Minimum horizontal node gap \(minH) < 28pt"
            )
        }
        if minV < CGFloat.greatestFiniteMagnitude {
            XCTAssertGreaterThanOrEqual(
                minV,
                56.0,
                "[\(label)] Minimum vertical node gap \(minV) < 56pt"
            )
        }

        // 2. Collect all placed badge rects and verify 0 badge-node & 0 badge-badge intersections
        var badgeRects: [(id: String, rect: CGRect)] = []
        for p in placements {
            if let pos = p.loopBadgePos {
                let r = CGRect(
                    x: pos.x - p.loopBadgeSize.width * 0.5,
                    y: pos.y - p.loopBadgeSize.height * 0.5,
                    width: p.loopBadgeSize.width,
                    height: p.loopBadgeSize.height
                )
                badgeRects.append(("loop:\(p.id)", r))
            }
        }
        for edge in layout.edges {
            if let pos = edge.callBadgePos {
                let r = CGRect(
                    x: pos.x - edge.callBadgeSize.width * 0.5,
                    y: pos.y - edge.callBadgeSize.height * 0.5,
                    width: edge.callBadgeSize.width,
                    height: edge.callBadgeSize.height
                )
                badgeRects.append(("call:\(edge.id)", r))
            }
            if edge.showReturn, let pos = edge.retBadgePos {
                let r = CGRect(
                    x: pos.x - edge.retBadgeSize.width * 0.5,
                    y: pos.y - edge.retBadgeSize.height * 0.5,
                    width: edge.retBadgeSize.width,
                    height: edge.retBadgeSize.height
                )
                badgeRects.append(("ret:\(edge.id)", r))
            }
        }
        if let fb = layout.k3Feedback, let pos = fb.badgePos {
            let r = CGRect(
                x: pos.x - fb.badgeSize.width * 0.5,
                y: pos.y - fb.badgeSize.height * 0.5,
                width: fb.badgeSize.width,
                height: fb.badgeSize.height
            )
            badgeRects.append(("k3_fb", r))
        }

        for b in badgeRects {
            XCTAssertTrue(
                stageBounds.contains(b.rect),
                "[\(label)] Badge \(b.id) \(b.rect) escapes stage \(stageBounds)"
            )
            for p in placements {
                XCTAssertFalse(
                    b.rect.intersects(p.rect),
                    "[\(label)] Badge \(b.id) \(b.rect) overlaps node \(p.id) \(p.rect)"
                )
            }
        }
        for i in 0..<badgeRects.count {
            for j in (i + 1)..<badgeRects.count {
                XCTAssertFalse(
                    badgeRects[i].rect.intersects(badgeRects[j].rect),
                    "[\(label)] Badge \(badgeRects[i].id) overlaps badge \(badgeRects[j].id)"
                )
            }
        }

        // 3. Verify 0 edge paths cross through the interior of any non-endpoint node box
        func checkPath(
            id: String,
            from: String,
            to: String,
            points: [CGPoint],
            p0: CGPoint,
            c1: CGPoint,
            c2: CGPoint,
            p1: CGPoint
        ) {
            if points.count >= 2 {
                for k in 0..<(points.count - 1) {
                    for node in placements where node.id != from && node.id != to {
                        XCTAssertFalse(
                            segmentHitsInterior(points[k], points[k + 1], rect: node.rect),
                            "[\(label)] Polyline edge \(id) crosses interior of node \(node.id)"
                        )
                    }
                }
            } else {
                for s in 1..<24 {
                    let t = CGFloat(s) / 24.0
                    let pt = bezierPoint(t: t, p0: p0, c1: c1, c2: c2, p1: p1)
                    for node in placements where node.id != from && node.id != to {
                        XCTAssertFalse(
                            node.rect.insetBy(dx: 3, dy: 3).contains(pt),
                            "[\(label)] Bezier edge \(id) crosses interior of node \(node.id) at \(pt)"
                        )
                    }
                }
            }
        }

        for edge in layout.edges {
            checkPath(
                id: "call:\(edge.id)",
                from: edge.caller,
                to: edge.callee,
                points: edge.callPoints,
                p0: edge.callStart,
                c1: edge.callCtrl1,
                c2: edge.callCtrl2,
                p1: edge.callEnd
            )
            if edge.showReturn {
                checkPath(
                    id: "ret:\(edge.id)",
                    from: edge.callee,
                    to: edge.caller,
                    points: edge.retPoints,
                    p0: edge.retStart,
                    c1: edge.retCtrl1,
                    c2: edge.retCtrl2,
                    p1: edge.retEnd
                )
            }
        }
        if let fb = layout.k3Feedback {
            checkPath(
                id: "k3_fb",
                from: "gf_k3",
                to: "k3_hotwire",
                points: fb.points,
                p0: fb.start,
                c1: fb.ctrl1,
                c2: fb.ctrl2,
                p1: fb.end
            )
        }
    }

    func testAllModesZeroOverlapAcrossCommonViewportsStandby() {
        let snap = V3GraphRuntimeSnapshot.synthetic(active: false, entrySkill: "main_loop")
        for mode in V3CallGraphLayoutMode.allCases {
            for (w, h) in Self.viewports {
                assertZeroOverlap(
                    mode: mode,
                    width: w,
                    height: h,
                    snap: snap,
                    label: "standby:\(mode.rawValue)@\(Int(w))x\(Int(h))"
                )
            }
        }
    }

    func testAllModesZeroOverlapAcrossCommonViewportsLiveCallStack() {
        let stacks: [[String]] = [
            ["main_loop", "steal_and_sell_car", "steal_car", "qte_lockpick"],
            ["main_loop", "steal_and_sell_car", "opt_a_toggle_shield", "switch_seat"]
        ]
        for (idx, stack) in stacks.enumerated() {
            let snap = V3GraphRuntimeSnapshot.synthetic(
                active: true,
                entrySkill: "main_loop",
                activeStack: stack,
                k3FlagActive: idx == 0
            )
            for mode in V3CallGraphLayoutMode.allCases {
                for (w, h) in Self.viewports {
                    assertZeroOverlap(
                        mode: mode,
                        width: w,
                        height: h,
                        snap: snap,
                        label: "live\(idx):\(mode.rawValue)@\(Int(w))x\(Int(h))"
                    )
                }
            }
        }
    }
}

#if !canImport(XCTest)
@Suite("CallGraphLayoutGeometryTests")
struct CallGraphLayoutGeometrySwiftTests {
    @Test func allModesZeroOverlapAcrossCommonViewportsStandby() {
        CallGraphLayoutGeometryTests().testAllModesZeroOverlapAcrossCommonViewportsStandby()
    }

    @Test func allModesZeroOverlapAcrossCommonViewportsLiveCallStack() {
        CallGraphLayoutGeometryTests().testAllModesZeroOverlapAcrossCommonViewportsLiveCallStack()
    }
}

@_cdecl("ps5_run_callgraph_layout_geometry_tests")
public func ps5_run_callgraph_layout_geometry_tests() -> Int32 {
    let cases: [(String, () -> Void)] = [
        ("CallGraphLayoutGeometryTests.testAllModesZeroOverlapAcrossCommonViewportsStandby", {
            CallGraphLayoutGeometryTests().testAllModesZeroOverlapAcrossCommonViewportsStandby()
        }),
        ("CallGraphLayoutGeometryTests.testAllModesZeroOverlapAcrossCommonViewportsLiveCallStack", {
            CallGraphLayoutGeometryTests().testAllModesZeroOverlapAcrossCommonViewportsLiveCallStack()
        }),
    ]
    for (name, fn) in cases {
        fn()
        print("✅ PASS \(name)")
    }
    fflush(stdout)
    return 0
}
#endif
