import AppKit
import CoreGraphics
import Foundation
import ImageIO
import Metal
import QuartzCore
import SwiftUI
import UniformTypeIdentifiers
import simd

// MARK: - Apple M4 Metal GPU 3D Occupancy Voxel Renderer (`64×112×8`, `[-12..+32m] × [±12m]` Persistent 360° + Parallax Highlight)

/// True hardware Z-buffered Apple Metal 3D Occupancy Voxel Renderer driven directly by `V3BEV25cmGridFrame`
/// (`compactCells112x64` + additive `voxelZMask112x64` + `parallaxMask112x64` + `snapshot` DWA arcs / tracks / L5 contact lock).
/// Renders in `< 0.35 ms` GPU time with zero per-frame Metal buffer allocations, supporting both:
/// - Zero-copy live `CAMetalLayer` presentation (`V3MetalBEVVoxel3DView`) with drag-to-orbit & reset
/// - Deterministic offscreen `CGImage` / PNG export (`renderOffscreenCGImage` / `renderOffscreenPNGData`) for tests & 360° snapshots
public final class V3MetalBEVVoxel3DRenderer: @unchecked Sendable {
    public static let shared = V3MetalBEVVoxel3DRenderer()

    public struct CameraParams: Equatable, Sendable {
        public var yawDeg: Float
        public var pitchDeg: Float
        public var distance: Float
        public var target: SIMD3<Float>
        public var fovYDeg: Float

        public static let chaseDefault = CameraParams(
            yawDeg: 0.0,
            pitchDeg: 34.0,
            distance: 21.5,
            target: SIMD3<Float>(0.0, 0.55, 8.2),
            fovYDeg: 46.0
        )

        /// High bird's-eye 360° verification view centered on ego covering full `[-12..+32m] × [±12m]` surround!
        public static let topDown360 = CameraParams(
            yawDeg: 0.0,
            pitchDeg: 78.0,
            distance: 34.0,
            target: SIMD3<Float>(0.0, 0.4, 4.5),
            fovYDeg: 48.0
        )

        /// Isometric 3/4 orbit view showing 3D height bins (`0..2.8m`) across all 4 quadrants around ego!
        public static let orbit360 = CameraParams(
            yawDeg: -36.0,
            pitchDeg: 44.0,
            distance: 27.5,
            target: SIMD3<Float>(0.0, 0.7, 3.0),
            fovYDeg: 48.0
        )

        public init(
            yawDeg: Float = 0.0,
            pitchDeg: Float = 34.0,
            distance: Float = 21.5,
            target: SIMD3<Float> = SIMD3<Float>(0.0, 0.55, 8.2),
            fovYDeg: Float = 46.0
        ) {
            self.yawDeg = yawDeg
            self.pitchDeg = pitchDeg
            self.distance = distance
            self.target = target
            self.fovYDeg = fovYDeg
        }
    }

    /// BEV V3.8h (#2605): Unclamped real top-down follow-pitch mapping (`[-65°, +15°]` -> camera elevation `[18°, 86°]`).
    /// Normal `-8°` chase cam -> `36°`; `P-38°` -> `66°`; `P-45°` -> `73°`; `P-58°+` -> `86°` true bird's-eye top-down!
    public static func computeFollowCameraPitchDeg(
        rawPitchDeg: Double,
        baseChasePitchDeg: Float = 28.0
    ) -> (clampedFollowPitchDeg: Float, cameraPitchDeg: Float) {
        let clampedFollow = rawPitchDeg.isFinite ? Float(max(-65.0, min(15.0, rawPitchDeg))) : 0.0
        let camPitch = max(18.0, min(86.0, baseChasePitchDeg - clampedFollow))
        return (clampedFollow, camPitch)
    }

    // Must match MSL structs verbatim
    private struct SceneUniforms {
        var viewProj: simd_float4x4
        var cameraPos: SIMD4<Float> // xyz = eye, w = pulsePhase
        var fogColor: SIMD4<Float>  // rgb = bg fog, w = maxFogDist
    }

    private struct VoxelBoxInstance {
        var center: SIMD4<Float>     // xyz = center, w = bevelStrength
        var halfExtent: SIMD4<Float> // xyz = half size, w = unused
        var color: SIMD4<Float>      // rgba
        var edgeTint: SIMD4<Float>   // rgb = crisp edge tint, a = edgeMix
    }

    private struct LineVertex {
        var pos: SIMD4<Float>
        var color: SIMD4<Float>
    }

    private struct CubeVertex {
        var pos: SIMD3<Float>
        var normal: SIMD3<Float>
        var uv: SIMD2<Float>
    }

    private static let maxOpaqueBoxes = 10240
    private static let maxTranslucentBoxes = 4096
    private static let maxLineVertices = 16384
    private static let inflightSlots = 3

    private let lock = NSLock()
    private let inFlightSemaphore = DispatchSemaphore(value: inflightSlots)
    private var ringSlot: Int = 0
    public let device: MTLDevice?
    private let commandQueue: MTLCommandQueue?
    private let psoBoxOpaque: MTLRenderPipelineState?
    private let psoBoxTranslucent: MTLRenderPipelineState?
    private let psoLines: MTLRenderPipelineState?
    private let depthOpaqueState: MTLDepthStencilState?
    private let depthTranslucentState: MTLDepthStencilState?
    private let unitCubeVertexBuf: MTLBuffer?
    private let opaqueBoxBufs: [MTLBuffer]
    private let translucentBoxBufs: [MTLBuffer]
    private let lineVertexBufs: [MTLBuffer]

    // Cached offscreen textures for fast deterministic snapshot/test rendering
    private var offscreenColorTex: MTLTexture?
    private var offscreenDepthTex: MTLTexture?
    private var offscreenW: Int = 0
    private var offscreenH: Int = 0

    public let isMetalActive: Bool
    public let initError: String?
    public private(set) var lastRenderGpuMs: Double = 0.0
    public private(set) var lastRenderWallMs: Double = 0.0
    public private(set) var lastOpaqueBoxCount: Int = 0
    public private(set) var lastTranslucentBoxCount: Int = 0
    public private(set) var lastLineVertexCount: Int = 0

    private static let mslSource: String = """
    #include <metal_stdlib>
    using namespace metal;

    struct SceneUniforms {
        float4x4 viewProj;
        float4 cameraPos; // xyz = eye, w = pulsePhase
        float4 fogColor;  // rgb = bg fog, w = fogEndDist
    };

    struct VoxelBoxInstance {
        float4 center;     // xyz = world center, w = bevelStrength
        float4 halfExtent; // xyz = half extents, w = yawRad (around +Y axis: +Z rotates toward +X!)
        float4 color;      // rgba
        float4 edgeTint;   // rgb = edge highlight, a = edgeMix
    };

    struct CubeVertex {
        float3 pos;
        float3 normal;
        float2 uv;
    };

    struct BoxVSOut {
        float4 clipPos [[position]];
        float4 color;
        float4 edgeTint;
        float3 worldPos;
        float3 normal;
        float2 uv;
        float bevelStrength;
    };

    struct LineVertex {
        float4 pos;
        float4 color;
    };

    struct LineVSOut {
        float4 clipPos [[position]];
        float4 color;
        float3 worldPos;
    };

    vertex BoxVSOut vox3d_box_vertex(
        const device CubeVertex* verts [[buffer(0)]],
        const device VoxelBoxInstance* instances [[buffer(1)]],
        constant SceneUniforms& u [[buffer(2)]],
        uint vid [[vertex_id]],
        uint iid [[instance_id]]
    ) {
        CubeVertex cv = verts[vid];
        VoxelBoxInstance inst = instances[iid];
        float3 localP = cv.pos * inst.halfExtent.xyz;
        float3 localN = cv.normal;
        float yaw = inst.halfExtent.w;
        if (fabs(yaw) > 1e-4f) {
            float cy = cos(yaw);
            float sy = sin(yaw);
            localP = float3(localP.x * cy + localP.z * sy, localP.y, -localP.x * sy + localP.z * cy);
            localN = float3(localN.x * cy + localN.z * sy, localN.y, -localN.x * sy + localN.z * cy);
        }
        float3 wp = inst.center.xyz + localP;
        BoxVSOut out;
        out.clipPos = u.viewProj * float4(wp, 1.0f);
        out.color = inst.color;
        out.edgeTint = inst.edgeTint;
        out.worldPos = wp;
        out.normal = localN;
        out.uv = cv.uv;
        out.bevelStrength = inst.center.w;
        return out;
    }

    fragment float4 vox3d_box_fragment(
        BoxVSOut in [[stage_in]],
        constant SceneUniforms& u [[buffer(0)]]
    ) {
        // Studio directional key + cool rim + hemisphere ambient so 3D faces separate crisply
        float3 n = normalize(in.normal);
        float3 keyDir = normalize(float3(0.42f, 0.84f, -0.34f));
        float3 rimDir = normalize(float3(-0.55f, 0.35f, 0.76f));
        float ndl = max(0.0f, dot(n, keyDir));
        float rim = max(0.0f, dot(n, rimDir));
        float topBoost = (n.y > 0.5f) ? 1.12f : ((n.y < -0.5f) ? 0.55f : 0.90f);
        float shade = (0.42f + 0.52f * ndl + 0.16f * rim) * topBoost;

        float3 baseCol = in.color.rgb * shade;

        // Subtle vertical height luminosity gradient so tall walls pop against ground
        float hLift = clamp(in.worldPos.y * 0.08f, 0.0f, 0.22f);
        baseCol += in.edgeTint.rgb * hLift * 0.35f;

        // Crisp procedural voxel bevel/edge highlight using face UV
        float2 dEdge = min(in.uv, 1.0f - in.uv);
        float minEdge = min(dEdge.x, dEdge.y);
        float edgeMask = (1.0f - smoothstep(0.035f, 0.115f, minEdge)) * in.bevelStrength;
        baseCol = mix(baseCol, in.edgeTint.rgb, clamp(edgeMask * in.edgeTint.a, 0.0f, 0.85f));

        // Gentle horizon atmospheric fog past 26m (preserves crisp 32m horizon visibility!)
        float dist = length(in.worldPos - u.cameraPos.xyz);
        float fogT = clamp((dist - 26.0f) / max(1.0f, u.fogColor.w), 0.0f, 0.40f);
        float3 finalCol = mix(baseCol, u.fogColor.rgb, fogT);
        return float4(finalCol, in.color.a);
    }

    vertex LineVSOut vox3d_line_vertex(
        const device LineVertex* verts [[buffer(0)]],
        constant SceneUniforms& u [[buffer(1)]],
        uint vid [[vertex_id]]
    ) {
        LineVertex lv = verts[vid];
        LineVSOut out;
        out.clipPos = u.viewProj * float4(lv.pos.xyz, 1.0f);
        out.color = lv.color;
        out.worldPos = lv.pos.xyz;
        return out;
    }

    fragment float4 vox3d_line_fragment(
        LineVSOut in [[stage_in]],
        constant SceneUniforms& u [[buffer(0)]]
    ) {
        float dist = length(in.worldPos - u.cameraPos.xyz);
        float fogT = clamp((dist - 28.0f) / max(1.0f, u.fogColor.w), 0.0f, 0.36f);
        float3 col = mix(in.color.rgb, u.fogColor.rgb, fogT);
        return float4(col, in.color.a);
    }
    """

    public init() {
        guard let dev = MTLCreateSystemDefaultDevice(),
              let q = dev.makeCommandQueue() else {
            self.device = nil
            self.commandQueue = nil
            self.psoBoxOpaque = nil
            self.psoBoxTranslucent = nil
            self.psoLines = nil
            self.depthOpaqueState = nil
            self.depthTranslucentState = nil
            self.unitCubeVertexBuf = nil
            self.opaqueBoxBufs = []
            self.translucentBoxBufs = []
            self.lineVertexBufs = []
            self.isMetalActive = false
            self.initError = "Metal device unavailable"
            return
        }

        self.device = dev
        self.commandQueue = q

        do {
            let lib = try dev.makeLibrary(source: Self.mslSource, options: nil)
            guard let boxV = lib.makeFunction(name: "vox3d_box_vertex"),
                  let boxF = lib.makeFunction(name: "vox3d_box_fragment"),
                  let lineV = lib.makeFunction(name: "vox3d_line_vertex"),
                  let lineF = lib.makeFunction(name: "vox3d_line_fragment") else {
                throw NSError(domain: "V3MetalVoxel3D", code: -1, userInfo: [NSLocalizedDescriptionKey: "Missing MSL shader functions"])
            }

            let opaqueDesc = MTLRenderPipelineDescriptor()
            opaqueDesc.vertexFunction = boxV
            opaqueDesc.fragmentFunction = boxF
            opaqueDesc.colorAttachments[0].pixelFormat = .bgra8Unorm
            opaqueDesc.depthAttachmentPixelFormat = .depth32Float
            let pOpaque = try dev.makeRenderPipelineState(descriptor: opaqueDesc)

            let transDesc = MTLRenderPipelineDescriptor()
            transDesc.vertexFunction = boxV
            transDesc.fragmentFunction = boxF
            transDesc.colorAttachments[0].pixelFormat = .bgra8Unorm
            transDesc.colorAttachments[0].isBlendingEnabled = true
            transDesc.colorAttachments[0].rgbBlendOperation = .add
            transDesc.colorAttachments[0].alphaBlendOperation = .add
            transDesc.colorAttachments[0].sourceRGBBlendFactor = .sourceAlpha
            transDesc.colorAttachments[0].destinationRGBBlendFactor = .oneMinusSourceAlpha
            transDesc.colorAttachments[0].sourceAlphaBlendFactor = .one
            transDesc.colorAttachments[0].destinationAlphaBlendFactor = .oneMinusSourceAlpha
            transDesc.depthAttachmentPixelFormat = .depth32Float
            let pTrans = try dev.makeRenderPipelineState(descriptor: transDesc)

            let lineDesc = MTLRenderPipelineDescriptor()
            lineDesc.vertexFunction = lineV
            lineDesc.fragmentFunction = lineF
            lineDesc.colorAttachments[0].pixelFormat = .bgra8Unorm
            lineDesc.colorAttachments[0].isBlendingEnabled = true
            lineDesc.colorAttachments[0].rgbBlendOperation = .add
            lineDesc.colorAttachments[0].alphaBlendOperation = .add
            lineDesc.colorAttachments[0].sourceRGBBlendFactor = .sourceAlpha
            lineDesc.colorAttachments[0].destinationRGBBlendFactor = .oneMinusSourceAlpha
            lineDesc.colorAttachments[0].sourceAlphaBlendFactor = .one
            lineDesc.colorAttachments[0].destinationAlphaBlendFactor = .oneMinusSourceAlpha
            lineDesc.depthAttachmentPixelFormat = .depth32Float
            let pLines = try dev.makeRenderPipelineState(descriptor: lineDesc)

            let dOpaque = MTLDepthStencilDescriptor()
            dOpaque.depthCompareFunction = .lessEqual
            dOpaque.isDepthWriteEnabled = true
            let dsOpaque = dev.makeDepthStencilState(descriptor: dOpaque)

            let dTrans = MTLDepthStencilDescriptor()
            dTrans.depthCompareFunction = .lessEqual
            dTrans.isDepthWriteEnabled = false
            let dsTrans = dev.makeDepthStencilState(descriptor: dTrans)

            let cubeVerts = Self.makeUnitCubeVertices()
            let cubeBuf = dev.makeBuffer(
                bytes: cubeVerts,
                length: cubeVerts.count * MemoryLayout<CubeVertex>.stride,
                options: .storageModeShared
            )
            var obs: [MTLBuffer] = []
            var tbs: [MTLBuffer] = []
            var lbs: [MTLBuffer] = []
            obs.reserveCapacity(Self.inflightSlots)
            tbs.reserveCapacity(Self.inflightSlots)
            lbs.reserveCapacity(Self.inflightSlots)
            for _ in 0..<Self.inflightSlots {
                if let ob = dev.makeBuffer(length: Self.maxOpaqueBoxes * MemoryLayout<VoxelBoxInstance>.stride, options: .storageModeShared),
                   let tb = dev.makeBuffer(length: Self.maxTranslucentBoxes * MemoryLayout<VoxelBoxInstance>.stride, options: .storageModeShared),
                   let lb = dev.makeBuffer(length: Self.maxLineVertices * MemoryLayout<LineVertex>.stride, options: .storageModeShared) {
                    obs.append(ob)
                    tbs.append(tb)
                    lbs.append(lb)
                }
            }

            self.psoBoxOpaque = pOpaque
            self.psoBoxTranslucent = pTrans
            self.psoLines = pLines
            self.depthOpaqueState = dsOpaque
            self.depthTranslucentState = dsTrans
            self.unitCubeVertexBuf = cubeBuf
            self.opaqueBoxBufs = obs
            self.translucentBoxBufs = tbs
            self.lineVertexBufs = lbs
            self.isMetalActive = (cubeBuf != nil
                                  && obs.count == Self.inflightSlots
                                  && tbs.count == Self.inflightSlots
                                  && lbs.count == Self.inflightSlots
                                  && dsOpaque != nil && dsTrans != nil)
            self.initError = self.isMetalActive ? nil : "Failed to allocate 3D voxel Metal triple-buffered ring"
        } catch {
            self.psoBoxOpaque = nil
            self.psoBoxTranslucent = nil
            self.psoLines = nil
            self.depthOpaqueState = nil
            self.depthTranslucentState = nil
            self.unitCubeVertexBuf = nil
            self.opaqueBoxBufs = []
            self.translucentBoxBufs = []
            self.lineVertexBufs = []
            self.isMetalActive = false
            self.initError = error.localizedDescription
        }
    }

    // MARK: - Unit Cube Geometry (36 vertices, outward normals + face UVs)

    private static func makeUnitCubeVertices() -> [CubeVertex] {
        func face(_ p0: SIMD3<Float>, _ p1: SIMD3<Float>, _ p2: SIMD3<Float>, _ p3: SIMD3<Float>, n: SIMD3<Float>) -> [CubeVertex] {
            let v0 = CubeVertex(pos: p0, normal: n, uv: SIMD2<Float>(0, 0))
            let v1 = CubeVertex(pos: p1, normal: n, uv: SIMD2<Float>(1, 0))
            let v2 = CubeVertex(pos: p2, normal: n, uv: SIMD2<Float>(1, 1))
            let v3 = CubeVertex(pos: p3, normal: n, uv: SIMD2<Float>(0, 1))
            return [v0, v1, v2, v0, v2, v3]
        }
        var verts: [CubeVertex] = []
        verts.reserveCapacity(36)
        // +Y Top
        verts += face(SIMD3(-1, 1, -1), SIMD3(1, 1, -1), SIMD3(1, 1, 1), SIMD3(-1, 1, 1), n: SIMD3(0, 1, 0))
        // -Y Bottom
        verts += face(SIMD3(-1, -1, 1), SIMD3(1, -1, 1), SIMD3(1, -1, -1), SIMD3(-1, -1, -1), n: SIMD3(0, -1, 0))
        // -Z Near (facing chase camera)
        verts += face(SIMD3(-1, -1, -1), SIMD3(1, -1, -1), SIMD3(1, 1, -1), SIMD3(-1, 1, -1), n: SIMD3(0, 0, -1))
        // +Z Far
        verts += face(SIMD3(1, -1, 1), SIMD3(-1, -1, 1), SIMD3(-1, 1, 1), SIMD3(1, 1, 1), n: SIMD3(0, 0, 1))
        // -X Left
        verts += face(SIMD3(-1, -1, 1), SIMD3(-1, -1, -1), SIMD3(-1, 1, -1), SIMD3(-1, 1, 1), n: SIMD3(-1, 0, 0))
        // +X Right
        verts += face(SIMD3(1, -1, -1), SIMD3(1, -1, 1), SIMD3(1, 1, 1), SIMD3(1, 1, -1), n: SIMD3(1, 0, 0))
        return verts
    }

    // MARK: - Left-Handed Metal Chase-Cam Projection (`+X=Right, +Y=Up, +Z=Forward`)

    private static func makeLookAtLH(eye: SIMD3<Float>, target: SIMD3<Float>, up: SIMD3<Float>) -> simd_float4x4 {
        let zAxis = simd_normalize(target - eye)
        let xAxis = simd_normalize(simd_cross(up, zAxis))
        let yAxis = simd_cross(zAxis, xAxis)
        return simd_float4x4(columns: (
            SIMD4<Float>(xAxis.x, yAxis.x, zAxis.x, 0.0),
            SIMD4<Float>(xAxis.y, yAxis.y, zAxis.y, 0.0),
            SIMD4<Float>(xAxis.z, yAxis.z, zAxis.z, 0.0),
            SIMD4<Float>(-simd_dot(xAxis, eye), -simd_dot(yAxis, eye), -simd_dot(zAxis, eye), 1.0)
        ))
    }

    private static func makePerspectiveLH(fovYRad: Float, aspect: Float, nearZ: Float, farZ: Float) -> simd_float4x4 {
        let ys = 1.0 / tan(fovYRad * 0.5)
        let xs = ys / max(0.1, aspect)
        let zs = farZ / (farZ - nearZ)
        return simd_float4x4(columns: (
            SIMD4<Float>(xs, 0.0, 0.0, 0.0),
            SIMD4<Float>(0.0, ys, 0.0, 0.0),
            SIMD4<Float>(0.0, 0.0, zs, 1.0),
            SIMD4<Float>(0.0, 0.0, -nearZ * zs, 0.0)
        ))
    }

    private static func makeUniforms(camera: CameraParams, width: Int, height: Int, pulsePhase: Float) -> SceneUniforms {
        let yaw = camera.yawDeg * Float.pi / 180.0
        let pitch = max(12.0, min(86.0, camera.pitchDeg)) * Float.pi / 180.0
        let dist = max(6.5, min(46.0, camera.distance))
        let horiz = dist * cos(pitch)
        let eye = SIMD3<Float>(
            camera.target.x + horiz * sin(yaw),
            camera.target.y + dist * sin(pitch),
            camera.target.z - horiz * cos(yaw)
        )
        let view = makeLookAtLH(eye: eye, target: camera.target, up: SIMD3<Float>(0, 1, 0))
        let aspect = Float(max(1, width)) / Float(max(1, height))
        let proj = makePerspectiveLH(fovYRad: camera.fovYDeg * Float.pi / 180.0, aspect: aspect, nearZ: 0.25, farZ: 120.0)
        return SceneUniforms(
            viewProj: simd_mul(proj, view),
            cameraPos: SIMD4<Float>(eye.x, eye.y, eye.z, pulsePhase),
            fogColor: SIMD4<Float>(0.028, 0.042, 0.072, 34.0)
        )
    }

    // MARK: - Zero-Allocation Scene Assembly from `V3BEV25cmGridFrame`

    private func populateGeometryUnlocked(
        frame: V3BEV25cmGridFrame,
        pulsePhase: Float,
        slot: Int
    ) -> (opaqueCount: Int, translucentCount: Int, lineVertCount: Int) {
        guard slot >= 0, slot < opaqueBoxBufs.count,
              slot < translucentBoxBufs.count, slot < lineVertexBufs.count else {
            return (0, 0, 0)
        }
        let opPtr = opaqueBoxBufs[slot].contents().assumingMemoryBound(to: VoxelBoxInstance.self)
        let trPtr = translucentBoxBufs[slot].contents().assumingMemoryBound(to: VoxelBoxInstance.self)
        let lnPtr = lineVertexBufs[slot].contents().assumingMemoryBound(to: LineVertex.self)

        var opN = 0
        var trN = 0
        var lnN = 0

        @inline(__always)
        func pushOpaque(cx: Float, cy: Float, cz: Float, hx: Float, hy: Float, hz: Float, col: SIMD4<Float>, edge: SIMD4<Float>, bevel: Float = 0.85) {
            guard opN < Self.maxOpaqueBoxes else { return }
            opPtr[opN] = VoxelBoxInstance(
                center: SIMD4<Float>(cx, cy, cz, bevel),
                halfExtent: SIMD4<Float>(hx, hy, hz, 0),
                color: col,
                edgeTint: edge
            )
            opN += 1
        }

        @inline(__always)
        func pushTranslucent(cx: Float, cy: Float, cz: Float, hx: Float, hy: Float, hz: Float, col: SIMD4<Float>, edge: SIMD4<Float>, bevel: Float = 1.0, yawRad: Float = 0.0) {
            guard trN < Self.maxTranslucentBoxes else { return }
            trPtr[trN] = VoxelBoxInstance(
                center: SIMD4<Float>(cx, cy, cz, bevel),
                halfExtent: SIMD4<Float>(hx, hy, hz, yawRad),
                color: col,
                edgeTint: edge
            )
            trN += 1
        }

        @inline(__always)
        func pushLine(_ a: SIMD3<Float>, _ b: SIMD3<Float>, col: SIMD4<Float>) {
            guard lnN + 2 <= Self.maxLineVertices else { return }
            lnPtr[lnN] = LineVertex(pos: SIMD4<Float>(a.x, a.y, a.z, 1), color: col)
            lnPtr[lnN + 1] = LineVertex(pos: SIMD4<Float>(b.x, b.y, b.z, 1), color: col)
            lnN += 2
        }

        let snap = frame.snapshot
        let cells = frame.compactCells112x64
        let zMasks = frame.voxelZMask112x64
        let parMasks = frame.parallaxMask112x64
        let hasZMask = (zMasks.count == V3MetalBEVOccupancySensor.gridCells)
        let hasParMask = (parMasks.count == V3MetalBEVOccupancySensor.gridCells)
        let pulse = 0.58 + 0.42 * sin(pulsePhase * 5.8)

        // 1. Wide-Range 360° Dark Base Floor Slab (`24m × 44m`: `[-12..+12m] × [-12..+32m]`)
        pushOpaque(
            cx: 0.0, cy: -0.028, cz: 10.0,
            hx: 12.0, hy: 0.02, hz: 22.0,
            col: SIMD4<Float>(0.032, 0.046, 0.078, 1.0),
            edge: SIMD4<Float>(0.08, 0.14, 0.22, 0.35),
            bevel: 0.15
        )
        // Subtle Far-Rear [-12..-4m], Mid-Far [8..16m] & Ultra-Far [16..32m] Ground Accent Tints
        pushOpaque(
            cx: 0.0, cy: -0.020, cz: -8.0,
            hx: 11.96, hy: 0.015, hz: 3.98,
            col: SIMD4<Float>(0.040, 0.056, 0.098, 1.0),
            edge: SIMD4<Float>(0.18, 0.30, 0.48, 0.38),
            bevel: 0.20
        )
        pushOpaque(
            cx: 0.0, cy: -0.020, cz: 12.0,
            hx: 11.96, hy: 0.015, hz: 3.98,
            col: SIMD4<Float>(0.042, 0.064, 0.108, 1.0),
            edge: SIMD4<Float>(0.16, 0.34, 0.50, 0.40),
            bevel: 0.20
        )
        pushOpaque(
            cx: 0.0, cy: -0.022, cz: 24.0,
            hx: 11.96, hy: 0.014, hz: 7.98,
            col: SIMD4<Float>(0.036, 0.056, 0.098, 1.0),
            edge: SIMD4<Float>(0.14, 0.28, 0.46, 0.36),
            bevel: 0.18
        )

        // 2. Perspective Wide-Range 360° Ground Grid + `±6m`, `-4m` & `+8m` Dual-Res Seams + `-12/-8/+16/+24/+32m` Range Lines
        let gridColNear = SIMD4<Float>(0.14, 0.26, 0.38, 0.40)
        let gridColFar = SIMD4<Float>(0.16, 0.32, 0.48, 0.34)
        for xi in stride(from: -12, through: 12, by: 2) {
            let fx = Float(xi)
            let isCenter = (xi == 0)
            let isLatSeam = (xi == -6 || xi == 6)
            if isLatSeam {
                // Highlighted ±6m lateral dual-res `25cm | 75cm` seam (subtle dashed cyan)
                var zDash: Float = -12.0
                while zDash < 31.95 {
                    let zEnd = min(32.0, zDash + 0.85)
                    pushLine(SIMD3(fx, 0.026, zDash), SIMD3(fx, 0.026, zEnd), col: SIMD4<Float>(0.24, 0.78, 0.96, 0.56))
                    zDash += 1.45
                }
            } else {
                let colN = isCenter ? SIMD4<Float>(0.22, 0.48, 0.64, 0.52) : gridColNear
                let colF = isCenter ? SIMD4<Float>(0.26, 0.56, 0.74, 0.50) : gridColFar
                pushLine(SIMD3(fx, 0.015, -12.0), SIMD3(fx, 0.015, -4.0), col: colF)
                pushLine(SIMD3(fx, 0.015, -4.0), SIMD3(fx, 0.015, 8.0), col: colN)
                pushLine(SIMD3(fx, 0.015, 8.0), SIMD3(fx, 0.015, 32.0), col: colF)
            }
        }
        for zi in stride(from: -12, through: 32, by: 4) {
            let fz = Float(zi)
            if zi == 8 || zi == -4 {
                // Highlighted +8m & -4m Dual-Res `25cm | 50cm` seams (dashed luminous cyan)
                var xDash: Float = -12.0
                while xDash < 11.95 {
                    let xEnd = min(12.0, xDash + 0.70)
                    pushLine(SIMD3(xDash, 0.032, fz), SIMD3(xEnd, 0.032, fz), col: SIMD4<Float>(0.28, 0.86, 1.00, zi == 8 ? 0.85 : 0.72))
                    xDash += 1.15
                }
            } else if zi == -12 || zi == -8 {
                pushLine(SIMD3(-12.0, 0.026, fz), SIMD3(12.0, 0.026, fz), col: SIMD4<Float>(0.34, 0.68, 0.94, zi == -12 ? 0.68 : 0.48))
            } else if zi == 16 || zi == 24 {
                // Subtle 16m / 24m range markers
                pushLine(SIMD3(-12.0, 0.026, fz), SIMD3(12.0, 0.026, fz), col: SIMD4<Float>(0.32, 0.72, 0.96, zi == 16 ? 0.62 : 0.48))
            } else if zi == 32 {
                // 32m Horizon Line
                pushLine(SIMD3(-12.0, 0.030, fz), SIMD3(12.0, 0.030, fz), col: SIMD4<Float>(0.42, 0.80, 1.00, 0.76))
            } else if zi == 0 {
                pushLine(SIMD3(-12.0, 0.020, fz), SIMD3(12.0, 0.020, fz), col: SIMD4<Float>(0.26, 0.54, 0.68, 0.48))
            } else {
                pushLine(SIMD3(-12.0, 0.015, fz), SIMD3(12.0, 0.015, fz), col: (zi > 8 || zi < -4) ? gridColFar : gridColNear)
            }
        }

        // 3. Populate True 3D Voxels from `112×64` Wide-Range 360° Grid + 8-Bit Z-Height Mask + Bright Cyan/Magenta Parallax Highlight!
        let gridW = V3MetalBEVOccupancySensor.gridW
        let gridH = V3MetalBEVOccupancySensor.gridH
        let gridHFar = V3MetalBEVOccupancySensor.gridHFar
        let gridHNearEnd = gridHFar + V3MetalBEVOccupancySensor.gridHNear

        if cells.count == V3MetalBEVOccupancySensor.gridCells {
            for r in 0..<gridH {
                let isFar = (r < gridHFar) || (r >= gridHNearEnd)
                let fwdM = Float(V3MetalBEVOccupancySensor.rowToFwdM(r))
                let hz: Float = Float(V3MetalBEVOccupancySensor.rowHalfDepthM(r)) * 0.912
                let rowBase = r * gridW
                var roadRunStart: Int = -1
                var roadRunSumV: Float = 0.0
                var roadRunCount: Int = 0

                func flushRoadRun(endExclusive: Int) {
                    guard roadRunStart >= 0, roadRunCount > 0 else { return }
                    let c0 = roadRunStart
                    let c1 = endExclusive - 1
                    let lat0 = Float(V3MetalBEVOccupancySensor.colToLatM(c0) - V3MetalBEVOccupancySensor.colHalfWidthM(c0))
                    let lat1 = Float(V3MetalBEVOccupancySensor.colToLatM(c1) + V3MetalBEVOccupancySensor.colHalfWidthM(c1))
                    let cx = 0.5 * (lat0 + lat1)
                    let spanHX = max(0.115, 0.5 * (lat1 - lat0) - 0.008)
                    let meanV = roadRunSumV / Float(roadRunCount)
                    let t = max(0.0, min(1.0, (meanV - 1.0) / 48.0))
                    let gVal: Float = isFar ? (0.15 + 0.13 * t) : (0.22 + 0.20 * t)
                    pushOpaque(
                        cx: cx, cy: 0.016, cz: fwdM,
                        hx: spanHX, hy: 0.016, hz: hz * 1.03,
                        col: SIMD4<Float>(0.045, gVal, 0.16 + 0.09 * t, 1.0),
                        edge: SIMD4<Float>(0.12, 0.44, 0.30, 0.26),
                        bevel: 0.20
                    )
                    roadRunStart = -1
                    roadRunSumV = 0.0
                    roadRunCount = 0
                }

                for c in 0..<gridW {
                    let idx = rowBase + c
                    let v = cells[idx]
                    let zm: UInt8 = hasZMask ? zMasks[idx] : 0
                    let pm: UInt8 = hasParMask ? parMasks[idx] : 0
                    let isParallaxHit = (pm >= 90) && (v < 245)
                    let isPaintStripe = (v == 49) && !isParallaxHit
                    let isWalkedFlat = (v == 48) && !isParallaxHit
                    let isPureRoad = (v >= 1 && v <= 47) && !isParallaxHit
                    if !isPureRoad {
                        flushRoadRun(endExclusive: c)
                    }
                    if v == 0 && zm == 0 && !isParallaxHit { continue }

                    let latM = Float(V3MetalBEVOccupancySensor.colToLatM(c))
                    let hx = Float(V3MetalBEVOccupancySensor.colHalfWidthM(c)) * 0.912
                    let hasOverheadBit = (zm & 0xC0) != 0

                    if isPureRoad {
                        if roadRunStart < 0 { roadRunStart = c }
                        roadRunSumV += Float(v)
                        roadRunCount += 1
                    } else if isWalkedFlat {
                        // BEV V3.7 Permanent Zero-Decay Walked-Flat Ground Lock (`enc == 48`, crisp locked flat pavement!)
                        pushOpaque(
                            cx: latM, cy: 0.020, cz: fwdM,
                            hx: hx * 1.03, hy: 0.018, hz: hz * 1.03,
                            col: SIMD4<Float>(0.10, 0.56, 0.48, 1.0),
                            edge: SIMD4<Float>(0.24, 0.86, 0.72, 0.62),
                            bevel: 0.22
                        )
                    } else if isPaintStripe {
                        // BEV V3.6b / V3.8a Painted Parking-Stall / Lane Ground Marking (`enc == 49`, flat drivable road — crisp pure white!)
                        pushOpaque(
                            cx: latM, cy: 0.022, cz: fwdM,
                            hx: hx * 1.02, hy: 0.018, hz: hz * 1.03,
                            col: SIMD4<Float>(0.94, 0.97, 1.00, 1.0),
                            edge: SIMD4<Float>(1.00, 1.00, 1.00, 0.88),
                            bevel: 0.25
                        )
                    } else if v >= 245 {
                        // L5 Contact Memory Bumper Lock (vivid pulsing magenta block!)
                        let h: Float = 0.78 + 0.22 * pulse
                        pushOpaque(
                            cx: latM, cy: h * 0.5, cz: fwdM,
                            hx: hx, hy: h * 0.5, hz: hz,
                            col: SIMD4<Float>(0.96, 0.14 + 0.12 * pulse, 0.80, 1.0),
                            edge: SIMD4<Float>(1.00, 0.62, 0.96, 0.95),
                            bevel: 1.0
                        )
                    } else if isParallaxHit {
                        // BEV V3.5 True Visual Parallax-Discovered Obstacle (electric cyan-magenta 3D column!)
                        let tp = Float(pm) / 255.0
                        var hiBin = 0
                        let colBits = (zm & 0x3E)
                        if colBits != 0 {
                            for b in stride(from: 5, through: 1, by: -1) {
                                if (colBits & UInt8(1 << b)) != 0 { hiBin = b; break }
                            }
                        }
                        let h: Float = hiBin > 0 ? Float(hiBin + 1) * 0.35 : (1.10 + 0.55 * tp)
                        pushOpaque(
                            cx: latM, cy: h * 0.5, cz: fwdM,
                            hx: hx, hy: h * 0.5, hz: hz,
                            col: SIMD4<Float>(0.18 + 0.68 * tp, 0.92 - 0.50 * tp, 1.00, 1.0),
                            edge: SIMD4<Float>(1.00, 0.34, 0.94, 0.98),
                            bevel: 1.0
                        )
                    } else if v >= 230 {
                        // Pure Overhead cell (`>= 2.10m` floating translucent cyan bridge slab!)
                        let botH: Float = ((zm & 0x40) != 0 || zm == 0) ? 2.10 : 2.45
                        let topH: Float = ((zm & 0x80) != 0) ? 2.80 : 2.52
                        let halfH = max(0.16, (topH - botH) * 0.5)
                        pushTranslucent(
                            cx: latM, cy: botH + halfH, cz: fwdM,
                            hx: hx * 1.02, hy: halfH, hz: hz * 1.02,
                            col: SIMD4<Float>(0.22, 0.84, 1.00, 0.44),
                            edge: SIMD4<Float>(0.68, 0.96, 1.00, 0.92),
                            bevel: 1.0
                        )
                    } else if v >= 220 {
                        // V3.3 Low-Curb / Planter (`bin 0`, crisp teal flat slab `0..0.35m`)
                        let h: Float = 0.34
                        pushOpaque(
                            cx: latM, cy: h * 0.5, cz: fwdM,
                            hx: hx, hy: h * 0.5, hz: hz,
                            col: SIMD4<Float>(0.12, 0.80, 0.74, 1.0),
                            edge: SIMD4<Float>(0.50, 1.00, 0.94, 0.88),
                            bevel: 0.90
                        )
                    } else if v >= 200 {
                        // P1 Minimap Building Contour Prior (architectural indigo prism)
                        let t = Float(v - 200) / 19.0
                        let h: Float = 0.80 + 0.45 * t
                        pushOpaque(
                            cx: latM, cy: h * 0.5, cz: fwdM,
                            hx: hx, hy: h * 0.5, hz: hz,
                            col: SIMD4<Float>(0.32, 0.34, 0.74, 1.0),
                            edge: SIMD4<Float>(0.62, 0.66, 1.00, 0.72),
                            bevel: 0.75
                        )
                    } else if v >= 150 {
                        // Water Hazard (sapphire-blue flat slab)
                        let t = Float(v - 150) / 49.0
                        let h: Float = 0.10 + 0.06 * t
                        pushOpaque(
                            cx: latM, cy: h * 0.5, cz: fwdM,
                            hx: hx * 1.03, hy: h * 0.5, hz: hz * 1.03,
                            col: SIMD4<Float>(0.10, 0.46 + 0.20 * t, 0.96, 1.0),
                            edge: SIMD4<Float>(0.42, 0.82, 1.00, 0.82),
                            bevel: 0.65
                        )
                    } else if v >= 100 {
                        // Dynamic 3D Vehicle / Pedestrian (glowing amber 3D block scaled by real Z bins `1..4`)
                        let t = Float(v - 100) / 49.0
                        var hiBin = 0
                        let dynBits = (zm & 0x1E)
                        if dynBits != 0 {
                            for b in stride(from: 4, through: 1, by: -1) {
                                if (dynBits & UInt8(1 << b)) != 0 { hiBin = b; break }
                            }
                        }
                        let h: Float = hiBin > 0 ? Float(hiBin + 1) * 0.35 : (1.15 + 0.55 * t)
                        let baseR: Float = isFar ? 0.92 : 1.00
                        let baseG: Float = isFar ? 0.54 + 0.14 * t : 0.60 + 0.18 * t
                        pushOpaque(
                            cx: latM, cy: h * 0.5, cz: fwdM,
                            hx: hx, hy: h * 0.5, hz: hz,
                            col: SIMD4<Float>(baseR, baseG, 0.10, 1.0),
                            edge: SIMD4<Float>(1.00, 0.90, 0.48, 0.92),
                            bevel: 0.95
                        )
                    } else if v >= 50 {
                        // Static 3D Wall / Pillar / Barrier (crimson column scaled by exact Z bins `1..5` -> `0.70..2.10m`)
                        let t = Float(v - 50) / 49.0
                        var hiBin = 0
                        let wallBits = (zm & 0x3E)
                        if wallBits != 0 {
                            for b in stride(from: 5, through: 1, by: -1) {
                                if (wallBits & UInt8(1 << b)) != 0 { hiBin = b; break }
                            }
                        }
                        let h: Float = hiBin > 0 ? Float(hiBin + 1) * 0.35 : (0.75 + 1.35 * t)
                        let cR: Float = isFar ? (0.76 + 0.16 * t) : (0.86 + 0.14 * t)
                        let cG: Float = isFar ? 0.16 : 0.18
                        let cB: Float = isFar ? 0.28 : 0.26
                        pushOpaque(
                            cx: latM, cy: h * 0.5, cz: fwdM,
                            hx: hx, hy: h * 0.5, hz: hz,
                            col: SIMD4<Float>(cR, cG, cB, 1.0),
                            edge: SIMD4<Float>(1.00, 0.52, 0.58, 0.88),
                            bevel: 0.92
                        )
                    }

                    // Simultaneous Floating Translucent Overhead Slab (`bins 6..7`, `>2.10m`) ABOVE road/curb/wall!
                    if hasOverheadBit && v < 230 {
                        let botH: Float = (zm & 0x40) != 0 ? 2.10 : 2.45
                        let topH: Float = (zm & 0x80) != 0 ? 2.80 : 2.45
                        let halfH = max(0.16, (topH - botH) * 0.5)
                        pushTranslucent(
                            cx: latM, cy: botH + halfH, cz: fwdM,
                            hx: hx * 1.02, hy: halfH, hz: hz * 1.02,
                            col: SIMD4<Float>(0.22, 0.84, 1.00, 0.42),
                            edge: SIMD4<Float>(0.68, 0.96, 1.00, 0.90),
                            bevel: 1.0
                        )
                    }
                }
                flushRoadRun(endExclusive: gridW)
            }
        }

        // 4. Seven Glowing Curved Forward DWA Arcs on Ground Plane (Wide-Range up to 28m!)
        let fwdCurv: [Float] = [-0.26, -0.17, -0.085, 0.0, 0.085, 0.17, 0.26]
        let egoHalfL: Float = snap.isOnFootMode ? V3MetalBEVOccupancySensor.egoHalfLOnFootM : 2.25
        let horizonM: Float = max(7.5, min(28.0, Float(snap.dwaHorizonM)))

        func evalFwdArc(kappa: Float, s: Float) -> (x: Float, z: Float, nx: Float, nz: Float) {
            if abs(kappa) < 1e-5 {
                return (0.0, egoHalfL + s, 1.0, 0.0)
            }
            let rRad = 1.0 / kappa
            let ang = s * kappa
            return (
                rRad * (1.0 - cos(ang)),
                egoHalfL + rRad * sin(ang),
                cos(ang),
                -sin(ang)
            )
        }

        for i in 0..<7 {
            let kappa = fwdCurv[i]
            let clearM = (i < snap.fwdArcClearM.count) ? max(0.25, Float(snap.fwdArcClearM[i])) : 0.25
            let isCmd = (i == snap.cmdArcIdx)
            let isBest = (i == snap.bestFwdArcIdx)

            let arcCol: SIMD4<Float>
            let ribbonCol: SIMD4<Float>?
            if isCmd {
                if snap.cmdArcBlocked {
                    arcCol = SIMD4<Float>(1.00, 0.26, 0.32, 1.00)
                    ribbonCol = SIMD4<Float>(1.00, 0.22, 0.28, 0.48)
                } else {
                    arcCol = SIMD4<Float>(0.18, 1.00, 0.58, 1.00)
                    ribbonCol = SIMD4<Float>(0.16, 0.95, 0.52, 0.44)
                }
            } else if isBest {
                arcCol = SIMD4<Float>(0.20, 0.94, 1.00, 1.00)
                ribbonCol = SIMD4<Float>(0.18, 0.88, 1.00, 0.38)
            } else {
                arcCol = SIMD4<Float>(0.36, 0.64, 0.82, 0.50)
                ribbonCol = nil
            }

            let stepS: Float = 0.50
            let maxS = min(clearM, horizonM)
            var prev = evalFwdArc(kappa: kappa, s: 0.0)
            var s = stepS
            while s <= maxS + 0.01 {
                let sClamped = min(s, maxS)
                if abs(kappa) >= 1e-5 && abs(sClamped * kappa) > 1.65 { break }
                let cur = evalFwdArc(kappa: kappa, s: sClamped)
                if cur.z < 32.0 && abs(cur.x) <= 12.0 {
                    let yH: Float = isCmd ? 0.075 : (isBest ? 0.068 : 0.052)
                    pushLine(SIMD3(prev.x, yH, prev.z), SIMD3(cur.x, yH, cur.z), col: arcCol)
                    if isCmd || isBest {
                        // Parallel outer rails for bold crisp arc visibility
                        let wRail: Float = isCmd ? 0.09 : 0.06
                        pushLine(
                            SIMD3(prev.x - prev.nx * wRail, yH, prev.z - prev.nz * wRail),
                            SIMD3(cur.x - cur.nx * wRail, yH, cur.z - cur.nz * wRail),
                            col: arcCol
                        )
                        pushLine(
                            SIMD3(prev.x + prev.nx * wRail, yH, prev.z + prev.nz * wRail),
                            SIMD3(cur.x + cur.nx * wRail, yH, cur.z + cur.nz * wRail),
                            col: arcCol
                        )
                        if let rCol = ribbonCol {
                            let midX = 0.5 * (prev.x + cur.x)
                            let midZ = 0.5 * (prev.z + cur.z)
                            pushTranslucent(
                                cx: midX, cy: 0.052, cz: midZ,
                                hx: isCmd ? 0.14 : 0.10, hy: 0.014, hz: 0.22,
                                col: rCol,
                                edge: arcCol,
                                bevel: 0.45
                            )
                        }
                    }
                    // If cmdArc == bestArc, overlay a bright inner cyan centerline so BOTH badges read simultaneously!
                    if isCmd && isBest {
                        pushLine(
                            SIMD3(prev.x, 0.092, prev.z),
                            SIMD3(cur.x, 0.092, cur.z),
                            col: SIMD4<Float>(0.36, 0.96, 1.00, 1.00)
                        )
                    }
                }
                prev = cur
                if sClamped >= maxS { break }
                s += stepS
            }

            // Blocked termination marker bar on blocked `cmdArcIdx` (red barrier) or short arc
            if isCmd && snap.cmdArcBlocked && prev.z < 32.0 && abs(prev.x) <= 12.0 {
                let bx = prev.x
                let bz = prev.z
                let wBar: Float = 0.48
                let barCol = SIMD4<Float>(1.00, 0.24, 0.30, 1.0)
                pushLine(SIMD3(bx - prev.nx * wBar, 0.12, bz - prev.nz * wBar),
                         SIMD3(bx + prev.nx * wBar, 0.12, bz + prev.nz * wBar), col: barCol)
                pushLine(SIMD3(bx - prev.nx * wBar, 0.52, bz - prev.nz * wBar),
                         SIMD3(bx + prev.nx * wBar, 0.52, bz + prev.nz * wBar), col: barCol)
                pushLine(SIMD3(bx - prev.nx * wBar, 0.12, bz - prev.nz * wBar),
                         SIMD3(bx - prev.nx * wBar, 0.52, bz - prev.nz * wBar), col: barCol)
                pushLine(SIMD3(bx + prev.nx * wBar, 0.12, bz + prev.nz * wBar),
                         SIMD3(bx + prev.nx * wBar, 0.52, bz + prev.nz * wBar), col: barCol)
            }
        }

        // Best Reverse Arc (`bestRevDir ∈ {-1, 0, +1}`)
        let revKappa: Float = Float(snap.bestRevDir) * 0.24
        let revClear = max(0.0, min(3.8, Float(snap.bestRevClearM)))
        if revClear >= 0.35 {
            var pX: Float = 0.0
            var pZ: Float = -egoHalfL
            var s: Float = 0.30
            let revCol = SIMD4<Float>(0.24, 0.94, 0.72, 0.85)
            while s <= revClear + 0.01 {
                let sc = min(s, revClear)
                let cX: Float
                let cZ: Float
                if abs(revKappa) < 1e-5 {
                    cX = 0.0; cZ = -egoHalfL - sc
                } else {
                    let rRad = 1.0 / revKappa
                    let ang = sc * revKappa
                    cX = rRad * (1.0 - cos(ang))
                    cZ = -egoHalfL - rRad * sin(ang)
                }
                if cZ > -12.0 && abs(cX) <= 12.0 {
                    pushLine(SIMD3(pX, 0.06, pZ), SIMD3(cX, 0.06, cZ), col: revCol)
                }
                pX = cX; pZ = cZ
                if sc >= revClear { break }
                s += 0.30
            }
        }

        // 5. Ego Icon (On-Foot Glowing Pedestrian Capsule vs In-Vehicle Futuristic Car Box) + Heading-Up Camera FOV Cone & Arrow!
        let egoCol = snap.l5ContactLocked
            ? SIMD4<Float>(1.00, 0.42, 0.92, 1.00)
            : (snap.corroboratedAebFlag ? SIMD4<Float>(1.00, 0.40, 0.38, 1.00) : SIMD4<Float>(0.36, 0.94, 1.00, 0.98))

        func pushWireBox(cx: Float, cy: Float, cz: Float, hx: Float, hy: Float, hz: Float, col: SIMD4<Float>) {
            let x0 = cx - hx, x1 = cx + hx
            let y0 = cy - hy, y1 = cy + hy
            let z0 = cz - hz, z1 = cz + hz
            // Bottom ring
            pushLine(SIMD3(x0, y0, z0), SIMD3(x1, y0, z0), col: col)
            pushLine(SIMD3(x1, y0, z0), SIMD3(x1, y0, z1), col: col)
            pushLine(SIMD3(x1, y0, z1), SIMD3(x0, y0, z1), col: col)
            pushLine(SIMD3(x0, y0, z1), SIMD3(x0, y0, z0), col: col)
            // Top ring
            pushLine(SIMD3(x0, y1, z0), SIMD3(x1, y1, z0), col: col)
            pushLine(SIMD3(x1, y1, z0), SIMD3(x1, y1, z1), col: col)
            pushLine(SIMD3(x1, y1, z1), SIMD3(x0, y1, z1), col: col)
            pushLine(SIMD3(x0, y1, z1), SIMD3(x0, y1, z0), col: col)
            // Pillars
            pushLine(SIMD3(x0, y0, z0), SIMD3(x0, y1, z0), col: col)
            pushLine(SIMD3(x1, y0, z0), SIMD3(x1, y1, z0), col: col)
            pushLine(SIMD3(x1, y0, z1), SIMD3(x1, y1, z1), col: col)
            pushLine(SIMD3(x0, y0, z1), SIMD3(x0, y1, z1), col: col)
        }

        func pushGroundRing(cx: Float, cz: Float, y: Float, radius: Float, segs: Int, col: SIMD4<Float>) {
            for sIdx in 0..<segs {
                let a0 = (Float(sIdx) / Float(segs)) * Float.pi * 2.0
                let a1 = (Float(sIdx + 1) / Float(segs)) * Float.pi * 2.0
                pushLine(
                    SIMD3(cx + sin(a0) * radius, y, cz + cos(a0) * radius),
                    SIMD3(cx + sin(a1) * radius, y, cz + cos(a1) * radius),
                    col: col
                )
            }
        }

        if snap.isOnFootMode {
            // Glowing Pedestrian Capsule (torso + head + crisp ground halo) + Rotating Character Face / Body Heading Arrow (#2543)!
            let bodyYaw = Float(snap.egoBodyYawRelRad)
            let bxDir = sin(bodyYaw)
            let bzDir = cos(bodyYaw)
            let rxDir = cos(bodyYaw)
            let rzDir = -sin(bodyYaw)
            let faceGold = SIMD4<Float>(1.00, 0.88, 0.18, 1.00)
            let faceGlow = SIMD4<Float>(1.00, 0.96, 0.58, 0.98)

            pushTranslucent(
                cx: 0.0, cy: 0.68, cz: 0.0,
                hx: 0.28, hy: 0.44, hz: 0.22,
                col: SIMD4<Float>(0.12, 0.72, 0.88, 0.52),
                edge: egoCol,
                bevel: 1.0
            )
            pushOpaque(
                cx: 0.0, cy: 1.38, cz: 0.0,
                hx: 0.17, hy: 0.17, hz: 0.17,
                col: SIMD4<Float>(0.45, 0.96, 1.00, 1.0),
                edge: SIMD4<Float>(1.0, 1.0, 1.0, 0.95),
                bevel: 1.0
            )
            // Bright glowing gold Face/Visor indicator protruding along Jason's actual facing direction
            pushOpaque(
                cx: bxDir * 0.16, cy: 1.41, cz: bzDir * 0.16,
                hx: 0.10, hy: 0.07, hz: 0.10,
                col: faceGold,
                edge: faceGlow,
                bevel: 1.0
            )
            // Rotated shoulder bar showing body orientation cleanly
            pushLine(
                SIMD3(-rxDir * 0.38, 1.04, -rzDir * 0.38),
                SIMD3(rxDir * 0.38, 1.04, rzDir * 0.38),
                col: faceGlow
            )
            pushWireBox(cx: 0.0, cy: 0.68, cz: 0.0, hx: 0.30, hy: 0.46, hz: 0.24, col: egoCol)
            pushGroundRing(cx: 0.0, cz: 0.0, y: 0.06, radius: 0.52, segs: 16, col: egoCol)

            // Luminous Rotating Character Face / Body Facing Arrow (`bodyYaw` relative to fixed UP Camera FOV Cone!)
            let fStart: Float = 0.42
            let fTip: Float = 2.15
            let pStart = SIMD3<Float>(bxDir * fStart, 0.26, bzDir * fStart)
            let pTip = SIMD3<Float>(bxDir * fTip, 0.26, bzDir * fTip)
            let wLeft = SIMD3<Float>(bxDir * (fTip - 0.52) - rxDir * 0.38, 0.26, bzDir * (fTip - 0.52) - rzDir * 0.38)
            let wRight = SIMD3<Float>(bxDir * (fTip - 0.52) + rxDir * 0.38, 0.26, bzDir * (fTip - 0.52) + rzDir * 0.38)
            let sideOff = SIMD3<Float>(rxDir * 0.045, 0.0, rzDir * 0.045)
            pushLine(pStart, pTip, col: faceGold)
            pushLine(pStart - sideOff, pTip - sideOff * 0.4, col: faceGold)
            pushLine(pStart + sideOff, pTip + sideOff * 0.4, col: faceGold)
            pushLine(wLeft, pTip, col: faceGold)
            pushLine(wRight, pTip, col: faceGold)
            // Secondary ground chevron echoing character facing vector
            let cTip = SIMD3<Float>(bxDir * (fTip + 0.42), 0.11, bzDir * (fTip + 0.42))
            let cL = SIMD3<Float>(bxDir * (fTip + 0.02) - rxDir * 0.34, 0.11, bzDir * (fTip + 0.02) - rzDir * 0.34)
            let cR = SIMD3<Float>(bxDir * (fTip + 0.02) + rxDir * 0.34, 0.11, bzDir * (fTip + 0.02) + rzDir * 0.34)
            pushLine(cL, cTip, col: faceGlow)
            pushLine(cR, cTip, col: faceGlow)
        } else {
            // BEV V3.8h Option A (#2608): Rotate Ego 3D car chassis/cabin/windshield/headlights by `egoBodyYawRelRad`
            // so orbiting R 90° around a parked SUV shows the SUV sideways at 90° while the cyan FOV cone stays fixed UP!
            let carYaw = Float(snap.egoBodyYawRelRad)
            let cY = cos(carYaw)
            let sY = sin(carYaw)
            @inline(__always)
            func rotCar(_ lx: Float, _ ly: Float, _ lz: Float) -> SIMD3<Float> {
                SIMD3<Float>(lx * cY + lz * sY, ly, -lx * sY + lz * cY)
            }
            func pushRotWireBox(cxL: Float, cy: Float, czL: Float, hx: Float, hy: Float, hz: Float, col: SIMD4<Float>) {
                let p000 = rotCar(cxL - hx, cy - hy, czL - hz)
                let p100 = rotCar(cxL + hx, cy - hy, czL - hz)
                let p101 = rotCar(cxL + hx, cy - hy, czL + hz)
                let p001 = rotCar(cxL - hx, cy - hy, czL + hz)
                let p010 = rotCar(cxL - hx, cy + hy, czL - hz)
                let p110 = rotCar(cxL + hx, cy + hy, czL - hz)
                let p111 = rotCar(cxL + hx, cy + hy, czL + hz)
                let p011 = rotCar(cxL - hx, cy + hy, czL + hz)
                pushLine(p000, p100, col: col); pushLine(p100, p101, col: col)
                pushLine(p101, p001, col: col); pushLine(p001, p000, col: col)
                pushLine(p010, p110, col: col); pushLine(p110, p111, col: col)
                pushLine(p111, p011, col: col); pushLine(p011, p010, col: col)
                pushLine(p000, p010, col: col); pushLine(p100, p110, col: col)
                pushLine(p101, p111, col: col); pushLine(p001, p011, col: col)
            }
            // Translucent futuristic car chassis core + cabin wireframe (`2.0m × 4.5m × 1.42m`), rotated by `carYaw`
            pushTranslucent(
                cx: 0.0, cy: 0.48, cz: 0.0,
                hx: 0.96, hy: 0.34, hz: 2.20,
                col: SIMD4<Float>(0.10, 0.32, 0.46, 0.30),
                edge: egoCol,
                bevel: 1.0,
                yawRad: carYaw
            )
            let cabCtr = rotCar(0.0, 1.06, -0.22)
            pushTranslucent(
                cx: cabCtr.x, cy: cabCtr.y, cz: cabCtr.z,
                hx: 0.78, hy: 0.26, hz: 1.08,
                col: SIMD4<Float>(0.16, 0.48, 0.68, 0.24),
                edge: egoCol,
                bevel: 1.0,
                yawRad: carYaw
            )
            pushRotWireBox(cxL: 0.0, cy: 0.50, czL: 0.0, hx: 1.00, hy: 0.36, hz: 2.25, col: egoCol)
            pushRotWireBox(cxL: 0.0, cy: 1.12, czL: -0.22, hx: 0.80, hy: 0.28, hz: 1.10, col: SIMD4<Float>(0.72, 0.96, 1.00, 0.90))
            // Forward windshield + headlight bar + hood chevron + rear taillight bar (rotated with car!)
            let wsCol = SIMD4<Float>(0.55, 0.92, 1.0, 0.92)
            pushLine(rotCar(-0.78, 0.86, 1.08), rotCar(0.78, 0.86, 1.08), col: wsCol)
            pushLine(rotCar(-0.78, 0.86, 1.08), rotCar(-0.74, 1.38, 0.66), col: wsCol)
            pushLine(rotCar(0.78, 0.86, 1.08), rotCar(0.74, 1.38, 0.66), col: wsCol)
            pushLine(rotCar(-0.88, 0.55, 2.26), rotCar(0.88, 0.55, 2.26), col: SIMD4<Float>(1.0, 1.0, 0.92, 1.0))
            pushLine(rotCar(-0.52, 0.14, 1.45), rotCar(0.0, 0.14, 2.08), col: SIMD4<Float>(1.0, 1.0, 1.0, 0.95))
            pushLine(rotCar(0.52, 0.14, 1.45), rotCar(0.0, 0.14, 2.08), col: SIMD4<Float>(1.0, 1.0, 1.0, 0.95))
            pushLine(rotCar(-0.85, 0.56, -2.26), rotCar(0.85, 0.56, -2.26), col: SIMD4<Float>(1.0, 0.24, 0.24, 0.95))
        }

        // Heading-Up Forward Camera FOV Cone (`±34°`, always pointing UP `+Z` = PS5 Camera Look!)
        let fovOriginZ: Float = egoHalfL + 0.05
        let fovReachM: Float = snap.isOnFootMode ? 5.2 : 6.4
        let fovHalfAng: Float = 34.0 * Float.pi / 180.0
        let fovEndX = sin(fovHalfAng) * fovReachM
        let fovEndZ = fovOriginZ + cos(fovHalfAng) * fovReachM
        let fovRayCol = SIMD4<Float>(0.32, 0.96, 1.00, 0.62)
        let fovArcCol = SIMD4<Float>(0.24, 0.88, 1.00, 0.42)
        pushLine(SIMD3(0.0, 0.12, fovOriginZ), SIMD3(-fovEndX, 0.12, fovEndZ), col: fovRayCol)
        pushLine(SIMD3(0.0, 0.12, fovOriginZ), SIMD3(fovEndX, 0.12, fovEndZ), col: fovRayCol)
        let fovSegs = 12
        for fi in 0..<fovSegs {
            let a0 = -fovHalfAng + (2.0 * fovHalfAng) * (Float(fi) / Float(fovSegs))
            let a1 = -fovHalfAng + (2.0 * fovHalfAng) * (Float(fi + 1) / Float(fovSegs))
            pushLine(
                SIMD3(sin(a0) * fovReachM, 0.12, fovOriginZ + cos(a0) * fovReachM),
                SIMD3(sin(a1) * fovReachM, 0.12, fovOriginZ + cos(a1) * fovReachM),
                col: fovArcCol
            )
        }
        if snap.isOnFootMode {
            // Subtle fixed cyan camera-up centerline tick at FOV rim (`+Z`) so camera look vs rotating gold character arrow stay distinct!
            let camRimZ = fovOriginZ + fovReachM
            pushLine(SIMD3(-0.34, 0.14, camRimZ - 0.36), SIMD3(0.0, 0.14, camRimZ + 0.16), col: fovRayCol)
            pushLine(SIMD3(0.34, 0.14, camRimZ - 0.36), SIMD3(0.0, 0.14, camRimZ + 0.16), col: fovRayCol)
        } else {
            // BEV V3.8h Option A (#2608): Car heading arrow rotates with car nose (`egoBodyYawRelRad`) while cyan FOV cone stays fixed UP!
            let carYawA = Float(snap.egoBodyYawRelRad)
            let cA = cos(carYawA)
            let sA = sin(carYawA)
            @inline(__always)
            func rotArr(_ lx: Float, _ ly: Float, _ lz: Float) -> SIMD3<Float> {
                SIMD3<Float>(lx * cA + lz * sA, ly, -lx * sA + lz * cA)
            }
            let arrBaseZ = egoHalfL + 0.35
            let arrTipZ = egoHalfL + 2.35
            let arrCol = SIMD4<Float>(0.82, 1.00, 0.96, 1.00)
            pushLine(rotArr(0.0, 0.22, arrBaseZ), rotArr(0.0, 0.22, arrTipZ), col: arrCol)
            pushLine(rotArr(-0.04, 0.22, arrBaseZ), rotArr(-0.04, 0.22, arrTipZ - 0.15), col: arrCol)
            pushLine(rotArr(0.04, 0.22, arrBaseZ), rotArr(0.04, 0.22, arrTipZ - 0.15), col: arrCol)
            pushLine(rotArr(-0.46, 0.22, arrTipZ - 0.56), rotArr(0.0, 0.22, arrTipZ), col: arrCol)
            pushLine(rotArr(0.46, 0.22, arrTipZ - 0.56), rotArr(0.0, 0.22, arrTipZ), col: arrCol)
            pushLine(rotArr(-0.34, 0.22, arrTipZ - 0.82), rotArr(0.0, 0.22, arrTipZ - 0.34), col: SIMD4<Float>(0.30, 0.96, 1.00, 0.92))
            pushLine(rotArr(0.34, 0.22, arrTipZ - 0.82), rotArr(0.0, 0.22, arrTipZ - 0.34), col: SIMD4<Float>(0.30, 0.96, 1.00, 0.92))
            // Fixed cyan camera-up rim tick (`+Z`) so camera look vs rotated car nose stay unmistakably distinct!
            let camRimZ = fovOriginZ + fovReachM
            pushLine(SIMD3(-0.38, 0.14, camRimZ - 0.40), SIMD3(0.0, 0.14, camRimZ + 0.18), col: fovRayCol)
            pushLine(SIMD3(0.38, 0.14, camRimZ - 0.40), SIMD3(0.0, 0.14, camRimZ + 0.18), col: fovRayCol)
        }

        // 5b. BEV V3.8e Glowing 3D Locked Target Beacon Pillar + Pulsing Ground Rings + Guidance Line (`car`=Gold, `waypoint`=Cyan, `paynspray`=Magenta)
        // BEV V3.8j (#2647): Suppress stale on-foot `"car"` beacon whenever driving (`!snap.isOnFootMode`).
        let locked = snap.lockedTarget
        if locked.active && !(!snap.isOnFootMode && locked.kind == "car") {
            let tx = max(-11.8, min(11.8, Float(locked.latM)))
            let tz = max(-11.8, min(31.8, Float(locked.fwdM)))
            let bRGB: SIMD3<Float>
            let bEdge: SIMD3<Float>
            switch locked.kind {
            case "car":
                bRGB = SIMD3<Float>(1.00, 0.82, 0.14)  // Gold
                bEdge = SIMD3<Float>(1.00, 0.96, 0.58)
            case "paynspray":
                bRGB = SIMD3<Float>(1.00, 0.22, 0.86)  // Magenta
                bEdge = SIMD3<Float>(1.00, 0.68, 0.98)
            default:
                bRGB = SIMD3<Float>(0.14, 0.92, 1.00)  // Cyan
                bEdge = SIMD3<Float>(0.72, 0.98, 1.00)
            }
            let beaconH: Float = 4.20
            // Tall glowing translucent outer pillar + crisp opaque inner spire + floating top crown
            pushTranslucent(
                cx: tx, cy: beaconH * 0.5, cz: tz,
                hx: 0.24, hy: beaconH * 0.5, hz: 0.24,
                col: SIMD4<Float>(bRGB.x, bRGB.y, bRGB.z, 0.34 + 0.16 * pulse),
                edge: SIMD4<Float>(bEdge.x, bEdge.y, bEdge.z, 0.98),
                bevel: 1.0
            )
            pushOpaque(
                cx: tx, cy: beaconH * 0.5, cz: tz,
                hx: 0.085, hy: beaconH * 0.5, hz: 0.085,
                col: SIMD4<Float>(bEdge.x, bEdge.y, bEdge.z, 1.0),
                edge: SIMD4<Float>(1.0, 1.0, 1.0, 0.95),
                bevel: 1.0
            )
            pushOpaque(
                cx: tx, cy: beaconH + 0.28 + 0.16 * pulse, cz: tz,
                hx: 0.32, hy: 0.22, hz: 0.32,
                col: SIMD4<Float>(bRGB.x, bRGB.y, bRGB.z, 1.0),
                edge: SIMD4<Float>(1.0, 1.0, 1.0, 1.0),
                bevel: 1.0
            )
            pushWireBox(cx: tx, cy: beaconH * 0.5, cz: tz, hx: 0.27, hy: beaconH * 0.5, hz: 0.27,
                        col: SIMD4<Float>(bEdge.x, bEdge.y, bEdge.z, 0.92))
            // 2 concentric pulsing ground rings around target
            pushGroundRing(cx: tx, cz: tz, y: 0.09, radius: 0.82 + 0.22 * pulse, segs: 20,
                           col: SIMD4<Float>(bEdge.x, bEdge.y, bEdge.z, 0.95))
            pushGroundRing(cx: tx, cz: tz, y: 0.07, radius: 1.38 + 0.30 * pulse, segs: 24,
                           col: SIMD4<Float>(bRGB.x, bRGB.y, bRGB.z, 0.62))
            // Elevated dashed straight sightline from Ego to Target (`y=0.42m`), visually distinct from floor Planned Path Ribbon!
            let gLineCol = SIMD4<Float>(bEdge.x, bEdge.y, bEdge.z, 0.84)
            let sDx = tx
            let sDz = tz - egoHalfL
            let sLen = hypot(sDx, sDz)
            if sLen > 0.25 {
                let dashOn: Float = 0.65
                let dashStep: Float = 1.15
                var ds: Float = 0.0
                while ds < sLen {
                    let t0 = ds / sLen
                    let t1 = min(1.0, (ds + dashOn) / sLen)
                    pushLine(
                        SIMD3(sDx * t0, 0.42, egoHalfL + sDz * t0),
                        SIMD3(sDx * t1, 0.42, egoHalfL + sDz * t1),
                        col: gLineCol
                    )
                    ds += dashStep
                }
            }
        }

        // 5c. BEV V3.8g (#2575) Projected Planned Path / Nav Route Floor Ribbon + Chevron Ticks (Glowing Emerald/Cyan, Distinct from Target Sightline!)
        let pPath = snap.plannedPath
        if pPath.active {
            let isExplicitFsm = (pPath.source == "fsm")
            let ribFill = isExplicitFsm
                ? SIMD4<Float>(0.08, 0.98, 0.64, 0.34 + 0.10 * pulse)
                : SIMD4<Float>(0.10, 0.94, 0.82, 0.28 + 0.09 * pulse)
            let ribEdge = isExplicitFsm
                ? SIMD4<Float>(0.42, 1.00, 0.78, 0.96)
                : SIMD4<Float>(0.36, 0.98, 0.92, 0.92)
            let ribCore = SIMD4<Float>(0.84, 1.00, 0.95, 0.98)
            let chevCol = SIMD4<Float>(0.78, 1.00, 0.92, 0.96)
            let ribHalfW: Float = snap.isOnFootMode ? 0.20 : 0.28
            let chevHalfW: Float = snap.isOnFootMode ? 0.28 : 0.38
            let chevBack: Float = snap.isOnFootMode ? 0.32 : 0.44
            let chevStepM: Float = snap.isOnFootMode ? 1.15 : 1.45
            let yRib: Float = 0.098
            let yCore: Float = 0.118

            var pts3: [SIMD2<Float>] = []
            pts3.reserveCapacity(pPath.points.count)
            for pt in pPath.points where pt.count >= 2 {
                let f = max(-11.8, min(31.8, Float(pt[0])))
                let l = max(-11.8, min(11.8, Float(pt[1])))
                pts3.append(SIMD2<Float>(l, f))
            }
            var arcAccum: Float = 0.0
            var nextChevAt: Float = 0.85
            if pts3.count >= 2 {
                for si in 0..<(pts3.count - 1) {
                    let a = pts3[si]
                    let b = pts3[si + 1]
                    let segDx = b.x - a.x
                    let segDz = b.y - a.y
                    let segLen = hypot(segDx, segDz)
                    if segLen < 0.04 { continue }
                    let tx = segDx / segLen
                    let tz = segDz / segLen
                    let nx = -tz
                    let nz = tx

                    // Twin glowing outer ribbon rails + luminous centerline
                    pushLine(SIMD3(a.x - nx * ribHalfW, yRib, a.y - nz * ribHalfW),
                             SIMD3(b.x - nx * ribHalfW, yRib, b.y - nz * ribHalfW), col: ribEdge)
                    pushLine(SIMD3(a.x + nx * ribHalfW, yRib, a.y + nz * ribHalfW),
                             SIMD3(b.x + nx * ribHalfW, yRib, b.y + nz * ribHalfW), col: ribEdge)
                    pushLine(SIMD3(a.x, yCore, a.y), SIMD3(b.x, yCore, b.y), col: ribCore)

                    // Subdivided glowing translucent floor ribbon tiles along segment
                    let nSub = max(1, Int(ceil(segLen / 0.42)))
                    for k in 0..<nSub {
                        let tm = (Float(k) + 0.5) / Float(nSub)
                        let cx = a.x + segDx * tm
                        let cz = a.y + segDz * tm
                        pushTranslucent(
                            cx: cx, cy: 0.072, cz: cz,
                            hx: ribHalfW * 0.92, hy: 0.014, hz: ribHalfW * 0.92,
                            col: ribFill, edge: ribEdge, bevel: 0.35
                        )
                    }

                    // Forward-pointing chevron ticks (`^`) evenly spaced along arc length
                    while nextChevAt <= (arcAccum + segLen - 0.15) {
                        let dLocal = max(0.0, nextChevAt - arcAccum)
                        let tipX = a.x + tx * dLocal
                        let tipZ = a.y + tz * dLocal
                        let baseX = tipX - tx * chevBack
                        let baseZ = tipZ - tz * chevBack
                        pushLine(SIMD3(baseX - nx * chevHalfW, yCore + 0.012, baseZ - nz * chevHalfW),
                                 SIMD3(tipX, yCore + 0.012, tipZ), col: chevCol)
                        pushLine(SIMD3(baseX + nx * chevHalfW, yCore + 0.012, baseZ + nz * chevHalfW),
                                 SIMD3(tipX, yCore + 0.012, tipZ), col: chevCol)
                        nextChevAt += chevStepM
                    }
                    arcAccum += segLen
                }
                // Bold terminal chevron arrow + destination ring at final planned waypoint
                let pPrev = pts3[pts3.count - 2]
                let pEnd = pts3[pts3.count - 1]
                let eDx = pEnd.x - pPrev.x
                let eDz = pEnd.y - pPrev.y
                let eLen = hypot(eDx, eDz)
                if eLen > 0.04 {
                    let tx = eDx / eLen
                    let tz = eDz / eLen
                    let nx = -tz
                    let nz = tx
                    let headBack = chevBack * 1.25
                    let headW = chevHalfW * 1.30
                    let bx = pEnd.x - tx * headBack
                    let bz = pEnd.y - tz * headBack
                    pushLine(SIMD3(bx - nx * headW, yCore + 0.02, bz - nz * headW),
                             SIMD3(pEnd.x, yCore + 0.02, pEnd.y), col: ribCore)
                    pushLine(SIMD3(bx + nx * headW, yCore + 0.02, bz + nz * headW),
                             SIMD3(pEnd.x, yCore + 0.02, pEnd.y), col: ribCore)
                    pushGroundRing(cx: pEnd.x, cz: pEnd.y, y: yCore, radius: snap.isOnFootMode ? 0.34 : 0.46, segs: 12, col: ribEdge)
                }
            }
        }

        // 6. Pulsing Magenta L5 Front-Bumper Collision Halo when `l5ContactLocked == true`
        if snap.l5ContactLocked {
            let haloAlpha: Float = 0.24 + 0.30 * pulse
            let haloRim = SIMD4<Float>(1.00, 0.36, 0.92, 0.98)
            pushTranslucent(
                cx: 0.0, cy: 0.55, cz: 2.46,
                hx: 1.24 + 0.10 * pulse, hy: 0.42, hz: 0.18,
                col: SIMD4<Float>(1.00, 0.12, 0.82, haloAlpha),
                edge: haloRim,
                bevel: 1.0
            )
            // 3 concentric pulsing shockwave arcs radiating ahead of front bumper
            for ring in 0..<3 {
                let rad: Float = 0.26 + Float(ring) * 0.28 + 0.12 * pulse
                let ringAlpha: Float = max(0.25, (1.0 - Float(ring) * 0.26) * (0.65 + 0.35 * pulse))
                let ringCol = SIMD4<Float>(1.00, 0.22 + Float(ring) * 0.14, 0.88, ringAlpha)
                let segs = 14
                for sIdx in 0..<segs {
                    let a0 = -Float.pi * 0.42 + (Float.pi * 0.84) * (Float(sIdx) / Float(segs))
                    let a1 = -Float.pi * 0.42 + (Float.pi * 0.84) * (Float(sIdx + 1) / Float(segs))
                    let p0 = SIMD3<Float>(sin(a0) * (1.15 + rad), 0.18 + Float(ring) * 0.10, 2.22 + cos(a0) * rad)
                    let p1 = SIMD3<Float>(sin(a1) * (1.15 + rad), 0.18 + Float(ring) * 0.10, 2.22 + cos(a1) * rad)
                    pushLine(p0, p1, col: ringCol)
                }
            }
        }

        // 7. Kalman Dynamic Track 3D Bounding Wireframes + 1.2s Velocity Vectors (`[-12..+32m] × ±12m`)
        for tr in snap.tracks {
            let tx = Float(tr.x)
            let tz = Float(tr.y)
            guard tz >= -12.0 && tz <= 32.0 && abs(tx) <= 12.0 else { continue }
            let isDanger = tr.ttcSec < 2.0
            let tCol = isDanger
                ? SIMD4<Float>(1.00, 0.26, 0.28, 1.00)
                : SIMD4<Float>(1.00, 0.86, 0.26, 0.96)
            let hBox: Float = (tr.cls == 1) ? 1.65 : 1.55
            let hw = max(0.35, Float(tr.halfW))
            let hl = max(0.35, Float(tr.halfL))
            pushWireBox(cx: tx, cy: hBox * 0.5, cz: tz, hx: hw, hy: hBox * 0.5, hz: hl, col: tCol)

            // Velocity arrow (1.2s future trajectory on ground plane)
            let vx = Float(tr.vx)
            let vz = Float(tr.vy)
            let spd = hypot(vx, vz)
            if spd >= 0.35 {
                let ex = max(-12.0, min(12.0, tx + vx * 1.2))
                let ez = max(-4.0, min(32.0, tz + vz * 1.2))
                pushLine(SIMD3(tx, 0.22, tz), SIMD3(ex, 0.22, ez), col: tCol)
                let dx = (ex - tx) / max(0.01, hypot(ex - tx, ez - tz))
                let dz = (ez - tz) / max(0.01, hypot(ex - tx, ez - tz))
                let ah: Float = 0.32
                pushLine(SIMD3(ex, 0.22, ez), SIMD3(ex - dx * ah - dz * ah * 0.5, 0.22, ez - dz * ah + dx * ah * 0.5), col: tCol)
                pushLine(SIMD3(ex, 0.22, ez), SIMD3(ex - dx * ah + dz * ah * 0.5, 0.22, ez - dz * ah - dx * ah * 0.5), col: tCol)
            }
        }

        lastOpaqueBoxCount = opN
        lastTranslucentBoxCount = trN
        lastLineVertexCount = lnN
        return (opN, trN, lnN)
    }

    // MARK: - Core Metal Render Pass Encoding (Shared by Live CAMetalLayer & Offscreen Snapshot)

    private func encodeRenderPassUnlocked(
        commandBuffer: MTLCommandBuffer,
        colorTexture: MTLTexture,
        depthTexture: MTLTexture,
        frame: V3BEV25cmGridFrame,
        camera: CameraParams,
        pulsePhase: Float,
        slot: Int
    ) -> Bool {
        guard let psoBoxOpaque, let psoBoxTranslucent, let psoLines,
              let depthOpaqueState, let depthTranslucentState,
              let unitCubeVertexBuf,
              slot >= 0, slot < opaqueBoxBufs.count,
              slot < translucentBoxBufs.count, slot < lineVertexBufs.count else {
            return false
        }
        let opaqueBoxBuf = opaqueBoxBufs[slot]
        let translucentBoxBuf = translucentBoxBufs[slot]
        let lineVertexBuf = lineVertexBufs[slot]

        let counts = populateGeometryUnlocked(frame: frame, pulsePhase: pulsePhase, slot: slot)
        var uniforms = Self.makeUniforms(
            camera: camera,
            width: colorTexture.width,
            height: colorTexture.height,
            pulsePhase: pulsePhase
        )

        let rpd = MTLRenderPassDescriptor()
        rpd.colorAttachments[0].texture = colorTexture
        rpd.colorAttachments[0].loadAction = .clear
        rpd.colorAttachments[0].storeAction = .store
        rpd.colorAttachments[0].clearColor = MTLClearColor(red: 0.028, green: 0.042, blue: 0.072, alpha: 1.0)
        rpd.depthAttachment.texture = depthTexture
        rpd.depthAttachment.loadAction = .clear
        rpd.depthAttachment.storeAction = .dontCare
        rpd.depthAttachment.clearDepth = 1.0

        guard let enc = commandBuffer.makeRenderCommandEncoder(descriptor: rpd) else {
            return false
        }

        // Pass A: Opaque 3D Voxels (Depth-Written)
        if counts.opaqueCount > 0 {
            enc.setRenderPipelineState(psoBoxOpaque)
            enc.setDepthStencilState(depthOpaqueState)
            enc.setCullMode(.none)
            enc.setVertexBuffer(unitCubeVertexBuf, offset: 0, index: 0)
            enc.setVertexBuffer(opaqueBoxBuf, offset: 0, index: 1)
            enc.setVertexBytes(&uniforms, length: MemoryLayout<SceneUniforms>.stride, index: 2)
            enc.setFragmentBytes(&uniforms, length: MemoryLayout<SceneUniforms>.stride, index: 0)
            enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 36, instanceCount: counts.opaqueCount)
        }

        // Pass B: 3D Lines (Ground Grid, 8m Seam, 7 Curved DWA Arcs, Ego Wireframe, L5 Shockwaves, Tracks)
        if counts.lineVertCount > 0 {
            enc.setRenderPipelineState(psoLines)
            enc.setDepthStencilState(depthTranslucentState)
            enc.setVertexBuffer(lineVertexBuf, offset: 0, index: 0)
            enc.setVertexBytes(&uniforms, length: MemoryLayout<SceneUniforms>.stride, index: 1)
            enc.setFragmentBytes(&uniforms, length: MemoryLayout<SceneUniforms>.stride, index: 0)
            enc.drawPrimitives(type: .line, vertexStart: 0, vertexCount: counts.lineVertCount)
        }

        // Pass C: Translucent 3D Voxels (Floating >2.1m Cyan Overhead Bridges, Glowing DWA Ribbons, Ego Shell, L5 Halo)
        if counts.translucentCount > 0 {
            enc.setRenderPipelineState(psoBoxTranslucent)
            enc.setDepthStencilState(depthTranslucentState)
            enc.setCullMode(.none)
            enc.setVertexBuffer(unitCubeVertexBuf, offset: 0, index: 0)
            enc.setVertexBuffer(translucentBoxBuf, offset: 0, index: 1)
            enc.setVertexBytes(&uniforms, length: MemoryLayout<SceneUniforms>.stride, index: 2)
            enc.setFragmentBytes(&uniforms, length: MemoryLayout<SceneUniforms>.stride, index: 0)
            enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 36, instanceCount: counts.translucentCount)
        }

        enc.endEncoding()
        return true
    }

    // MARK: - Zero-Copy Live `CAMetalLayer` Draw (Async Present, ZERO CPU Readback!)

    @discardableResult
    public func renderToDrawable(
        drawable: CAMetalDrawable,
        depthTexture: MTLTexture,
        frame: V3BEV25cmGridFrame,
        camera: CameraParams,
        pulsePhase: Float
    ) -> Bool {
        guard isMetalActive, let commandQueue else { return false }
        // Non-blocking triple-buffered ring acquire: drops redundant >120Hz drags without ever stalling MainActor or racing GPU!
        guard inFlightSemaphore.wait(timeout: .now() + .milliseconds(8)) == .success else { return false }
        var semaphoreTransferredToGPU = false
        defer {
            if !semaphoreTransferredToGPU {
                inFlightSemaphore.signal()
            }
        }
        return lock.withLock {
            let t0 = CFAbsoluteTimeGetCurrent()
            let slot = ringSlot
            ringSlot = (ringSlot + 1) % Self.inflightSlots
            guard let cmdBuf = commandQueue.makeCommandBuffer() else { return false }
            let ok = encodeRenderPassUnlocked(
                commandBuffer: cmdBuf,
                colorTexture: drawable.texture,
                depthTexture: depthTexture,
                frame: frame,
                camera: camera,
                pulsePhase: pulsePhase,
                slot: slot
            )
            guard ok else { return false }
            let sem = inFlightSemaphore
            cmdBuf.addCompletedHandler { _ in
                sem.signal()
            }
            semaphoreTransferredToGPU = true
            cmdBuf.present(drawable)
            cmdBuf.commit()
            lastRenderWallMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
            return true
        }
    }

    // MARK: - Deterministic Offscreen Render (`CGImage` + PNG + GPU Benchmark)

    private func ensureOffscreenTexturesUnlocked(width: Int, height: Int) -> (MTLTexture, MTLTexture)? {
        guard let device else { return nil }
        if offscreenW == width, offscreenH == height, let c = offscreenColorTex, let d = offscreenDepthTex {
            return (c, d)
        }
        let cDesc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .bgra8Unorm,
            width: width,
            height: height,
            mipmapped: false
        )
        cDesc.usage = [.renderTarget, .shaderRead]
        cDesc.storageMode = .shared
        let dDesc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .depth32Float,
            width: width,
            height: height,
            mipmapped: false
        )
        dDesc.usage = .renderTarget
        dDesc.storageMode = .private

        guard let cTex = device.makeTexture(descriptor: cDesc),
              let dTex = device.makeTexture(descriptor: dDesc) else {
            return nil
        }
        offscreenColorTex = cTex
        offscreenDepthTex = dTex
        offscreenW = width
        offscreenH = height
        return (cTex, dTex)
    }

    public func renderOffscreenCGImage(
        frame: V3BEV25cmGridFrame,
        width: Int = 720,
        height: Int = 460,
        camera: CameraParams = .chaseDefault,
        pulsePhase: Float = 0.4
    ) -> CGImage? {
        guard isMetalActive, let commandQueue else { return nil }
        let w = max(160, min(1920, width))
        let h = max(120, min(1200, height))

        inFlightSemaphore.wait()
        defer { inFlightSemaphore.signal() }

        return lock.withLock {
            let t0 = CFAbsoluteTimeGetCurrent()
            let slot = ringSlot
            ringSlot = (ringSlot + 1) % Self.inflightSlots
            guard let (cTex, dTex) = ensureOffscreenTexturesUnlocked(width: w, height: h),
                  let cmdBuf = commandQueue.makeCommandBuffer() else {
                return nil
            }
            guard encodeRenderPassUnlocked(
                commandBuffer: cmdBuf,
                colorTexture: cTex,
                depthTexture: dTex,
                frame: frame,
                camera: camera,
                pulsePhase: pulsePhase,
                slot: slot
            ) else { return nil }

            cmdBuf.commit()
            cmdBuf.waitUntilCompleted()

            let wallMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
            let gpuMs = (cmdBuf.gpuEndTime > cmdBuf.gpuStartTime)
                ? (cmdBuf.gpuEndTime - cmdBuf.gpuStartTime) * 1000.0
                : wallMs
            lastRenderGpuMs = gpuMs
            lastRenderWallMs = wallMs

            let bytesPerRow = w * 4
            var raw = Data(count: bytesPerRow * h)
            raw.withUnsafeMutableBytes { ptr in
                guard let base = ptr.baseAddress else { return }
                cTex.getBytes(
                    base,
                    bytesPerRow: bytesPerRow,
                    from: MTLRegionMake2D(0, 0, w, h),
                    mipmapLevel: 0
                )
            }

            guard let provider = CGDataProvider(data: raw as CFData) else { return nil }
            let bitmapInfo = CGBitmapInfo.byteOrder32Little.rawValue | CGImageAlphaInfo.premultipliedFirst.rawValue
            return CGImage(
                width: w,
                height: h,
                bitsPerComponent: 8,
                bitsPerPixel: 32,
                bytesPerRow: bytesPerRow,
                space: CGColorSpaceCreateDeviceRGB(),
                bitmapInfo: CGBitmapInfo(rawValue: bitmapInfo),
                provider: provider,
                decode: nil,
                shouldInterpolate: true,
                intent: .defaultIntent
            )
        }
    }

    public func renderOffscreenPNGData(
        frame: V3BEV25cmGridFrame,
        width: Int = 720,
        height: Int = 460,
        camera: CameraParams = .chaseDefault,
        pulsePhase: Float = 0.4
    ) -> Data? {
        guard let cg = renderOffscreenCGImage(
            frame: frame,
            width: width,
            height: height,
            camera: camera,
            pulsePhase: pulsePhase
        ) else { return nil }
        let out = NSMutableData()
        guard let dest = CGImageDestinationCreateWithData(out as CFMutableData, UTType.png.identifier as CFString, 1, nil) else {
            return nil
        }
        CGImageDestinationAddImage(dest, cg, nil)
        guard CGImageDestinationFinalize(dest) else { return nil }
        return out as Data
    }

    /// Render a matching pair of Top-Down 360° + 3/4 Orbit 3D Voxel verification PNGs for offline `360°` spin inspection.
    public func render360SnapshotPairPNGData(
        frame: V3BEV25cmGridFrame,
        width: Int = 960,
        height: Int = 720
    ) -> (topDownPNG: Data?, orbitPNG: Data?) {
        let top = renderOffscreenPNGData(frame: frame, width: width, height: height, camera: .topDown360, pulsePhase: 0.4)
        let orb = renderOffscreenPNGData(frame: frame, width: width, height: height, camera: .orbit360, pulsePhase: 0.4)
        return (top, orb)
    }

    public func makeDepthTexture(width: Int, height: Int) -> MTLTexture? {
        guard let device, width > 0, height > 0 else { return nil }
        let dDesc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .depth32Float,
            width: width,
            height: height,
            mipmapped: false
        )
        dDesc.usage = .renderTarget
        dDesc.storageMode = .private
        return device.makeTexture(descriptor: dDesc)
    }
}

// MARK: - Zero-Copy Interactive SwiftUI `NSViewRepresentable` Metal 3D Occupancy Voxel Viewport

/// Zero-copy `CAMetalLayer` SwiftUI host for the interactive 3D Occupancy Voxel live view.
/// Supports smooth mouse drag yaw/pitch orbit, scroll-wheel zoom, double-click reset, and programmatic `resetToken`.
/// Detaches cleanly from `V3PreviewLayerRelay` when hidden (`0.00%` idle GPU/CPU!).
struct V3MetalBEVVoxel3DView: NSViewRepresentable {
    let previewRelay: V3PreviewLayerRelay
    let initialFrame: V3BEV25cmGridFrame
    var resetToken: Int = 0
    var onManualOrbitChanged: ((Bool) -> Void)? = nil

    final class MetalVoxelNSView: NSView, V3BEVGridFrameSink {
        private let renderer = V3MetalBEVVoxel3DRenderer.shared
        private let metalLayer = CAMetalLayer()
        private var depthTexture: MTLTexture?
        private var depthW: Int = 0
        private var depthH: Int = 0

        private var latestFrame: V3BEV25cmGridFrame = .empty
        private var camera: V3MetalBEVVoxel3DRenderer.CameraParams = .chaseDefault
        private var isManualOrbit: Bool = false
        private var emaFollowPitchDeg: Float = 0.0
        private var lastDragPoint: NSPoint?
        private var pulsePhase: Float = 0.0
        private var pulseTimer: Timer?
        weak var attachedRelay: V3PreviewLayerRelay?
        var lastResetToken: Int = 0
        var onManualOrbitChanged: ((Bool) -> Void)?

        override init(frame frameRect: NSRect) {
            super.init(frame: frameRect)
            setupMetalLayer()
        }

        required init?(coder: NSCoder) {
            super.init(coder: coder)
            setupMetalLayer()
        }

        deinit {
            pulseTimer?.invalidate()
            attachedRelay?.detachBEV3DSink(self)
        }

        private func setupMetalLayer() {
            wantsLayer = true
            layer?.backgroundColor = NSColor(red: 0.028, green: 0.042, blue: 0.072, alpha: 1.0).cgColor
            metalLayer.device = renderer.device
            metalLayer.pixelFormat = .bgra8Unorm
            metalLayer.framebufferOnly = true
            metalLayer.presentsWithTransaction = false
            metalLayer.backgroundColor = NSColor(red: 0.028, green: 0.042, blue: 0.072, alpha: 1.0).cgColor
            metalLayer.actions = [
                "bounds": NSNull(),
                "position": NSNull(),
                "contents": NSNull()
            ]
            layer?.addSublayer(metalLayer)
        }

        override func layout() {
            super.layout()
            guard bounds.width.isFinite, bounds.height.isFinite else { return }
            CATransaction.begin()
            CATransaction.setDisableActions(true)
            metalLayer.frame = bounds
            let rawScale = window?.backingScaleFactor ?? NSScreen.main?.backingScaleFactor ?? 2.0
            let scale = rawScale.isFinite ? max(1.0, min(4.0, rawScale)) : 2.0
            metalLayer.contentsScale = scale
            let pw = max(1, min(4096, Int((bounds.width * scale).rounded())))
            let ph = max(1, min(4096, Int((bounds.height * scale).rounded())))
            if Int(metalLayer.drawableSize.width) != pw || Int(metalLayer.drawableSize.height) != ph {
                metalLayer.drawableSize = CGSize(width: pw, height: ph)
            }
            CATransaction.commit()
            renderNow()
        }

        func setInitialFrameIfEmpty(_ frame: V3BEV25cmGridFrame) {
            if latestFrame.timestampSec <= 0.0 && frame.timestampSec > 0.0 {
                latestFrame = frame
            } else if latestFrame.snapshot.roadCells == 0 && frame.snapshot.roadCells > 0 {
                latestFrame = frame
            }
            renderNow()
        }

        private func applyLiveFollowCamera(from snap: V3BEV25cmSnapshot, instant: Bool = false) {
            let (rawPitch, _) = V3MetalBEVVoxel3DRenderer.computeFollowCameraPitchDeg(rawPitchDeg: snap.pitchDeg)
            if instant {
                emaFollowPitchDeg = rawPitch
            } else {
                emaFollowPitchDeg += (rawPitch - emaFollowPitchDeg) * 0.22
            }
            var cam = V3MetalBEVVoxel3DRenderer.CameraParams.chaseDefault
            cam.yawDeg = 0.0
            let (_, targetCamPitch) = V3MetalBEVVoxel3DRenderer.computeFollowCameraPitchDeg(rawPitchDeg: Double(emaFollowPitchDeg))
            cam.pitchDeg = targetCamPitch
            if targetCamPitch > 40.0 {
                let tTop = min(1.0, (targetCamPitch - 40.0) / 46.0)
                cam.distance = V3MetalBEVVoxel3DRenderer.CameraParams.chaseDefault.distance + tTop * 8.5
            }
            camera = cam
        }

        func didReceiveBEVGridFrame(_ frame: V3BEV25cmGridFrame) {
            latestFrame = frame
            if !isManualOrbit {
                applyLiveFollowCamera(from: frame.snapshot, instant: false)
            }
            if frame.snapshot.l5ContactLocked {
                ensurePulseTimerRunning()
            } else {
                stopPulseTimer()
            }
            renderNow()
        }

        func resetCamera() {
            let wasManual = isManualOrbit
            isManualOrbit = false
            applyLiveFollowCamera(from: latestFrame.snapshot, instant: true)
            if wasManual {
                DispatchQueue.main.async { [weak self] in
                    self?.onManualOrbitChanged?(false)
                }
            }
            renderNow()
        }

        private func ensurePulseTimerRunning() {
            guard pulseTimer == nil else { return }
            let t = Timer(timeInterval: 0.05, repeats: true) { [weak self] _ in
                guard let self else { return }
                self.pulsePhase += 0.08
                if self.pulsePhase > 1000.0 { self.pulsePhase = 0.0 }
                self.renderNow()
            }
            RunLoop.main.add(t, forMode: .common)
            pulseTimer = t
        }

        func stopPulseTimer() {
            pulseTimer?.invalidate()
            pulseTimer = nil
        }

        func renderNow() {
            guard renderer.isMetalActive,
                  window != nil,
                  bounds.width.isFinite, bounds.height.isFinite,
                  bounds.width >= 8, bounds.height >= 8 else { return }
            let rawW = metalLayer.drawableSize.width
            let rawH = metalLayer.drawableSize.height
            guard rawW.isFinite, rawH.isFinite, rawW >= 8, rawH >= 8 else { return }
            let pw = max(1, min(4096, Int(rawW.rounded())))
            let ph = max(1, min(4096, Int(rawH.rounded())))
            if depthW != pw || depthH != ph || depthTexture == nil {
                depthTexture = renderer.makeDepthTexture(width: pw, height: ph)
                depthW = pw
                depthH = ph
            }
            guard let dTex = depthTexture, let drawable = metalLayer.nextDrawable() else { return }
            renderer.renderToDrawable(
                drawable: drawable,
                depthTexture: dTex,
                frame: latestFrame,
                camera: camera,
                pulsePhase: pulsePhase
            )
        }

        // MARK: - Smooth Mouse Orbit / Zoom / Double-Click Reset

        override func mouseDown(with event: NSEvent) {
            if event.clickCount == 2 {
                resetCamera()
                lastDragPoint = nil
                return
            }
            lastDragPoint = convert(event.locationInWindow, from: nil)
        }

        override func mouseDragged(with event: NSEvent) {
            let pt = convert(event.locationInWindow, from: nil)
            if let prev = lastDragPoint {
                let dx = Float(pt.x - prev.x)
                let dy = Float(pt.y - prev.y)
                if !isManualOrbit && (abs(dx) > 0.5 || abs(dy) > 0.5) {
                    isManualOrbit = true
                    DispatchQueue.main.async { [weak self] in
                        self?.onManualOrbitChanged?(true)
                    }
                }
                camera.yawDeg = max(-80.0, min(80.0, camera.yawDeg - dx * 0.42))
                camera.pitchDeg = max(16.0, min(86.0, camera.pitchDeg - dy * 0.35))
                renderNow()
            }
            lastDragPoint = pt
        }

        override func mouseUp(with event: NSEvent) {
            lastDragPoint = nil
        }

        override func scrollWheel(with event: NSEvent) {
            let delta = Float(event.scrollingDeltaY)
            if abs(delta) > 0.01 {
                if !isManualOrbit {
                    isManualOrbit = true
                    DispatchQueue.main.async { [weak self] in
                        self?.onManualOrbitChanged?(true)
                    }
                }
                camera.distance = max(8.0, min(42.0, camera.distance - delta * 0.12))
                renderNow()
            }
        }
    }

    func makeNSView(context: Context) -> MetalVoxelNSView {
        let view = MetalVoxelNSView()
        view.attachedRelay = previewRelay
        view.lastResetToken = resetToken
        view.onManualOrbitChanged = onManualOrbitChanged
        view.setInitialFrameIfEmpty(initialFrame)
        previewRelay.attachBEV3DSink(view)
        return view
    }

    func updateNSView(_ nsView: MetalVoxelNSView, context: Context) {
        nsView.onManualOrbitChanged = onManualOrbitChanged
        if nsView.attachedRelay !== previewRelay {
            nsView.attachedRelay?.detachBEV3DSink(nsView)
            nsView.attachedRelay = previewRelay
            previewRelay.attachBEV3DSink(nsView)
        }
        if nsView.lastResetToken != resetToken {
            nsView.lastResetToken = resetToken
            nsView.resetCamera()
        }
    }

    static func dismantleNSView(_ nsView: MetalVoxelNSView, coordinator: ()) {
        nsView.stopPulseTimer()
        nsView.attachedRelay?.detachBEV3DSink(nsView)
        nsView.attachedRelay = nil
    }
}
