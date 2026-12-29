# Pixel Phone LiteRT / TFLite Export (`VisionV31_DAV2` + `WorldModel V4.1`)

Production-verified **Google LiteRT / TFLite (`.tflite`)** conversions of PS5AIStudio's two neural models—**`VisionV31_DAV2`** (`5.461M` deploy params) and **`WorldModel V4.1`** (`17.471M` deploy params)—with **100% pure built-in TFLite ops (`0` Flex / `SELECT_TF_OPS` / Custom ops)** and full numerical parity verified on held-out real GTA-6 driving frames.

---

## 1. Precision Audit & Pixel Delegate Matrix (`FP32` vs `FP16` vs `BF16` vs `INT8`)

> **Direct answer on current precisions across the entire stack:**
> - **Training (GCP NVIDIA L4 CUDA):** **BF16 mixed-precision autocast (`torch.bfloat16`)** with **FP32 master weights & FP32 losses** for VisionV31 base + WorldModel V4.0 Phase-A + V4.1 Phase-B. The local Apple M4 MPS DAV2 `depth_neck` distillation ran in **pure FP32** (with FP16 DAV2 teacher labels).
> - **Saved `.pt` Checkpoints:** **100% `FP32` (`torch.float32`)** (`vision_v31_depth_v2.pt` = `34.88 MB`, `wm_v41_best.pt` = `66.81 MB`).
> - **Apple M4 Deployment (CoreML ANE):** **100% `FP16`** (FP16 weights, FP16 activations, FP16 I/O on `CPU_AND_NE`, 0% Metal GPU).
> - **Pixel Phone Deployment (LiteRT / TFLite):** **Recommended default is `FP16` on Pixel Mali/Immortalis GPU Delegate** (`10.73 MB` Vision + `33.81 MB` WorldModel, `1.000000` cosine parity), or **`INT8 Full` (`5.93 MB`)** for Vision on Pixel Tensor NPU / **`INT8 DRQ` (`5.72 MB` + `17.56 MB`)** on Pixel CPU XNNPACK. *(Note: `BF16` is used during NVIDIA L4 CUDA training only; mobile LiteRT GPU/NPU delegates execute `FP16` or `INT8`, not `BF16`.)*

| Stage / Target | Weights | Activations | I/O Tensors | Best Hardware Delegate | `VisionV31_DAV2` | `WorldModel V4.1` | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **PyTorch Training (GCP L4)** | FP32 master | **BF16** autocast | FP32 / FP16 shards | NVIDIA L4 CUDA Tensor Cores | Base: BF16 / Depth V2: **FP32** (M4 MPS) | Phase-A & B: **BF16** (FP32 losses) | Zero gradient underflow (`BF16` exponent = FP32) |
| **PyTorch `.pt` Checkpoints** | **FP32** | FP32 | FP32 | Training / Export Source | `34.88 MB` (`9.106M` total / `5.461M` deploy) | `66.81 MB` (`17.471M` deploy) | Training-only decoder (`3.645M`) stripped on export |
| **Apple M4 CoreML (`.mlmodelc`)** | **FP16** | **FP16** | **FP16** | Apple Neural Engine (`CPU_AND_NE`) | `11.0 MB` (`2.83 ms` P50, `354 FPS`) | `33.61 MB` (`1.89 ms` B1 / `3.34 ms` B3) | Production macOS live runtime |
| **Pixel LiteRT `FP32`** | **FP32** | **FP32** | **FP32** | Reference / Debug CPU | `21.07 MB` (`cos = 1.000000`) | `67.01 MB` (`cos = 1.000000`) | Exact PyTorch parity baseline (`max_diff <= 3.1e-5`) |
| **Pixel LiteRT `FP16` ⭐** | **FP16** | FP16 (GPU) / FP32 (CPU) | **FP32** | **Pixel Mali / Immortalis GPU Delegate** | **`10.73 MB`** (`cos = 1.000000`) | **`33.81 MB`** (`cos = 1.000000`) | **Best overall Pixel choice**: 2x smaller, `99.99%` sem argmax, `< 0.0004` action diff |
| **Pixel LiteRT `INT8 DRQ`** | **INT8** | FP32 (dynamic) | **FP32** | **Pixel CPU (XNNPACK)** / Low-RAM | `5.72 MB` (`cos >= 0.9983`) | `17.56 MB` (`act cos = 0.9999`) | 4x smaller weights, drop-in FP32 I/O, zero calibration needed |
| **Pixel LiteRT `INT8 Full`** | **INT8** | **INT8** (static) | **INT8** | **Pixel Tensor NPU / LiteRT NPU / NNAPI** | `5.93 MB` (`depth cos = 0.9955`, `sem 96.4%`) | *Not recommended* (see §4) | Calibrated on 48 real GTA-6 frames (`98.9%` INT8 tensor footprint) |

---

## 2. Direct GitHub Release Downloads (`pixel-tflite-v1`)

All `.tflite` binaries and source FP32 `.pt` checkpoints are hosted permanently on GitHub Release **[`pixel-tflite-v1`](https://github.com/vicnobody/PS5AIStudio/releases/tag/pixel-tflite-v1)** (keeping git history lean):

| File | Precision | Size | Recommended Pixel Delegate | Direct Download |
| :--- | :--- | :---: | :--- | :--- |
| **`vision_v31_depth_v2_fp16.tflite`** ⭐ | FP16 weights, FP32 I/O | `10.73 MB` | Pixel GPU Delegate (Mali / Immortalis) | [Download](https://github.com/vicnobody/PS5AIStudio/releases/download/pixel-tflite-v1/vision_v31_depth_v2_fp16.tflite) |
| **`vision_v31_depth_v2_int8_full.tflite`** | Full Static INT8 (W8/A8/IO8) | `5.93 MB` | Pixel Tensor NPU / LiteRT NPU Delegate | [Download](https://github.com/vicnobody/PS5AIStudio/releases/download/pixel-tflite-v1/vision_v31_depth_v2_int8_full.tflite) |
| **`vision_v31_depth_v2_int8_drq.tflite`** | INT8 DRQ weights, FP32 I/O | `5.72 MB` | Pixel CPU XNNPACK | [Download](https://github.com/vicnobody/PS5AIStudio/releases/download/pixel-tflite-v1/vision_v31_depth_v2_int8_drq.tflite) |
| **`vision_v31_depth_v2_fp32.tflite`** | FP32 weights + activations | `21.07 MB` | Reference / Debugging | [Download](https://github.com/vicnobody/PS5AIStudio/releases/download/pixel-tflite-v1/vision_v31_depth_v2_fp32.tflite) |
| **`wm_v41_fp16.tflite`** ⭐ | FP16 weights, FP32 I/O | `33.81 MB` | Pixel GPU Delegate (Mali / Immortalis) | [Download](https://github.com/vicnobody/PS5AIStudio/releases/download/pixel-tflite-v1/wm_v41_fp16.tflite) |
| **`wm_v41_int8_drq.tflite`** | INT8 DRQ weights, FP32 I/O | `17.56 MB` | Pixel CPU XNNPACK / Low-RAM | [Download](https://github.com/vicnobody/PS5AIStudio/releases/download/pixel-tflite-v1/wm_v41_int8_drq.tflite) |
| **`wm_v41_fp32.tflite`** | FP32 weights + activations | `67.01 MB` | Reference / Debugging | [Download](https://github.com/vicnobody/PS5AIStudio/releases/download/pixel-tflite-v1/wm_v41_fp32.tflite) |
| **`vision_v31_depth_v2.pt`** | Source PyTorch FP32 checkpoint | `34.88 MB` | Re-export / Fine-tuning | [Download](https://github.com/vicnobody/PS5AIStudio/releases/download/pixel-tflite-v1/vision_v31_depth_v2.pt) |
| **`wm_v41_best.pt`** | Source PyTorch FP32 checkpoint | `66.81 MB` | Re-export / Fine-tuning | [Download](https://github.com/vicnobody/PS5AIStudio/releases/download/pixel-tflite-v1/wm_v41_best.pt) |

Full SHA-256 digests and per-tensor metrics live in [`TFLITE_EXPORT_REPORT.json`](TFLITE_EXPORT_REPORT.json).

---

## 3. Verified Numerical Parity & Benchmark Report

Evaluated against **PyTorch FP32** on **8 zero-leakage held-out real GTA-6 driving frames / 8-frame driving sequences** (completely disjoint from the 48 calibration frames used for `vision_v31_depth_v2_int8_full.tflite`). All outputs verified 100% finite (`NaN`/`Inf` = 0) with **0 Flex / Custom ops**.

### A. `VisionV31_DAV2` (`5,460,649` deploy params, `2.909 G MACs`)

| Variant | Size | Built-in Ops (Custom) | `z_wm` (`max` / `mean` / `cos`) | `depth` (`max` / `mean` / `cos`) | `sem_logits` (`max` / `mean` / `cos` / Argmax %) | Host CPU XNNPACK P50* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`fp32`** | `21.07 MB` | `520` (`0`) | `0.000005` / `0.000001` / **`1.000000`** | `0.000016` / `0.000000` / **`1.000000`** | `0.000031` / `0.000004` / **`1.000000`** / **`100.0%`** | `37.0 ms` |
| **`fp16`** ⭐ | `10.73 MB` | `611` (`0`) | `0.002113` / `0.000250` / **`1.000000`** | `0.001961` / `0.000051` / **`1.000000`** | `0.011533` / `0.001523` / **`1.000000`** / **`99.99%`** | `38.2 ms` |
| **`int8_drq`** | `5.72 MB` | `520` (`0`) | `0.251410` / `0.023423` / **`0.998303`** | `0.279518` / `0.006129` / **`0.999567`** | `1.361279` / `0.113989` / **`0.999395`** / **`99.13%`** | `36.5 ms` |
| **`int8_full`** | `5.93 MB` | `532` (`0`) | `0.775774` / `0.068501` / **`0.985569`** | `0.984314` / `0.022105` / **`0.995521`** | `4.433714` / `0.436421` / **`0.991229`** / **`96.41%`** | `62.7 ms` |

### B. `WorldModel V4.1` (`17,470,615` deploy params, `1.535 G MACs`)

| Variant | Size | Built-in Ops (Custom) | `act_chunk` (`max` / `mean` / `cos`) | `z_next_pred` (`max` / `mean` / `cos`) | `risk_prob_cal` (`max` / `mean` / `cos`) | V4.1 Invariants (`navGate` / `cf ΔLX` / `r2·l2`) | Host CPU XNNPACK P50* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`fp32`** | `67.01 MB` | `1,143` (`0`) | `0.000001` / `0.000000` / **`1.000000`** | `0.000005` / `0.000000` / **`1.000000`** | `0.000000` / `0.000000` / **`1.000000`** | `1.2e-7` / `+0.141` / **`0.0`** | `8.6 ms` |
| **`fp16`** ⭐ | `33.81 MB` | `1,265` (`0`) | `0.000322` / `0.000042` / **`1.000000`** | `0.000686` / `0.000015` / **`1.000000`** | `0.000052` / `0.000021` / **`1.000000`** | `1.8e-7` / `+0.141` / **`0.0`** | `8.3 ms` |
| **`int8_drq`** | `17.56 MB` | `1,143` (`0`) | `0.016332` / `0.003465` / **`0.999867`** | `0.023356` / `0.001672` / **`0.999989`** | `0.010767` / `0.002615` / **`0.999971`** | **`0.0`** / `+0.152` / **`0.0`** | `10.5 ms` |

*\*Host CPU XNNPACK timings are measured on macOS arm64 (Apple M4 CPU, 4 threads) solely as a relative graph-efficiency reference—not Pixel on-device GPU/NPU timings. On Pixel 8/9/10 Tensor SoCs with the LiteRT GPU Delegate (`fp16`) or Tensor NPU Delegate (`int8_full`), throughput is substantially higher and offloads CPU.*

---

## 4. TFLite Op Engineering Notes (Zero Custom / Flex Ops)

1. **`WorldModel V4.1` Pure-1D-Gather Optical Flow Warp (`0.0` exact diff):**
   PyTorch's default `aten.grid_sampler_2d` lowering generates 5D `BROADCAST_TO`, `bool` masks, `GREATER_EQUAL`, `LESS`, `LOGICAL_AND`, `SELECT`, and `SELECT_V2` ops totaling `7.60 MB` of temporary `int32` + `0.91 MB` of `bool` scratch tensors. `export_pixel_tflite.py` uses a scoped, mathematically bit-exact (`0.00e+00` max abs diff vs `F.grid_sample`) pure-1D `index_select` bilinear border sampler during `litert_torch.convert`:
   - Cuts `int32` scratch tensor footprint **152x** (`7.60 MB` → `0.05 MB`) and eliminates **all `bool` / `SELECT_V2` / `BROADCAST_TO`** ops.
   - Cuts host CPU XNNPACK P50 latency **2.1x** (`18.31 ms` → `8.60 ms`).
   - Leaves `models_v40.py` and `models_v41.py` 100% untouched.
2. **Why `wm_v41` Ships `fp32` / `fp16` / `int8_drq` (No `int8_full`):**
   Static 8-bit activation quantization (`static_wi8_ai8`) on `WorldModel V4.1` fails in `litert-quantizer 0.13.0` on broadcast scalar `MAXIMUM` clamps and is mathematically undesirable for sub-pixel optical flow (`[-1.35, 1.35]`), RoPE cosine/sine attention, and continuous single-axis pedal control (`[-1, +1]`). Use **`wm_v41_fp16.tflite`** on Pixel GPU Delegate (`1.000000` cosine parity, `< 0.0004` max action diff) or **`wm_v41_int8_drq.tflite`** on Pixel CPU XNNPACK (`17.56 MB`).
3. **`VisionV31_DAV2` `int8_full` Tensor Coverage:**
   `658` tensors (`79.03 MB` = `98.9%` of tensor footprint) run in pure `int8`; only 4 tiny scalar/head ops (`2x RELU_0_TO_1`, `1x POW` in CLIP L2-norm, `1x REDUCE_MAX` in UI peak pool, totaling `0.84 MB`) auto-wrap in `DEQUANTIZE`/`QUANTIZE`.

---

## 5. Exact Model I/O Contracts (`serving_default` Signature)

### A. `VisionV31_DAV2` (`vision_v31_depth_v2_*.tflite`)

- **Input (1 tensor):**
  - `image`: **`[1, 3, 288, 512]`**, **NCHW**, RGB normalized to **`[0.0, 1.0]`** (`float32` for `fp32`/`fp16`/`int8_drq`; `int8` with `scale=0.00391632, zeroPoint=-128` for `int8_full`).
  - **ImageNet normalization (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`) is baked inside the graph**—pass raw `[0, 1]` RGB directly!
- **Outputs (13 tensors, NCHW where spatial):**

| Output Name | Shape | Semantics / Range | `int8_full` `(scale, zeroPoint)` |
| :--- | :--- | :--- | :--- |
| `z_wm` | `[1, 64, 18, 32]` | Shared WorldModel latent in `(-4, 4)` (feeds `wm_v41.z_seq` directly, zero transpose!) | `(0.01997844, 0)` |
| `depth` | `[1, 1, 144, 256]` | Metric-calibrated disparity in `[0, 1]` (`Z_m = 5.985 / max(depth, 0.0748)`) | `(0.00392157, -128)` |
| `sem_logits` | `[1, 8, 144, 256]` | 8-class logits: `[Other, Sky, Road, Vehicle, Wall/Bldg, Vegetation, Water, Person]` | `(0.09775874, -2)` |
| `det_hm_logits` | `[1, 6, 36, 64]` | CenterNet object heatmap logits (6 classes) | `(0.0454965, 78)` |
| `det_wh` | `[1, 2, 36, 64]` | CenterNet normalized `(w, h)` in `[0, 1]` | `(0.00390625, -128)` |
| `clip` | `[1, 512]` | L2-normalized 512D CLIP visual embedding | `(0.00180748, 23)` |
| `game_state_logits` | `[1, 13]` | 13 binary game-state logits (`menu, map, loading, in_vehicle, on_foot, ...`) | `(0.08154996, 99)` |
| `qte_logits` | `[1, 4]` | 4-class QTE prompt detector logits | `(0.03136095, 50)` |
| `nav_aux` | `[1, 4]` | Auxiliary road/nav regression | `(0.01535203, 5)` |
| `s0_route_logits` | `[1, 6]` | System-0 fast route classifier logits | `(0.01610946, 4)` |
| `s0_act_cont` | `[1, 6]` | System-0 reflex continuous `[lx, ly, rx, ry, r2, l2]` | `(0.00022779, 88)` |
| `s0_act_btn_logits` | `[1, 10]` | System-0 reflex 10-button logits | `(0.06319904, 127)` |
| `cam_pose` | `[1, 3]` | `[pitch_norm (-1..1), horizon_y (0..1), topdown_logit]` | `(0.04238395, 119)` |

### B. `WorldModel V4.1` (`wm_v41_*.tflite`)

- **Inputs (14 `float32` tensors):**
  - `z_seq [1, 8, 64, 18, 32]`: 8-frame rolling window of VisionV31 `z_wm` (`t-7..t`, newest at index 7).
  - `a_hist [1, 8, 16]`: 8-frame action history `[lx, ly, rx, ry, r2, l2, 10 buttons]`.
  - `dt_seq [1, 8]`: Elapsed seconds ago for each frame (e.g., `[0.28, 0.24, ..., 0.0]`).
  - `rope_cos [1, 8, 32]`, `rope_sin [1, 8, 32]`: Continuous-Time RoPE (`freqs = logspace(log10(0.5), log10(16.0), 32) * 2π`; `angles = dt_seq[:, :, None] * freqs`).
  - `valid_mask [1, 8]`: `1.0` for valid frames, `0.0` for padded startup frames.
  - `intent_vec [1, 512]`: L2-normalized CLIP mission intent embedding.
  - `nav_hint [1, 4]`: `[gps_dx, cam_pitch_norm, cam_spin_rate, loop_alert]`.
  - `dt_next [1, 1]`: Target prediction horizon in seconds (e.g., `0.033` for 30 Hz).
  - `obj_mem_slots [1, 32, 32]`, `obj_mem_mask [1, 32]`: 32-slot ego-centric object memory pool.
  - `depth_cue [1, 6]`: Upper-hood 3-band disparity `[uL, uC, uR, duL/dt, duC/dt, duR/dt]` from `VisionV31.depth`.
  - `audio_feat8 [1, 8]`: Optional 8D acoustic cues (pass all zeros when muted; exact zero-at-zero invariant).
  - `nav_cond [1, 8]`: `[nav_valid, gps_conf, nav_steer, near_steer, far_steer, turn_ahead_sev, turn_ahead_signed, dest_prox]` (zero-gated when `nav_valid == 0`).
- **Outputs (15 `float32` tensors):**
  - `act_cont [1, 5]`: Step-0 single-axis control **`[lx, ly, rx, ry, pedal]`** all in `[-1, +1]` (`r2 = max(0, pedal)`, `l2 = max(0, -pedal)` ⇒ mathematically `0.0%` simultaneous gas+brake!).
  - `act_chunk [1, 4, 5]`: `H=4` temporal action chunk of `[lx, ly, rx, ry, pedal]`.
  - `act_conf [1, 1]`, `btn_prob_cal [1, 10]`, `risk_prob_cal [1, 1]`, `stuck_logit [1, 1]`, `traj5 [1, 5, 2]`, `z_next_pred [1, 64, 18, 32]`, `flow_1f [1, 2, 18, 32]`, `mem_target_bearing [1, 2]`, `mem_hit_prob [1, 1]`, `stage_done_prob [1, 1]`, `ego_speed [1, 2]`, `skill_logits [1, 12]`, `flow_yaw_rate [1, 1]`.

---

## 6. Android / Pixel LiteRT Integration Guide (Kotlin)

### Gradle Dependencies (`app/build.gradle.kts`)

```kotlin
dependencies {
    // Google LiteRT (successor to org.tensorflow:tensorflow-lite)
    implementation("com.google.ai.edge.litert:litert:1.4.0")
    implementation("com.google.ai.edge.litert:litert-gpu:1.4.0")
    implementation("com.google.ai.edge.litert:litert-gpu-api:1.4.0")
}
```

### Pixel GPU Delegate Runner (`FP16` Recommended Default — Vision + WorldModel)

```kotlin
import android.content.Context
import android.graphics.Bitmap
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.gpu.CompatibilityList
import org.tensorflow.lite.gpu.GpuDelegate
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import kotlin.math.*

class PixelWorldModelEngine(context: Context) : AutoCloseable {
    private val gpuDelegate: GpuDelegate?
    private val vision: Interpreter
    private val worldModel: Interpreter

    init {
        val compat = CompatibilityList()
        gpuDelegate = if (compat.isDelegateSupportedOnThisDevice) {
            val gpuOpts = compat.bestOptionsForThisDevice.apply {
                setPrecisionLossAllowed(true) // Native FP16 execution on Pixel Mali / Immortalis GPU!
                setInferencePreference(
                    GpuDelegate.Options.INFERENCE_PREFERENCE_SUSTAINED_SPEED
                )
            }
            GpuDelegate(gpuOpts)
        } else null

        val opts = Interpreter.Options().apply {
            numThreads = 4
            useXNNPACK = true
            gpuDelegate?.let { addDelegate(it) }
        }
        vision = Interpreter(loadAsset(context, "vision_v31_depth_v2_fp16.tflite"), opts)
        worldModel = Interpreter(loadAsset(context, "wm_v41_fp16.tflite"), opts)
    }

    /** Pack a 512x288 ARGB_8888 Bitmap into NCHW [1, 3, 288, 512] FP32 in [0, 1]. */
    fun bitmapToNchwFloat(bmp512x288: Bitmap): FloatArray {
        val w = 512; val h = 288; val hw = w * h
        val pixels = IntArray(hw)
        bmp512x288.getPixels(pixels, 0, w, 0, 0, w, h)
        val out = FloatArray(3 * hw)
        val inv255 = 1f / 255f
        for (i in 0 until hw) {
            val p = pixels[i]
            out[i]          = ((p ushr 16) and 0xFF) * inv255 // R
            out[hw + i]     = ((p ushr 8)  and 0xFF) * inv255 // G
            out[2 * hw + i] = (p and 0xFF) * inv255           // B
        }
        return out
    }

    /** Run VisionV31_DAV2 via named `serving_default` signature. */
    fun runVision(nchwRgb01: FloatArray): Map<String, Any> {
        val imageBuf = ByteBuffer.allocateDirect(nchwRgb01.size * 4)
            .order(ByteOrder.nativeOrder()).apply { asFloatBuffer().put(nchwRgb01) }

        val outputs = mutableMapOf<String, Any>(
            "z_wm"              to Array(1) { Array(64) { Array(18) { FloatArray(32) } } },
            "depth"             to Array(1) { Array(1)  { Array(144) { FloatArray(256) } } },
            "sem_logits"        to Array(1) { Array(8)  { Array(144) { FloatArray(256) } } },
            "det_hm_logits"     to Array(1) { Array(6)  { Array(36) { FloatArray(64) } } },
            "det_wh"            to Array(1) { Array(2)  { Array(36) { FloatArray(64) } } },
            "clip"              to Array(1) { FloatArray(512) },
            "game_state_logits" to Array(1) { FloatArray(13) },
            "qte_logits"        to Array(1) { FloatArray(4) },
            "nav_aux"           to Array(1) { FloatArray(4) },
            "s0_route_logits"   to Array(1) { FloatArray(6) },
            "s0_act_cont"       to Array(1) { FloatArray(6) },
            "s0_act_btn_logits" to Array(1) { FloatArray(10) },
            "cam_pose"          to Array(1) { FloatArray(3) }
        )
        vision.runSignature(mapOf("image" to imageBuf), outputs, "serving_default")
        return outputs
    }

    /** Precompute Continuous-Time RoPE cos/sin [1, 8, 32] on CPU (< 0.01 ms). */
    fun computeRoPE(dtSeq: FloatArray): Pair<Array<Array<FloatArray>>, Array<Array<FloatArray>>> {
        val half = 32
        val cosArr = Array(1) { Array(8) { FloatArray(half) } }
        val sinArr = Array(1) { Array(8) { FloatArray(half) } }
        val logMin = log10(0.5); val logMax = log10(16.0)
        for (j in 0 until half) {
            val freq = 10.0.pow(logMin + (logMax - logMin) * j / (half - 1)) * 2.0 * PI
            for (t in 0 until 8) {
                val ang = dtSeq[t] * freq
                cosArr[0][t][j] = cos(ang).toFloat()
                sinArr[0][t][j] = sin(ang).toFloat()
            }
        }
        return cosArr to sinArr
    }

    /** Decode V4.1 single-axis pedal in [-1, +1] -> mutually-exclusive (r2, l2). */
    fun decodePedal(pedal: Float): Pair<Float, Float> =
        max(0f, pedal) to max(0f, -pedal)

    override fun close() {
        vision.close()
        worldModel.close()
        gpuDelegate?.close()
    }

    private fun loadAsset(ctx: Context, name: String): MappedByteBuffer {
        val fd = ctx.assets.openFd(name)
        return FileInputStream(fd.fileDescriptor).channel
            .map(FileChannel.MapMode.READ_ONLY, fd.startOffset, fd.length)
    }
}
```

### Using `vision_v31_depth_v2_int8_full.tflite` on Pixel Tensor NPU / LiteRT NPU

For `vision_v31_depth_v2_int8_full.tflite`, inputs and outputs are `INT8` (read exact `scale` / `zeroPoint` dynamically from `vision.getInputTensorFromSignature("image", "serving_default").quantizationParams()`):

```kotlin
// Quantize float32 [0, 1] -> int8:  q = round(x / scale + zeroPoint).coerceIn(-128, 127).toByte()
// Dequantize int8 -> float32:       x = (q.toInt() - zeroPoint) * scale
// Tip: On Pixel 9/10 Tensor G4/G5, swap GpuDelegate for Google Play Services LiteRT NPU / NNAPI delegate!
```

---

## 7. Reproducing the Export Locally (Isolated Scratch Venv)

```bash
uv venv --python /opt/homebrew/bin/python3.11 /tmp/tflite_venv
uv pip install --python /tmp/tflite_venv/bin/python \
  litert-torch==0.12.0 litert-quantizer==0.13.0 ai-edge-litert==2.5.0 timm opencv-python-headless

/tmp/tflite_venv/bin/python world_model/pixel_tflite/export_pixel_tflite.py \
  --cal-frames-per-video 6 --bench-iters 20 --num-threads 4
```

This regenerates all 7 `.tflite` models and `TFLITE_EXPORT_REPORT.json` strictly inside `world_model/pixel_tflite/` without touching any other repository directory or Python environment.
