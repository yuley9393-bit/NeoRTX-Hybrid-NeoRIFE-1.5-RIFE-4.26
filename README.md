# NeoRTX Hybrid — NeoRIFE 1.5 + RIFE 4.26 / 4.25 Lite

**2×, cadence-aware anime frame interpolation for mpv + VapourSynth**  
**GPU editions:** 6 GB GPU edition and Mid/High-End GPU edition.

NeoRTX combines **NeoRIFE 1.5** (`vsmlrt.inference`) with **RIFE v4.26 / v4.25 Lite** (`vsmlrt.RIFEMerge`) in a VapourSynth graph accelerated by **Akarin** and **TensorRT**. It is designed for anime timing and compositing: authored holds, limited animation, pans, lineart, smears, and localized character movement are classified and routed instead of blindly interpolating every frame in the same way.

> [!IMPORTANT]
> ## Required mpv buffering — do not use the old `4:4` setting
>
> Use **`buffered-frames=24:concurrent-frames=8`** in the mpv VapourSynth filter options.
>
> ```ini
> vf=vapoursynth="~~/vs/NeoRTX-rife_v4_26-x2-rife_v2-v16_68.vpy":buffered-frames=24:concurrent-frames=8
> ```
>
> This is a critical runtime requirement for the current graph, especially the SlowPanWalk look-ahead path. Too-small buffering can cause VapourSynth/mpv crashes or severe frame drops. The older `buffered-frames=4:concurrent-frames=4` example is obsolete. The v16.68 source comments report that 20 buffered frames dropped frames, while 24 was tested cleanly. Keep `concurrent-frames=8` as shown.

---**Important (`mpv.conf`):** Set **`video-sync=display-resample-desync`** instead of `display-resample`.
>
> `display-resample` keeps video strictly locked to the audio clock, so whenever TensorRT and Anime4K hit a heavy scene transition, `mpv` drops bursts of frames just to catch back up to the audio timestamp. `display-resample-desync` keeps smooth `48 fps`without dumping frames on brief GPU spikes.

## Choose the correct GPU edition

There are **two separate script editions**. Choose the one intended for your GPU before configuring mpv. Do not combine the Quick Config values from one edition with the other.

| Edition | Intended target | Guidance |
| :--- | :--- | :--- |
| **6 GB GPU edition** | GPUs with approximately 6 GB of dedicated VRAM; conservative inference sizing for playback alongside filters such as Anime4K. | The documented v16.68 profile below was tested on an **RTX 3060 Laptop GPU (75 W) + Intel i7-11800H**, with Anime4K. It uses a static-lane height cap of 832 and a 47.04 MP/s static-lane budget ceiling. |
| **Mid/High-End GPU edition** | Systems with more GPU compute and memory headroom. | Use the separate Mid/High-End `.vpy` supplied in the repository. Follow that file's own Quick Config and comments for its exact model, resolution, and budget defaults. Do not assume the 6 GB edition's limits or measured performance apply to it. |

**Important distinction:** the 6 GB profile is a tested configuration, not a universal guarantee for every 6 GB GPU. Results also depend on GPU power limits, driver/TensorRT versions, mpv, source resolution, and other GPU filters. The Mid/High-End edition's precise hardware floor and benchmark figures are not specified here.

---

## 6 GB GPU edition — v16.68 profile

The supplied v16.68 6 GB script is tuned around a laptop RTX 3060 75 W, with Anime4K running alongside interpolation.

### Default lane split

1. **Main lane — RIFE 4.26 (`RIFEMerge(426)`)**
   - Full-resolution, approximately 1080p inference on an aspect-fitted `mod64` RGBH canvas.
   - Occlusion-aware path for selected 1s motion, fast/localized character movement, and special routes such as Tsuke/parallax work.
   - `ModelID = 426`; `FallbackModelID = 4251`.
2. **Static / cadence lane — NeoRIFE 1.5 (`vsmlrt.inference`)**
   - Reduced-resolution inference, capped by `StaticRifeMaxH = 832` in this profile.
   - Handles cadence/hold interpolation, subtle acting, 2s/3s holds, longer bridged holds, and selected pan routes.
   - Uses the 7-channel `[clipa, clipb, mask]` FP16 ONNX graph. The configured model is `NeoRIFE_v1_5_fp16_nogate.onnx`.
   - If the NeoRIFE node cannot be constructed, the script can fall back through its configured RIFEMerge model path.

**Recommended 6 GB pairing:** `UseNeoRIFE = True`, `NeoRIFELanes = "static"`, `ModelID = 426`, and `FallbackModelID = 4251`. Keeping NeoRIFE on the static lane avoids keeping a second NeoRIFE engine resident alongside the main RIFE engine. Setting `NeoRIFELanes = "both"` can materially increase simultaneous VRAM residency and TensorRT engine-build memory.

### Key 6 GB defaults

| Setting | v16.68 default | Meaning |
| :--- | :---: | :--- |
| `StaticRifeMaxH` | `832` | Static-lane height cap; padded working canvas is approximately `1472×832` (`1.225 MP`). |
| `GpuBudgetMPs` | `48.0` | Static-lane throughput budget input. |
| `BudgetHeadroom` | `0.98` | Effective static-lane ceiling: `48.0 × 0.98 = 47.04 MP/s`. |
| `ModelID` | `426` | Main RIFE 4.26 model. |
| `FallbackModelID` | `4251` | RIFE 4.25 Lite fallback. |
| `UseNeoRIFE` | `True` | Enables the NeoRIFE ONNX lane. |
| `NeoRIFELanes` | `"static"` | Keeps NeoRIFE on the reduced-resolution static lane. |
| `NeoRIFEAutoUniformT` | `True` | Uses uniform `t` for the no-gate NeoRIFE static lane to avoid doubled/ghosted limbs. |
| `NeoLimbGapFill` | `False` | Keeps the validated single-frame limb redirect; avoids contiguous full-resolution Main-lane bursts. |
| `StaticLockMode` | `"both"` | Enables per-lane stationary-ink protection. |
| `StaticLockChroma` | `True` | Applies the stationary lock to U/V chroma as well. |
| `InkKeep` | `True` | Restores lost contrast on existing thin dark lineart in the static lane. |
| `GhostProbe` / `GhostGate` | `True` / `True` | Enables static-lane interpolation-collapse detection and runtime protection. |
| `SlowPanWalkRescue` / `SlowPanWalkBridge` | `True` / `True` | Enables slow-pan character-walk detection and pan-compensated cel bridging. |
| `VSThreads` | `8` | VapourSynth worker-thread setting used by this profile. |
| `VSCacheMB` | `1536` | VapourSynth frame-cache budget; **not** dedicated VRAM reserved. |
| `MainNumStreams` / `StaticNumStreams` | `1` / `1` | Separate single-stream TensorRT inference lanes. |
| `UseFP16` | `True` | Enables FP16 where supported by the configured backend. |

---

## Architecture — cadence-aware, not a redraw

NeoRTX does not assume every source transition should be interpolated. It preserves authored timing and selects among source copies, Main RIFE, NeoRIFE static interpolation, cadence-specific routes, and exact blends.

### Zero Python per-frame callbacks

Frame classification, cadence scheduling, routing, and per-pixel masks are evaluated in VapourSynth's native filter graph using:

- `akarin.PropExpr` — frame-property arithmetic and temporal decisions.
- `akarin.Expr` — per-pixel difference maps, masks, and local image calculations.
- `akarin.Select` — property-driven selection among prebuilt clip branches.
- `std.PlaneStats` — normalized frame statistics that feed the expression graph.

The v16.68 script contains **zero Python `FrameEval` and zero Python `ModifyFrame` callbacks**. Python helpers build the graph; frame-by-frame decisions execute in the native filter graph.

### Hold model and cadence scheduling

- Active hold-length model supports **2–5-frame cel holds** (`HoldModelMode = "active"`, `HoldMaxLen = 5`).
- The scheduler chooses interpolation-slot counts according to cadence length and the configured GPU budget.
- `Static2s = "full"` uses three slots per 2s draw.
- `Static3s = "F5"` is the configured mode, but the governor may choose a lower-cost schedule for particular pan/motion classes.
- `PlainPan3Mode = "steady"` avoids repeated F5/R4 duty switching on ordinary 3s pans.
- Tsuke and orbit routes preserve their own endpoint and temporal phase rules.

**Calibrated 2s timestep — preserve as measured:**

```python
Static2sTRemap = (0.25, 0.365, 0.485)
```

These are screenshot-calibrated NeoRIFE model phases for the three interpolated slots of a 2s hold. They are intentionally non-uniform; do not replace them with `(0.25, 0.5, 0.75)` as a generic cleanup. SlowPanWalk's geometric displacement phase is a separate domain and must not be conflated with the model's `t` values.

### SlowPanWalk — small character motion over a moving background

SlowPanWalk targets slow tracking pans where a character continues to move against a largely translating background. It uses a 256×144 multi-candidate pan tracker, pan-compensated residuals, and cadence patterns for both 2s and 3s holds. When the walk pattern is recognized, the bridge pre-aligns the static-lane input and compensates the displacement after interpolation.

This path is enabled in the v16.68 6 GB configuration and is the reason the **mpv buffering requirement above is mandatory**. The detector/bridge has a multi-frame look-ahead; do not lower `buffered-frames` to the old 4-frame setting.

---

## Motion and cadence analysis

The script combines several analysis scales rather than relying on one global frame-difference threshold:

| Analysis scale | Main purpose |
| :--- | :--- |
| `128×72` | Blurred and raw luma differences, coverage, noise floors, global pan/cut/dissolve evidence, chroma differences, cadence classification. |
| `256×144` | Facial micro-motion, blink/lip detail rescue, edge-weighted lineart movement, bright-region motion, SlowPanWalk, thin smears and impacts. |
| `480×270` | Optional/focused fine pan and foreground-residual evidence, plus interpolation-collapse/ghost analysis. |

Active protection and classification systems include adaptive noise-floor estimation, clean-master sensitivity, dark-scene normalization, edge/detail rescue, chroma motion detection, bright-region coherence/persistence, smear/impact handling, pan discrimination, and exact dissolve validation.

### Exact dissolves and source-frame preservation

- `ExactDissolveMerge = True` allows validated linear dissolves/fades to use an exact 0.5 source merge rather than RIFE interpolation.
- Pan-vs-dissolve guards prevent ordinary background motion from being mistaken for a linear dissolve.
- Smear/impact copy and other source-copy routes preserve authored drawings where interpolation is not the appropriate operation.
- Cut and anti-ping-pong guards protect transitions and isolated drawing changes.

---

## Lineart and interpolation-artifact protection

### StaticLock

`StaticLockMode = "both"` and `StaticLockChroma = True` apply the stationary-ink mask independently to the Main and static lanes before the final mux. The mask checks endpoint luma similarity, edge strength, and local patch correspondence, and can bypass locking on conditions such as verified dissolves or active line boil/grain.

### InkKeep — v16.68 addition

`InkKeep = True` adds static-lane thin-ink contrast conservation. NeoRIFE's no-gate interpolation can average a thin moving outline with the background and reduce its contrast. InkKeep compares local thin-line energy against the temporal endpoint blend and restores only missing darkness on existing thin dark lines.

- It does **not** paste a keyframe or move geometry.
- It does not lighten pixels or add a new outline.
- Areas whose line energy already matches the reference receive no correction.
- It is skipped on cuts, exact dissolves, and pans.

### GhostProbe, GhostGate, and fill-core GhostSnap

- GhostProbe evaluates reduced-resolution interpolation-collapse evidence on the static lane by default (`GhostProbeMain = False`).
- GhostGate is a whole-frame safety gate with attack/release hysteresis; severe collapse can select a clean temporal endpoint.
- GhostSnap applies a localized correction only inside a sufficiently filled collapse core, moving affected pixels toward the appropriate clean endpoint.
- The fill-core test is designed to avoid repainting clean antialiased limb rims. The pan guard prevents wide-area moving backgrounds from being treated as local ghost artifacts.

---

## GPU budget governor — understand what the number means

For the 6 GB profile, the static-lane working canvas at `StaticRifeMaxH = 832` is approximately `1472×832` (`1.225 MP`). The documented inference-throughput estimates are:

| Static schedule | Approximate throughput |
| :--- | ---: |
| F(5) | `48.94 MP/s` |
| F(3) | `44.05 MP/s` |
| R(4) / S(4) | `39.15 MP/s` |

With `GpuBudgetMPs = 48.0` and `BudgetHeadroom = 0.98`, the effective ceiling is **47.04 MP/s**. As a result, a schedule that would exceed the ceiling can be reduced or phase-governed. In the documented profile, common examples include:

- Tsuke pans → S(4).
- Localized 3s motion → R(4).
- Plain Pan3 → phase-aligned F(5)/R(4) scheduling.
- 2s holds → full F(3), within the static-lane estimate.

**This is not a VRAM meter or a total-GPU limiter.** It estimates static-lane inference throughput. It does not directly measure allocated VRAM, include the separate Main RIFE lane, or account for unrelated GPU filters such as Anime4K. Real memory headroom must be checked on the target machine.

---

## Requirements

- **mpv** with `vo=gpu-next`.
- VapourSynth with:
  - `vsmlrt` and TensorRT support (`core.trt` or `core.trt_rtx`, depending on installation/backend).
  - `akarin` (`core.akarin`).
  - `misc` for `misc.SCDetect` (optional where the script's guarded fallback permits it).
- Model files:
  - `NeoRIFE_v1_5_fp16_nogate.onnx` at `vs-plugins\models\55ai\NeoRIFE_v1_5_fp16_nogate.onnx`, or set `NeoRIFEPath` to its actual location.
  - RIFE v4.26 (`426`) and/or v4.25 Lite (`4251`) model files in the model directory expected by your `vsmlrt` installation.
- NVIDIA GPU and a compatible NVIDIA driver / CUDA / TensorRT stack for the TensorRT path.

---

## Quick setup

1. Choose the **6 GB** or **Mid/High-End** `.vpy` edition that matches your GPU.
2. Place `NeoRIFE_v1_5_fp16_nogate.onnx` in `vs-plugins\models\55ai\` inside the portable mpv folder, or set `NeoRIFEPath` in the selected script.
3. Save the selected `.vpy` file under `portable_config/vs/`.
4. Add the following to `mpv.conf` (update the filename to the edition you selected):

   ```ini
   vo=gpu-next
   hwdec=no
   vf=vapoursynth="~~/vs/NeoRTX-rife_v4_26-x2-rife_v2-v16_68.vpy":buffered-frames=24:concurrent-frames=8
   ```

5. Keep the required buffer settings. Do not substitute `4:4` or reduce `buffered-frames` below 24 for this configuration.
6. Start with the selected script's shipped Quick Config. Change one setting at a time and re-test the same difficult scenes after tuning.

---

## Troubleshooting notes

| Symptom | First thing to check |
| :--- | :--- |
| mpv/VapourSynth crashes or drops frames during playback | Confirm `buffered-frames=24:concurrent-frames=8` is present in the VapourSynth filter options. |
| 6 GB GPU runs out of memory or stutters during engine build | Confirm you are using the 6 GB edition; keep `NeoRIFELanes = "static"`, one stream per lane, and its conservative resolution/budget defaults. Close other GPU-heavy workloads while TensorRT builds engines. |
| TensorRT model/node fails to initialize | Confirm the model file paths, TensorRT/vsmlrt compatibility, and the selected `ModelID`/fallback model files. Check the script log. |
| Moving limbs look wrong on the static lane | Confirm the correct NeoRIFE model was loaded and that the Main RIFE 4.26 route is available. The static NeoRIFE model is a no-gate model; the two lanes have different roles. |
| Thin lineart loses contrast | Confirm you are using v16.68 or newer with `InkKeep = True`; do not assume GhostGate alone detects thin-line attenuation. |

---

## Configuration and calibration notes

- The v16.68 6 GB script is configured with `Static2sTRemap = (0.25, 0.365, 0.485)`. These measured values are intentional.
- `NeoLimbGapFill = False` is intentional in the tested 6 GB profile. Enabling neighbour gap-fill can create contiguous Main RIFE bursts and exceed the measured 47.04 MP/s static-lane budget context; re-profile the GPU before changing it.
- `VSCacheMB = 1536` refers to VapourSynth's frame cache, **not** 1.5 GB of dedicated VRAM.
- `GpuBudgetMPs` is a static-lane throughput estimate, not a hard VRAM cap.
- Not every available subsystem runs in the default configuration. Experimental, diagnostic, or optional features may be present in the script but disabled by default; inspect the selected file's Quick Config before enabling them.
- Keep the mpv buffer requirement intact when using the current SlowPanWalk-enabled build.

**Development principle:** preserve anime's authored timing, reconstruct only where the source supports it, protect original lineart, and avoid spending GPU inference on frames that should remain source copies.

**More correct motion. Fewer hallucinations. Better anime interpolation.**
