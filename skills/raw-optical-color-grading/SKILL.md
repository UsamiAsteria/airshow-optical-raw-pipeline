---
name: raw-optical-color-grading
description: >-
  Non-generative, 100% deterministic 16-bit RAW optical processing, lens correction, classical Richardson-Lucy PSF deconvolution, single-pass color grading, and lossless 14-bit DNG preservation. Use when developing Sony/camera RAW files to maximum photographic fidelity without any AI image generation.
---

# 16-Bit RAW Optical Development & Color Grading Pipeline

A strict, photography-purist development standard: **zero generative AI**, pure physics, classical optics, and single-pass 16-bit tonal integrity.

## 1. Iron Rules
- **ZERO Generative AI**: Never invoke diffusion, GAN super-resolution, AI sky replacement, or generative fill. Every pixel must originate deterministically from the camera sensor via classical optics and mathematics.
- **Single-Pass 16-Bit RAW Only**: Never re-grade or re-sharpen an already compressed 8-bit JPEG. Always decode directly from 14/16-bit linear sensor data in a single unified color and detail pass.
- **Honor EXIF Orientation**: Respect vertical/rotated RAW frames (`Orientation=6/8`) natively from sensor decode through final export and DNG preservation.
- **No Layouts/Watermarks**: Deliver full-bleed single photographs unless explicitly asked otherwise.

## 2. Deterministic Optical Pre-Processing
1. **Linear 16-Bit Demosaic (`rawpy` / `AHD` + `FBDD_Light`)** in linear sRGB working space with exact camera white-balance multipliers (`user_flip=0` before lens warp!). Avoid `DHT` on high-ISO shadows.
2. **Exact Manufacturer Lens Correction**: Apply embedded lens distortion, lateral chromatic aberration (R/B), and vignetting correction polynomials directly from the camera MakerNotes (e.g., Sony `0x7032`/`0x7035`/`0x7037`).
3. **Deterministic Sensor Dust Healing**: Detect stationary dust spots empirically across flat sky frames and heal exclusively on smooth, low-gradient flat sky via local planar interpolation—zero healing over aircraft or textured terrain.
4. **Scene-Adaptive Exposure & Bugle-100 Dynamic Range ("通透" Without Artificial Templates)**: Lift underexposed RAWs cleanly in linear light using percentile highlight guards (`p99.6`), choosing the **true physical tonal architecture** instead of forcing one universal stretch:
   - **High-Key Pearl Overcast (`OvcL = 82–94`)**: Keep bright overcast skies luminous and clean (`p99 ≈ 0.88–0.98`, `clip_hi < 0.2%`, `a ∈ [-2,+1], b ∈ [-6,-1], S <= 0.06`)—never drag bright overcast into muddy `0.75` gray or paint fake storm-blue/amber gradients onto uniform clouds.
   - **Mid-Key Storm-Slate Vapor Overcast (`OvcL = 55–74`)**: Specifically for dense LERX vapor cones & glowing afterburners on 5th-gen stealth fighters under thick storm clouds, hold sky ceiling at `p99 ≈ 0.65–0.76` (`0.00%` clip) and NEVER blindly whiten self-shadowed dark dorsal vapor (`L ≈ 40–55`).
   - **Dual Blue-Sky Ceiling**: Airy coastal daylight blue sits at `H = 208–216°, S = 0.30–0.45, V = 0.72–0.91, a ∈ [-3,+2]`; deep high-zenith cobalt (`H = 216–222°, S = 0.46–0.62, a ∈ [+2,+7]`) is reserved strictly for clear high-angle zenith shots (hard guard `a <= +8`, `S <= 0.65`, zero wing glare blowout). Cap sky `S <= 0.22` when hazy hills/towers share the frame.
   - **Material-Specific Shadow Floors (`p01`) & Zero-Radius Step-Edge Safety**: Use pure zero-radius (`radius=0`) monotonic shadow curves (NEVER spatial dark-channel dehaze or large-radius dodge across bright-to-dark step edges!). Anchor matte-black aircraft/tires/intakes/night silhouettes cleanly at `p01 = 0.02–0.06`; keep overcast stealth bellies open at `p01 = 0.08–0.15`; let hazy/sunlit airborne frames float naturally at `p01 = 0.15–0.32`. Keep stealth RAM coatings strictly zero-green (`a ∈ [0,+2]`).
   - **Luminance-Ratio Flame / Afterburner Shoulder**: Preserve `R:G:B` hue ratios through electric violet/amber afterburners and orange fireballs, softly converging only the innermost `<2%` plasma core toward warm cream-white (`MagentaClip == 0.00%`). Always distinguish true white (`min(RGB)>=250`) and true black (`max(RGB)<=2`) from single-channel chroma extrema.

## 3. Genre-Adaptive Zero-Smear Denoising & Texture-Adaptive Optical Sharpening (GPU Accelerated)
- **Strict Chroma Noise Elimination (`非彩噪`)**: Always apply strong edge-guided joint bilateral denoising to `Cr/Cb` chroma channels (with extra shadow boost) so color blotches are 100% eliminated.
- **Natural Luminance Detail Preservation (`减少涂抹感`)**: Never use heavy BM3D hard-thresholding-only passes or aggressive luminance smoothing that turn fabric and skin into plastic. Use shared-memory CUDA fine-patch (`3×3`, wide `11×11` search) shadow-adaptive Non-Local Means blended with `22%–35%` original raw luminance (`flight ≈ 22%`, `static/portrait ≈ 32%`) to achieve tight, ultra-fine organic grain with razor-sharp eyelashes, fabric weave, and rivets (zero artificial added film grain).
- **GPU-Saturated 3-Stage Pipeline**: On multi-core CPUs + discrete GPUs, run GIL-free LibRaw `uint16` decoding in a parallel multi-worker producer pool, move lens vignetting/distortion/lateral-CA + rotation into a fused 1-pass CUDA kernel (`~25ms` vs `6.5s` CPU), reuse CuPy's VRAM pool across frames, and save `Q=100` JPEGs in a parallel consumer pool so the GPU stays saturated at `85–99%` with zero decode/save stalls.
- **Texture-Adaptive Deconvolution & Anti-Halo Clamping**: Apply **Classical Damped Richardson-Lucy Optical PSF Deconvolution** (`sigma ≈ 1.05`, local `5×5` min/max anti-ringing guard) strictly inside crisp aircraft/hardware structures—**modulating sharpening DOWN ~35%** on soft vapor/overcast stealth passes (`fine_to_coarse ≈ 0.20–0.35`) and crowd-heavy tarmac scenes (`<= 0.30`) so mist, clouds, and crowds never turn gritty or haloed.
- **Static Ground & Human Portraits (`mode="static"` / `mode="portrait"`)**: Shadow-guarded + skin-protected gentle optical micro-contrast so dark uniforms stay clean and human skin/eyes stay razor-sharp without waxy smear or crunchy halos.

## 5. Archival Dual-Format Delivery
- **Master Print/View JPEG**: **100% Native Full Sensor Resolution (ZERO downsampling on full-frame captures, e.g., `9984×6656` 66.5MP)**, maximum JPEG quality **`Q=100`, `4:4:4` chroma subsampling (`subsampling=0`)**, **embedded official `sRGB IEC61966-2.1` ICC profile** + **EXIF SubIFD `ColorSpace = 1 (sRGB)`** + full original camera EXIF preserved so color-managed wide-gamut displays never misinterpret the file as washed-out untagged RGB.
- **Archival Original RAW DNG**: Standards-compliant **14-bit Lossless Original-Sensor Bayer `.dng`** (`ColorMatrix1`, `AsShotNeutral`, `BlackLevel`/`WhiteLevel`, full EXIF SubIFD) verified via LibRaw round-trip, paired with matching `.xmp` sidecar metadata.
