---
name: airshow-offline-docker-pipeline
description: Master end-to-end orchestration skill for the Airshow Optical RAW Pipeline v10 (Docker + Offline GPU + 100% Deterministic 16-bit RAW + 3-Layer Optical CA Fix + Lossless 14-bit DNG + Visual QA). Use whenever an AI agent drives this repository to cull, art-direct, render, and QA aviation/airshow/documentary RAW shoots.
---

# Airshow Optical RAW Pipeline v10 — Master Orchestration Skill

## Non-Negotiable Iron Rules
1. **ZERO Generative AI**: Never run diffusion, inpainting, AI upscaling, or AI relighting on pixels. Every output pixel comes strictly from deterministic 16-bit optical RAW math (`airshow_pipeline/engine/`).
2. **Mandatory Dual Delivery (JPG + Lossless 14-bit DNG)**: Every curated export MUST output:
   - `JPG/`: Maximum quality `Q=100`, `4:4:4` chroma, official `sRGB IEC61966-2.1` (`3144B`) ICC profile, EXIF `ColorSpace=1`.
   - `DNG/`: 100% lossless 14-bit original Bayer `.dng` + `.xmp` sidecar (`--no-dng` is forbidden for final delivery).
   - `BA/`: Side-by-side Before/After comparison card.
   - `艺术指导台账/`: Per-photo Markdown Art Direction Ledger + `delivery_manifest.json`.
3. **3-Layer Optical CA Elimination**: Always active automatically (Sony `0x7035` `+ca_b` fix + single-pass 16-bit 2-iter verified Auto-CA + CIE Lab step-edge defringe). Never reintroduce double-interpolation or chromatic halos.
4. **Multi-Vendor GPU & Dynamic VRAM Auto-Sizing**: Supports **NVIDIA CUDA**, **AMD ROCm**, **Intel Arc / Iris Xe OpenCL (`cv2.UMat`)**, and **Multi-Core CPU** automatically. Never hardcode VRAM GB limits — CUDA/ROCm engines read live `memGetInfo()` and eat ~95% of whatever GPU is attached (6 GB to 80 GB+) without overflowing into host shared RAM.
5. **Dynamic Camera Color Profile DB + Auto Web-Lookup Rule**:
   - After Stage 1 (`scan`), inspect `scan_index.json["summary"]["missing_camera_profiles"]` (or watch for `[CAMERA_PROFILE_MISSING]`).
   - If the user's camera model (`EXIF Make/Model`) is **NOT** in `airshow_pipeline/assets/camera_profiles.json`, **you MUST automatically search the web** (Adobe DNG DCP / LibRaw `camconst.json` / DxOMark / Lensfun) for that camera's official calibrated D65 `ColorMatrix2` (`xyz_to_cam_d65`), sensor `white_level` / `black_level`, CFA type (`bayer` vs `xtrans`), and whether it carries embedded lens MakerNotes, then register it via:
     ```bash
     airshow-pipeline camera-add --id "<MAKE> <MODEL>" --make "<MAKE>" --model "<MODEL>" --xyz2cam "m00,m01,m02,m10,m11,m12,m20,m21,m22" --white-level 16383 --black-level 512
     ```
     (or edit `airshow_pipeline/assets/camera_profiles.json` directly) **before running Stage 4 (`render`)**!
6. **Fine 1px Monochrome Grain (`v10`)**: Always preserve crisp 1px monochrome film-like micro-grain in shadows with zero watercolor smearing, zero blotches, and vivid micro-paint protection (red torque-seal lacquer, insignia).
7. **Per-Photo Bespoke Art Direction**: Never copy-paste a single preset across all images. Every hero photo must be visually inspected and receive its own score, critique, composition crop/rotation, archetype, and parameter deltas in `recipes.json`.
8. **Never Touch Video Files**: `.MP4`, `.MOV`, `.XML` sidecars in RAW folders must remain untouched.
9. **Always Load All 6 Companion Photography Skills** in `skills/` before culling or writing recipes:
   - `skills/photo-culling-mastery/SKILL.md`
   - `skills/aviation-airshow-photography/SKILL.md`
   - `skills/china-military-bugle-art-direction/SKILL.md`
   - `skills/editorial-documentary-composition/SKILL.md`
   - `skills/raw-optical-color-grading/SKILL.md`
   - `skills/solar-ephemeris-and-lighting/SKILL.md`

---

## Standard 5-Stage Command Workflow

### Stage 0 — Environment Check (Docker GPU or Native Portable Python)
```bash
# Docker mode (recommended):
docker compose run --rm airshow-pipeline self-test

# Native Python mode:
python -m airshow_pipeline.cli self-test
```
Verify `"icc_profile_bytes": 3144` and `"gpu": {"available": true}`.

### Stage 1 — Fast Optical Scan & Visual Contact Sheets
```bash
airshow-pipeline scan --input /data/input --work-dir /data/work
```
Outputs `/data/work/scan_index.json`, `/data/work/thumbs/`, and `/data/work/contact_sheets/Sheet_001.jpg ...`.

### Stage 2 — Visual Culling (1/3 Archive Cull + Hero Pick)
- Inspect every `Sheet_*.jpg` visually (split into parallel subagents if > 20 sheets).
- Eliminate out-of-focus blur, foreground head/hand obstructions, clipped-wing cutoffs, and redundant burst frames.
- Preserve rare rainbow wingtip condensation, dynamic vapor/afterburners, meaningful civil+military framing, and authentic documentary moments (unavoidable tarmac railings are acceptable when composition holds).
- Write `/data/work/cull_decisions.json` conforming to `schemas/cull_decisions.schema.json`.
- Preview trash moves first (dry-run), then execute only after user confirmation:
  ```bash
  airshow-pipeline cull-apply --cull-json /data/work/cull_decisions.json --trash-dir /data/work/待删除_Trash
  # After confirmation:
  airshow-pipeline cull-apply --cull-json /data/work/cull_decisions.json --trash-dir /data/work/待删除_Trash --execute
  ```
- *(Zero-AI offline fallback: `airshow-pipeline cull-auto -s /data/work/scan_index.json -o /data/work/cull_decisions.json`)*

### Stage 3 — Per-Photo AI Art Direction (`recipes.json`)
Inspect each selected Hero photo's upright preview (`/data/work/thumbs/{uid}.jpg`) and author `/data/work/recipes.json` conforming to `schemas/recipes.schema.json`.

**Available China Military Bugle 100-Photo Archetypes (`v10`, `style_mode="high_open"`)**:
| Archetype | Use When |
|---|---|
| `airy_blue_flight` | Daylight blue sky + clouds + crisp jets/smoke |
| `zenith_cobalt_flight` | Deep high-zenith blue sky, polarized royal cobalt punch |
| `highkey_overcast_flight` | Bright pearl overcast sky, dark-anchored aircraft & vivid smoke |
| `storm_vapor_stealth` | Heavy moody clouds, stealth RAM fighters, rainbow wingtip condensation (`preserve_dark_vapor=true`) |
| `hill_haze_takeoff` | Aircraft climbing/banking over hazy coastal mountains or trees |
| `tarmac_overcast_equip` | Static apron aircraft, wheels/nozzles/ladders, overcast tarmac documentary |
| `portrait_human` | Ground crew / pilots / portraits (skin-tone protected) |
| `golden_warm_ramp` | Late-afternoon golden hour ramp & backlit sun glow |

*(For heavily overcast overcast-sky solar sculpting, `--engine v8.4_solar` with `variant: D1|D2|D3` is also available.)*

**Safe Parameter Adjustment Ranges**:
- `crop`: `[x0, y0, x1, y1]` in `[0.0, 1.0]` (`null` for full frame; trim ~0.015–0.025 if uncropped pincushion corner clamp appears)
- `rot_deg`: `-7.5` to `+7.5` (horizon leveling / vertical plumb symmetry)
- `exp_mul`: `0.85` to `1.18`
- `temp`: `-0.020` (cooler) to `+0.025` (warmer)
- `tint`: `-0.015` (greener) to `+0.020` (more magenta)
- `dehaze_add`: `-0.18` to `+0.12` (reduce dehaze on backlit matte-gray aircraft to avoid Prussian cyan cast!)
- `vibrance_add`, `blue_sat_add`, `blue_lum_add`, `sh_lift_add`, `whites_add`, `blacks_add`: subtle `±0.08` deltas
- `yellow_smoke_clean`: `true` ONLY for brown/yellow upper-left haze artifacts on bright overcast skies
- `dust_spots`: `[[x_norm, y_norm, radius_norm], ...]` for flat-sky sensor dust removal

### Stage 4 — 16-bit GPU Render (JPG + Lossless 14-bit DNG + BA + Ledger)
```bash
airshow-pipeline render \
  --recipes /data/work/recipes.json \
  --output /data/output \
  --raw-dirs /data/input \
  --engine v10 \
  --style-mode high_open
# Add --sequential-io if reading from a mechanical HDD!
```

### Stage 5 — Quantitative Audit & 100% Visual QA Refix Loop
```bash
airshow-pipeline audit --output /data/output
```
1. Inspect `/data/output/QA/audit_report.json`: confirm `icc_3144b_ok == total`, `exif_srgb_ok == total`, `tw_clean_ok == total`, `dng_dir_files == total`.
2. Visually inspect EVERY `/data/output/QA/QA_Full_*.jpg` and `/data/output/QA/CA_Audit_2x_Proof.jpg`.
3. For any photo needing framing, rotation, shadow, or cast refinement, edit its entry in `recipes.json` and fast re-render ONLY those UIDs:
   ```bash
   airshow-pipeline render --recipes /data/work/recipes.json --output /data/output --only-uids UID1,UID2
   airshow-pipeline audit --output /data/output
   ```
4. Repeat until **100% PASS**.
