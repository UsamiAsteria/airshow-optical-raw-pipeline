---
name: china-military-bugle-art-direction
description: >-
  Empirical 100-photo China Military Bugle (@ChinaMilBugle / 中国军号) aircraft and military equipment art direction playbook derived from quantitative colorimetry and full-resolution visual audits of 99 official PLA Air Force, Navy, Army, and Airshow China photographs. Use when art-directing, grading, cropping, or quality-auditing military aviation, warship, armor, or airshow photography.
---

# China Military Bugle (`@ChinaMilBugle`) Aircraft & Equipment Art Direction Playbook

Empirically distilled from **100 official `@ChinaMilBugle` X posts** (99 verified photographs across Airshow China, PLAAF fighters/transports/helicopters, PLAN carrier *Fujian*, Type 055/075/054A warships, HQ-9/PCL-181 live-fire, and sea-launched rockets; excluding 1 non-photographic watercolor poster).

> **Core Philosophy**: Authoritative, zero-gimmick, optical military press realism. Clean neutral steel, honest weather and haze, zero HDR halos, material-true shadows, luminous highlight roll-off, and disciplined saturation where small real-world military insignia, afterburners, flags, and crew gear act as focal jewels.

---

## 1. The 8 Empirical Lighting & Grading Archetypes (`v8.0_Bugle100`)

Never force all photos into one brightness curve or one blue-sky / overcast template. Classify every frame independently into its true physical archetype before designing bespoke per-photo adjustments:

| # | Archetype | Real `@ChinaMilBugle` Reference Regime | Target Exposure & Sky Telemetry |
|---|---|---|---|
| 1 | `airy_blue_flight` | Daylight coastal/cloud-mix flight (Su-35S, Y-8Q, J-11BS, J-35 on *Fujian*, Z-10) | Sky **`H=208–216°`, `S=0.30–0.45`, `V=0.72–0.91`, `L=62–76`, `a∈[-3,+2]`**; `p01=0.14–0.23`, `p99=0.86–0.96`. Bright, transparent daylight blue — never heavy navy or purple. |
| 2 | `zenith_cobalt_flight` | Clear high-zenith blue sky with sunlit vapor/fighters (J-16D, J-16, J-15, Su-35S 4-ship) | Sky **`H=216–222°`, `S=0.46–0.62`, `L=35–54`, `a∈[+2,+7]`**. **Hard guard**: NEVER exceed `a>+8`, `S>0.65`, or clip sunlit wings (`clip_hi<=0.5%`). |
| 3 | `highkey_overcast_flight` | Bright uniform overcast for graphic silhouettes, contrails, colorful liveries, helicopters (J-20/J-35A Day 2, Su-35S, Z-20F, Mi-17) | Subject-priority metering (`metal L=38–45`); sky clean luminous neutral-cool pearl **`OvcL=82–94`, `p99=0.88–0.98`, `clip_hi<0.2%`, `S<=0.06`, `a∈[-2,+1]`, `b∈[-6,-1]`**. Zero gloomy gray mud; zero fake blue/amber gradients. |
| 4 | `storm_vapor_stealth` | Thick dark coastal overcast with 5th-gen stealth fighters + dense LERX/strake condensation cones & glowing afterburners | **Deliberately mid-key sky (`OvcL=55–74`, `p99=0.63–0.76`, `clip_hi=0.00%`, `S<=0.14`, `a∈[-2,0]`, `b∈[-9,-1]`)** with open stealth undersides (`p01=0.08–0.15`). Preserves 25–35% tonal headroom for amber/violet afterburners, gold canopies, cyan EOTS & vapor rims. |
| 5 | `hill_haze_takeoff` | Aircraft/equipment sharing the frame with coastal hills, ATC towers, distant trees, or sea haze (YY-20A takeoff, KQ-200, armor climbs) | **Honest atmosphere**: cap sky **`S<=0.22`**, let distant shadows float (`p01=0.12–0.28`), keep coastal foliage muted earthy olive (**`H=68–122°`, `S<=0.38–0.42`, `V=0.37–0.49`, `a≈-9, b≈+13`**). Ban heavy Dehaze over hills or heat shimmer. |
| 6 | `tarmac_overcast_equip` | Outdoor tarmac lineups, static aircraft/UAVs, warships at pier/sea, armored dynamic demos (J-35A 64061, J-20 pair, WZ-7, Type 055/075, KJ-600) | Clean bright overcast (`OvcL=78–91`), dead-neutral steel/concrete (`metal chroma<=7.5`), grounded tire/undercarriage blacks (`p01=0.03–0.10`), low crowd/concrete clarity (`fine_to_coarse<=0.30`). Let small red/orange/yellow/cyan accents pop cleanly. |
| 7 | `golden_fire_dusk` | Golden hour, twilight afterburners, night piers, rocket ignition, artillery/cannon live fire (Z-20F dusk, J-10C sunset AB, HQ-9, PCL-181, Lijian-1, Type 075 night) | Respect physical warm ambient & flash bounce light (NEVER strip sodium/sunset/muzzle warmth with global neutral WB); cap night floodlights at `p99<=0.80`; use **luminance-ratio flame shoulder** (`MagentaClip==0.00%`). |
| 8 | `portrait_human` | Ground crew, flight-line airmen, marshallers, pilots, deck directors (`调运`) | Natural protected skin tones, crisp eyes & insignia patches, airy shadow separation, zero gritty facial clarity. |

---

## 2. Iron Optical & Colorimetry Rules

### A. Material-Specific Shadow Floors (`p01`)
Stop applying a single shadow lift across all subjects:
- **True Deep Black Anchors (`p01 = 0.02–0.06`)**: Matte-black airframes (`Z-10`), recessed intakes, rubber tires, backlit ink-wash silhouettes, indoor dark floors, twilight ridges, and night harbor water. Rely on crisp specular edge highlights for separation rather than lifting blacks to milky gray.
- **Open Stealth / Tarmac Charcoal (`p01 = 0.08–0.15`)**: Overcast stealth bellies (`J-20A`, `J-35A`), armored vehicles, and static apron machinery.
- **Atmospheric Float (`p01 = 0.15–0.32`)**: Sunlit haze passes, humid coastal broadsides, and vapor-shrouded jets—do NOT stretch black points to `0.00` against misty distance.

### B. Zero-Green Stealth & Warship Neutrality + Jewel Accents
- **Stealth RAM Grays (`J-35A`, `J-20`, `WZ-7`)**: Strictly zero green drift (`Lab a* ∈ [0, +2]`). Airborne reads dead-neutral to cool (`b* ∈ [-5, -1]`); warm concrete bounce (`b* ∈ [+5, +9]`) belongs strictly to ground undersides.
- **Naval Warship Haze-Gray (`Type 055/075/054A`)**: Lighter, crisp cool architectural steel (`L_med = 52–62`, `a* ∈ [-6, +1]`, `b* ∈ [-8, -2]`, `chroma <= 8`).
- **Global Saturation Restraint**: Keep outdoor overcast/tarmac/naval median saturation low (`sat_p50 <= 0.14–0.20`) so genuine military focal sparks (**violet-magenta/amber afterburners, cyan EOTS, gold canopies, red FOD covers/ensigns, orange vests/towbars, yellow deck handlers**) pop cleanly without global Vibrance inflation.
- **Mixed Indoor Exhibition WB**: Anchor white balance to neutral overhead LEDs, white missiles, or signage—preserving intentional blue/violet stage uplights on lower fuselage chines without turning the hall yellow-green.

### C. Dual-Tone Condensation Vapor Physics
- **Never apply blanket whitening or Clarity to vapor masks.**
- Thin sunlit/grazing LERX ribbons glow luminous silver-white (`L ≈ 75–92`, `sat_hi <= 0.04`), whereas thick backlit/dorsal condensation sheets naturally **self-shadow darker than the overcast sky behind them (`L ≈ 40–55` vs `L = 65`)** like ink wash—preserving that dark tonal density is essential to realistic aerodynamic drama.

### D. Hue-Preserving Fire, Afterburner & Plume Roll-Off (`0.00%` Magenta Clip)
- Preserve `R:G:B` hue ratios across high-intensity exhausts:
  - Jet afterburners: retain **electric violet-magenta outer petals + cobalt/amber Mach shock diamonds** inside dark serrated nozzles.
  - Rockets & live-fire blasts: roll orange-gold coronas smoothly into a tiny (`<2%`) warm cream-white heart (`RGB ≈ 252, 241, 205`), NEVER clipping to chalk-white cutouts or magenta edges (`R>=250 & B>G+15` MUST equal `0.00%`).
  - Keep physical warm bounce light on adjacent steel, cab armor, and sea ripples intact.

### E. Texture-Adaptive Sharpness (`fine_to_coarse`) & Zero-Halo Discipline
- **Zero Step-Edge Halos**: Strict `5×5` overshoot clamping around high-contrast boundaries (fuselage/tailfin vs bright sky, whip antennas, prop blades, sunlit vs shadowed tarmac).
- **Modulate Sharpness by Scene Texture**:
  - Soft vapor/overcast stealth passes (`storm_vapor_stealth`, `highkey_overcast_flight`) & crowd-heavy tarmac scenes: **reduce acutance/micro-contrast ~35%** (`fine_to_coarse ≈ 0.20–0.35`), keeping mist and crowds silky with zero HDR crunch.
  - Dry sunlit close-ups (nozzles, rivets, serial stencils, ship masts): crisp optical fine detail (`fine_to_coarse ≈ 0.45–0.70`).
  - Retain `25–35%` subtle natural luminance grain in shadows—zero waxy plastic smearing.

### F. True-Clip Telemetry Hygiene
Always separate true white/black clipping from high-chroma light when diagnosing renders:
- **True White Blowout**: `min(R,G,B) >= 250` (not `max >= 254`, which misflags warm peach sunset skies).
- **True Black Crush**: `max(R,G,B) <= 2` (not `min <= 2`, which misflags deep olive-gold gunsmoke or rich cobalt skies).
- **Magenta Flame Clip**: `(R >= 250) & (B > G + 15)` (must be `0.00%`).

---

## 3. Four Evolved Power-Aesthetic Framing Archetypes (`力量美学`)

Default to native **`3:2`** (`~80%` of official output); use **`2:3` vertical** for steep climbs/twin-nozzle monumentality, **`16:9 / 2:1+` panorama** for multi-ship formations & warship broadsides, or **`4:3`** for bilateral belly climbs.

1. **Monumental Tight Power Fill (`65–90%` fill)**: Telephoto hero close-ups (`400–600mm`), vertical `2:3` steep climbs/nozzle sculptures, and intentional tail-cropped helicopter close-ups highlighting armed door gunners, cockpit crews, or missile pods.
2. **Minimalist High-Key Negative Space (`15–35%` fill)**: Graphic stealth silhouettes and contrails carving diagonally across bright luminous pearl sky (`65–85%` clean air).
3. **Trailing Vapor-Wake / Plume Allocation (`35–50%` behind subject)**: Shift nose forward when massive LERX vapor cones, multi-color smoke ribbons, or Mach-diamond afterburner wakes are the primary visual climax.
4. **Bilateral Cathedral Symmetry & Human-Scale Layering**: Exempt dead-center head-on/tail-on icons (e.g., head-on KJ-600 with deck director, Y-20 centerline echelon, Type 055 VLS bow, rocket liftoff) from the 60% nose-room rule; actively prize human/crowd/crew scale contrast, 3-plane foreground aperture framing, and authentic **rotor/prop motion disc blur + panning speed streaks**.
