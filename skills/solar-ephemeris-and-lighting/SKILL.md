---
name: solar-ephemeris-and-lighting
description: >-
  Physically grounded natural lighting and graduated-mask modeling based on NOAA solar ephemeris (latitude, longitude, date, EXIF timestamp) and venue compass geometry. Use when sculpting atmospheric sky gradients and directional light on overcast outdoor or aviation photography.
---

# Solar Ephemeris & Natural Graduated-Mask Lighting

Real photographers never paint random spotlights or contradictory light directions onto overcast skies. Every graduated light mask must obey real-world solar physics for the exact shoot location, date, time, and viewing orientation.

## 1. Compute Exact Solar Vector (NOAA Ephemeris)
Given venue `(latitude, longitude)`, date (`day-of-year`), UTC offset, and each frame's EXIF timestamp:
1. Compute solar declination $\delta$, equation of time $E_t$, and local true solar time.
2. Compute **Solar Elevation ($\alpha$)** above horizon and **Solar Azimuth ($Az_\odot$)** clockwise from true North (`0°=N, 90°=E, 180°=S, 270°=W`).
3. Determine venue spectator viewing azimuth $Az_{\text{view}}$ (verified against runway compass headings, landmarks, mountains, and existing shadow/highlight cues on faces and fuselages).
4. Derive relative light angle $\Delta Az = Az_\odot - Az_{\text{view}}$:
   - $\Delta Az \in (-150^\circ, -20^\circ)$: Light originates from **UPPER-LEFT** of frame.
   - $\Delta Az \in (+20^\circ, +150^\circ)$: Light originates from **UPPER-RIGHT** of frame.
   - Elevation $\alpha$ sets the vertical tilt of the graduated sunbreak (`~30–45°` winter afternoon produces a sweeping oblique diagonal shaft rather than overhead midday glare).

### Reference Case: Example Coastal Airfield (Winter Afternoon, 13:00–15:00 Local Time)
- Coordinates: `22.006°N, 113.376°E` (UTC+8), Runway `05/23` (`048° / 228°`).
- Main viewing line sits on the E/SE side facing **NW (`~315°`)** across the apron and runway toward Sanzao hills.
- **Winter Afternoon (13:00–15:00 Local Time) Solar Path**:
  - `13:00`: Elevation `44.1°`, Azimuth `193.2°` (SSW) -> Upper-Left / Rear-Left side light.
  - `13:30`: Elevation `42.0°`, Azimuth `202.3°` (SSW) -> Upper-Left side light.
  - `14:00`: Elevation `38.9°`, Azimuth `210.4°` (SW) -> Oblique Upper-Left along Runway 23 axis.
  - `14:30`: Elevation `35.0°`, Azimuth `217.6°` (SW) -> Lower, slightly warmer oblique Upper-Left light.
  - `15:00`: Elevation `30.5°`, Azimuth `223.8°` (SW) -> Low winter-afternoon cross/back-light from Left.
- **Morning Reference (`08:30–10:30 CST`)**: Azimuth `125°–148°` (SE, directly behind NW-facing viewer) -> soft front/overhead-right diffuse light.

## 2. Three Approved Lightroom-Style Graduated Mask Archetypes
All lighting uses **wide planar linear gradients intersected with smooth luminance-range sky masks**—never small oval radial spotlights and never hard binary cutouts:
- **D1 — Cool Silver-Blue Diagonal Sunbreak**: Airy luminous silver daylight entering along the true solar diagonal, transitioning smoothly into deep aerospace steel-blue on the opposite sky quadrant. Best for crisp stealth passes, afterburners, and clean high-speed fighter close-ups.
- **D2 — Storm-Break Warm Golden Light Shaft + Deep Steel Blue**: Delicate, atmospheric winter-afternoon warm cloud-break glow along the true solar vector against cool deep Nordic steel-blue storm sky. Best for dramatic vapor/LERX arcs, heavy tankers/transports in cloud, and atmospheric wide flight scenes.
- **D3 — Classic Graduated ND Zenith-to-Horizon**: Deep steel-cobalt zenith smoothly lifting to luminous cool misty horizon, subtly tilted toward the real solar side. Best for static flight-line aircraft with hills/horizon backdrops and environmental portraits.

## 3. Absolute Lighting Quality Guardrails
- **ZERO oval/circular halo spotlights** around aircraft.
- **ZERO binary mask vitiligo** (mottled white/blue patches on stealth noses, tails, or canopy frames).
- **ZERO glowing edge halos** around thin objects (refueling hoses, pitot tubes, antennas, mountain ridges).
- Protect human skin tones strictly from heavy blue or yellow sky tint casts (`skin_w` protection).
