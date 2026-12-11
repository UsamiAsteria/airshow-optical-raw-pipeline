import os
import sys
import math
import time
import numpy as np
import cv2
try:
    import bm3d
except Exception:
    bm3d = None
from PIL import Image

from . import airshow_engine as ae
lab16 = None  # Legacy CPU path unused in GPU pipeline


# ==============================================================================
# 1. GENERALIZED NOAA SOLAR EPHEMERIS CALCULATOR (PARSES EXIF DATE & TIME)
# ==============================================================================
def compute_solar_position(datetime_str, lat_deg=22.0, lon_deg=113.4, tz_hours=8.0, doy=None):
    """
    Compute solar elevation (deg) and azimuth (deg CW from North) from EXIF YYYY:MM:DD HH:MM:SS.
    Automatically derives day-of-year (doy) from EXIF date when available.
    """
    import datetime as _dt
    hh = 13.75
    if doy is None:
        doy = 172
    if datetime_str and len(datetime_str) >= 19:
        try:
            s = datetime_str.strip()
            d_part, t_part = s.split(" ")[:2]
            yr, mo, dy = [int(x) for x in d_part.replace("-", ":").split(":")[:3]]
            doy = _dt.date(yr, mo, dy).timetuple().tm_yday
            parts = t_part.split(":")
            hh = int(parts[0]) + int(parts[1]) / 60.0 + int(parts[2]) / 3600.0
        except Exception:
            pass

    lat = math.radians(lat_deg)
    gamma = 2.0 * math.pi / 365.0 * (doy - 1)
    eqtime = 229.18 * (
        0.000075
        + 0.001868 * math.cos(gamma)
        - 0.032077 * math.sin(gamma)
        - 0.014615 * math.cos(2 * gamma)
        - 0.040849 * math.sin(2 * gamma)
    )
    decl = (
        0.006918
        - 0.399912 * math.cos(gamma)
        + 0.070257 * math.sin(gamma)
        - 0.006758 * math.cos(2 * gamma)
        + 0.000907 * math.sin(2 * gamma)
        - 0.002697 * math.cos(3 * gamma)
        + 0.001480 * math.sin(3 * gamma)
    )
    tst = hh * 60.0 + eqtime + 4.0 * lon_deg - 60.0 * tz_hours
    ha = math.radians(tst / 4.0 - 180.0)
    cos_z = max(-1.0, min(1.0, math.sin(lat) * math.sin(decl) + math.cos(lat) * math.cos(decl) * math.cos(ha)))
    zen = math.acos(cos_z)
    elev = 90.0 - math.degrees(zen)
    sin_z = max(1e-6, math.sin(zen))
    cos_az = max(-1.0, min(1.0, (math.sin(decl) - math.sin(lat) * math.cos(zen)) / (math.cos(lat) * sin_z)))
    az = math.degrees(math.acos(cos_az))
    if ha > 0:
        az = 360.0 - az
    return elev, az, hh


def derive_solar_lighting_params(datetime_str, viewer_az_deg=315.0, sun_side_override=None):
    """
    Translate NOAA solar ephemeris into physically grounded graduated-mask parameters
    relative to viewer compass azimuth (viewer_az_deg).
    """
    elev, az, hh = compute_solar_position(datetime_str)
    # Relative azimuth in [-180, +180]: negative = sun to LEFT of viewer, positive = sun to RIGHT
    rel_az = ((az - viewer_az_deg + 180.0) % 360.0) - 180.0
    if sun_side_override in ("left", "right"):
        sun_side = sun_side_override
    else:
        sun_side = "left" if rel_az < 0.0 else "right"

    # Oblique factor: 0.0 at high noon (elev>=48), 1.0 at low winter sun (elev<=28)
    oblique = float(np.clip((48.0 - elev) / 20.0, 0.0, 1.0))
    # Horizontal vs vertical gradient weights driven directly by real solar elevation angle!
    # Higher sun (13:00, 44 deg) -> slightly steeper top-down angle; lower sun (14:30+, 35 deg) -> wider horizontal sweep
    wx = 0.62 + 0.12 * oblique
    wy = 0.56 - 0.10 * oblique
    return {
        "sun_side": sun_side,
        "elev_deg": elev,
        "az_deg": az,
        "rel_az_deg": rel_az,
        "oblique": oblique,
        "wx": wx,
        "wy": wy,
        "hour": hh,
    }


# ==============================================================================
# 2. SILKY DETAIL-PRESERVING STATIC / PORTRAIT BM3D (ZERO COARSE BLUR, ZERO AI)
# ==============================================================================
def denoise_static_silky(srgb_raw, iso=800):
    """
    Ultra-clean light BM3D luminance denoising + edge-guided chroma denoising for static aircraft
    and human portraits. ZERO half-res coarse bilateral smearing -> preserves tack-sharp eyes,
    insignia stitching, rivets, and creamy telephoto bokeh!
    """
    H, W = srgb_raw.shape[:2]
    ycrcb = cv2.cvtColor(np.clip(srgb_raw, 0, 1).astype(np.float32), cv2.COLOR_RGB2YCrCb)
    Y, Cr, Cb = ycrcb[:, :, 0], ycrcb[:, :, 1], ycrcb[:, :, 2]

    est_sig = ae.estimate_noise_sigma(Y)
    sig_y = float(np.clip(max(est_sig * 0.95, 0.0035 + 0.0045 * min(iso, 3200) / 1600.0), 0.004, 0.0125))
    prof = bm3d.BM3DProfileLC()
    prof.nf = 16

    # Tile cleanly into overlapping blocks so 4800px masters run fast and seamlessly
    tile_max = 2200
    ov = 64
    if H <= tile_max and W <= tile_max:
        Y_dn = bm3d.bm3d(Y, sigma_psd=sig_y, profile=prof, stage_arg=bm3d.BM3DStages.HARD_THRESHOLDING).astype(np.float32)
    else:
        ny = max(1, math.ceil((H - ov) / (tile_max - ov)))
        nx = max(1, math.ceil((W - ov) / (tile_max - ov)))
        ys = np.linspace(0, max(0, H - tile_max), ny, dtype=int) if ny > 1 else [0]
        xs = np.linspace(0, max(0, W - tile_max), nx, dtype=int) if nx > 1 else [0]
        # Compute exact tile boundaries covering full H, W with overlap
        y_edges = [int(round(i * H / ny)) for i in range(ny + 1)]
        x_edges = [int(round(i * W / nx)) for i in range(nx + 1)]
        Y_dn = np.zeros_like(Y)
        wacc = np.zeros_like(Y)
        for iy in range(ny):
            y0 = max(0, y_edges[iy] - (ov if iy > 0 else 0))
            y1 = min(H, y_edges[iy + 1] + (ov if iy < ny - 1 else 0))
            for ix in range(nx):
                x0 = max(0, x_edges[ix] - (ov if ix > 0 else 0))
                x1 = min(W, x_edges[ix + 1] + (ov if ix < nx - 1 else 0))
                tdn = bm3d.bm3d(Y[y0:y1, x0:x1], sigma_psd=sig_y, profile=prof, stage_arg=bm3d.BM3DStages.HARD_THRESHOLDING).astype(np.float32)
                th, tw = tdn.shape
                wy = np.ones(th, dtype=np.float32)
                wx = np.ones(tw, dtype=np.float32)
                f = min(ov * 2, th // 3, tw // 3)
                if f > 2:
                    if iy > 0: wy[:f] = np.linspace(0, 1, f, dtype=np.float32)
                    if iy < ny - 1: wy[-f:] = np.linspace(1, 0, f, dtype=np.float32)
                    if ix > 0: wx[:f] = np.linspace(0, 1, f, dtype=np.float32)
                    if ix < nx - 1: wx[-f:] = np.linspace(1, 0, f, dtype=np.float32)
                ww = np.outer(wy, wx)
                Y_dn[y0:y1, x0:x1] += tdn * ww
                wacc[y0:y1, x0:x1] += ww
        Y_dn = Y_dn / np.maximum(wacc, 1e-6)

    # Edge-preserving chroma denoise (zero color bleed on red stars / skin / orange ladders!)
    Cr_s = cv2.bilateralFilter(cv2.resize(Cr, (W // 2, H // 2), interpolation=cv2.INTER_AREA), 9, 0.040, 8)
    Cb_s = cv2.bilateralFilter(cv2.resize(Cb, (W // 2, H // 2), interpolation=cv2.INTER_AREA), 9, 0.040, 8)
    Cr_dn = ae.guided_filter(Y_dn, cv2.resize(Cr_s, (W, H), interpolation=cv2.INTER_LINEAR), radius=5, eps=0.002, subsample=2)
    Cb_dn = ae.guided_filter(Y_dn, cv2.resize(Cb_s, (W, H), interpolation=cv2.INTER_LINEAR), radius=5, eps=0.002, subsample=2)
    return np.clip(cv2.cvtColor(np.stack([np.clip(Y_dn, 0, 1), Cr_dn, Cb_dn], axis=2), cv2.COLOR_YCrCb2RGB), 0.0, 1.0)


# ==============================================================================
# 3. SINGLE-PASS 16-BIT MASTER PREPARATION (MAX QUALITY 4400-4800PX, ZERO AI)
# ==============================================================================
def prepare_16bit_master_hq(
    arw_path,
    mode="flight",
    custom_crop=None,
    has_drogues=False,
    style_crop="default",
    max_long_edge_flight=4200,
    max_long_edge_static=4800,
):
    """
    Decode Sony 14-bit ARW -> exact lens correction (0x7032/35/37) -> flat-sky dust heal
    -> native EXIF orientation -> secondary crop -> single-pass 16-bit light BM3D + classical RL (flight)
    or silky BM3D (static/portrait). 100% deterministic optical math, ZERO AI.
    """
    lin, meta = ae.decode_and_lens_correct_arw(arw_path)

    # Save a quick sRGB "Before (RAW Neutral)" preview thumbnail for Before/After comparison BEFORE cropping?
    # Better: crop first so Before and After match geometry 1:1!
    if custom_crop is not None:
        H0, W0 = lin.shape[:2]
        x0 = max(0, min(W0 - 64, int(round(W0 * custom_crop[0]))))
        y0 = max(0, min(H0 - 64, int(round(H0 * custom_crop[1]))))
        x1 = max(x0 + 64, min(W0, int(round(W0 * custom_crop[2]))))
        y1 = max(y0 + 64, min(H0, int(round(H0 * custom_crop[3]))))
        lin = lin[y0:y1, x0:x1]

    if mode == "flight":
        sky_med = float(np.percentile(lin[:, :, 1], 78))
        if sky_med > 0.015:
            g = float(np.clip(0.46 / sky_med, 0.35, 8.5))
            p995 = float(np.percentile(lin, 99.6))
            if p995 * g > 1.12:
                g = max(1.0, 1.12 / max(p995, 0.02))
            lin = np.clip(lin * g, 0.0, 1.0)
        init_srgb = ae.linear_to_srgb(lin)
        bbox0, _ = ae.find_aircraft_bbox(init_srgb)
        if custom_crop is None:
            lin, _, _ = ae.smart_recompose_flight(
                lin, bbox0, style=style_crop, has_drogues=has_drogues, target_out_w=max_long_edge_flight
            )
        else:
            cur_long = max(lin.shape[:2])
            if cur_long > max_long_edge_flight:
                sc = max_long_edge_flight / cur_long
                lin = cv2.resize(lin, (int(round(lin.shape[1] * sc)), int(round(lin.shape[0] * sc))), interpolation=cv2.INTER_AREA)
            elif cur_long < 3200:
                # Deterministic Lanczos4 optical upscaling up to 1.45x max (ZERO AI)
                sc = min(1.45, 3400.0 / cur_long)
                lin = cv2.resize(lin, (int(round(lin.shape[1] * sc)), int(round(lin.shape[0] * sc))), interpolation=cv2.INTER_LANCZOS4)

        raw_before_u8 = np.clip(ae.linear_to_srgb(lin) * 255.0 + 0.5, 0, 255).astype(np.uint8)
        srgb_raw = ae.linear_to_srgb(lin)
        bbox, _ = ae.find_aircraft_bbox(srgb_raw)
        srgb_dn = lab16.denoise_and_deconvolve_flight(srgb_raw, iso=meta["iso"], bbox=bbox)
        srgb_dn = ae.suppress_purple_green_fringing(srgb_dn, strength=0.55)
        lin_dn = ae.srgb_to_linear(srgb_dn)

        # Mild physical atmospheric haze removal in linear light (protects aircraft tonal gradation!)
        A_lin = np.array([float(np.percentile(lin_dn[:, :, c], 78)) for c in range(3)], dtype=np.float32)
        A_y = float(0.299 * A_lin[0] + 0.587 * A_lin[1] + 0.114 * A_lin[2])
        bx0, by0, bx1, by1 = bbox
        roi = lin_dn[by0:by1, bx0:bx1]
        ry = 0.299 * roi[:, :, 0] + 0.587 * roi[:, :, 1] + 0.114 * roi[:, :, 2]
        dp = ry[ry < A_y * 0.88]
        if len(dp) > 200:
            p03 = float(np.percentile(dp, 3))
            t_eff = float(np.clip(1.0 - max(0.0, p03 - 0.025) / max(A_y, 0.15), 0.42, 0.90))
        else:
            t_eff = 0.84
        lin_clean = np.clip(A_lin[None, None, :] + (lin_dn - A_lin[None, None, :]) / t_eff, 0.0, 1.8)
        wb_n = np.clip(float(A_lin.mean()) / np.maximum(A_lin, 0.05), 0.88, 1.14).astype(np.float32)
        lin_clean = np.clip(lin_clean * wb_n[None, None, :], 0.0, 1.6)
        lin_clean = lin_clean / (1.0 + 0.28 * np.maximum(0.0, lin_clean - 0.72))
        return np.clip(lin_clean, 0.0, 1.0), meta, raw_before_u8
    else:
        # Static aircraft / human documentary / vertical portrait / mechanical macro
        cur_long = max(lin.shape[:2])
        if cur_long > max_long_edge_static:
            sc = max_long_edge_static / cur_long
            lin = cv2.resize(lin, (int(round(lin.shape[1] * sc)), int(round(lin.shape[0] * sc))), interpolation=cv2.INTER_AREA)

        raw_before_u8 = np.clip(ae.linear_to_srgb(np.clip(lin * 1.15, 0, 1)) * 255.0 + 0.5, 0, 255).astype(np.uint8)
        ly = 0.299 * lin[:, :, 0] + 0.587 * lin[:, :, 1] + 0.114 * lin[:, :, 2]
        p50, p98 = float(np.percentile(ly, 50)), float(np.percentile(ly, 98.5))
        g = float(np.clip(0.20 / max(p50, 0.03), 0.58, 2.15))
        if p98 * g > 0.76:
            g = min(g, 0.76 / max(p98, 0.1))
        lin = np.clip(lin * g, 0.0, 1.2)
        lin = lin / (1.0 + 0.25 * np.maximum(0.0, lin - 0.70))
        srgb_raw = ae.linear_to_srgb(lin)
        srgb_dn = denoise_static_silky(srgb_raw, iso=meta["iso"])
        srgb_dn = ae.suppress_purple_green_fringing(srgb_dn, strength=0.45)
        return ae.srgb_to_linear(srgb_dn), meta, raw_before_u8


# ==============================================================================
# 4. STYLE D ('STORMFRONT STEEL ARMOR') + Solar Ephemeris GRADUATED LIGHT
# ==============================================================================
def render_solar_style_D(
    lin_clean,
    meta,
    mode="flight",            # "flight" | "static" | "portrait" | "indoor"
    variant="D1",             # "D1" | "D2" | "D3"
    sun_side_override=None,   # None = compute strictly from Solar Ephemeris solar ephemeris!
    has_afterburner=False,
    seed=42,
):
    """
    User-approved Style D ('Stormfront Steel Armor') driven by real-world Solar Ephemeris
    13:00-15:00 NOAA Solar Ephemeris + Lightroom Graduated Linear Masks (ZERO ovals, ZERO AI).
    """
    H, W = lin_clean.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    xn = xx / max(W - 1, 1)
    yn = yy / max(H - 1, 1)

    sol = derive_solar_lighting_params(meta.get("datetime", ""), viewer_az_deg=315.0, sun_side_override=sun_side_override)
    xs = xn if sol["sun_side"] == "left" else (1.0 - xn)
    wx, wy = sol["wx"], sol["wy"]
    oblique = sol["oblique"]

    # 1) Linear Camera Calibration (Style D Steel-Cobalt primaries + warm fiery reds/oranges) + Halation
    if mode == "indoor":
        cal = (+0.16, +0.04, -0.14, +0.12)
        wb_rgb = (0.98, 0.99, 1.01)
    elif mode == "portrait":
        cal = (+0.26, +0.05, -0.26, +0.18)
        wb_rgb = (0.96, 0.98, 1.02)
    else:
        cal = (+0.34, +0.06, -0.34, +0.24) if variant != "D2" else (+0.38, +0.06, -0.36, +0.24)
        wb_rgb = (0.86, 0.93, 1.04) if mode == "flight" else (0.94, 0.97, 1.02)

    lin = np.clip(np.einsum("ij,hwj->hwi", lab16._cal_mat(*cal), lin_clean), 0.0, 1.5)
    lin = np.clip(lin * np.array(wb_rgb, dtype=np.float32)[None, None, :], 0.0, 1.45)
    lin = lab16._apply_halation(
        lin,
        warm_amt=(0.88 if has_afterburner else (0.20 if mode == "portrait" else 0.30)),
        white_amt=(0.18 if has_afterburner else 0.09),
    )
    srgb = ae.linear_to_srgb(np.clip(lin, 0.0, 1.0))

    # 2) CIE LAB Single-Pass Tonal & Micro-Contrast Sculpting
    lab = cv2.cvtColor(srgb, cv2.COLOR_RGB2LAB)
    L = lab[:, :, 0] / 100.0
    a_c, b_c = lab[:, :, 1], lab[:, :, 2]
    chroma = np.hypot(a_c, b_c)

    if mode in ("static", "portrait", "indoor"):
        hue = np.arctan2(b_c, a_c)
        skin_w = (
            np.exp(-((hue - 0.82) / 0.36) ** 2)
            * np.clip((chroma - 4.5) / 8.5, 0.0, 1.0)
            * np.clip(1.0 - (chroma - 30.0) / 18.0, 0.0, 1.0)
        )
        p01, p99 = float(np.percentile(L, 0.6)), float(np.percentile(L, 99.4))
        bl = max(0.0, p01 - 0.022) * 0.65
        L = np.clip((L - bl) / max(p99 - bl, 0.60), 0.0, 0.955)
    else:
        skin_w = np.zeros_like(L)

    if mode == "flight":
        L = lab16._edge_preserving_metallic_detail(
            L, W, sh_lift=0.25, dodge=0.17, clarity=0.062, texture=0.046, acutance=0.38, skin_w=skin_w
        )
    elif mode == "portrait":
        # Medium-format silky clarity: tack-sharp eyes & badges, creamy skin & bokeh!
        L = lab16._edge_preserving_metallic_detail(
            L, W, sh_lift=0.17, dodge=0.09, clarity=0.024, texture=0.018, acutance=0.14, skin_w=skin_w
        )
    else:
        L = lab16._edge_preserving_metallic_detail(
            L, W, sh_lift=0.18, dodge=0.12, clarity=0.032, texture=0.022, acutance=0.16, skin_w=skin_w
        )

    # 3) Smooth Luminance-Range Sky Mask & Solar-Aware Lightroom Graduated Linear Masks
    warm_em = np.clip((a_c - 5.0) / 12.0, 0.0, 1.0) * np.clip((b_c - 3.0) / 12.0, 0.0, 1.0)
    if mode == "flight":
        sky_luma_m = np.clip((L - 0.50) / 0.24, 0.0, 1.0) * (1.0 - warm_em)
    elif mode == "static":
        L_smooth = ae.guided_filter(L, L, radius=max(20, int(W * 0.015)), eps=0.020, subsample=2)
        sky_luma_m = (
            np.clip((L_smooth - 0.64) / 0.20, 0.0, 1.0)
            * np.clip(1.0 - (chroma - 12.0) / 14.0, 0.0, 1.0)
            * (1.0 - skin_w)
            * (1.0 - warm_em)
        )
    elif mode == "portrait":
        # Ultra-gentle atmospheric directional light kiss on bright background bokeh only (protects face & navy uniform!)
        L_smooth = ae.guided_filter(L, L, radius=max(24, int(W * 0.018)), eps=0.025, subsample=2)
        sky_luma_m = np.clip((L_smooth - 0.68) / 0.22, 0.0, 1.0) * np.clip(1.0 - (chroma - 14.0) / 16.0, 0.0, 1.0) * (1.0 - skin_w)
    else:
        sky_luma_m = np.zeros_like(L)

    a_sky = np.zeros_like(L)
    b_sky = np.zeros_like(L)

    if mode == "indoor":
        # Subtle directional editorial lighting gradient without sky blue shift
        sun_lin = np.clip(1.0 - (0.65 * xs + 0.55 * yn), 0.0, 1.0) ** 1.5
        L = np.clip(L + 0.045 * sun_lin, 0.0, 0.98)
    elif mode == "portrait":
        # Real Solar Ephemeris upper-left gentle natural key-light modeling on portrait + cool steel depth on right!
        sun_lin = np.clip(1.0 - (wx * xs + wy * yn), 0.0, 1.0) ** 1.55
        opp_lin = np.clip(0.62 * xs + 0.45 * (1.0 - yn) - 0.14, 0.0, 1.0) ** 1.40
        L = np.clip(L + 0.060 * sun_lin * (0.45 + 0.55 * sky_luma_m) - 0.075 * opp_lin * (0.30 + 0.70 * sky_luma_m), 0.0, 0.985)
        b_sky = (+2.0 * sun_lin * (1.0 - 0.80 * skin_w) - 6.5 * opp_lin * sky_luma_m)
        a_sky = (+0.3 * sun_lin * (1.0 - 0.80 * skin_w) - 0.9 * opp_lin * sky_luma_m)
    elif variant == "D1":
        # D1: COOL SILVER-BLUE DIAGONAL SUNBREAK (angled by real Solar Ephemeris solar elevation!)
        sun_lin = np.clip(1.0 - (wx * xs + wy * yn), 0.0, 1.0) ** 1.45
        opp_lin = np.clip(0.62 * xs + 0.48 * (1.0 - yn) - 0.15, 0.0, 1.0) ** 1.35
        zen_lin = np.clip(1.0 - yn / 0.72, 0.0, 1.0) ** 1.35

        L = np.clip(L + 0.11 * sun_lin * (0.35 + 0.65 * sky_luma_m) - 0.13 * opp_lin * sky_luma_m - 0.04 * zen_lin * sky_luma_m, 0.0, 0.985)
        b_sky = (+2.8 * sun_lin - 11.5 * opp_lin - 8.5 * zen_lin) * sky_luma_m
        a_sky = (-0.2 * sun_lin - 1.6 * opp_lin - 1.2 * zen_lin) * sky_luma_m
    elif variant == "D2":
        # D2: DEEP STEEL-BLUE SKY + DELICATE WARM-GOLD DIAGONAL CLOUD-BREAK SHAFT (oblique winter afternoon sun!)
        sun_lin = np.clip(1.0 - (wx * xs + wy * yn), 0.0, 1.0) ** 1.55
        beam_axis = np.abs((wy * yn - (wx - 0.18) * xs) - 0.02)
        beam_w = np.exp(-((beam_axis / 0.38) ** 2)) * np.clip(1.0 - (0.55 * xs + 0.45 * yn), 0.0, 1.0)
        sun_shaft = np.clip(0.65 * sun_lin + 0.50 * beam_w, 0.0, 1.0)
        opp_lin = np.clip(0.65 * xs + 0.45 * (1.0 - yn) - 0.10, 0.0, 1.0) ** 1.30
        zen_lin = np.clip(1.0 - yn / 0.75, 0.0, 1.0) ** 1.35

        # Subtle elevation warmth modulation: 14:20 (36 deg) slightly warmer than 13:15 (43 deg)
        w_scale = 0.92 + 0.16 * oblique
        L = np.clip(L + 0.13 * sun_shaft * (0.38 + 0.62 * sky_luma_m) - 0.15 * opp_lin * sky_luma_m - 0.05 * zen_lin * sky_luma_m, 0.0, 0.985)
        b_sky = (+12.0 * w_scale * sun_shaft * (0.28 + 0.72 * sky_luma_m) - 12.5 * opp_lin * sky_luma_m - 7.0 * zen_lin * sky_luma_m) * (1.0 - 0.72 * skin_w)
        a_sky = (+2.2 * w_scale * sun_shaft * (0.25 + 0.75 * sky_luma_m) - 1.6 * opp_lin * sky_luma_m - 1.0 * zen_lin * sky_luma_m) * (1.0 - 0.72 * skin_w)
    else:  # D3
        # D3: CLASSIC GRADUATED ND ZENITH-TO-HORIZON SKY (subtly tilted toward real Solar Ephemeris side!)
        tilt_y = np.clip(yn + 0.14 * (xs - 0.5), 0.0, 1.0)
        zen_nd = np.clip(1.0 - tilt_y / 0.68, 0.0, 1.0) ** 1.35
        hor_glow = np.exp(-((tilt_y - 0.78) / 0.28) ** 2)

        L = np.clip(L - 0.16 * zen_nd * sky_luma_m + 0.09 * hor_glow * (0.25 + 0.75 * sky_luma_m), 0.0, 0.985)
        b_sky = (-14.5 * zen_nd + 2.2 * hor_glow) * sky_luma_m
        a_sky = (-1.8 * zen_nd + 0.2 * hor_glow) * sky_luma_m

    # Grounded tarmac linear gradient for static ground shots (does not darken portrait subjects!)
    if mode == "static":
        bot_nd = np.clip((yn - 0.68) / 0.32, 0.0, 1.0) ** 1.5
        L = np.clip(L * (1.0 - 0.08 * bot_nd), 0.0, 0.985)

    # 4) Global Film S-Curve + Velvety Shadow Floor + Whisper Corner Grounding
    sc_amp = 0.040 if mode == "flight" else (0.026 if mode == "portrait" else 0.032)
    L = np.clip(L - sc_amp * np.sin(2.0 * np.pi * L), 0.0, 1.0)
    toe, shd = (0.010, 0.978) if mode == "flight" else (0.014, 0.976)
    L = toe + (shd - toe) * L
    rf = np.hypot((xx - W * 0.5) / (W * 0.70), (yy - H * 0.5) / (H * 0.70))
    vig_k = 0.055 if mode == "flight" else 0.048
    L = np.clip(L * np.clip(1.0 - vig_k * (rf ** 2.6), 0.88, 1.0), toe, 0.99)

    # 5) Subtractive HSL Harmony + 3-Way Style D Steel Color Grading + Sky Gradient Tint
    hue_ang = np.arctan2(b_c, a_c)
    is_warm = np.exp(-((hue_ang - 0.65) / 0.68) ** 2) * np.clip((chroma - 4.0) / 10.0, 0.0, 1.0)
    is_cool = np.clip((-b_c - 3.0) / 14.0, 0.0, 1.0)
    is_grn = np.exp(-((hue_ang - 2.15) / 0.55) ** 2) * np.clip((chroma - 5.0) / 12.0, 0.0, 1.0)
    base_sat = 1.04 if mode == "portrait" else 1.06
    smul = (
        base_sat
        * (1.0 + 0.25 * is_warm * (1.0 - 0.72 * skin_w))
        * (1.0 + 0.08 * is_cool)
        * (1.0 - 0.22 * is_grn)
    )
    a_c = a_c * smul
    b_c = b_c * smul

    sh_w = (np.clip((0.36 - L) / 0.32, 0.0, 1.0) ** 1.4) * (1.0 - 0.86 * skin_w)
    sh_b_shift = -3.2 if mode == "portrait" else -4.8
    sh_a_shift = -1.0 if mode == "portrait" else -1.5
    a_c = np.clip(a_c + sh_a_shift * sh_w + a_sky, -127, 127)
    b_c = np.clip(b_c + sh_b_shift * sh_w + b_sky, -127, 127)

    # Unclipped fiery afterburner glow preservation
    if has_afterburner:
        ab_w = np.exp(-((hue_ang - 0.68) / 0.55) ** 2) * np.clip((chroma - 5.0) / 10.0, 0.0, 1.0)
        a_c = np.clip(a_c * (1.0 + 0.45 * ab_w), -127, 127)
        b_c = np.clip(b_c * (1.0 + 0.45 * ab_w), -127, 127)
        L = np.clip(L - 0.045 * ab_w * np.clip((L - 0.56) / 0.38, 0.0, 1.0), 0.0, 1.0)

    if mode in ("static", "portrait"):
        L = np.clip(L + (0.024 if mode == "portrait" else 0.018) * skin_w, 0.0, 0.97)

    L = lab16._organic_grain(L, 0.0040 if mode == "flight" else 0.0034, seed)
    lab[:, :, 0] = L * 100.0
    lab[:, :, 1] = a_c
    lab[:, :, 2] = b_c
    rgb = np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0.0, 1.0)
    rng_d = np.random.default_rng(seed + 321)
    dith = rng_d.uniform(-0.45 / 255.0, 0.45 / 255.0, size=rgb.shape).astype(np.float32)
    out_u8 = np.clip((rgb + dith) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return out_u8, sol


_SRGB_ICC_BYTES = None

def get_srgb_icc_bytes():
    """Load official Windows sRGB IEC61966-2.1 ICC profile (fallback to PIL ImageCms sRGB)."""
    global _SRGB_ICC_BYTES
    if _SRGB_ICC_BYTES is not None:
        return _SRGB_ICC_BYTES
    bundled_icc = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "sRGB_IEC61966-2.1.icc")
    sys_icm = r"C:\Windows\System32\spool\drivers\color\sRGB Color Space Profile.icm"
    for cand in (bundled_icc, sys_icm):
        if os.path.exists(cand):
            with open(cand, "rb") as f:
                _SRGB_ICC_BYTES = f.read()
            return _SRGB_ICC_BYTES
    else:
        from PIL import ImageCms
        _SRGB_ICC_BYTES = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    return _SRGB_ICC_BYTES


def save_jpg_with_exif(rgb_u8, out_path, meta, quality=100):
    """Save maximum-quality 4:4:4 sRGB JPEG with official sRGB IEC61966-2.1 ICC profile & proper EXIF SubIFD."""
    im = Image.fromarray(rgb_u8, mode="RGB")
    exif = Image.Exif()
    exif[271] = meta.get("make") or "SONY"
    exif[272] = meta.get("model") or "ILCE-7RM6"
    exif[274] = 1  # Already rotated upright
    exif[305] = "Airshow Optical RAW Pipeline v10 (16-bit sRGB ICC, 3-Layer CA-Fix, Zero AI)"
    if meta.get("datetime"):
        exif[306] = meta["datetime"]

    # Properly populate Exif SubIFD (0x8769) including ColorSpace = 1 (sRGB)
    exif_ifd = exif.get_ifd(0x8769)
    exif_ifd[0xA001] = 1  # Exif ColorSpace = 1 (sRGB)
    if meta.get("datetime"):
        exif_ifd[36867] = meta["datetime"]
        exif_ifd[36868] = meta["datetime"]
    if meta.get("iso"):
        exif_ifd[34855] = int(meta["iso"])
    if meta.get("focal_mm"):
        exif_ifd[37386] = (int(round(meta["focal_mm"] * 10)), 10)
    if meta.get("aperture"):
        exif_ifd[33437] = (int(round(meta["aperture"] * 10)), 10)
    if meta.get("shutter") and meta["shutter"] > 0:
        if meta["shutter"] < 1.0:
            exif_ifd[33434] = (1, max(1, int(round(1.0 / meta["shutter"]))))
        else:
            exif_ifd[33434] = (int(round(meta["shutter"] * 10)), 10)
    if meta.get("lens"):
        exif_ifd[42036] = meta["lens"]

    im.save(
        out_path,
        format="JPEG",
        quality=quality,
        subsampling=0,
        icc_profile=get_srgb_icc_bytes(),
        exif=exif.tobytes(),
    )
