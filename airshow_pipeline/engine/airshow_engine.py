import os
import sys
import math
import struct
import json
import time
import numpy as np
import cv2
import rawpy
try:
    import bm3d
except Exception:
    bm3d = None

# ==============================================================================
# 0. DETERMINISTIC EDGE-PRESERVING GUIDED FILTER (ZERO HALOS, ZERO AI GENERATION)
# ==============================================================================
def guided_filter(guide, src, radius=16, eps=1e-3, subsample=1):
    """Fast O(N) He et al. Guided Image Filter — purely mathematical, edge-preserving, zero halos."""
    H, W = guide.shape[:2]
    if subsample > 1 and min(H, W) > subsample * 40:
        gs = cv2.resize(guide, (W // subsample, H // subsample), interpolation=cv2.INTER_AREA)
        ps = cv2.resize(src, (W // subsample, H // subsample), interpolation=cv2.INTER_AREA)
        r = max(2, radius // subsample)
    else:
        gs, ps, r = guide, src, max(2, radius)

    ksize = (2 * r + 1, 2 * r + 1)
    mean_I = cv2.boxFilter(gs, cv2.CV_32F, ksize)
    mean_p = cv2.boxFilter(ps, cv2.CV_32F, ksize)
    corr_I = cv2.boxFilter(gs * gs, cv2.CV_32F, ksize)
    corr_Ip = cv2.boxFilter(gs * ps, cv2.CV_32F, ksize)

    var_I = np.maximum(corr_I - mean_I * mean_I, 0.0)
    cov_Ip = corr_Ip - mean_I * mean_p
    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I

    mean_a = cv2.boxFilter(a, cv2.CV_32F, ksize)
    mean_b = cv2.boxFilter(b, cv2.CV_32F, ksize)

    if subsample > 1 and min(H, W) > subsample * 40:
        mean_a = cv2.resize(mean_a, (W, H), interpolation=cv2.INTER_LINEAR)
        mean_b = cv2.resize(mean_b, (W, H), interpolation=cv2.INTER_LINEAR)

    return mean_a * guide + mean_b


# ==============================================================================
# 1. SONY ARW METADATA & EXACT FACTORY OPTICAL LENS CORRECTION (0x7032/35/37)
# ==============================================================================
def read_sony_arw_metadata(arw_path):
    """Extract universal EXIF (Make/Model/ISO/Lens/Shutter/Orient) + Sony SubIFD optical lens tables (0x7032/35/37)."""
    meta = {
        "make": "", "model": "",
        "vig": None, "ca_r": None, "ca_b": None, "dist": None,
        "iso": 800, "focal_mm": 400.0, "orient": 1,
        "datetime": "", "lens": "", "shutter": 0.001, "aperture": 5.6,
    }
    with open(arw_path, "rb") as f:
        hdr = f.read(524288)
    if len(hdr) < 16 or hdr[:2] not in (b"II", b"MM"):
        return meta
    en = "<" if hdr[:2] == b"II" else ">"

    def u16(o): return struct.unpack_from(en + "H", hdr, o)[0]
    def u32(o): return struct.unpack_from(en + "I", hdr, o)[0]
    def rat(o):
        if o < 0 or o + 8 > len(hdr): return 0.0
        n, d = struct.unpack_from(en + "II", hdr, o)
        return float(n) / d if d else 0.0
    def ascii_str(entry_off, val_off, cnt):
        if cnt <= 0: return ""
        src_off = (entry_off + 8) if cnt <= 4 else val_off
        if src_off < 0 or src_off + cnt > len(hdr): return ""
        return hdr[src_off:src_off + cnt].decode("ascii", errors="ignore").rstrip("\x00 ")

    ifd0 = u32(4)
    if ifd0 + 2 >= len(hdr):
        return meta
    n0 = u16(ifd0)
    sub_ifd = exif_ifd = 0
    for i in range(n0):
        e = ifd0 + 2 + i * 12
        if e + 12 > len(hdr): break
        tag, typ, cnt, val = struct.unpack_from(en + "HHII", hdr, e)
        if tag == 0x010F: meta["make"] = ascii_str(e, val, cnt)
        elif tag == 0x0110: meta["model"] = ascii_str(e, val, cnt)
        elif tag == 0x0112: meta["orient"] = (struct.unpack_from(en + "H", hdr, e + 8)[0])
        elif tag == 0x014A: sub_ifd = val
        elif tag == 0x8769: exif_ifd = val

    if exif_ifd and exif_ifd + 2 < len(hdr):
        ne = u16(exif_ifd)
        for i in range(ne):
            e = exif_ifd + 2 + i * 12
            if e + 12 > len(hdr): break
            tag, typ, cnt, val = struct.unpack_from(en + "HHII", hdr, e)
            if tag == 0x829A: meta["shutter"] = rat(val)
            elif tag == 0x829D: meta["aperture"] = rat(val)
            elif tag == 0x8827: meta["iso"] = struct.unpack_from(en + "H", hdr, e + 8)[0]
            elif tag == 0x9003: meta["datetime"] = ascii_str(e, val, cnt)
            elif tag == 0x920A: meta["focal_mm"] = rat(val)
            elif tag == 0xA434: meta["lens"] = ascii_str(e, val, cnt)

    if sub_ifd and sub_ifd + 2 < len(hdr) and en == "<":
        ns = u16(sub_ifd)
        for i in range(ns):
            e = sub_ifd + 2 + i * 12
            if e + 12 > len(hdr): break
            tag, typ, cnt, val = struct.unpack_from("<HHII", hdr, e)
            if tag == 0x7032 and cnt == 17 and val + 34 <= len(hdr):
                meta["vig"] = np.array(struct.unpack_from("<17h", hdr, val)[1:], dtype=np.float64)
            elif tag == 0x7035 and cnt == 33 and val + 66 <= len(hdr):
                arr = struct.unpack_from("<33h", hdr, val)
                meta["ca_r"] = np.array(arr[1:17], dtype=np.float64)
                meta["ca_b"] = np.array(arr[17:33], dtype=np.float64)
            elif tag == 0x7037 and cnt == 17 and val + 34 <= len(hdr):
                meta["dist"] = np.array(struct.unpack_from("<17h", hdr, val)[1:], dtype=np.float64)
    return meta


def apply_sony_lens_corrections(img, meta, apply_vignetting=True):
    """Apply exact Sony MakerNotes vignetting (0x7032), distortion (0x7037), lateral CA (0x7035, +ca_b fixed) & EXIF orientation."""
    H, W = img.shape[:2]
    cx, cy = (W - 1) * 0.5, (H - 1) * 0.5
    rmax = math.hypot(cx, cy)

    ds = 4
    hs, ws = (H + ds - 1) // ds, (W + ds - 1) // ds
    ys = (np.arange(hs, dtype=np.float32) * ds + (ds - 1) * 0.5)
    xs = (np.arange(ws, dtype=np.float32) * ds + (ds - 1) * 0.5)
    yy_s, xx_s = np.meshgrid(ys, xs, indexing="ij")
    r_s = np.hypot(xx_s - cx, yy_s - cy) / rmax
    ks = (np.arange(16, dtype=np.float64) + 0.5) / 16.0

    if apply_vignetting and meta.get("vig") is not None:
        v_s = np.interp(r_s, ks, meta["vig"]).astype(np.float32)
        gain_s = np.power(2.0, np.clip(0.60 * v_s / 16384.0, -0.3, 1.5)).astype(np.float32)
        img = img * cv2.resize(gain_s, (W, H), interpolation=cv2.INTER_LINEAR)[:, :, None]

    has_dist = meta.get("dist") is not None and np.max(np.abs(meta["dist"])) > 2
    has_ca = meta.get("ca_r") is not None and meta.get("ca_b") is not None
    if has_dist or has_ca:
        if has_dist:
            d_s = np.interp(r_s, ks, meta["dist"]).astype(np.float32)
            d_edge = float(np.interp(0.832, ks, meta["dist"]))
            s_fit = 1.0 / (1.0 + min(0.0, d_edge / 16384.0))
            base_scale_s = s_fit * (1.0 + d_s / 16384.0)
        else:
            base_scale_s = np.ones_like(r_s, dtype=np.float32)

        ca_r_s = np.interp(r_s, ks, meta["ca_r"]).astype(np.float32) * (1.0 / 1048576.0) if has_ca else np.zeros_like(r_s, np.float32)
        ca_b_s = np.interp(r_s, ks, meta["ca_b"]).astype(np.float32) * (1.0 / 1048576.0) if has_ca else np.zeros_like(r_s, np.float32)

        dx_1d = (np.arange(W, dtype=np.float32) - cx)[None, :]
        dy_1d = (np.arange(H, dtype=np.float32) - cy)[:, None]
        out = np.empty_like(img)
        for ch_idx, ca_s in [(0, ca_r_s), (1, None), (2, ca_b_s)]:
            sc_s = base_scale_s if ca_s is None else (base_scale_s * (1.0 + ca_s))
            sc_f = cv2.resize(sc_s, (W, H), interpolation=cv2.INTER_LINEAR)
            out[:, :, ch_idx] = cv2.remap(
                img[:, :, ch_idx],
                (dx_1d * sc_f + cx).astype(np.float32),
                (dy_1d * sc_f + cy).astype(np.float32),
                cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
            )
            del sc_f
        img = out

    o = int(meta.get("orient", 1) or 1)
    if o == 6: img = np.rot90(img, -1)
    elif o == 8: img = np.rot90(img, 1)
    elif o == 3: img = np.rot90(img, 2)
    return np.ascontiguousarray(np.clip(img, 0.0, 1.0))


def decode_and_lens_correct_arw(arw_path, apply_vignetting=True):
    """
    Decode Sony ILCE-7RM6 ARW to 16-bit linear float32 [0..1] RGB (active sensor crop),
    applying exact per-shot Sony optical vignetting (0x7032), distortion (0x7037),
    and lateral CA (0x7035). 100% real camera pixels, zero generative AI.
    """
    meta = read_sony_arw_metadata(arw_path)
    with rawpy.imread(arw_path) as raw:
        s = raw.sizes
        rgb16 = raw.postprocess(
            demosaic_algorithm=rawpy.DemosaicAlgorithm.AHD,
            fbdd_noise_reduction=rawpy.FBDDNoiseReductionMode.Light,
            use_camera_wb=True,
            no_auto_bright=True,
            output_bps=16,
            gamma=(1, 1),
            output_color=rawpy.ColorSpace.sRGB,
            highlight_mode=rawpy.HighlightMode.Blend,
            half_size=False,
            user_flip=0,
        )
        y0, x0 = s.crop_top_margin, s.crop_left_margin
        ch, cw = s.crop_height, s.crop_width
        if ch > 0 and cw > 0 and y0 + ch <= rgb16.shape[0] and x0 + cw <= rgb16.shape[1]:
            rgb16 = rgb16[y0:y0+ch, x0:x0+cw]

    img = rgb16.astype(np.float32) * (1.0 / 65535.0)
    del rgb16

    H, W = img.shape[:2]
    cx, cy = (W - 1) * 0.5, (H - 1) * 0.5
    rmax = math.hypot(cx, cy)

    ds = 4
    hs, ws = (H + ds - 1) // ds, (W + ds - 1) // ds
    ys = (np.arange(hs, dtype=np.float32) * ds + (ds - 1) * 0.5)
    xs = (np.arange(ws, dtype=np.float32) * ds + (ds - 1) * 0.5)
    yy_s, xx_s = np.meshgrid(ys, xs, indexing="ij")
    r_s = np.hypot(xx_s - cx, yy_s - cy) / rmax
    ks = (np.arange(16, dtype=np.float64) + 0.5) / 16.0

    # 1) Linear optical vignetting correction (0x7032)
    if apply_vignetting and meta["vig"] is not None:
        v_s = np.interp(r_s, ks, meta["vig"]).astype(np.float32)
        gain_s = np.power(2.0, np.clip(0.60 * v_s / 16384.0, -0.3, 1.5)).astype(np.float32)
        img *= cv2.resize(gain_s, (W, H), interpolation=cv2.INTER_LINEAR)[:, :, None]

    # 2) Joint geometric distortion (0x7037) + lateral CA (0x7035)
    has_dist = meta["dist"] is not None and np.max(np.abs(meta["dist"])) > 2
    has_ca = meta["ca_r"] is not None and meta["ca_b"] is not None
    if has_dist or has_ca:
        if has_dist:
            d_s = np.interp(r_s, ks, meta["dist"]).astype(np.float32)
            d_edge = float(np.interp(0.832, ks, meta["dist"]))
            s_fit = 1.0 / (1.0 + min(0.0, d_edge / 16384.0))
            base_scale_s = s_fit * (1.0 + d_s / 16384.0)
        else:
            base_scale_s = np.ones_like(r_s, dtype=np.float32)

        ca_r_s = np.interp(r_s, ks, meta["ca_r"]).astype(np.float32) * (1.0 / 1048576.0) if has_ca else np.zeros_like(r_s, np.float32)
        ca_b_s = np.interp(r_s, ks, meta["ca_b"]).astype(np.float32) * (1.0 / 1048576.0) if has_ca else np.zeros_like(r_s, np.float32)

        dx_1d = (np.arange(W, dtype=np.float32) - cx)[None, :]
        dy_1d = (np.arange(H, dtype=np.float32) - cy)[:, None]
        out = np.empty_like(img)
        for ch_idx, ca_s in [(0, ca_r_s), (1, None), (2, ca_b_s)]:
            sc_s = base_scale_s if ca_s is None else (base_scale_s * (1.0 + ca_s))
            sc_f = cv2.resize(sc_s, (W, H), interpolation=cv2.INTER_LINEAR)
            out[:, :, ch_idx] = cv2.remap(
                img[:, :, ch_idx],
                (dx_1d * sc_f + cx).astype(np.float32),
                (dy_1d * sc_f + cy).astype(np.float32),
                cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
            )
            del sc_f
        img = out

    o = meta["orient"]
    # 3) Deterministic flat-sky sensor dust spot healing (runs in unrotated native sensor coords!)
    if H >= 2000 and W >= 3000:
        cx_d = int(round(W * 0.3088))
        cy_d = int(round(H * 0.8929))
        rad = max(24, int(round(W * 0.0115)))
        r_out = int(round(rad * 1.9))
        y0d, y1d = max(0, cy_d - r_out), min(H, cy_d + r_out + 1)
        x0d, x1d = max(0, cx_d - r_out), min(W, cx_d + r_out + 1)
        patch = img[y0d:y1d, x0d:x1d]
        py, px = np.mgrid[y0d:y1d, x0d:x1d].astype(np.float32)
        dist = np.hypot(px - cx_d, py - cy_d)
        ring = (dist >= rad * 1.15) & (dist <= r_out)
        core = dist <= rad * 0.70
        if np.any(ring) and np.any(core):
            p_gray = 0.299 * patch[:, :, 0] + 0.587 * patch[:, :, 1] + 0.114 * patch[:, :, 2]
            ring_std = float(np.std(p_gray[ring]))
            ring_med = float(np.median(p_gray[ring]))
            core_min = float(np.percentile(p_gray[core], 5))
            if ring_std / max(ring_med, 1e-4) < 0.045 and ring_med > 0.02 and (ring_med - core_min) / max(ring_med, 1e-4) > 0.020:
                # Smooth planar interpolation from surrounding empty sky ring (100% deterministic, zero AI)
                ys_r, xs_r = py[ring], px[ring]
                A_mat = np.stack([xs_r - cx_d, ys_r - cy_d, np.ones_like(xs_r)], axis=1)
                w_blend = np.clip((rad * 1.25 - dist) / (rad * 0.55), 0.0, 1.0)
                w_blend = w_blend * w_blend * (3.0 - 2.0 * w_blend)
                dx_g, dy_g = px - cx_d, py - cy_d
                for ch_i in range(3):
                    coef, _, _, _ = np.linalg.lstsq(A_mat, patch[:, :, ch_i][ring], rcond=None)
                    plane = (coef[0] * dx_g + coef[1] * dy_g + coef[2]).astype(np.float32)
                    patch[:, :, ch_i] = patch[:, :, ch_i] * (1.0 - w_blend) + plane * w_blend
                img[y0d:y1d, x0d:x1d] = patch

    if o == 6: img = np.rot90(img, -1)
    elif o == 8: img = np.rot90(img, 1)
    elif o == 3: img = np.rot90(img, 2)
    return np.clip(img, 0.0, 1.0), meta


# ==============================================================================
# 2. LINEAR <-> sRGB & MATHEMATICAL BM3D DENOISING (ZERO AI GENERATION)
# ==============================================================================
def linear_to_srgb(x):
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(np.maximum(x, 1e-7), 1.0 / 2.4) - 0.055).astype(np.float32)

def srgb_to_linear(x):
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, np.power(np.maximum((x + 0.055) / 1.055, 1e-7), 2.4)).astype(np.float32)

def estimate_noise_sigma(gray_f32):
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)
    return float(np.median(np.abs(cv2.filter2D(gray_f32, cv2.CV_32F, k)))) * 1.4826 / 6.0


def denoise_srgb_bm3d_clean(img_srgb, iso=1000, strength=1.0, roi_bbox=None, preserve_fine_sky=False):
    """Purely mathematical BM3D + multi-scale chroma/luma denoising (zero AI generation)."""
    img_srgb = np.clip(img_srgb, 0.0, 1.0).astype(np.float32)
    H, W = img_srgb.shape[:2]

    ycrcb = cv2.cvtColor(img_srgb, cv2.COLOR_RGB2YCrCb)
    Y, Cr, Cb = ycrcb[:, :, 0], ycrcb[:, :, 1], ycrcb[:, :, 2]

    est_sig = estimate_noise_sigma(Y)
    iso_floor = 0.0045 + 0.010 * min(iso, 3200) / 1600.0
    sigma_y = float(np.clip(max(est_sig * 1.65, iso_floor) * strength, 0.0055, 0.045))

    profile = bm3d.BM3DProfileLC()
    profile.nf = 16

    def run_bm3d(arr, sig):
        st = bm3d.BM3DStages.HARD_THRESHOLDING
        ah, aw = arr.shape[:2]
        if ah * aw <= 5_500_000:
            return bm3d.bm3d(arr, sigma_psd=sig, profile=profile, stage_arg=st).astype(np.float32)
        my, mx = ah // 2, aw // 2
        ov = 64
        quads = [(0, my+ov, 0, mx+ov), (0, my+ov, mx-ov, aw), (my-ov, ah, 0, mx+ov), (my-ov, ah, mx-ov, aw)]
        out_arr = np.zeros_like(arr)
        w_acc = np.zeros_like(arr)
        for y0, y1, x0, x1 in quads:
            tdn = bm3d.bm3d(arr[y0:y1, x0:x1], sigma_psd=sig, profile=profile, stage_arg=st).astype(np.float32)
            th, tw = tdn.shape
            wy, wx = np.ones(th, np.float32), np.ones(tw, np.float32)
            if y0 > 0: wy[:ov*2] = np.linspace(0, 1, ov*2, dtype=np.float32)
            if y1 < ah: wy[-ov*2:] = np.linspace(1, 0, ov*2, dtype=np.float32)
            if x0 > 0: wx[:ov*2] = np.linspace(0, 1, ov*2, dtype=np.float32)
            if x1 < aw: wx[-ov*2:] = np.linspace(1, 0, ov*2, dtype=np.float32)
            w = np.outer(wy, wx)
            out_arr[y0:y1, x0:x1] += tdn * w
            w_acc[y0:y1, x0:x1] += w
        return out_arr / np.maximum(w_acc, 1e-6)

    if roi_bbox is not None:
        sky_sc = 0.012 if preserve_fine_sky else 0.020
        Y_sky_s = cv2.bilateralFilter(cv2.resize(Y, (W//2, H//2), interpolation=cv2.INTER_AREA), d=9, sigmaColor=sky_sc, sigmaSpace=8)
        Y_dn = guided_filter(Y, cv2.resize(Y_sky_s, (W, H), interpolation=cv2.INTER_LINEAR), radius=5, eps=(0.006 if preserve_fine_sky else 0.014)**2, subsample=2)

        rx0, ry0, rx1, ry1 = roi_bbox
        pad = 160
        rx0, ry0 = max(0, rx0 - pad), max(0, ry0 - pad)
        rx1, ry1 = min(W, rx1 + pad), min(H, ry1 + pad)
        roi_dn = run_bm3d(Y[ry0:ry1, rx0:rx1], sigma_y)
        if iso >= 800:
            rh, rw = roi_dn.shape
            r_half = cv2.resize(roi_dn, (max(16, rw//2), max(16, rh//2)), interpolation=cv2.INTER_AREA)
            r_coarse = cv2.resize(cv2.bilateralFilter(r_half, d=9, sigmaColor=0.022*strength, sigmaSpace=7), (rw, rh), interpolation=cv2.INTER_LINEAR)
            gx = cv2.Sobel(roi_dn, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(roi_dn, cv2.CV_32F, 0, 1, ksize=3)
            edge_keep = cv2.GaussianBlur(np.clip(np.hypot(gx, gy) * 18.0, 0.0, 1.0), (5, 5), 1.0)
            roi_dn = roi_dn * edge_keep + (roi_dn * 0.35 + r_coarse * 0.65) * (1.0 - edge_keep)

        blend = np.ones((ry1 - ry0, rx1 - rx0), dtype=np.float32)
        bf = min(64, (ry1 - ry0)//4, (rx1 - rx0)//4)
        if bf > 2:
            ramp = np.linspace(0, 1, bf, dtype=np.float32)
            blend[:bf, :] *= ramp[:, None]; blend[-bf:, :] *= ramp[::-1, None]
            blend[:, :bf] *= ramp[None, :]; blend[:, -bf:] *= ramp[None, ::-1]
        Y_dn[ry0:ry1, rx0:rx1] = Y_dn[ry0:ry1, rx0:rx1] * (1.0 - blend) + roi_dn * blend
    else:
        Y_dn = run_bm3d(Y, sigma_y)

    hs, ws = H // 2, W // 2
    Cr_s = cv2.bilateralFilter(cv2.bilateralFilter(cv2.resize(Cr, (ws, hs), interpolation=cv2.INTER_AREA), 9, 0.055*strength, 8), 13, 0.040*strength, 16)
    Cb_s = cv2.bilateralFilter(cv2.bilateralFilter(cv2.resize(Cb, (ws, hs), interpolation=cv2.INTER_AREA), 9, 0.055*strength, 8), 13, 0.040*strength, 16)
    Cr_dn = guided_filter(Y_dn, cv2.resize(Cr_s, (W, H), interpolation=cv2.INTER_LINEAR), radius=6, eps=0.002, subsample=2)
    Cb_dn = guided_filter(Y_dn, cv2.resize(Cb_s, (W, H), interpolation=cv2.INTER_LINEAR), radius=6, eps=0.002, subsample=2)

    return np.clip(cv2.cvtColor(np.stack([np.clip(Y_dn, 0, 1), Cr_dn, Cb_dn], axis=2), cv2.COLOR_YCrCb2RGB), 0.0, 1.0)


def suppress_purple_green_fringing(img_srgb, strength=0.55):
    hsv = cv2.cvtColor((np.clip(img_srgb, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
    h, s, v = hsv[:,:,0], hsv[:,:,1] / 255.0, hsv[:,:,2] / 255.0
    gray = cv2.cvtColor(img_srgb, cv2.COLOR_RGB2GRAY)
    grad = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)**2 + cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)**2
    edge = cv2.dilate(np.clip(np.sqrt(grad) * 6.0, 0.0, 1.0), np.ones((3,3), np.uint8))
    purple = ((h >= 132) & (h <= 166) & (s > 0.22) & (v < 0.85)).astype(np.float32)
    mask = cv2.GaussianBlur(purple * edge, (5,5), 1.0) * strength
    return img_srgb * (1.0 - mask[:, :, None]) + gray[:, :, None] * mask[:, :, None]


# ==============================================================================
# 3. AIRCRAFT BOUNDING-BOX FINDER & NON-GENERATIVE RECOMPOSITION
# ==============================================================================
def find_aircraft_bbox(img_srgb):
    """Locate coarse aircraft bounding box (for secondary crop & global histogram metering ONLY)."""
    H, W = img_srgb.shape[:2]
    scale = min(1.0, 1000.0 / max(H, W))
    ws, hs = int(round(W * scale)), int(round(H * scale))
    small = cv2.resize(img_srgb, (ws, hs), interpolation=cv2.INTER_AREA)
    gray_s = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)

    bg_est = cv2.GaussianBlur(cv2.medianBlur((gray_s * 255).astype(np.uint8), 31).astype(np.float32) / 255.0, (0, 0), sigmaX=max(ws, hs) * 0.06)
    dark_diff = np.maximum(0.0, bg_est - gray_s)
    peak_dark = float(np.percentile(dark_diff, 99.7))
    thr_hi = max(0.028, peak_dark * 0.32)

    sure_fg = (dark_diff > thr_hi).astype(np.uint8)
    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(sure_fg, connectivity=8)
    if num_l <= 1:
        return (0, 0, W, H), max(H, W) * 0.4

    best_lbl, best_sc = 1, -1.0
    for l in range(1, num_l):
        area = stats[l, cv2.CC_STAT_AREA]
        if area < 20: continue
        x, y, bw, bh = stats[l, cv2.CC_STAT_LEFT], stats[l, cv2.CC_STAT_TOP], stats[l, cv2.CC_STAT_WIDTH], stats[l, cv2.CC_STAT_HEIGHT]
        touches_bot = (y + bh >= hs - 2) and (area < ws * hs * 0.15)
        sc = area * (float(dark_diff[labels == l].mean()) ** 0.75) * (0.12 if touches_bot else 1.0)
        if sc > best_sc:
            best_sc, best_lbl = sc, l

    bx, by, bw, bh = stats[best_lbl, cv2.CC_STAT_LEFT], stats[best_lbl, cv2.CC_STAT_TOP], stats[best_lbl, cv2.CC_STAT_WIDTH], stats[best_lbl, cv2.CC_STAT_HEIGHT]
    main_mask = (labels == best_lbl)
    pad = int(max(bw, bh) * 0.45) + 25
    for l in range(1, num_l):
        if l == best_lbl: continue
        lx, ly, lw, lh, la = stats[l]
        if la < 10: continue
        if lx < bx + bw + pad and lx + lw > bx - pad and ly < by + bh + pad and ly + lh > by - pad:
            if not ((ly + lh >= hs - 2) and (by + bh < hs * 0.75)):
                main_mask |= (labels == l)

    ys, xs = np.where(main_mask)
    if len(xs) < 10:
        return (0, 0, W, H), max(H, W) * 0.4
    bbox = (int(xs.min() / scale), int(ys.min() / scale), int(xs.max() / scale), int(ys.max() / scale))
    return bbox, max(math.hypot(bbox[2] - bbox[0], bbox[3] - bbox[1]), 200.0)


def smart_recompose_flight(img_lin, bbox, style="stealth_closeup", has_long_vortex=False, has_drogues=False, aspect=1.5, target_out_w=4200):
    """Flexible secondary cropping ('二次构图') + purely deterministic Lanczos4 super-resolution (zero AI generation)."""
    H, W = img_lin.shape[:2]
    x0, y0, x1, y1 = bbox
    bw, bh = x1 - x0, y1 - y0
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)

    # Content-aware editorial framing:
    # - Long twin vortices: wide sweeping composition (leave trails spanning the sky!)
    # - Mist breakthrough: poetic minimalist negative space (Eastern ink-wash framing!)
    # - Close-ups / afterburners / heavy titans: bold powerful frame presence!
    if has_long_vortex or style == "stealth_vortex":
        desired_fill = 0.34
    elif style == "stealth_mist":
        desired_fill = 0.42
    elif has_drogues:
        desired_fill = 0.62
    elif style == "stealth_afterburner":
        desired_fill = 0.48
    else:
        desired_fill = 0.54

    cur_fill = max(bw / W, bh / H)
    if cur_fill < desired_fill * 0.90 or abs(aspect - W / float(H)) > 0.08:
        crop_w = int(round(max(bw / desired_fill, (bh / desired_fill) * aspect)))
        crop_w = max(crop_w, min(W, 1850))
        crop_w = min(crop_w, W)
        crop_h = int(round(crop_w / aspect))
        if crop_h > H:
            crop_h = H
            crop_w = int(round(crop_h * aspect))

        if has_long_vortex or style == "stealth_vortex":
            # Give trailing vortices generous room behind aircraft
            plane_frac_x = 0.66 if cx > W * 0.50 else (0.34 if cx < W * 0.46 else 0.60)
        elif style == "stealth_mist":
            # Poetic rule-of-thirds lead space into the mist
            plane_frac_x = 0.38 if cx < W * 0.50 else 0.62
        else:
            plane_frac_x = 0.50

        nx0 = max(0, min(W - crop_w, int(round(cx - crop_w * plane_frac_x))))
        ny0 = max(0, min(H - crop_h, int(round(cy - crop_h * 0.50))))
        margin = int(max(bw, bh) * 0.12)
        if nx0 > x0 - margin: nx0 = max(0, x0 - margin)
        if nx0 + crop_w < x1 + margin: nx0 = min(W - crop_w, x1 + margin - crop_w)
        if ny0 > y0 - margin: ny0 = max(0, y0 - margin)
        if ny0 + crop_h < y1 + margin: ny0 = min(H - crop_h, y1 + margin - crop_h)

        img_crop = img_lin[ny0:ny0+crop_h, nx0:nx0+crop_w]
        crop_ratio = W / float(crop_w)
    else:
        img_crop = img_lin
        crop_ratio = 1.0

    ch, cw = img_crop.shape[:2]
    sr_applied = 1.0
    if cw < 3200:
        sr_scale = min(1.45, 3400.0 / cw)
        img_crop = cv2.resize(img_crop, (int(round(cw * sr_scale)), int(round(ch * sr_scale))), interpolation=cv2.INTER_LANCZOS4)
        sr_applied = sr_scale
    elif cw > target_out_w:
        sc = target_out_w / float(cw)
        img_crop = cv2.resize(img_crop, (target_out_w, int(round(ch * sc))), interpolation=cv2.INTER_AREA)

    return np.clip(img_crop, 0.0, 1.0), crop_ratio, sr_applied


# ==============================================================================
# 4. FLEXIBLE CONTENT-AWARE FLIGHT RETOUCHING ENGINE v5 (6 DISTINCT PRO STYLES!)
# ==============================================================================
FLIGHT_STYLE_RECIPES = {
    # 1) RIAT "Steel & Fire": crisp luminous daytime sky-blue contrasting naturally against fiery orange-gold afterburners
    "stealth_afterburner": dict(
        sky_target=0.47, t_min=0.38, t_blend=0.95, hi_knee=0.74, hi_comp=0.30,
        mood_rgb=(0.88, 0.96, 1.05), sky_blue=6.5, sky_cyan=1.8, sky_l_lift=0.045,
        s_curve=0.035, mid_lift=0.045,
        clar_b=0.072, clar_m=0.045, vert_grad=0.055, vig=0.065,
        ab_orange_sat=0.62, ab_lum_guard=0.065, vivid_boost=0.22,
    ),
    # 2) 500px Military Industrial: clean luminous cool-blue sky so crisp white wingtip/LERX vortices stand out naturally
    "stealth_vortex": dict(
        sky_target=0.48, t_min=0.39, t_blend=0.95, hi_knee=0.75, hi_comp=0.28,
        mood_rgb=(0.89, 0.96, 1.05), sky_blue=6.2, sky_cyan=1.8, sky_l_lift=0.045,
        s_curve=0.034, mid_lift=0.042,
        clar_b=0.075, clar_m=0.048, vert_grad=0.055, vig=0.060,
        ab_orange_sat=0.0, ab_lum_guard=0.0, vivid_boost=0.22,
    ),
    # 3) Stealth Close-Up: sculptural matte-metallic titanium sheen against bright natural cool-blue sky
    "stealth_closeup": dict(
        sky_target=0.50, t_min=0.40, t_blend=0.95, hi_knee=0.76, hi_comp=0.26,
        mood_rgb=(0.90, 0.96, 1.04), sky_blue=5.8, sky_cyan=1.6, sky_l_lift=0.045,
        s_curve=0.035, mid_lift=0.052,
        clar_b=0.078, clar_m=0.050, vert_grad=0.050, vig=0.060,
        ab_orange_sat=0.0, ab_lum_guard=0.0, vivid_boost=0.25,
    ),
    # 4) Minimalist Mist Breakthrough: airy luminous pale cool-blue silver mist, poetic crisp stealth silhouette
    "stealth_mist": dict(
        sky_target=0.56, t_min=0.50, t_blend=0.76, hi_knee=0.82, hi_comp=0.20,
        mood_rgb=(0.94, 0.98, 1.03), sky_blue=4.2, sky_cyan=1.4, sky_l_lift=0.040,
        s_curve=0.028, mid_lift=0.022,
        clar_b=0.056, clar_m=0.035, vert_grad=0.040, vig=0.045,
        ab_orange_sat=0.0, ab_lum_guard=0.0, vivid_boost=0.20,
    ),
    # 5) Heavy Transport / Airlifter: clean luminous daytime sky-blue making giant dark airlifter & hoses pop naturally
    "heavy_titan": dict(
        sky_target=0.48, t_min=0.40, t_blend=0.95, hi_knee=0.76, hi_comp=0.28,
        mood_rgb=(0.89, 0.96, 1.05), sky_blue=6.5, sky_cyan=1.8, sky_l_lift=0.045,
        s_curve=0.036, mid_lift=0.058,
        clar_b=0.084, clar_m=0.052, vert_grad=0.055, vig=0.065,
        ab_orange_sat=0.0, ab_lum_guard=0.0, vivid_boost=0.28,
    ),
    # 6) Civil Aviation Editorial (COMAC C909 / B737): bright airy JetPhotos light-blue sky, spotless white fuselage & vivid livery
    "civil_editorial": dict(
        sky_target=0.53, t_min=0.46, t_blend=0.88, hi_knee=0.80, hi_comp=0.20,
        mood_rgb=(0.91, 0.97, 1.05), sky_blue=6.5, sky_cyan=1.8, sky_l_lift=0.045,
        s_curve=0.028, mid_lift=0.040,
        clar_b=0.066, clar_m=0.044, vert_grad=0.040, vig=0.040,
        ab_orange_sat=0.0, ab_lum_guard=0.0, vivid_boost=0.36,
    ),
}


def grade_flight_editorial(
    img_lin,
    meta,
    style="stealth_closeup",
    has_afterburner=False,
    has_long_vortex=False,
    has_drogues=False,
    aspect=1.5,
    custom_crop=None,
    enable_recompose=True,
):
    """
    100% mask-free, content-aware editorial 16-bit flight RAW development (v5):
    - Adapts exposure, dehaze, atmosphere, contrast, clarity, framing & HSL palette to each photo's genre/story!
    - Zero binary subject-mask blending -> zero vitiligo patches, zero hose outlines, zero oval spotlights!
    - Zero synthetic flame paint -> pure 16-bit RAW unclipped afterburner recovery!
    """
    cfg = FLIGHT_STYLE_RECIPES.get(style, FLIGHT_STYLE_RECIPES["stealth_closeup"])

    orig_w = img_lin.shape[1]
    if custom_crop is not None:
        H0, W0 = img_lin.shape[:2]
        img_lin = img_lin[int(H0*custom_crop[1]):int(H0*custom_crop[3]), int(W0*custom_crop[0]):int(W0*custom_crop[2])]

    # Normalize sky baseline smoothly according to the editorial style (handles 14-bit low-ISO underexposed overcast RAWs cleanly!)
    sky_med_lin = float(np.percentile(img_lin[:, :, 1], 78))
    if sky_med_lin > 0.015:
        exp_gain = float(np.clip(cfg["sky_target"] / sky_med_lin, 0.35, 8.5))
        p995_lin = float(np.percentile(img_lin, 99.6))
        if p995_lin * exp_gain > 1.15:
            exp_gain = max(1.0, 1.15 / max(p995_lin, 0.02))
        img_lin = np.clip(img_lin * exp_gain, 0.0, 1.0)

    init_srgb = linear_to_srgb(img_lin)
    bbox_full, _ = find_aircraft_bbox(init_srgb)

    if enable_recompose and custom_crop is None:
        img_lin, crop_ratio, sr_scale = smart_recompose_flight(
            img_lin, bbox_full, style=style,
            has_long_vortex=has_long_vortex, has_drogues=has_drogues,
            aspect=aspect, target_out_w=4200
        )
    else:
        crop_ratio = orig_w / float(max(1, img_lin.shape[1]))
        sr_scale = 1.0
        ch, cw = img_lin.shape[:2]
        if max(cw, ch) > 4200:
            sc = 4200.0 / max(cw, ch)
            img_lin = cv2.resize(img_lin, (int(round(cw * sc)), int(round(ch * sc))), interpolation=cv2.INTER_AREA)
        elif max(cw, ch) < 3400:
            sr_scale = min(2.0, 3840.0 / max(cw, ch))
            img_lin = cv2.resize(img_lin, (int(round(cw * sr_scale)), int(round(ch * sr_scale))), interpolation=cv2.INTER_LANCZOS4)

    srgb_raw = linear_to_srgb(img_lin)
    bbox, span = find_aircraft_bbox(srgb_raw)
    H, W = srgb_raw.shape[:2]

    # Mathematical BM3D + Multi-Scale + Chroma Denoising (zero AI generation)
    dn_strength = 1.25 + 0.20 * max(0.0, sr_scale - 1.0)
    srgb_dn = denoise_srgb_bm3d_clean(
        srgb_raw, iso=meta["iso"], strength=dn_strength,
        roi_bbox=bbox, preserve_fine_sky=(has_long_vortex or has_drogues or style == "stealth_vortex")
    )
    srgb_dn = suppress_purple_green_fringing(srgb_dn, strength=0.55)

    # Pure Global Continuous Physical Dehaze (100% uniform formula across entire image -> ZERO patches!)
    lin_dn = srgb_to_linear(srgb_dn)
    A_lin = np.array([
        float(np.percentile(lin_dn[:, :, 0], 78)),
        float(np.percentile(lin_dn[:, :, 1], 78)),
        float(np.percentile(lin_dn[:, :, 2], 78)),
    ], dtype=np.float32)
    A_luma = float(0.299 * A_lin[0] + 0.587 * A_lin[1] + 0.114 * A_lin[2])

    bx0, by0, bx1, by1 = bbox
    roi_lin = lin_dn[by0:by1, bx0:bx1]
    roi_y = 0.299 * roi_lin[:, :, 0] + 0.587 * roi_lin[:, :, 1] + 0.114 * roi_lin[:, :, 2]
    dark_pix = roi_y[roi_y < A_luma * 0.88]
    if len(dark_pix) > 200:
        p03_lin = float(np.percentile(dark_pix, 3))
        fog_veil = max(0.0, p03_lin - 0.022)
        t_raw = float(np.clip(1.0 - (fog_veil / max(A_luma, 0.15)), cfg["t_min"], 0.90))
        t_eff = 1.0 - cfg["t_blend"] * (1.0 - t_raw)
    else:
        t_eff = 0.84

    lin_dehaz = np.clip(A_lin[None, None, :] + (lin_dn - A_lin[None, None, :]) / t_eff, 0.0, 2.0)
    lin_dehaz = lin_dehaz / (1.0 + cfg["hi_comp"] * np.maximum(0.0, lin_dehaz - cfg["hi_knee"]))

    # Pure Global Atmospheric White Balance + Editorial Mood
    a_mean = float(A_lin.mean())
    wb_norm = np.clip(a_mean / np.maximum(A_lin, 0.05), 0.90, 1.12).astype(np.float32)
    mood_rgb = np.array(cfg["mood_rgb"], dtype=np.float32)
    srgb_work = linear_to_srgb(np.clip(lin_dehaz * (wb_norm * mood_rgb)[None, None, :], 0.0, 1.25))

    # Global Tone Curve, Guided Clarity & HSL Color Panel
    lab = cv2.cvtColor(srgb_work, cv2.COLOR_RGB2LAB)
    L = lab[:, :, 0] / 100.0
    a_ch, b_ch = lab[:, :, 1], lab[:, :, 2]

    L = np.clip(L - cfg["s_curve"] * np.sin(2.0 * np.pi * L), 0.0, 1.0)
    L = np.clip(L + cfg["mid_lift"] * np.exp(-((L - 0.22) / 0.16) ** 2), 0.0, 1.0)

    # Adaptive Guided-Filter Clarity (halo-free, preserves silky stealth skin on high-ISO foggy shots!)
    fog_clean = float(np.clip((t_eff - 0.54) / 0.30, 0.0, 1.0))
    iso_clean = float(np.clip(1.0 - (meta["iso"] - 400.0) / 2200.0, 0.32, 1.0))
    clar_scale = 0.42 + 0.58 * (fog_clean * iso_clean)

    L_broad = guided_filter(L, L, radius=max(18, int(span * 0.028)), eps=0.015, subsample=2)
    L_med   = guided_filter(L, L, radius=max(5,  int(span * 0.007)), eps=0.006, subsample=1)
    L = np.clip(L + np.tanh((L - L_broad) * 2.5) * (cfg["clar_b"] * clar_scale) + np.tanh((L - L_med) * 3.5) * (cfg["clar_m"] * clar_scale), 0.0, 1.0)

    # Thresholded Optical Micro-Sharpening
    sig_usm = 1.1 if sr_scale <= 1.1 else 1.4
    amt_usm = (0.42 + 0.22 * clar_scale) * (1.0 if sr_scale <= 1.1 else 1.22)
    usm_thr = 0.0060 + 0.0055 * (1.0 - clar_scale)
    hf = L - cv2.GaussianBlur(L, (0, 0), sigmaX=sig_usm)
    L = np.clip(L + np.sign(hf) * np.maximum(0.0, np.abs(hf) - usm_thr) * amt_usm, 0.0, 1.0)

    # Natural wide graduated sky depth + whisper-soft corner grounding (ZERO oval!)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    y_norm = yy / max(H - 1, 1)
    vert_grad = 1.0 - cfg["vert_grad"] * ((1.0 - y_norm) ** 1.3)
    r_frame = np.hypot((xx - W * 0.5) / (W * 0.68), (yy - H * 0.5) / (H * 0.68))
    soft_vig = np.clip(1.0 - cfg["vig"] * (r_frame ** 2.6), 0.86, 1.0)
    L = np.clip(L * vert_grad * soft_vig, 0.0, 1.0)

    # Global HSL Color Polish + Lightroom-style Continuous Highlight Blue-Sky Grading (100% mask-free!)
    chroma = np.hypot(a_ch, b_ch)
    green_cast = np.clip(-a_ch / 8.0, 0.0, 1.0) * np.clip(1.0 - (chroma - 4.0) / 14.0, 0.0, 1.0)
    a_ch = a_ch + green_cast * 0.65 * np.minimum(-a_ch, 4.0)

    # Smooth luminance-band sky-blue lift: turns murky dark overcast gray into clean, luminous azure-steel blue
    # while leaving dark aircraft panels, white vortices/fuselages, and warm afterburner flames 100% untouched!
    sky_blue_push = cfg.get("sky_blue", 10.0)
    sky_cyan_push = cfg.get("sky_cyan", 1.5)
    sky_l_lift    = cfg.get("sky_l_lift", 0.045)
    t_lo = np.clip((L - 0.50) / 0.22, 0.0, 1.0)
    t_lo = t_lo * t_lo * (3.0 - 2.0 * t_lo)
    # Taper gently on pure specular white (>0.92) so white condensation clouds & beacons stay crisp white
    t_hi = 1.0 - np.clip((L - 0.88) / 0.11, 0.0, 1.0)
    # Protect warm saturated colors (flames, red beacons, warm badges) & strong blue liveries
    warm_prot = np.clip((a_ch - 3.0) / 8.0, 0.0, 1.0) * np.clip((b_ch - 1.5) / 8.0, 0.0, 1.0)
    neut_sky_w = np.clip(1.0 - (chroma - 12.0) / 16.0, 0.0, 1.0)
    sky_tone_w = t_lo * t_hi * (1.0 - warm_prot) * neut_sky_w

    L = np.clip(L + sky_l_lift * t_lo * (1.0 - warm_prot) * (1.0 - np.clip((L - 0.86) / 0.14, 0.0, 1.0)), 0.0, 0.96)
    b_ch = np.clip(b_ch - sky_blue_push * sky_tone_w, -127, 127)
    a_ch = np.clip(a_ch - sky_cyan_push * sky_tone_w, -127, 127)

    if has_afterburner or cfg["ab_orange_sat"] > 0:
        hue_ang = np.arctan2(b_ch, a_ch)
        warm_hue_w = np.exp(-((hue_ang - 0.68) / 0.55) ** 2) * np.clip((chroma - 5.0) / 10.0, 0.0, 1.0)
        ab_sat = 1.0 + max(0.55, cfg["ab_orange_sat"]) * warm_hue_w
        a_ch = np.clip(a_ch * ab_sat, -127, 127)
        b_ch = np.clip(b_ch * ab_sat, -127, 127)
        L = np.clip(L - max(0.055, cfg["ab_lum_guard"]) * warm_hue_w * np.clip((L - 0.50) / 0.45, 0.0, 1.0), 0.0, 1.0)
    else:
        vivid_w = np.clip((chroma - 8.5) / 18.0, 0.0, 1.0)
        a_ch = np.clip(a_ch * (1.0 + cfg["vivid_boost"] * vivid_w), -127, 127)
        b_ch = np.clip(b_ch * (1.0 + cfg["vivid_boost"] * vivid_w), -127, 127)

    lab[:, :, 0] = L * 100.0
    lab[:, :, 1] = a_ch
    lab[:, :, 2] = b_ch
    final_img = np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0.0, 1.0)

    rng = np.random.default_rng(42)
    dither = rng.uniform(-0.5/255.0, 0.5/255.0, size=final_img.shape).astype(np.float32)
    final_u8 = np.clip((final_img + dither) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    before_u8 = np.clip(srgb_raw * 255.0 + 0.5, 0, 255).astype(np.uint8)

    return final_u8, before_u8, {
        "style": style, "crop_ratio": round(crop_ratio, 2), "sr_scale": round(sr_scale, 2),
        "t_fog": round(t_eff, 3), "out_size": f"{W}x{H}",
    }


# ==============================================================================
# 5. FLEXIBLE CONTENT-AWARE STATIC / HUMAN / WET-APRON RETOUCHING v5 (3 PRO STYLES!)
# ==============================================================================
STATIC_STYLE_RECIPES = {
    # 1) Rain-Slicked Apron & Bayi Aerobatics: punchy wet tarmac reflections, royal blue & crimson pop
    "wet_apron_bayi": dict(
        p50_tgt=0.19, hi_cap=0.74, black_cut=0.72, sh_lift=0.115,
        s_curve=0.032, clar_b=0.072, clar_m=0.052, vig=0.11,
        vib=0.22, cool_b=-1.1, skin_protect=False, wet_reflect_boost=True,
    ),
    # 2) Documentary Cinema Portraits ("Top Gun" pilots walk, "地勤擦玻璃", PLAN naval officers):
    #    bright clear faces & dark uniforms, natural healthy skin tones, Teal-Steel vs Warm-Orange cinema harmony!
    "human_story_cinema": dict(
        p50_tgt=0.20, hi_cap=0.72, black_cut=0.62, sh_lift=0.150,
        s_curve=0.025, clar_b=0.058, clar_m=0.040, vig=0.12,
        vib=0.18, cool_b=-0.7, skin_protect=True, wet_reflect_boost=False,
    ),
    # 3) Industrial Mechanical Close-Up (J-15T folded wing/missile, catapult nose gear, KQ-200 torpedo bay):
    #    tactile hyper-crisp metallic/hydraulic micro-contrast, vivid red safety chocks & warning markings
    "industrial_macro": dict(
        p50_tgt=0.19, hi_cap=0.76, black_cut=0.75, sh_lift=0.120,
        s_curve=0.034, clar_b=0.080, clar_m=0.058, vig=0.10,
        vib=0.22, cool_b=-0.8, skin_protect=False, wet_reflect_boost=False,
    ),
}


def grade_static_editorial(img_lin, meta, style="wet_apron_bayi", custom_crop=None, target_out_w=4500):
    cfg = STATIC_STYLE_RECIPES.get(style, STATIC_STYLE_RECIPES["wet_apron_bayi"])

    crop_ratio = 1.0
    if custom_crop is not None:
        H, W = img_lin.shape[:2]
        x0, y0 = int(W * custom_crop[0]), int(H * custom_crop[1])
        x1, y1 = int(W * custom_crop[2]), int(H * custom_crop[3])
        img_lin = img_lin[y0:y1, x0:x1]
        crop_ratio = W / float(max(1, x1 - x0))

    sr_scale = 1.0
    if img_lin.shape[1] > target_out_w:
        sc = target_out_w / float(img_lin.shape[1])
        img_lin = cv2.resize(img_lin, (target_out_w, int(round(img_lin.shape[0]*sc))), interpolation=cv2.INTER_AREA)
    elif img_lin.shape[1] < 3600:
        sr_scale = min(1.8, 3840.0 / img_lin.shape[1])
        img_lin = cv2.resize(img_lin, (int(round(img_lin.shape[1]*sr_scale)), int(round(img_lin.shape[0]*sr_scale))), interpolation=cv2.INTER_LANCZOS4)

    luma_lin = 0.299*img_lin[:,:,0] + 0.587*img_lin[:,:,1] + 0.114*img_lin[:,:,2]
    p50 = float(np.percentile(luma_lin, 50))
    p98 = float(np.percentile(luma_lin, 98.5))
    gain = float(np.clip(cfg["p50_tgt"] / max(p50, 0.03), 0.58, 2.25))
    if p98 * gain > cfg["hi_cap"]:
        gain = min(gain, cfg["hi_cap"] / max(p98, 0.1))
    img_lin = np.clip(img_lin * gain, 0.0, 1.2)
    img_lin = img_lin / (1.0 + 0.25 * np.maximum(0.0, img_lin - 0.68))

    srgb_raw = linear_to_srgb(img_lin)
    srgb_dn = denoise_srgb_bm3d_clean(srgb_raw, iso=meta["iso"], strength=0.88, roi_bbox=None)
    srgb_dn = suppress_purple_green_fringing(srgb_dn, strength=0.50)

    lab = cv2.cvtColor(srgb_dn.astype(np.float32), cv2.COLOR_RGB2LAB)
    L = lab[:, :, 0] / 100.0

    p01 = float(np.percentile(L, 0.6))
    p99 = float(np.percentile(L, 99.4))
    black_lift = max(0.0, p01 - 0.022) * cfg["black_cut"]
    L = np.clip((L - black_lift) / max(p99 - black_lift, 0.60), 0.0, 0.93)

    # Edge-preserving natural shadow & dark-subject lift (brightens faces, hands, dark uniforms cleanly!)
    H, W = L.shape
    L_illum = guided_filter(L, L, radius=max(32, int(W * 0.025)), eps=0.020, subsample=2)
    shadow_weight = np.clip((0.52 - L_illum) / 0.44, 0.0, 1.0) ** 1.22
    black_guard = np.clip((L - 0.015) / 0.08, 0.16, 1.0)
    L = np.clip(L + cfg["sh_lift"] * shadow_weight * black_guard, 0.0, 0.94)

    # Wet-apron subtle lower-frame reflection contrast boost (Xiaohongshu/500px rain-tarmac sheen!)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    if cfg["wet_reflect_boost"]:
        y_low = np.clip((yy / max(H - 1, 1) - 0.62) / 0.38, 0.0, 1.0) ** 1.4
        L = np.clip(L - 0.030 * y_low * np.sin(2.0 * np.pi * L), 0.0, 0.95)

    L = np.clip(L - cfg["s_curve"] * np.sin(2.0 * np.pi * L), 0.0, 0.95)

    # Halo-free Guided-Filter Clarity
    L_broad = guided_filter(L, L, radius=max(24, int(W * 0.018)), eps=0.015, subsample=2)
    L_med   = guided_filter(L, L, radius=max(6,  int(W * 0.004)), eps=0.005, subsample=1)
    L = L + np.tanh((L - L_broad) * 2.8) * cfg["clar_b"] + np.tanh((L - L_med) * 3.8) * cfg["clar_m"]

    hf = L - cv2.GaussianBlur(L, (0, 0), sigmaX=1.0)
    L = L + np.sign(hf) * np.maximum(0.0, np.abs(hf) - 0.0045) * 0.40

    r = np.hypot((xx - W*0.5)/(W*0.60), (yy - H*0.5)/(H*0.60))
    L = np.clip(L * np.clip(1.0 - cfg["vig"] * (r ** 2.4), 0.84, 1.0), 0.0, 0.95)

    lab[:, :, 0] = L * 100.0
    a_c, b_c = lab[:, :, 1], lab[:, :, 2]
    chroma = np.hypot(a_c, b_c)
    vib = 1.0 + cfg["vib"] * np.clip(1.0 - chroma / 45.0, 0.25, 1.0)
    if cfg["skin_protect"]:
        # Protect warm natural human skin tones (hue 0.45..1.15 rad, moderate chroma) from over-cooling or over-saturation!
        hue_ang = np.arctan2(b_c, a_c)
        skin_w = np.exp(-((hue_ang - 0.82) / 0.35) ** 2) * np.clip((chroma - 5.0) / 10.0, 0.0, 1.0) * np.clip(1.0 - (chroma - 26.0) / 20.0, 0.0, 1.0)
        vib = vib * (1.0 - 0.55 * skin_w) + 1.06 * (0.55 * skin_w)
        cool_shift = cfg["cool_b"] * (1.0 - np.clip(chroma / 24.0, 0.0, 1.0)) * (1.0 - skin_w)
        # Keep faces gently luminous (+2.5% skin glow)
        lab[:, :, 0] = np.clip(lab[:, :, 0] + 2.2 * skin_w, 0.0, 96.0)
    else:
        cool_shift = cfg["cool_b"] * (1.0 - np.clip(chroma / 25.0, 0.0, 1.0))

    lab[:, :, 1] = a_c * vib
    # Clean pale sky-blue clarity on bright neutral overcast sky highlights (replaces murky beige-gray overcast sky!)
    hi_sky_w = np.clip((L - 0.72) / 0.20, 0.0, 1.0) * np.clip(1.0 - (chroma - 4.0) / 10.0, 0.0, 1.0)
    if cfg["skin_protect"]:
        hi_sky_w = hi_sky_w * (1.0 - skin_w)
    lab[:, :, 2] = np.clip(b_c * vib + cool_shift - 3.2 * hi_sky_w, -127, 127)
    lab[:, :, 1] = np.clip(lab[:, :, 1] - 0.5 * hi_sky_w, -127, 127)

    final_img = np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0.0, 1.0)
    rng = np.random.default_rng(42)
    dither = rng.uniform(-0.5/255.0, 0.5/255.0, size=final_img.shape).astype(np.float32)
    final_u8 = np.clip((final_img + dither) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    before_u8 = np.clip(srgb_raw * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return final_u8, before_u8, {"style": style, "crop_ratio": round(crop_ratio, 2), "sr_scale": round(sr_scale, 2), "out_size": f"{W}x{H}"}


def save_before_after_card(before_u8, after_u8, out_path, title=""):
    H, W = after_u8.shape[:2]
    tw = 960
    th = int(round(H * tw / W))
    b_rz = cv2.resize(before_u8, (tw, th), interpolation=cv2.INTER_AREA)
    a_rz = cv2.resize(after_u8, (tw, th), interpolation=cv2.INTER_AREA)
    hh = 42
    canvas = np.full((hh + th, tw * 2 + 6, 3), (38, 38, 42), np.uint8)
    canvas[hh:hh+th, 0:tw] = b_rz
    canvas[hh:hh+th, tw+6:tw*2+6] = a_rz
    cv2.putText(canvas, f"BEFORE (RAW)  {title}", (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (210, 210, 215), 2, cv2.LINE_AA)
    cv2.putText(canvas, "AFTER (Sony Lens Corrected + BM3D + Content-Aware Editorial Grade)", (tw + 14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (120, 225, 255), 2, cv2.LINE_AA)
    cv2.imwrite(out_path, canvas[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
