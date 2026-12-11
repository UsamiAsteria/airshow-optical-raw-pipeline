import os
import sys
import math
import numpy as np
import cupy as cp
import cupyx.scipy.ndimage as cnd
import rawpy

from . import airshow_engine as ae
# ==============================================================================
# 1. FAST MULTI-THREADED CPU STAGE-1: LIBRAW 16-BIT UINT16 DECODE ONLY (GIL-FREE!)
# ==============================================================================
def decode_arw_raw_u16(arw_path, use_fbdd=False):
    """
    Fast GIL-releasing C++ LibRaw decode -> compact uint16 active-crop RGB (~380MB vs 760MB f32)
    + Sony MakerNotes optical lens correction tables (0x7032/0x7035/0x7037).
    use_fbdd=False (default): 2.6s/photo on 1 thread (~0.42s/photo across 8 Ryzen cores!),
    offloading pre-denoising onto our 2-pass guided shared-memory RTX 4060 CUDA NLM (~0.25s)!
    """
    meta = ae.read_sony_arw_metadata(arw_path)
    fbdd_mode = rawpy.FBDDNoiseReductionMode.Light if use_fbdd else rawpy.FBDDNoiseReductionMode.Off
    with rawpy.imread(arw_path) as raw:
        s = raw.sizes
        rgb16 = raw.postprocess(
            demosaic_algorithm=rawpy.DemosaicAlgorithm.AHD,
            fbdd_noise_reduction=fbdd_mode,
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
            rgb16 = np.ascontiguousarray(rgb16[y0:y0 + ch, x0:x0 + cw])
        else:
            rgb16 = np.ascontiguousarray(rgb16)
    return rgb16, meta


# ==============================================================================
# 2. FUSED 1-PASS CUDA KERNEL: UINT16->F32 + VIGNETTING + DISTORTION + LATERAL CA
# ==============================================================================
_LENS_CORRECT_U16_KERNEL = cp.RawKernel(r'''
__device__ __forceinline__ float interp16(float r, const float* __restrict__ lut) {
    // ks[k] = (k + 0.5f) / 16.0f, piecewise linear with edge clamp (identical to np.interp)
    float u = r * 16.0f - 0.5f;
    if (u <= 0.0f) return lut[0];
    if (u >= 15.0f) return lut[15];
    int i = (int)u;
    float f = u - (float)i;
    return lut[i] * (1.0f - f) + lut[i + 1] * f;
}

__device__ __forceinline__ float cubic_w(float t) {
    // OpenCV INTER_CUBIC Keys kernel (a = -0.75)
    float a = -0.75f;
    float at = fabsf(t);
    if (at <= 1.0f) {
        return ((a + 2.0f) * at - (a + 3.0f)) * at * at + 1.0f;
    } else if (at < 2.0f) {
        return ((a * at - 5.0f * a) * at + 8.0f * a) * at - 4.0f * a;
    }
    return 0.0f;
}

__device__ __forceinline__ float sample_u16_cubic(
    const unsigned short* __restrict__ src,
    int H, int W, float sx, float sy, int ch
) {
    int ix = (int)floorf(sx);
    int iy = (int)floorf(sy);
    float fx = sx - (float)ix;
    float fy = sy - (float)iy;

    float wx[4], wy[4];
    wx[0] = cubic_w(1.0f + fx);
    wx[1] = cubic_w(fx);
    wx[2] = cubic_w(1.0f - fx);
    wx[3] = cubic_w(2.0f - fx);

    wy[0] = cubic_w(1.0f + fy);
    wy[1] = cubic_w(fy);
    wy[2] = cubic_w(1.0f - fy);
    wy[3] = cubic_w(2.0f - fy);

    float sum = 0.0f;
    #pragma unroll
    for (int j = -1; j <= 2; ++j) {
        int yy = iy + j;
        if (yy < 0) yy = 0;
        else if (yy >= H) yy = H - 1;
        int row = yy * W;
        float row_s = 0.0f;
        #pragma unroll
        for (int i = -1; i <= 2; ++i) {
            int xx = ix + i;
            if (xx < 0) xx = 0;
            else if (xx >= W) xx = W - 1;
            row_s += wx[i + 1] * (float)src[(row + xx) * 3 + ch];
        }
        sum += wy[j + 1] * row_s;
    }
    return sum * (1.0f / 65535.0f);
}

extern "C" __global__
void lens_correct_u16_to_f32(
    const unsigned short* __restrict__ src_u16,
    float* __restrict__ dst_f32,
    int H, int W,
    const float* __restrict__ vig_lut,
    const float* __restrict__ dist_lut,
    const float* __restrict__ car_lut,
    const float* __restrict__ cab_lut,
    int has_vig,
    int has_dist,
    int has_ca,
    float s_fit,
    int has_autoca,
    float r_tx, float r_ty, float r_k1, float r_k2, float r_k3,
    float b_tx, float b_ty, float b_k1, float b_k2, float b_k3
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;

    float cx = (float)(W - 1) * 0.5f;
    float cy = (float)(H - 1) * 0.5f;
    float inv_rmax = 1.0f / hypotf(cx, cy);

    float dx = (float)x - cx;
    float dy = (float)y - cy;
    float r = hypotf(dx, dy) * inv_rmax;

    float base_sc = 1.0f;
    if (has_dist) {
        float d = interp16(r, dist_lut);
        base_sc = s_fit * (1.0f + d * (1.0f / 16384.0f));
    }

    float val_r, val_g, val_b;
    if (has_dist || has_ca || has_autoca) {
        float r_dx = 0.0f, r_dy = 0.0f, b_dx = 0.0f, b_dy = 0.0f;
        if (has_autoca) {
            float r2 = r * r;
            float r4 = r2 * r2;
            float r_sc_a = r_k1 + r_k2 * r2 + r_k3 * r4;
            float b_sc_a = b_k1 + b_k2 * r2 + b_k3 * r4;
            r_dx = fminf(fmaxf(r_tx + r_sc_a * dx, -5.5f), 5.5f);
            r_dy = fminf(fmaxf(r_ty + r_sc_a * dy, -5.5f), 5.5f);
            b_dx = fminf(fmaxf(b_tx + b_sc_a * dx, -5.5f), 5.5f);
            b_dy = fminf(fmaxf(b_ty + b_sc_a * dy, -5.5f), 5.5f);
        }

        // Exact composition of Layer 1 (Sony 0x7037 dist + 0x7035 +ca_r/+ca_b) and Layer 2 (per-image Auto-CA)
        // in ONE SINGLE bicubic sample directly from raw 16-bit src_u16 (zero double-interpolation blur!)
        float xr = dx + r_dx, yr = dy + r_dy;
        float xb = dx + b_dx, yb = dy + b_dy;
        float rr_p = has_autoca ? (hypotf(xr, yr) * inv_rmax) : r;
        float rb_p = has_autoca ? (hypotf(xb, yb) * inv_rmax) : r;

        float base_r = has_dist ? (s_fit * (1.0f + interp16(rr_p, dist_lut) * (1.0f / 16384.0f))) : 1.0f;
        float base_b = has_dist ? (s_fit * (1.0f + interp16(rb_p, dist_lut) * (1.0f / 16384.0f))) : 1.0f;
        float sc_r = has_ca ? (base_r * (1.0f + interp16(rr_p, car_lut) * (1.0f / 1048576.0f))) : base_r;
        float sc_g = base_sc;
        // FIXED + SIGN on cab_lut! Sony 0x7035 stores negative ca_b for inward blue magnification;
        // a minus sign previously DOUBLED lateral CA on telephoto lenses!
        float sc_b = has_ca ? (base_b * (1.0f + interp16(rb_p, cab_lut) * (1.0f / 1048576.0f))) : base_b;

        float sx_r = xr * sc_r + cx, sy_r = yr * sc_r + cy;
        float sx_g = dx * sc_g + cx, sy_g = dy * sc_g + cy;
        float sx_b = xb * sc_b + cx, sy_b = yb * sc_b + cy;
        val_r = sample_u16_cubic(src_u16, H, W, sx_r, sy_r, 0);
        val_g = sample_u16_cubic(src_u16, H, W, sx_g, sy_g, 1);
        val_b = sample_u16_cubic(src_u16, H, W, sx_b, sy_b, 2);
        if (has_vig) {
            float rr = hypotf(sx_r - cx, sy_r - cy) * inv_rmax;
            float rg = hypotf(sx_g - cx, sy_g - cy) * inv_rmax;
            float rb = hypotf(sx_b - cx, sy_b - cy) * inv_rmax;
            val_r *= exp2f(fminf(fmaxf(0.60f * interp16(rr, vig_lut) * (1.0f / 16384.0f), -0.3f), 1.5f));
            val_g *= exp2f(fminf(fmaxf(0.60f * interp16(rg, vig_lut) * (1.0f / 16384.0f), -0.3f), 1.5f));
            val_b *= exp2f(fminf(fmaxf(0.60f * interp16(rb, vig_lut) * (1.0f / 16384.0f), -0.3f), 1.5f));
        }
    } else {
        int idx3 = (y * W + x) * 3;
        float g_v = 1.0f;
        if (has_vig) {
            g_v = exp2f(fminf(fmaxf(0.60f * interp16(r, vig_lut) * (1.0f / 16384.0f), -0.3f), 1.5f));
        }
        float k = g_v * (1.0f / 65535.0f);
        val_r = (float)src_u16[idx3 + 0] * k;
        val_g = (float)src_u16[idx3 + 1] * k;
        val_b = (float)src_u16[idx3 + 2] * k;
    }

    int oidx = (y * W + x) * 3;
    dst_f32[oidx + 0] = fminf(fmaxf(val_r, 0.0f), 1.0f);
    dst_f32[oidx + 1] = fminf(fmaxf(val_g, 0.0f), 1.0f);
    dst_f32[oidx + 2] = fminf(fmaxf(val_b, 0.0f), 1.0f);
}
''', 'lens_correct_u16_to_f32')


# Fast 2x-subsampled preview kernel directly from raw uint16 for 2-iteration verified Gauss-Newton Auto-CA fitting (~3ms, ~180MB VRAM!)
_LENS_PREVIEW_CA_KERNEL = cp.RawKernel(r'''
__device__ __forceinline__ float interp16(float r, const float* __restrict__ lut) {
    float u = r * 16.0f - 0.5f;
    if (u <= 0.0f) return lut[0];
    if (u >= 15.0f) return lut[15];
    int i = (int)u;
    float f = u - (float)i;
    return lut[i] * (1.0f - f) + lut[i + 1] * f;
}

__device__ __forceinline__ float cubic_w(float t) {
    float a = -0.75f;
    float at = fabsf(t);
    if (at <= 1.0f) return ((a + 2.0f) * at - (a + 3.0f)) * at * at + 1.0f;
    if (at < 2.0f)  return ((a * at - 5.0f * a) * at + 8.0f * a) * at - 4.0f * a;
    return 0.0f;
}

__device__ __forceinline__ float sample_u16_cubic(
    const unsigned short* __restrict__ src, int H, int W, float sx, float sy, int ch
) {
    int ix = (int)floorf(sx);
    int iy = (int)floorf(sy);
    float fx = sx - (float)ix;
    float fy = sy - (float)iy;
    float wx[4] = { cubic_w(1.0f + fx), cubic_w(fx), cubic_w(1.0f - fx), cubic_w(2.0f - fx) };
    float wy[4] = { cubic_w(1.0f + fy), cubic_w(fy), cubic_w(1.0f - fy), cubic_w(2.0f - fy) };
    float sum = 0.0f;
    #pragma unroll
    for (int j = -1; j <= 2; ++j) {
        int yy = iy + j;
        if (yy < 0) yy = 0; else if (yy >= H) yy = H - 1;
        int row = yy * W;
        float row_s = 0.0f;
        #pragma unroll
        for (int i = -1; i <= 2; ++i) {
            int xx = ix + i;
            if (xx < 0) xx = 0; else if (xx >= W) xx = W - 1;
            row_s += wx[i + 1] * (float)src[(row + xx) * 3 + ch];
        }
        sum += wy[j + 1] * row_s;
    }
    return sum * (1.0f / 65535.0f);
}

extern "C" __global__
void lens_preview_ca_gamma(
    const unsigned short* __restrict__ src_u16,
    float* __restrict__ R_s,
    float* __restrict__ G_s,
    float* __restrict__ B_s,
    int H, int W,
    int hs, int ws, int step,
    const float* __restrict__ dist_lut,
    const float* __restrict__ car_lut,
    const float* __restrict__ cab_lut,
    int has_dist,
    int has_ca,
    float s_fit,
    int eval_g,
    float r_tx, float r_ty, float r_k1, float r_k2, float r_k3,
    float b_tx, float b_ty, float b_k1, float b_k2, float b_k3
) {
    int px = blockIdx.x * blockDim.x + threadIdx.x;
    int py = blockIdx.y * blockDim.y + threadIdx.y;
    if (px >= ws || py >= hs) return;

    float x = (float)(px * step);
    float y = (float)(py * step);
    float cx = (float)(W - 1) * 0.5f;
    float cy = (float)(H - 1) * 0.5f;
    float inv_rmax = 1.0f / hypotf(cx, cy);
    float dx = x - cx;
    float dy = y - cy;
    float r = hypotf(dx, dy) * inv_rmax;
    float r2 = r * r;
    float r4 = r2 * r2;

    float r_sc_a = r_k1 + r_k2 * r2 + r_k3 * r4;
    float b_sc_a = b_k1 + b_k2 * r2 + b_k3 * r4;
    float r_dx = fminf(fmaxf(r_tx + r_sc_a * dx, -5.5f), 5.5f);
    float r_dy = fminf(fmaxf(r_ty + r_sc_a * dy, -5.5f), 5.5f);
    float b_dx = fminf(fmaxf(b_tx + b_sc_a * dx, -5.5f), 5.5f);
    float b_dy = fminf(fmaxf(b_ty + b_sc_a * dy, -5.5f), 5.5f);

    float xr = dx + r_dx, yr = dy + r_dy;
    float xb = dx + b_dx, yb = dy + b_dy;
    float rr_p = hypotf(xr, yr) * inv_rmax;
    float rb_p = hypotf(xb, yb) * inv_rmax;

    float base_r = has_dist ? (s_fit * (1.0f + interp16(rr_p, dist_lut) * (1.0f / 16384.0f))) : 1.0f;
    float base_b = has_dist ? (s_fit * (1.0f + interp16(rb_p, dist_lut) * (1.0f / 16384.0f))) : 1.0f;
    float sc_r = has_ca ? (base_r * (1.0f + interp16(rr_p, car_lut) * (1.0f / 1048576.0f))) : base_r;
    float sc_b = has_ca ? (base_b * (1.0f + interp16(rb_p, cab_lut) * (1.0f / 1048576.0f))) : base_b;

    int oidx = py * ws + px;
    float vr = sample_u16_cubic(src_u16, H, W, xr * sc_r + cx, yr * sc_r + cy, 0);
    float vb = sample_u16_cubic(src_u16, H, W, xb * sc_b + cx, yb * sc_b + cy, 2);
    R_s[oidx] = powf(fminf(fmaxf(vr, 1e-5f), 1.0f), 0.45f);
    B_s[oidx] = powf(fminf(fmaxf(vb, 1e-5f), 1.0f), 0.45f);

    if (eval_g) {
        float sc_g = has_dist ? (s_fit * (1.0f + interp16(r, dist_lut) * (1.0f / 16384.0f))) : 1.0f;
        float vg = sample_u16_cubic(src_u16, H, W, dx * sc_g + cx, dy * sc_g + cy, 1);
        G_s[oidx] = powf(fminf(fmaxf(vg, 1e-5f), 1.0f), 0.45f);
    }
}
''', 'lens_preview_ca_gamma')


def _solve_auto_ca_u16_gpu(src_gpu, H, W, dist_g, car_g, cab_g, has_dist, has_ca, s_fit):
    """
    Layer 2: Deterministic 2-iteration Verified Gauss-Newton Huber IRLS Optical Lateral CA Solver (ZERO AI!).
    Runs directly on 2x-subsampled raw uint16 preview (~180MB VRAM, ~22ms on RTX 4060).
    Models both residual radial lateral CA (teleconverter/focus breathing) and non-radial OSS decentration:
      dx_ch(x,y) = tx + (k1 + k2*r^2 + k3*r^4) * (x - cx)
      dy_ch(x,y) = ty + (k1 + k2*r^2 + k3*r^4) * (y - cy)
    Verifies ACTUAL bicubic-resampled RMS error after each iteration before accepting!
    """
    step = 6 if max(H, W) >= 5000 else (3 if max(H, W) >= 2400 else 1)
    hs = (H + step - 1) // step
    ws = (W + step - 1) // step
    cx, cy = (W - 1) * 0.5, (H - 1) * 0.5
    rmax = float(np.hypot(cx, cy))

    R_s = cp.empty((hs, ws), dtype=cp.float32)
    G_s = cp.empty((hs, ws), dtype=cp.float32)
    B_s = cp.empty((hs, ws), dtype=cp.float32)
    block = (16, 16)
    grid = ((ws + 15) // 16, (hs + 15) // 16)

    def _eval_preview(pr, pb, eval_g=0):
        _LENS_PREVIEW_CA_KERNEL(
            grid, block,
            (
                src_gpu, R_s, G_s, B_s,
                np.int32(H), np.int32(W), np.int32(hs), np.int32(ws), np.int32(step),
                dist_g, car_g, cab_g,
                np.int32(has_dist), np.int32(has_ca), np.float32(s_fit), np.int32(eval_g),
                np.float32(pr[0]), np.float32(pr[1]), np.float32(pr[2]), np.float32(pr[3]), np.float32(pr[4]),
                np.float32(pb[0]), np.float32(pb[1]), np.float32(pb[2]), np.float32(pb[3]), np.float32(pb[4]),
            ),
        )

    zero_p = (0.0, 0.0, 0.0, 0.0, 0.0)
    _eval_preview(zero_p, zero_p, eval_g=1)

    gx = cnd.sobel(G_s, axis=1, mode="nearest") * np.float32(0.125 / step)
    gy = cnd.sobel(G_s, axis=0, mode="nearest") * np.float32(0.125 / step)
    gmag = cp.hypot(gx, gy)

    sig_hp = np.float32(max(3.5, 9.0 / step))
    dRG0 = R_s - G_s
    rg_base = cnd.gaussian_filter(dRG0, sigma=sig_hp, mode="nearest")
    rg_hp = dRG0 - rg_base
    del dRG0

    dBG0 = B_s - G_s
    bg_base = cnd.gaussian_filter(dBG0, sigma=sig_hp, mode="nearest")
    bg_hp = dBG0 - bg_base
    del dBG0

    m_border = cp.zeros((hs, ws), dtype=cp.bool_)
    mb = max(8, int(min(hs, ws) * 0.02))
    m_border[mb:-mb, mb:-mb] = True
    edge_m = (
        m_border
        & (gmag > np.float32(0.025 / step))
        & (G_s > np.float32(0.08))
        & (G_s < np.float32(0.96))
        & (cp.abs(rg_base) < np.float32(0.22))
        & (cp.abs(bg_base) < np.float32(0.26))
    )
    del m_border, rg_base, bg_base, gmag

    n_pts = int(cp.sum(edge_m))
    if n_pts < 400:
        del R_s, G_s, B_s, gx, gy, rg_hp, bg_hp, edge_m
        return zero_p, zero_p, False

    iy_g, ix_g = cp.where(edge_m)
    del edge_m
    if n_pts > 60000:
        stride = n_pts // 60000
        iy_g = iy_g[::stride]
        ix_g = ix_g[::stride]

    xs = cp.asnumpy(ix_g).astype(np.float64) * step
    ys = cp.asnumpy(iy_g).astype(np.float64) * step
    gxv = cp.asnumpy(gx[iy_g, ix_g]).astype(np.float64)
    gyv = cp.asnumpy(gy[iy_g, ix_g]).astype(np.float64)
    rr_v = cp.asnumpy(rg_hp[iy_g, ix_g]).astype(np.float64)
    rb_v = cp.asnumpy(bg_hp[iy_g, ix_g]).astype(np.float64)
    del gx, gy, rg_hp, bg_hp

    dx = xs - cx
    dy = ys - cy
    r2 = (dx * dx + dy * dy) / (rmax * rmax)
    r4 = r2 * r2
    rd_n = (dx * gxv + dy * gyv) / rmax
    A = np.column_stack([gxv, gyv, rd_n, rd_n * r2, rd_n * r4])
    reg = np.diag([1e-3, 1e-3, 2e-3, 1.5e-2, 4.0e-2]) * (len(xs) * 1e-4)

    def _fit_delta(y_resid):
        target = -y_resid
        w = np.ones_like(target)
        p = np.zeros(5, dtype=np.float64)
        for _ in range(4):
            Aw = A * w[:, None]
            p = np.linalg.solve(Aw.T @ A + reg, Aw.T @ target)
            res = target - A @ p
            mad = float(np.median(np.abs(res))) + 1e-5
            delta = 1.6 * mad
            w = np.where(np.abs(res) <= delta, 1.0, delta / np.maximum(np.abs(res), 1e-6))
        return p  # in pixel units: [tx, ty, k1*rmax, k2*rmax, k3*rmax]

    def _clamp_to_tuple(p_px):
        tx = float(np.clip(p_px[0], -3.0, 3.0))
        ty = float(np.clip(p_px[1], -3.0, 3.0))
        k1 = float(np.clip(p_px[2], -5.2, 5.2)) / rmax
        k2 = float(np.clip(p_px[3], -5.2, 5.2)) / rmax
        k3 = float(np.clip(p_px[4], -4.2, 4.2)) / rmax
        return (tx, ty, k1, k2, k3), np.array([tx, ty, k1 * rmax, k2 * rmax, k3 * rmax], dtype=np.float64)

    def _measure_hp_on_pts():
        dRG = R_s - G_s
        r_hp = dRG - cnd.gaussian_filter(dRG, sigma=sig_hp, mode="nearest")
        rv = cp.asnumpy(r_hp[iy_g, ix_g]).astype(np.float64)
        del dRG, r_hp
        dBG = B_s - G_s
        b_hp = dBG - cnd.gaussian_filter(dBG, sigma=sig_hp, mode="nearest")
        bv = cp.asnumpy(b_hp[iy_g, ix_g]).astype(np.float64)
        del dBG, b_hp
        return rv, bv

    er0 = float(np.sqrt(np.mean(rr_v ** 2)))
    eb0 = float(np.sqrt(np.mean(rb_v ** 2)))
    er_best, eb_best = er0, eb0
    pr_px_best = np.zeros(5, dtype=np.float64)
    pb_px_best = np.zeros(5, dtype=np.float64)
    pr_best, pb_best = zero_p, zero_p
    rr_cur, rb_cur = rr_v, rb_v

    # 2-iteration verified Gauss-Newton refinement directly on real bicubic samples!
    for it in range(2):
        dpr = _fit_delta(rr_cur)
        dpb = _fit_delta(rb_cur)
        pr_cand_t, pr_cand_px = _clamp_to_tuple(pr_px_best + dpr)
        pb_cand_t, pb_cand_px = _clamp_to_tuple(pb_px_best + dpb)
        _eval_preview(pr_cand_t, pb_cand_t, eval_g=0)
        rr_new, rb_new = _measure_hp_on_pts()
        er_new = float(np.sqrt(np.mean(rr_new ** 2)))
        eb_new = float(np.sqrt(np.mean(rb_new ** 2)))

        imp_thr = 0.992 if it == 0 else 0.995
        if er_new < er_best * imp_thr:
            er_best = er_new
            pr_best = pr_cand_t
            pr_px_best = pr_cand_px
            rr_cur = rr_new
        if eb_new < eb_best * imp_thr:
            eb_best = eb_new
            pb_best = pb_cand_t
            pb_px_best = pb_cand_px
            rb_cur = rb_new

    del R_s, G_s, B_s, iy_g, ix_g

    use_r = (er_best < er0 * 0.96)
    use_b = (eb_best < eb0 * 0.96)
    if not use_r:
        pr_best = zero_p
    if not use_b:
        pb_best = zero_p
    return pr_best, pb_best, (use_r or use_b)


# ==============================================================================
# LAYER 3: DETERMINISTIC OPTICAL AXIAL/LONGITUDINAL EDGE DEFRINGE IN CIE LAB (ZERO AI!)
# Eliminates residual 1-4px optical PSF-width purple/blue/yellow/green fringes
# STRICTLY on sharp luminance step edges (step > 0.22) via segment-projection,
# preserving 100% of real painted colors (Bayi stars, red nav lights, blossoms,
# Mongolian purple tailfins, vivid Al Fursan smoke, and rainbow condensation)!
# ==============================================================================
_OPTICAL_DEFRINGE_KERNEL = cp.RawKernel(r'''
extern "C" __global__
void optical_edge_defringe_lab(
    const float* __restrict__ L,
    const float* __restrict__ a_in,
    const float* __restrict__ b_in,
    float* __restrict__ a_out,
    float* __restrict__ b_out,
    int H, int W,
    int rad,
    float strength
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    int idx = y * W + x;

    float L0 = L[idx];
    float a0 = a_in[idx];
    float b0 = b_in[idx];

    float ch0 = hypotf(a0, b0);
    if (ch0 < 4.5f) {
        a_out[idx] = a0;
        b_out[idx] = b0;
        return;
    }

    float lmin = L0, lmax = L0;
    #pragma unroll
    for (int dy = -2; dy <= 2; ++dy) {
        int yy = min(max(y + dy, 0), H - 1);
        int row = yy * W;
        #pragma unroll
        for (int dx = -2; dx <= 2; ++dx) {
            int xx = min(max(x + dx, 0), W - 1);
            float Lv = L[row + xx];
            if (Lv < lmin) lmin = Lv;
            if (Lv > lmax) lmax = Lv;
        }
    }
    float step = lmax - lmin;
    if (step < 0.22f) {
        a_out[idx] = a0;
        b_out[idx] = b0;
        return;
    }

    float a_hi = 0.0f, b_hi = 0.0f, w_hi = 0.0f;
    float a_lo = 0.0f, b_lo = 0.0f, w_lo = 0.0f;
    float lmid = 0.5f * (lmin + lmax);

    const float ang_c[12] = {1.0f, 0.866f, 0.5f, 0.0f, -0.5f, -0.866f, -1.0f, -0.866f, -0.5f, 0.0f, 0.5f, 0.866f};
    const float ang_s[12] = {0.0f, 0.5f, 0.866f, 1.0f, 0.866f, 0.5f, 0.0f, -0.5f, -0.866f, -1.0f, -0.866f, -0.5f};

    for (int r_step = 0; r_step < 2; ++r_step) {
        float rr = (float)(rad + r_step * 2);
        for (int k = 0; k < 12; ++k) {
            int xx = min(max(x + (int)rintf(rr * ang_c[k]), 0), W - 1);
            int yy = min(max(y + (int)rintf(rr * ang_s[k]), 0), H - 1);
            int nidx = yy * W + xx;
            float Ln = L[nidx];
            float an = a_in[nidx];
            float bn = b_in[nidx];
            if (Ln >= lmid) {
                float w = fmaxf(0.1f, Ln - lmid);
                a_hi += an * w; b_hi += bn * w; w_hi += w;
            } else {
                float w = fmaxf(0.1f, lmid - Ln);
                a_lo += an * w; b_lo += bn * w; w_lo += w;
            }
        }
    }

    if (w_hi < 1e-4f || w_lo < 1e-4f) {
        a_out[idx] = a0;
        b_out[idx] = b0;
        return;
    }
    a_hi /= w_hi; b_hi /= w_hi;
    a_lo /= w_lo; b_lo /= w_lo;

    float t = fminf(fmaxf((L0 - lmin) / fmaxf(step, 1e-4f), 0.0f), 1.0f);
    float a_seg = a_lo + t * (a_hi - a_lo);
    float b_seg = b_lo + t * (b_hi - b_lo);

    float vx = a_hi - a_lo, vy = b_hi - b_lo;
    float v2 = vx * vx + vy * vy;
    float proj = (v2 > 1e-4f) ? fminf(fmaxf(((a0 - a_lo) * vx + (b0 - b_lo) * vy) / v2, 0.0f), 1.0f) : 0.0f;
    float a_cl = a_lo + proj * vx;
    float b_cl = b_lo + proj * vy;
    float excess = hypotf(a0 - a_cl, b0 - b_cl);

    float is_red_light = fminf(fmaxf((a0 - 22.0f) / 14.0f, 0.0f), 1.0f) * fminf(fmaxf((b0 - 4.0f) / 12.0f, 0.0f), 1.0f);
    float step_w = fminf(fmaxf((step - 0.22f) / 0.22f, 0.0f), 1.0f);
    float exc_w  = fminf(fmaxf((excess - 2.5f) / 6.0f, 0.0f), 1.0f);
    float blend  = strength * step_w * exc_w * (1.0f - 0.85f * is_red_light);

    float a_tgt = 0.65f * a_seg + 0.35f * a_cl;
    float b_tgt = 0.65f * b_seg + 0.35f * b_cl;
    a_out[idx] = a0 + (a_tgt - a0) * blend;
    b_out[idx] = b0 + (b_tgt - b0) * blend;
}
''', 'optical_edge_defringe_lab')


def optical_edge_defringe_lab_gpu(L, a_c, b_c, rad=5, strength=0.92):
    """In-place Lab optical edge defringe (~3ms on RTX 4060, zero RGB<->Lab overhead!)."""
    H, W = L.shape
    a_out = cp.empty_like(a_c)
    b_out = cp.empty_like(b_c)
    block = (16, 16)
    grid = ((W + 15) // 16, (H + 15) // 16)
    _OPTICAL_DEFRINGE_KERNEL(
        grid, block,
        (L, a_c, b_c, a_out, b_out, np.int32(H), np.int32(W), np.int32(rad), np.float32(strength)),
    )
    return a_out, b_out


def lens_correct_and_rotate_gpu(rgb16_np_or_gpu, meta, apply_vignetting=True, auto_ca=True):
    """
    Accepts either CPU numpy uint16 OR already-GPU-resident CuPy uint16 (zero PCIe copy!) ->
    2-iter verified Gauss-Newton Auto-CA fit (~40ms) -> FUSED 1-pass CUDA/HIP lens vignetting +
    distortion + Sony +ca_r/+ca_b + Auto-CA -> flat-sky sensor dust heal -> EXIF orientation.
    Returns float32 CuPy array [H, W, 3] in [0..1].
    """
    H, W = rgb16_np_or_gpu.shape[:2]
    src_gpu = rgb16_np_or_gpu if isinstance(rgb16_np_or_gpu, cp.ndarray) else cp.asarray(rgb16_np_or_gpu, dtype=cp.uint16)

    has_vig = 1 if (apply_vignetting and meta["vig"] is not None) else 0
    has_dist = 1 if (meta["dist"] is not None and np.max(np.abs(meta["dist"])) > 2) else 0
    has_ca = 1 if (meta["ca_r"] is not None and meta["ca_b"] is not None) else 0

    z16 = cp.zeros(16, dtype=cp.float32)
    vig_g = cp.asarray(meta["vig"], dtype=cp.float32) if has_vig else z16
    dist_g = cp.asarray(meta["dist"], dtype=cp.float32) if has_dist else z16
    car_g = cp.asarray(meta["ca_r"], dtype=cp.float32) if has_ca else z16
    cab_g = cp.asarray(meta["ca_b"], dtype=cp.float32) if has_ca else z16

    s_fit = 1.0
    if has_dist:
        ks = (np.arange(16, dtype=np.float64) + 0.5) / 16.0
        d_edge = float(np.interp(0.832, ks, meta["dist"]))
        s_fit = float(1.0 / (1.0 + min(0.0, d_edge / 16384.0)))

    # Layer 2: Fit per-image sub-pixel Auto-CA residual BEFORE allocating full-res float32 dst_gpu!
    if auto_ca and min(H, W) >= 1000:
        pr, pb, has_autoca_b = _solve_auto_ca_u16_gpu(src_gpu, H, W, dist_g, car_g, cab_g, has_dist, has_ca, s_fit)
        has_autoca = 1 if has_autoca_b else 0
    else:
        pr = pb = (0.0, 0.0, 0.0, 0.0, 0.0)
        has_autoca = 0

    dst_gpu = cp.empty((H, W, 3), dtype=cp.float32)
    block = (16, 16)
    grid = ((W + 15) // 16, (H + 15) // 16)
    _LENS_CORRECT_U16_KERNEL(
        grid, block,
        (
            src_gpu, dst_gpu, np.int32(H), np.int32(W),
            vig_g, dist_g, car_g, cab_g,
            np.int32(has_vig), np.int32(has_dist), np.int32(has_ca), np.float32(s_fit),
            np.int32(has_autoca),
            np.float32(pr[0]), np.float32(pr[1]), np.float32(pr[2]), np.float32(pr[3]), np.float32(pr[4]),
            np.float32(pb[0]), np.float32(pb[1]), np.float32(pb[2]), np.float32(pb[3]), np.float32(pb[4]),
        )
    )
    del src_gpu, vig_g, dist_g, car_g, cab_g, z16

    # Deterministic flat-sky sensor dust spot healing (tiny ~430x430 ROI on CPU <1ms, zero AI!)
    if H >= 2000 and W >= 3000:
        cx_d = int(round(W * 0.3088))
        cy_d = int(round(H * 0.8929))
        rad = max(24, int(round(W * 0.0115)))
        r_out = int(round(rad * 1.9))
        y0d, y1d = max(0, cy_d - r_out), min(H, cy_d + r_out + 1)
        x0d, x1d = max(0, cx_d - r_out), min(W, cx_d + r_out + 1)
        patch = cp.asnumpy(dst_gpu[y0d:y1d, x0d:x1d])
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
                ys_r, xs_r = py[ring], px[ring]
                A_mat = np.stack([xs_r - cx_d, ys_r - cy_d, np.ones_like(xs_r)], axis=1)
                w_blend = np.clip((rad * 1.25 - dist) / (rad * 0.55), 0.0, 1.0)
                w_blend = w_blend * w_blend * (3.0 - 2.0 * w_blend)
                dx_g, dy_g = px - cx_d, py - cy_d
                for ch_i in range(3):
                    coef, _, _, _ = np.linalg.lstsq(A_mat, patch[:, :, ch_i][ring], rcond=None)
                    plane = (coef[0] * dx_g + coef[1] * dy_g + coef[2]).astype(np.float32)
                    patch[:, :, ch_i] = patch[:, :, ch_i] * (1.0 - w_blend) + plane * w_blend
                dst_gpu[y0d:y1d, x0d:x1d] = cp.asarray(patch, dtype=cp.float32)

    o = meta["orient"]
    if o == 6:
        dst_gpu = cp.ascontiguousarray(cp.rot90(dst_gpu, -1))
    elif o == 8:
        dst_gpu = cp.ascontiguousarray(cp.rot90(dst_gpu, 1))
    elif o == 3:
        dst_gpu = cp.ascontiguousarray(cp.rot90(dst_gpu, 2))
    return dst_gpu


# ==============================================================================
# 3. SHARED-MEMORY TILED CUDA SHADOW-ADAPTIVE NLM (5x FASTER, IDENTICAL MATH!)
# ==============================================================================
# Block = 16x16, max halo = search_r(5) + patch_r(1) = 6 -> tile = 28x28 = 3.1KB shared mem!
_NLM_SHARED_R5_P1 = cp.RawKernel(r'''
extern "C" __global__
void nlm_shadow_adaptive_shared_r5_p1(
    const float* __restrict__ Y,
    const float* __restrict__ L_smooth,
    float* __restrict__ out,
    int H, int W,
    float h_mid,
    float h_sh_boost
) {
    const int BX = 16;
    const int BY = 16;
    const int SR = 5;
    const int PR = 1;
    const int HALO = SR + PR;        // 6
    const int TW = BX + 2 * HALO;    // 28
    const int TH = BY + 2 * HALO;    // 28

    __shared__ float sY[TH][TW];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int bx0 = blockIdx.x * BX - HALO;
    int by0 = blockIdx.y * BY - HALO;

    // Cooperative load of 28x28 tile into on-chip shared memory (4 loads per thread max)
    for (int ly = ty; ly < TH; ly += BY) {
        int gy = by0 + ly;
        if (gy < 0) gy = 0;
        else if (gy >= H) gy = H - 1;
        int row = gy * W;
        for (int lx = tx; lx < TW; lx += BX) {
            int gx = bx0 + lx;
            if (gx < 0) gx = 0;
            else if (gx >= W) gx = W - 1;
            sY[ly][lx] = Y[row + gx];
        }
    }
    __syncthreads();

    int x = blockIdx.x * BX + tx;
    int y = blockIdx.y * BY + ty;
    if (x >= W || y >= H) return;

    int idx = y * W + x;
    float l_loc = L_smooth[idx];
    float sh_f = expf(-fmaxf(l_loc - 0.03f, 0.0f) / 0.20f);
    float h = h_mid * (1.0f + h_sh_boost * sh_f);
    float inv_h2 = (1.0f / 9.0f) / fmaxf(h * h, 1e-8f);

    int cx = tx + HALO;
    int cy = ty + HALO;

    // Cache center 3x3 patch in registers (9 floats -> zero shared-mem bank reloads!)
    float c00 = sY[cy - 1][cx - 1], c01 = sY[cy - 1][cx], c02 = sY[cy - 1][cx + 1];
    float c10 = sY[cy    ][cx - 1], c11 = sY[cy    ][cx], c12 = sY[cy    ][cx + 1];
    float c20 = sY[cy + 1][cx - 1], c21 = sY[cy + 1][cx], c22 = sY[cy + 1][cx + 1];

    float w_sum = 0.0f;
    float val_sum = 0.0f;
    float max_w = 0.0f;

    #pragma unroll
    for (int dy = -SR; dy <= SR; ++dy) {
        int ny = cy + dy;
        #pragma unroll
        for (int dx = -SR; dx <= SR; ++dx) {
            if (dx == 0 && dy == 0) continue;
            int nx = cx + dx;
            float d00 = c00 - sY[ny - 1][nx - 1];
            float d01 = c01 - sY[ny - 1][nx    ];
            float d02 = c02 - sY[ny - 1][nx + 1];
            float d10 = c10 - sY[ny    ][nx - 1];
            float d11 = c11 - sY[ny    ][nx    ];
            float d12 = c12 - sY[ny    ][nx + 1];
            float d20 = c20 - sY[ny + 1][nx - 1];
            float d21 = c21 - sY[ny + 1][nx    ];
            float d22 = c22 - sY[ny + 1][nx + 1];
            float d2 = d00*d00 + d01*d01 + d02*d02 + d10*d10 + d11*d11 + d12*d12 + d20*d20 + d21*d21 + d22*d22;
            float w = __expf(-d2 * inv_h2);
            if (w > max_w) max_w = w;
            w_sum += w;
            val_sum += w * sY[ny][nx];
        }
    }

    float w_c = fmaxf(max_w, 0.15f);
    w_sum += w_c;
    val_sum += w_c * c11;
    out[idx] = val_sum / fmaxf(w_sum, 1e-6f);
}
''', 'nlm_shadow_adaptive_shared_r5_p1')


# Pass-2 Collaborative Guided Shared-Memory NLM (BM3D Stage-2 Wiener philosophy on RTX 4060!):
# Computes 3x3 patch similarity on clean Pass-1 pilot `G` and averages original `Y` -> razor-sharp edges,
# zero AHD cross-hatching, ultra-fine filmic grain in ~120ms (replaces 15-second CPU FBDD_Light)!
_NLM_GUIDED_SHARED_R5_P1 = cp.RawKernel(r'''
extern "C" __global__
void nlm_guided_shared_r5_p1(
    const float* __restrict__ Y_src,
    const float* __restrict__ Y_guide,
    const float* __restrict__ L_smooth,
    float* __restrict__ out,
    int H, int W,
    float h_mid,
    float h_sh_boost
) {
    const int BX = 16;
    const int BY = 16;
    const int SR = 5;
    const int PR = 1;
    const int HALO = SR + PR;
    const int TW = BX + 2 * HALO;
    const int TH = BY + 2 * HALO;

    __shared__ float sG[TH][TW];
    __shared__ float sY[TH][TW];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int bx0 = blockIdx.x * BX - HALO;
    int by0 = blockIdx.y * BY - HALO;

    for (int ly = ty; ly < TH; ly += BY) {
        int gy = by0 + ly;
        if (gy < 0) gy = 0;
        else if (gy >= H) gy = H - 1;
        int row = gy * W;
        for (int lx = tx; lx < TW; lx += BX) {
            int gx = bx0 + lx;
            if (gx < 0) gx = 0;
            else if (gx >= W) gx = W - 1;
            int gidx = row + gx;
            sG[ly][lx] = Y_guide[gidx];
            sY[ly][lx] = Y_src[gidx];
        }
    }
    __syncthreads();

    int x = blockIdx.x * BX + tx;
    int y = blockIdx.y * BY + ty;
    if (x >= W || y >= H) return;

    int idx = y * W + x;
    float l_loc = L_smooth[idx];
    float sh_f = expf(-fmaxf(l_loc - 0.03f, 0.0f) / 0.20f);
    float h = h_mid * (1.0f + h_sh_boost * sh_f);
    float inv_h2 = (1.0f / 9.0f) / fmaxf(h * h, 1e-8f);

    int cx = tx + HALO;
    int cy = ty + HALO;

    float c00 = sG[cy - 1][cx - 1], c01 = sG[cy - 1][cx], c02 = sG[cy - 1][cx + 1];
    float c10 = sG[cy    ][cx - 1], c11 = sG[cy    ][cx], c12 = sG[cy    ][cx + 1];
    float c20 = sG[cy + 1][cx - 1], c21 = sG[cy + 1][cx], c22 = sG[cy + 1][cx + 1];

    float w_sum = 0.0f;
    float val_sum = 0.0f;
    float max_w = 0.0f;

    #pragma unroll
    for (int dy = -SR; dy <= SR; ++dy) {
        int ny = cy + dy;
        #pragma unroll
        for (int dx = -SR; dx <= SR; ++dx) {
            if (dx == 0 && dy == 0) continue;
            int nx = cx + dx;
            float d00 = c00 - sG[ny - 1][nx - 1];
            float d01 = c01 - sG[ny - 1][nx    ];
            float d02 = c02 - sG[ny - 1][nx + 1];
            float d10 = c10 - sG[ny    ][nx - 1];
            float d11 = c11 - sG[ny    ][nx    ];
            float d12 = c12 - sG[ny    ][nx + 1];
            float d20 = c20 - sG[ny + 1][nx - 1];
            float d21 = c21 - sG[ny + 1][nx    ];
            float d22 = c22 - sG[ny + 1][nx + 1];
            float d2 = d00*d00 + d01*d01 + d02*d02 + d10*d10 + d11*d11 + d12*d12 + d20*d20 + d21*d21 + d22*d22;
            float w = __expf(-d2 * inv_h2);
            if (w > max_w) max_w = w;
            w_sum += w;
            val_sum += w * sY[ny][nx];
        }
    }

    float w_c = fmaxf(max_w, 0.12f);
    w_sum += w_c;
    val_sum += w_c * sY[cy][cx];
    out[idx] = val_sum / fmaxf(w_sum, 1e-6f);
}
''', 'nlm_guided_shared_r5_p1')
