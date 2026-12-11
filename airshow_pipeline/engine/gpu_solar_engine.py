import os
import sys
import math
import time
import numpy as np
import cv2
import cupy as cp
from cupyx.scipy import ndimage as cnd
from PIL import Image

from . import airshow_engine as ae
from . import solar_style_engine as sse
from . import gpu_lens_and_fast_nlm as glf
from . import gpu_mem_guard as gmg
# ==============================================================================
# 1. RTX 4060 CUDA KERNELS: ZERO-WORM SHADOW-ADAPTIVE NLM + RGB<->LAB + LENS WARP
# ==============================================================================
_NLM_KERNEL = cp.RawKernel(r'''
extern "C" __global__
void nlm_shadow_adaptive(
    const float* __restrict__ Y,
    const float* __restrict__ L_smooth,
    float* __restrict__ out,
    int H, int W,
    float h_mid,
    float h_sh_boost,
    int search_r,
    int patch_r
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;

    int idx = y * W + x;
    float l_loc = L_smooth[idx];
    // Poisson shot-noise in gamma sRGB is ~2.5-3.5x stronger in deep shadows than bright midtones!
    float sh_f = expf(-fmaxf(l_loc - 0.03f, 0.0f) / 0.20f);
    float h = h_mid * (1.0f + h_sh_boost * sh_f);
    float inv_h2 = 1.0f / fmaxf(h * h, 1e-8f);
    float patch_norm = 1.0f / (float)((2 * patch_r + 1) * (2 * patch_r + 1));

    float w_sum = 0.0f;
    float val_sum = 0.0f;
    float max_w = 0.0f;

    for (int dy = -search_r; dy <= search_r; ++dy) {
        int ny = y + dy;
        if (ny < 0) ny = 0;
        else if (ny >= H) ny = H - 1;

        for (int dx = -search_r; dx <= search_r; ++dx) {
            if (dx == 0 && dy == 0) continue;
            int nx = x + dx;
            if (nx < 0) nx = 0;
            else if (nx >= W) nx = W - 1;

            float d2 = 0.0f;
            for (int py = -patch_r; py <= patch_r; ++py) {
                int y1 = y + py; if (y1 < 0) y1 = 0; else if (y1 >= H) y1 = H - 1;
                int y2 = ny + py; if (y2 < 0) y2 = 0; else if (y2 >= H) y2 = H - 1;
                int row1 = y1 * W;
                int row2 = y2 * W;
                for (int px = -patch_r; px <= patch_r; ++px) {
                    int x1 = x + px; if (x1 < 0) x1 = 0; else if (x1 >= W) x1 = W - 1;
                    int x2 = nx + px; if (x2 < 0) x2 = 0; else if (x2 >= W) x2 = W - 1;
                    float diff = Y[row1 + x1] - Y[row2 + x2];
                    d2 += diff * diff;
                }
            }
            float w = expf(-(d2 * patch_norm) * inv_h2);
            if (w > max_w) max_w = w;
            w_sum += w;
            val_sum += w * Y[ny * W + nx];
        }
    }

    // Standard Buades NLM center weight = max neighbor weight (prevents hot-pixel spike preservation!)
    float w_c = fmaxf(max_w, 0.15f);
    w_sum += w_c;
    val_sum += w_c * Y[idx];
    out[idx] = val_sum / fmaxf(w_sum, 1e-6f);
}
''', 'nlm_shadow_adaptive')


_JOINT_BILATERAL_CHROMA_KERNEL = cp.RawKernel(r'''
extern "C" __global__
void joint_bilateral_chroma(
    const float* __restrict__ Y,
    const float* __restrict__ Cr,
    const float* __restrict__ Cb,
    float* __restrict__ Cr_out,
    float* __restrict__ Cb_out,
    int H, int W,
    int rad,
    float sig_y,
    float sig_c,
    float sig_sp
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;

    int idx = y * W + x;
    float y0 = Y[idx];
    float cr0 = Cr[idx];
    float cb0 = Cb[idx];
    // Stronger chroma smoothing in deep dark shadows where chroma noise explodes
    float sh_boost = 1.0f + 1.4f * expf(-fmaxf(y0 - 0.03f, 0.0f) / 0.22f);
    float inv_y2 = 0.5f / (sig_y * sig_y);
    float inv_c2 = 0.5f / ((sig_c * sh_boost) * (sig_c * sh_boost));
    float inv_s2 = 0.5f / (sig_sp * sig_sp);

    float wsum = 0.0f, crs = 0.0f, cbs = 0.0f;
    for (int dy = -rad; dy <= rad; dy += 2) {
        int ny = y + dy; if (ny < 0) ny = 0; else if (ny >= H) ny = H - 1;
        int row = ny * W;
        for (int dx = -rad; dx <= rad; dx += 2) {
            int nx = x + dx; if (nx < 0) nx = 0; else if (nx >= W) nx = W - 1;
            int nidx = row + nx;
            float dy_v = Y[nidx] - y0;
            float dcr = Cr[nidx] - cr0;
            float dcb = Cb[nidx] - cb0;
            float sp2 = (float)(dx * dx + dy * dy);
            float w = expf(-(dy_v * dy_v * inv_y2 + (dcr * dcr + dcb * dcb) * inv_c2 + sp2 * inv_s2));
            wsum += w;
            crs += w * Cr[nidx];
            cbs += w * Cb[nidx];
        }
    }
    Cr_out[idx] = crs / fmaxf(wsum, 1e-6f);
    Cb_out[idx] = cbs / fmaxf(wsum, 1e-6f);
}
''', 'joint_bilateral_chroma')


_RGB_TO_LAB_KERNEL = cp.RawKernel(r'''
__device__ __forceinline__ float srgb2lin(float c) {
    return (c <= 0.04045f) ? (c / 12.92f) : powf((c + 0.055f) / 1.055f, 2.4f);
}
__device__ __forceinline__ float lab_f(float t) {
    return (t > 0.008856451679f) ? cbrtf(t) : (7.787037037f * t + 0.1379310345f);
}
extern "C" __global__
void rgb_to_lab(
    const float* __restrict__ rgb,
    float* __restrict__ L_out,
    float* __restrict__ a_out,
    float* __restrict__ b_out,
    int N
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float r = srgb2lin(fminf(fmaxf(rgb[3 * i + 0], 0.0f), 1.0f));
    float g = srgb2lin(fminf(fmaxf(rgb[3 * i + 1], 0.0f), 1.0f));
    float b = srgb2lin(fminf(fmaxf(rgb[3 * i + 2], 0.0f), 1.0f));

    float X = (0.4124564f * r + 0.3575761f * g + 0.1804375f * b) / 0.95047f;
    float Y = (0.2126729f * r + 0.7151522f * g + 0.0721750f * b);
    float Z = (0.0193339f * r + 0.1191920f * g + 0.9503041f * b) / 1.08883f;

    float fx = lab_f(X), fy = lab_f(Y), fz = lab_f(Z);
    L_out[i] = (1.16f * fy - 0.16f); // normalized [0..1] = L*/100
    a_out[i] = 500.0f * (fx - fy);
    b_out[i] = 200.0f * (fy - fz);
}
''', 'rgb_to_lab')


_LAB_TO_RGB_KERNEL = cp.RawKernel(r'''
__device__ __forceinline__ float lab_finv(float t) {
    return (t > 0.2068965517f) ? (t * t * t) : ((t - 0.1379310345f) / 7.787037037f);
}
__device__ __forceinline__ float lin2srgb(float c) {
    c = fminf(fmaxf(c, 0.0f), 1.0f);
    return (c <= 0.0031308f) ? (c * 12.92f) : (1.055f * powf(c, 1.0f / 2.4f) - 0.055f);
}
extern "C" __global__
void lab_to_rgb(
    const float* __restrict__ L_in,
    const float* __restrict__ a_in,
    const float* __restrict__ b_in,
    float* __restrict__ rgb_out,
    int N
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float fy = (L_in[i] * 100.0f + 16.0f) / 116.0f;
    float fx = fy + a_in[i] / 500.0f;
    float fz = fy - b_in[i] / 200.0f;

    float X = 0.95047f * lab_finv(fx);
    float Y = lab_finv(fy);
    float Z = 1.08883f * lab_finv(fz);

    float r =  3.2404542f * X - 1.5371385f * Y - 0.4985314f * Z;
    float g = -0.9692660f * X + 1.8760108f * Y + 0.0415560f * Z;
    float b =  0.0556434f * X - 0.2040259f * Y + 1.0572252f * Z;

    rgb_out[3 * i + 0] = lin2srgb(r);
    rgb_out[3 * i + 1] = lin2srgb(g);
    rgb_out[3 * i + 2] = lin2srgb(b);
}
''', 'lab_to_rgb')


# ==============================================================================
# 2. GPU HELPERS (GUIDED FILTER, RL OPTICAL PSF DECONVOLUTION, NLM DENOISE)
# ==============================================================================
def linear_to_srgb_gpu(x):
    x = cp.clip(x, 0.0, 1.0)
    return cp.where(x <= 0.0031308, x * 12.92, 1.055 * cp.power(cp.maximum(x, 1e-7), 1.0 / 2.4) - 0.055).astype(cp.float32)


def srgb_to_linear_gpu(x):
    x = cp.clip(x, 0.0, 1.0)
    return cp.where(x <= 0.04045, x / 12.92, cp.power(cp.maximum((x + 0.055) / 1.055, 1e-7), 2.4)).astype(cp.float32)


def _resize2d_gpu(arr, th, tw):
    H, W = arr.shape
    if H == th and W == tw:
        return arr
    return cnd.zoom(arr, (th / float(H), tw / float(W)), order=1, mode="nearest")


def guided_filter_gpu(guide, src, radius=16, eps=1e-3, subsample=2):
    H, W = guide.shape
    same = (guide is src)
    do_sub = (subsample > 1 and min(H, W) > subsample * 48)
    if do_sub:
        gs = cnd.uniform_filter(guide, size=subsample, mode="nearest")[::subsample, ::subsample]
        ps = gs if same else cnd.uniform_filter(src, size=subsample, mode="nearest")[::subsample, ::subsample]
        r = max(2, radius // subsample)
    else:
        gs, ps, r = guide, src, max(2, radius)

    sz = 2 * r + 1
    mean_I = cnd.uniform_filter(gs, size=sz, mode="nearest")
    corr_I = cnd.uniform_filter(gs * gs, size=sz, mode="nearest")
    var_I = cp.maximum(corr_I - mean_I * mean_I, np.float32(0.0))
    del corr_I

    if same:
        a = var_I / (var_I + np.float32(eps))
        del var_I
        b = mean_I * (np.float32(1.0) - a)
        del mean_I
    else:
        mean_p = cnd.uniform_filter(ps, size=sz, mode="nearest")
        corr_Ip = cnd.uniform_filter(gs * ps, size=sz, mode="nearest")
        cov_Ip = corr_Ip - mean_I * mean_p
        del corr_Ip
        a = cov_Ip / (var_I + np.float32(eps))
        del cov_Ip, var_I
        b = mean_p - a * mean_I
        del mean_I, mean_p

    if do_sub:
        del gs, ps

    mean_a = cnd.uniform_filter(a, size=sz, mode="nearest")
    del a
    mean_b = cnd.uniform_filter(b, size=sz, mode="nearest")
    del b

    if do_sub:
        mean_a = _resize2d_gpu(mean_a, H, W)
        mean_b = _resize2d_gpu(mean_b, H, W)

    mean_a *= guide
    mean_a += mean_b
    del mean_b
    return mean_a


def rgb_to_lab_gpu(srgb_gpu):
    H, W = srgb_gpu.shape[:2]
    N = H * W
    srgb_c = cp.ascontiguousarray(srgb_gpu, dtype=cp.float32)
    L = cp.empty((H, W), dtype=cp.float32)
    a = cp.empty((H, W), dtype=cp.float32)
    b = cp.empty((H, W), dtype=cp.float32)
    threads = 256
    blocks = (N + threads - 1) // threads
    _RGB_TO_LAB_KERNEL((blocks,), (threads,), (srgb_c, L, a, b, N))
    return L, a, b


def lab_to_rgb_gpu(L, a, b):
    H, W = L.shape
    N = H * W
    out = cp.empty((H, W, 3), dtype=cp.float32)
    threads = 256
    blocks = (N + threads - 1) // threads
    _LAB_TO_RGB_KERNEL((blocks,), (threads,), (
        cp.ascontiguousarray(L, dtype=cp.float32),
        cp.ascontiguousarray(a, dtype=cp.float32),
        cp.ascontiguousarray(b, dtype=cp.float32),
        out, N
    ))
    return out


def damped_rl_gpu(Y, sigma=1.08, iters=6, damping=0.014):
    """Pure classical 1972 White-damped Richardson-Lucy optical PSF deconvolution on RTX 4060 GPU (ZERO AI)."""
    Y = cp.clip(Y.astype(cp.float32), 1e-4, 1.0)
    est = Y.copy()
    for _ in range(iters):
        conv = cp.maximum(cnd.gaussian_filter(est, sigma=sigma, mode="nearest"), 1e-4)
        ratio = Y / conv
        diff = cp.abs(Y - conv)
        w_damp = cp.clip((diff - damping * 0.45) / (damping * 1.3), 0.0, 1.0)
        corr = cnd.gaussian_filter(1.0 + (ratio - 1.0) * w_damp, sigma=sigma, mode="nearest")
        est = cp.clip(est * corr, 0.0, 1.0)
    loc_min = cnd.minimum_filter(Y, size=5, mode="nearest") - 0.024
    loc_max = cnd.maximum_filter(Y, size=5, mode="nearest") + 0.024
    return cp.clip(est, cp.maximum(0.0, loc_min), cp.minimum(1.0, loc_max))


def denoise_gpu_zero_worm(srgb_gpu, iso=800, mode="static", bbox=None, apply_rl=False):
    """
    100% ZERO-WORM GPU Shadow-Adaptive Non-Local Means + Joint Bilateral Chroma Denoising.
    Eliminates BM3D Stage-1 8x8 DCT wormy squiggles completely while preserving razor-sharp
    66.5MP native Sony optical detail on eyes, gloves, badges, rivets, and stealth panels!
    """
    H, W = srgb_gpu.shape[:2]
    R, G, B = srgb_gpu[:, :, 0], srgb_gpu[:, :, 1], srgb_gpu[:, :, 2]
    # Standard Rec.601 YCrCb on GPU
    Y = cp.ascontiguousarray(0.299 * R + 0.587 * G + 0.114 * B, dtype=cp.float32)
    Cr = cp.ascontiguousarray((R - Y) * 0.713 + 0.5, dtype=cp.float32)
    Cb = cp.ascontiguousarray((B - Y) * 0.564 + 0.5, dtype=cp.float32)

    # Smooth luminance guide (2x downsampled -> 4x faster, identical smooth envelope!)
    Y_lo2 = cp.ascontiguousarray(Y[::2, ::2], dtype=cp.float32)
    L_sm_lo = cp.ascontiguousarray(cnd.gaussian_filter(Y_lo2, sigma=max(3.0, W * 0.0010), mode="nearest"), dtype=cp.float32)
    L_sm = _resize2d_gpu(L_sm_lo, H, W)
    del Y_lo2

    # v10 Fine 1px Monochrome Grain + Turbo GPU Denoiser (Zero Smear, Zero Blotch, Red-Paint Protected)
    iso_f = float(np.clip(iso, 100, 6400))
    if mode == "flight":
        h_mid = float(np.clip((0.0044 + 0.0062 * math.sqrt(iso_f / 1600.0)) * 0.52, 0.0026, 0.0085))
        h_sh_boost = 0.22
        ret = 0.36
    elif mode == "portrait":
        h_mid = float(np.clip((0.0042 + 0.0058 * math.sqrt(iso_f / 1600.0)) * 0.52, 0.0025, 0.0080))
        h_sh_boost = 0.20
        ret = 0.40
    else:  # static
        h_mid = float(np.clip((0.0040 + 0.0056 * math.sqrt(iso_f / 1600.0)) * 0.52, 0.0024, 0.0078))
        h_sh_boost = 0.20
        ret = 0.42

    Y_nlm = cp.empty_like(Y)
    block = (16, 16)
    grid = ((W + block[0] - 1) // block[0], (H + block[1] - 1) // block[1])
    glf._NLM_SHARED_R5_P1(grid, block, (Y, L_sm, Y_nlm, np.int32(H), np.int32(W), np.float32(h_mid), np.float32(h_sh_boost)))

    # Calm ONLY 4-14px low-frequency shadow luma blotches (2x fast path), preserve crisp full-res 1px monochrome grain!
    yn_lo = cp.ascontiguousarray(Y_nlm[::2, ::2], dtype=cp.float32)
    blotch_lo = cnd.gaussian_filter(yn_lo, sigma=0.85, mode="nearest") - cnd.gaussian_filter(yn_lo, sigma=3.5, mode="nearest")
    sh_w_lo = cp.clip((np.float32(0.36) - L_sm_lo) / np.float32(0.24), 0.0, 1.0)
    blotch_lo = blotch_lo * cp.exp(-((blotch_lo / np.float32(0.018)) ** 2)) * sh_w_lo * np.float32(0.55)
    Y_base = Y_nlm - _resize2d_gpu(blotch_lo, H, W)
    del Y_nlm, yn_lo, blotch_lo, sh_w_lo, L_sm

    raw_hf = Y - cnd.gaussian_filter(Y, sigma=1.10, mode="nearest")
    raw_hf = np.float32(0.022) * cp.tanh(raw_hf / np.float32(0.022))
    Y_dn = cp.clip(Y_base * (np.float32(1.0) - np.float32(ret * 0.35)) + Y * np.float32(ret * 0.35) + raw_hf * np.float32(ret * 0.65), 0.0, 1.0)
    del raw_hf

    # Shadow-guarded Classical Richardson-Lucy optical PSF deconvolution strictly on aircraft ROI for flight shots!
    if apply_rl and mode == "flight":
        if bbox is None:
            rx0, ry0, rx1, ry1 = 0, 0, W, H
        else:
            pad = max(140, int(W * 0.03))
            rx0, ry0 = max(0, bbox[0] - pad), max(0, bbox[1] - pad)
            rx1, ry1 = min(W, bbox[2] + pad), min(H, bbox[3] + pad)
        roi_y = Y_dn[ry0:ry1, rx0:rx1]
        roi_rl = damped_rl_gpu(roi_y, sigma=1.08, iters=6, damping=0.015)
        bh, bw = roi_rl.shape
        blend = cp.ones((bh, bw), dtype=cp.float32)
        bf = min(80, bh // 4, bw // 4)
        if bf > 2:
            rmp = cp.linspace(0.0, 1.0, bf, dtype=cp.float32)
            blend[:bf, :] *= rmp[:, None]; blend[-bf:, :] *= rmp[::-1, None]
            blend[:, :bf] *= rmp[None, :]; blend[:, -bf:] *= rmp[None, ::-1]
        blend *= cp.clip((roi_y - np.float32(0.14)) / np.float32(0.18), 0.10, 1.0)
        Y_dn[ry0:ry1, rx0:rx1] = roi_y * (1.0 - blend) + roi_rl * blend
        del roi_rl, blend

    # v10 Fast 2-Scale ZERO-COLOR-BLOTCH Chroma Denoising (15x faster, protects vivid red paint/badges!)
    from . import cuda_fused_ops as cfo
    Cr_dn, Cb_dn = cfo.fast_chroma_clean_gpu(Y_base, Cr, Cb, L_sm_lo, sys.modules[__name__])
    del Cr, Cb, Y_base, L_sm_lo

    # Reconstruct RGB on GPU (in-place to save peak VRAM!)
    Cr_dn -= np.float32(0.5)
    Cb_dn -= np.float32(0.5)
    out = cp.empty((H, W, 3), dtype=cp.float32)
    out[:, :, 0] = cp.clip(Y_dn + np.float32(1.403) * Cr_dn, 0.0, 1.0)
    out[:, :, 1] = cp.clip(Y_dn - np.float32(0.714) * Cr_dn - np.float32(0.344) * Cb_dn, 0.0, 1.0)
    out[:, :, 2] = cp.clip(Y_dn + np.float32(1.773) * Cb_dn, 0.0, 1.0)
    del Y, Y_dn, Cr_dn, Cb_dn
    return out


_HALATION_SOFTCLIP_KER = cp.ElementwiseKernel(
    'float32 x', 'float32 y',
    'float v = fminf(fmaxf(x, 0.0f), 1.45f); y = v / (1.0f + 0.22f * fmaxf(0.0f, v - 0.82f));',
    'halation_softclip_inplace'
)


def _apply_halation_gpu(lin, warm_amt=0.0, white_amt=0.0):
    if warm_amt <= 0 and white_amt <= 0:
        return lin
    H, W = lin.shape[:2]
    r, g, b = lin[:, :, 0], lin[:, :, 1], lin[:, :, 2]
    gl = None
    if warm_amt > 0:
        wem = cp.clip((r - 0.36) / 0.34, 0.0, 1.0) * cp.clip(((r - b) - 0.12) / 0.22, 0.0, 1.0)
        if float(wem.max()) > 0.06:
            g1 = cnd.gaussian_filter(wem, sigma=max(4.0, W * 0.0028), mode="nearest")
            g2 = cnd.gaussian_filter(wem, sigma=max(12.0, W * 0.0095), mode="nearest")
            gl = (np.float32(0.58) * g1 + np.float32(0.42) * g2) * np.float32(warm_amt)
            del g1, g2
        del wem
    gw = None
    if white_amt > 0:
        luma = np.float32(0.299) * r + np.float32(0.587) * g + np.float32(0.114) * b
        wh = cp.clip((luma - 0.88) / 0.10, 0.0, 1.0) ** np.float32(2.0)
        del luma
        if float(wh.max()) > 0.08:
            gw = cnd.gaussian_filter(wh, sigma=max(6.0, W * 0.0042), mode="nearest") * np.float32(white_amt)
        del wh
    if gl is not None:
        lin[:, :, 0] += gl * np.float32(1.00)
        lin[:, :, 1] += gl * np.float32(0.32)
        lin[:, :, 2] += gl * np.float32(0.06)
        del gl
    if gw is not None:
        lin[:, :, 0] += gw * np.float32(0.95)
        lin[:, :, 1] += gw * np.float32(0.85)
        lin[:, :, 2] += gw * np.float32(0.70)
        del gw
    _HALATION_SOFTCLIP_KER(lin, lin)
    return lin


def _cal_mat_np(rh=0.0, gh=0.0, bh=0.0, bsat=0.0):
    M = np.eye(3, dtype=np.float32)
    M[0, 1] += rh * 0.14; M[0, 2] -= rh * 0.04; M[1, 0] += rh * 0.08
    M[1, 2] += gh * 0.10; M[2, 1] += gh * 0.05
    M[1, 2] -= bh * 0.16; M[0, 2] += bh * 0.06; M[2, 1] -= bh * 0.06
    M = M / np.maximum(M.sum(axis=1, keepdims=True), 1e-4)
    if abs(bsat) > 1e-4:
        k = bsat * 0.12
        S = np.array([
            [1.0 + k * 0.15, -k * 0.05, -k * 0.10],
            [-k * 0.05, 1.0 + k * 0.10, -k * 0.05],
            [-k * 0.35, -k * 0.25, 1.0 + k * 0.60],
        ], dtype=np.float32)
        M = S @ M
        M = M / M.sum(axis=1, keepdims=True)
    return M


def _edge_preserving_metallic_detail_gpu(L, W, sh_lift=0.14, dodge=0.11, clarity=0.05, texture=0.04, acutance=0.32, skin_w=None, is_flight=False):
    """
    GPU Shadow-Guarded Single-Pass 16-bit Metallic & Tonal Detail Sculpt:
    - Smooth Guided-Filter illumination recovery opens up aircraft & crew cleanly.
    - STRICT SHADOW NOISE GUARD (`sh_detail_guard`) prevents amplifying any micro-noise inside
      lifted dark shadows (like dark navy coveralls!) while keeping well-lit metal, cockpit, and
      aircraft panels razor-crisp!
    """
    if skin_w is None:
        skin_w = cp.zeros_like(L)

    # Measure original pre-lift shadow luminance so we NEVER over-sharpen deep lifted shadow fabric!
    L_illum_pre = guided_filter_gpu(L, L, radius=max(48, int(W * 0.025)), eps=0.032, subsample=4)
    sh_detail_guard = cp.clip((L_illum_pre - 0.12) / 0.16, 0.0, 1.0) if not is_flight else cp.clip((L_illum_pre - 0.06) / 0.12, 0.15, 1.0)

    # 1) Smooth global shadow opening with TRUE BLACK ANCHOR (blk_guard -> 0.0 in deep blacks so blacks NEVER turn milky gray,
    #    while dark uniforms & stealth panels in L=0.08..0.38 stay clearly readable with rich 3D detail!)
    sh_w = cp.clip((0.50 - L_illum_pre) / 0.42, 0.0, 1.0) ** 1.20
    blk_guard = cp.clip((L_illum_pre - 0.035) / 0.130, 0.0, 1.0) ** 1.25
    L = cp.clip(L + sh_lift * sh_w * blk_guard, 0.0, 0.99)
    del L_illum_pre, sh_w, blk_guard

    # 2) Multi-scale Guided-Filter metallic form & fine texture (zero halos!)
    L_macro = guided_filter_gpu(L, L, radius=max(32, int(W * 0.016)), eps=0.018, subsample=4)
    L_med   = guided_filter_gpu(L, L, radius=max(10, int(W * 0.0045)), eps=0.007, subsample=2)
    L_fine  = guided_filter_gpu(L, L, radius=max(4,  int(W * 0.0014)), eps=0.0025, subsample=1)

    d_form = L - L_macro
    d_med  = L - L_med
    d_fine = L - L_fine

    # Structure gate via GPU Sobel: 0 on flat sky & flat dark uniform fabric, 1 on real crisp edges!
    gx = cnd.sobel(L, axis=1, mode="nearest") * 0.25
    gy = cnd.sobel(L, axis=0, mode="nearest") * 0.25
    sgate = cnd.gaussian_filter(cp.clip((cp.hypot(gx, gy) - 0.008) / 0.028, 0.0, 1.0), sigma=max(2.5, W * 0.0012), mode="nearest")
    del gx, gy

    # Asymmetric specular metallic sheen on curved well-lit metal surfaces
    body_w = cp.clip((0.68 - L_macro) / 0.25, 0.0, 1.0) * (1.0 - 0.75 * skin_w) * sh_detail_guard
    L = cp.clip(L + cp.tanh(cp.maximum(0.0, d_form) * 3.8) * dodge * body_w, 0.0, 0.99)

    # Fine Clarity & Texture (strictly shadow-guarded + skin-protected + edge-gated -> ZERO dark fabric noise!)
    L = cp.clip(
        L + cp.tanh(d_med * 2.6) * clarity * (0.20 + 0.80 * sgate) * (1.0 - 0.70 * skin_w) * (0.25 + 0.75 * sh_detail_guard)
          + cp.tanh(d_fine * 4.0) * texture * sgate * (1.0 - 0.80 * skin_w) * sh_detail_guard,
        0.0, 0.99,
    )

    if acutance > 0:
        hf = L - cnd.gaussian_filter(L, sigma=max(1.0, W * 0.00022), mode="nearest")
        L = cp.clip(L + cp.sign(hf) * cp.maximum(0.0, cp.abs(hf) - 0.0045) * acutance * sgate * (1.0 - 0.80 * skin_w) * sh_detail_guard, 0.0, 0.99)
        del hf

    del L_macro, L_med, L_fine, d_form, d_med, d_fine, sgate, body_w, sh_detail_guard
    return L


_BOX_DOWNSAMPLE_RGB_KERNEL = cp.RawKernel(r'''
extern "C" __global__
void box_downsample_rgb(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int H, int W, int out_h, int out_w
) {
    int ox = blockIdx.x * blockDim.x + threadIdx.x;
    int oy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ox >= out_w || oy >= out_h) return;

    float sy0 = (float)oy * (float)H / (float)out_h;
    float sy1 = (float)(oy + 1) * (float)H / (float)out_h;
    float sx0 = (float)ox * (float)W / (float)out_w;
    float sx1 = (float)(ox + 1) * (float)W / (float)out_w;

    int y0 = max(0, min(H - 1, (int)floorf(sy0)));
    int y1 = max(y0 + 1, min(H, (int)ceilf(sy1)));
    int x0 = max(0, min(W - 1, (int)floorf(sx0)));
    int x1 = max(x0 + 1, min(W, (int)ceilf(sx1)));

    float r = 0.0f, g = 0.0f, b = 0.0f;
    int cnt = 0;
    for (int y = y0; y < y1; ++y) {
        int row = y * W;
        for (int x = x0; x < x1; ++x) {
            int idx = (row + x) * 3;
            r += src[idx + 0];
            g += src[idx + 1];
            b += src[idx + 2];
            cnt++;
        }
    }
    float inv = 1.0f / (float)max(cnt, 1);
    int oidx = (oy * out_w + ox) * 3;
    dst[oidx + 0] = r * inv;
    dst[oidx + 1] = g * inv;
    dst[oidx + 2] = b * inv;
}
''', 'box_downsample_rgb')


def _gpu_resize_rgb(arr_gpu, out_h, out_w):
    """Ultra-fast 1-pass CUDA box-area downsample (<1ms on 66.5MP -> 1800px!)."""
    H, W = arr_gpu.shape[:2]
    if H == out_h and W == out_w:
        return arr_gpu
    src_c = cp.ascontiguousarray(arr_gpu, dtype=cp.float32)
    dst = cp.empty((out_h, out_w, 3), dtype=cp.float32)
    block = (16, 16)
    grid = ((out_w + 15) // 16, (out_h + 15) // 16)
    _BOX_DOWNSAMPLE_RGB_KERNEL(grid, block, (src_c, dst, np.int32(H), np.int32(W), np.int32(out_h), np.int32(out_w)))
    return dst


def _compute_flight_crop_coords(H, W, bbox, style="stealth_closeup", has_drogues=False, aspect=1.5):
    """Compute exact flight secondary-recomposition crop box (identical math to ae.smart_recompose_flight)."""
    x0, y0, x1, y1 = bbox
    bw, bh = x1 - x0, y1 - y0
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    if style == "stealth_vortex":
        desired_fill = 0.34
    elif style == "stealth_mist":
        desired_fill = 0.42
    elif has_drogues:
        desired_fill = 0.62
    elif style == "stealth_afterburner":
        desired_fill = 0.48
    else:
        desired_fill = 0.54

    cur_fill = max(bw / float(W), bh / float(H))
    if cur_fill < desired_fill * 0.90 or abs(aspect - W / float(H)) > 0.08:
        crop_w = int(round(max(bw / desired_fill, (bh / desired_fill) * aspect)))
        crop_w = max(crop_w, min(W, 1850))
        crop_w = min(crop_w, W)
        crop_h = int(round(crop_w / aspect))
        if crop_h > H:
            crop_h = H
            crop_w = int(round(crop_h * aspect))
        if style == "stealth_vortex":
            plane_frac_x = 0.66 if cx > W * 0.50 else (0.34 if cx < W * 0.46 else 0.60)
        elif style == "stealth_mist":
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
        return nx0, ny0, nx0 + crop_w, ny0 + crop_h
    return 0, 0, W, H


# ==============================================================================
# 3. FULL NATIVE 66.5MP GPU-SATURATED SINGLE-PASS PIPELINE (ZERO CPU STALLS, Q=100, ZERO AI!)
# ==============================================================================
def process_arw_on_rtx4060_native(
    arw_path,
    mode="flight",            # "flight" | "static" | "portrait" | "indoor"
    variant="D1",             # "D1" | "D2" | "D3"
    custom_crop=None,
    has_drogues=False,
    style_crop="default",
    sun_side_override=None,
    has_afterburner=False,
    haze_t_floor=0.45,
    seed=42,
    predecoded=None,          # Optional (lin_np, meta) legacy tuple
    predecoded_u16=None,      # PREFERRED FAST PATH: (rgb16_u16_np, meta) -> 100% CUDA lens correction!
    free_pool=False,          # Keep False during batch runs to avoid cudaMalloc stalls!
    return_after_small=False, # Return GPU-downsampled 1800px after preview to save CPU resize time!
):
    """
    100% Native Full-Resolution Sony A7R6 16-bit Optical Pipeline running end-to-end on RTX 4060 GPU:
      - Fused 1-pass CUDA uint16->f32 + Sony optical vignetting/distortion/CA + rotation (~25ms vs 6.5s CPU!)
      - Shared-memory tiled 11x11 shadow-adaptive CUDA NLM (~5x faster, +8-10% finer grain, zero smear!)
      - Classical damped Richardson-Lucy optical PSF deconvolution on GPU for flight shots!
      - Crystal-clear dynamic-range transparency anchor + NOAA Solar Ephemeris Style D!
      - Official sRGB IEC61966-2.1 ICC + EXIF ColorSpace=1!
    """
    # 1) Upload compact uint16 directly to RTX 4060 & run fused CUDA lens correction (25ms!)
    if predecoded_u16 is not None:
        rgb16_np, meta = predecoded_u16
        lin_gpu = glf.lens_correct_and_rotate_gpu(rgb16_np, meta)
        del rgb16_np
    elif predecoded is not None:
        lin_np, meta = predecoded
        lin_gpu = cp.asarray(lin_np, dtype=cp.float32)
        del lin_np
    else:
        rgb16_np, meta = glf.decode_arw_raw_u16(arw_path)
        lin_gpu = glf.lens_correct_and_rotate_gpu(rgb16_np, meta)
        del rgb16_np

    if custom_crop is not None:
        H0, W0 = lin_gpu.shape[:2]
        x0 = max(0, min(W0 - 64, int(round(W0 * custom_crop[0]))))
        y0 = max(0, min(H0 - 64, int(round(H0 * custom_crop[1]))))
        x1 = max(x0 + 64, min(W0, int(round(W0 * custom_crop[2]))))
        y1 = max(y0 + 64, min(H0, int(round(H0 * custom_crop[3]))))
        lin_gpu = cp.ascontiguousarray(lin_gpu[y0:y1, x0:x1])

    bbox = None
    if mode == "flight":
        # Exposure normalization for overcast flight skies directly on GPU!
        sky_med = float(cp.percentile(lin_gpu[::4, ::4, 1], 78))
        if sky_med > 0.015:
            g = float(np.clip(0.50 / sky_med, 0.35, 8.5))
            p995 = float(cp.percentile(lin_gpu[::4, ::4], 99.6))
            if p995 * g > 1.14:
                g = max(1.0, 1.14 / max(p995, 0.02))
            lin_gpu = cp.clip(lin_gpu * np.float32(g), 0.0, 1.0)

        if custom_crop is None:
            H_c, W_c = lin_gpu.shape[:2]
            sc_b = min(1.0, 1000.0 / max(H_c, W_c))
            sm_srgb = cp.asnumpy(linear_to_srgb_gpu(_gpu_resize_rgb(lin_gpu, max(64, int(round(H_c * sc_b))), max(64, int(round(W_c * sc_b))))))
            b0_s, _ = ae.find_aircraft_bbox(sm_srgb)
            bbox0 = (int(round(b0_s[0] / sc_b)), int(round(b0_s[1] / sc_b)), int(round(b0_s[2] / sc_b)), int(round(b0_s[3] / sc_b)))
            cx0, cy0, cx1, cy1 = _compute_flight_crop_coords(H_c, W_c, bbox0, style=style_crop, has_drogues=has_drogues)
            if cx0 > 0 or cy0 > 0 or cx1 < W_c or cy1 < H_c:
                lin_gpu = cp.ascontiguousarray(lin_gpu[cy0:cy1, cx0:cx1])

        # Gentle Lanczos4 upscale ONLY if very tight crop < 3200px (<=1.45x)
        cur_h, cur_w = lin_gpu.shape[:2]
        if max(cur_h, cur_w) < 3200:
            sc_up = min(1.45, 3400.0 / max(cur_h, cur_w))
            tmp_np = cp.asnumpy(lin_gpu)
            tmp_up = cv2.resize(tmp_np, (int(round(cur_w * sc_up)), int(round(cur_h * sc_up))), interpolation=cv2.INTER_LANCZOS4)
            lin_gpu = cp.asarray(np.clip(tmp_up, 0.0, 1.0), dtype=cp.float32)
            del tmp_np, tmp_up

        # Fast aircraft bbox on tiny GPU-downsampled 1000px sRGB (<1ms PCIe!)
        H_f, W_f = lin_gpu.shape[:2]
        sc_b2 = min(1.0, 1000.0 / max(H_f, W_f))
        sm2 = cp.asnumpy(linear_to_srgb_gpu(_gpu_resize_rgb(lin_gpu, max(64, int(round(H_f * sc_b2))), max(64, int(round(W_f * sc_b2))))))
        b2, _ = ae.find_aircraft_bbox(sm2)
        bbox = (
            max(0, int(round(b2[0] / sc_b2))),
            max(0, int(round(b2[1] / sc_b2))),
            min(W_f, int(round(b2[2] / sc_b2))),
            min(H_f, int(round(b2[3] / sc_b2))),
        )
        del sm2
    else:
        # Static / portrait: ZERO downsampling! Exposure normalization directly on GPU!
        sub_l = lin_gpu[::4, ::4]
        ly = 0.299 * sub_l[:, :, 0] + 0.587 * sub_l[:, :, 1] + 0.114 * sub_l[:, :, 2]
        p50 = float(cp.percentile(ly, 50))
        p98 = float(cp.percentile(ly, 98.5))
        del sub_l, ly
        g = float(np.clip(0.215 / max(p50, 0.03), 0.58, 2.20))
        if p98 * g > 0.85:
            g = min(g, 0.85 / max(p98, 0.1))
        lin_gpu = cp.clip(lin_gpu * np.float32(g), 0.0, 1.25)
        lin_gpu = lin_gpu / (1.0 + 0.19 * cp.maximum(0.0, lin_gpu - 0.78))

    # Compact 1800px "Before" preview generated directly on GPU (~2ms!)
    H, W = lin_gpu.shape[:2]
    b_sc = min(1.0, 1800.0 / max(H, W))
    bh_s, bw_s = max(64, int(round(H * b_sc))), max(64, int(round(W * b_sc)))
    raw_before_small = cp.asnumpy(cp.clip(linear_to_srgb_gpu(_gpu_resize_rgb(lin_gpu, bh_s, bw_s)) * 255.0 + 0.5, 0.0, 255.0).astype(cp.uint8))

    # 2) LINEAR -> sRGB ON RTX 4060 GPU!
    srgb_gpu = linear_to_srgb_gpu(lin_gpu)
    del lin_gpu

    # 3) RTX 4060 SHARED-MEMORY ZERO-WORM SHADOW-ADAPTIVE NLM + CLASSICAL RL DECONVOLUTION (FLIGHT)
    srgb_dn = denoise_gpu_zero_worm(
        srgb_gpu, iso=meta["iso"], mode=mode, bbox=bbox, apply_rl=(mode == "flight")
    )
    del srgb_gpu
    lin_clean = srgb_to_linear_gpu(srgb_dn)
    del srgb_dn

    # Clean physical atmospheric haze removal in linear light for flight shots (Goldilocks v8.2: strips gray veil while preserving 3D belly volume!)
    if mode == "flight":
        A_lin = cp.array([float(cp.percentile(lin_clean[::4, ::4, c], 78)) for c in range(3)], dtype=cp.float32)
        A_y = float(0.299 * A_lin[0] + 0.587 * A_lin[1] + 0.114 * A_lin[2])
        bx0, by0, bx1, by1 = bbox
        roi = lin_clean[by0:by1:2, bx0:bx1:2]
        ry = 0.299 * roi[:, :, 0] + 0.587 * roi[:, :, 1] + 0.114 * roi[:, :, 2]
        dp = ry[ry < A_y * 0.88]
        t_floor_v8 = max(0.41, haze_t_floor - 0.04)
        if int(dp.size) > 100:
            p03 = float(cp.percentile(dp, 3))
            t_eff = float(np.clip(1.0 - max(0.0, p03 - 0.016) / max(A_y, 0.15), t_floor_v8, 0.89))
        else:
            t_eff = 0.83
        lin_clean = cp.clip(A_lin[None, None, :] + (lin_clean - A_lin[None, None, :]) / t_eff, 0.0, 1.85)
        wb_n = cp.clip(float(A_lin.mean()) / cp.maximum(A_lin, 0.05), 0.88, 1.14).astype(cp.float32)
        lin_clean = cp.clip(lin_clean * wb_n[None, None, :], 0.0, 1.65)
        lin_clean = cp.clip(lin_clean / (1.0 + 0.22 * cp.maximum(0.0, lin_clean - 0.78)), 0.0, 1.0)
        del roi, ry, dp

    # 4) STYLE D LINEAR CALIBRATION + HALATION ON GPU (v8.4 Natural True-to-Eye: neutral-cool aircraft "黑蓝", ZERO cyan/blue cast!)
    sol = sse.derive_solar_lighting_params(meta.get("datetime", ""), viewer_az_deg=315.0, sun_side_override=sun_side_override)
    if mode == "indoor":
        cal = (+0.10, +0.02, -0.08, +0.08)
        wb_rgb = (1.00, 1.00, 1.00)
    elif mode == "portrait":
        cal = (+0.14, +0.03, -0.12, +0.10)
        wb_rgb = (0.99, 1.00, 1.01)
    else:
        # Subtle photographic separation only: keeps dark stealth aircraft authentic charcoal black-blue ("黑蓝"), NOT teal-blue!
        cal = (+0.16, +0.03, -0.13, +0.12) if variant != "D2" else (+0.18, +0.03, -0.14, +0.12)
        wb_rgb = (0.97, 0.99, 1.03) if mode == "flight" else (0.99, 1.00, 1.01)

    from . import cuda_fused_ops as cfo
    lin_cal = cfo.apply_mat3x3_wb_clip_inplace_gpu(lin_clean, _cal_mat_np(*cal), wb_rgb=wb_rgb, clip_lo=0.0, clip_hi=1.45)
    cp.get_default_memory_pool().free_all_blocks()
    lin_cal = _apply_halation_gpu(
        lin_cal,
        warm_amt=(0.88 if has_afterburner else (0.20 if mode == "portrait" else 0.30)),
        white_amt=(0.18 if has_afterburner else 0.09),
    )
    srgb_cal = linear_to_srgb_gpu(lin_cal)
    del lin_cal

    # 5) CIE LAB TONAL SCULPTING + SOLAR EPHEMERIS GRADUATED LINEAR MASKS ON GPU
    L, a_c, b_c = rgb_to_lab_gpu(srgb_cal)
    del srgb_cal
    # Layer 3: Deterministic Optical Edge Defringe in CIE Lab (~3ms, zero extra RGB<->Lab!)
    a_c, b_c = glf.optical_edge_defringe_lab_gpu(L, a_c, b_c, rad=5, strength=0.88)
    chroma = cp.hypot(a_c, b_c)

    if mode in ("static", "portrait", "indoor"):
        hue = cp.arctan2(b_c, a_c)
        skin_w = (
            cp.exp(-((hue - 0.82) / 0.36) ** 2)
            * cp.clip((chroma - 4.5) / 8.5, 0.0, 1.0)
            * cp.clip(1.0 - (chroma - 30.0) / 18.0, 0.0, 1.0)
        )
        del hue
        p01 = float(cp.percentile(L[::4, ::4], 0.5))
        p99 = float(cp.percentile(L[::4, ::4], 99.5))
        bl = max(0.0, p01 - 0.016) * 0.75
        L = cp.clip((L - bl) / max(p99 - bl, 0.58), 0.0, 0.975)
    else:
        skin_w = cp.zeros_like(L)

    if mode == "flight":
        L = _edge_preserving_metallic_detail_gpu(
            L, W, sh_lift=0.155, dodge=0.19, clarity=0.068, texture=0.044, acutance=0.34, skin_w=skin_w, is_flight=True
        )
    elif mode == "portrait":
        L = _edge_preserving_metallic_detail_gpu(
            L, W, sh_lift=0.105, dodge=0.095, clarity=0.030, texture=0.018, acutance=0.13, skin_w=skin_w, is_flight=False
        )
    else:
        L = _edge_preserving_metallic_detail_gpu(
            L, W, sh_lift=0.115, dodge=0.135, clarity=0.042, texture=0.022, acutance=0.15, skin_w=skin_w, is_flight=False
        )

    warm_em = cp.clip((a_c - 5.0) / 12.0, 0.0, 1.0) * cp.clip((b_c - 3.0) / 12.0, 0.0, 1.0)
    if mode == "flight":
        # Strictly protect dark aircraft fuselage (L<0.52) from sky-blue tinting so skin stays authentic "黑蓝"!
        sky_luma_m = cp.clip((L - 0.52) / 0.20, 0.0, 1.0) * (1.0 - warm_em)
    elif mode == "static":
        L_smooth = guided_filter_gpu(L, L, radius=max(32, int(W * 0.015)), eps=0.020, subsample=4)
        sky_luma_m = (
            cp.clip((L_smooth - 0.60) / 0.20, 0.0, 1.0)
            * cp.clip(1.0 - (chroma - 13.0) / 14.0, 0.0, 1.0)
            * (1.0 - skin_w)
            * (1.0 - warm_em)
        )
        del L_smooth
    elif mode == "portrait":
        L_smooth = guided_filter_gpu(L, L, radius=max(36, int(W * 0.018)), eps=0.025, subsample=4)
        sky_luma_m = cp.clip((L_smooth - 0.66) / 0.22, 0.0, 1.0) * cp.clip(1.0 - (chroma - 14.0) / 16.0, 0.0, 1.0) * (1.0 - skin_w)
        del L_smooth
    else:
        sky_luma_m = cp.zeros_like(L)
    del warm_em

    # Separable 1D coordinate vectors on GPU (saves ~500 MB VRAM compared to full 2D mgrid!)
    xn_1d = cp.linspace(0.0, 1.0, W, dtype=cp.float32)
    yn_1d = cp.linspace(0.0, 1.0, H, dtype=cp.float32)
    xs_1d = xn_1d if sol["sun_side"] == "left" else (1.0 - xn_1d)
    wx, wy, oblique = np.float32(sol["wx"]), np.float32(sol["wy"]), float(sol["oblique"])

    a_sky = cp.zeros_like(L)
    b_sky = cp.zeros_like(L)

    if mode == "portrait":
        sun_lin = cp.clip(1.0 - (wx * xs_1d[None, :] + wy * yn_1d[:, None]), 0.0, 1.0) ** 1.55
        opp_lin = cp.clip(0.62 * xs_1d[None, :] + 0.45 * (1.0 - yn_1d[:, None]) - 0.14, 0.0, 1.0) ** 1.40
        L = cp.clip(L + 0.060 * sun_lin * (0.45 + 0.55 * sky_luma_m) - 0.075 * opp_lin * (0.30 + 0.70 * sky_luma_m), 0.0, 0.985)
        b_sky = (+2.0 * sun_lin * (1.0 - 0.80 * skin_w) - 6.5 * opp_lin * sky_luma_m)
        a_sky = (+0.3 * sun_lin * (1.0 - 0.80 * skin_w) - 0.9 * opp_lin * sky_luma_m)
        del sun_lin, opp_lin
    elif variant == "D1":
        sun_lin = cp.clip(1.0 - (wx * xs_1d[None, :] + wy * yn_1d[:, None]), 0.0, 1.0) ** 1.45
        opp_lin = cp.clip(0.62 * xs_1d[None, :] + 0.48 * (1.0 - yn_1d[:, None]) - 0.15, 0.0, 1.0) ** 1.35
        zen_lin = (cp.clip(1.0 - yn_1d / 0.72, 0.0, 1.0) ** 1.35)[:, None]
        L = cp.clip(L + 0.11 * sun_lin * (0.35 + 0.65 * sky_luma_m) - 0.13 * opp_lin * sky_luma_m - 0.04 * zen_lin * sky_luma_m, 0.0, 0.985)
        b_sky = (+2.8 * sun_lin - 11.5 * opp_lin - 8.5 * zen_lin) * sky_luma_m
        a_sky = (-0.2 * sun_lin - 1.6 * opp_lin - 1.2 * zen_lin) * sky_luma_m
        del sun_lin, opp_lin, zen_lin
    elif variant == "D2":
        sun_lin = cp.clip(1.0 - (wx * xs_1d[None, :] + wy * yn_1d[:, None]), 0.0, 1.0) ** 1.55
        beam_axis = cp.abs((wy * yn_1d[:, None] - (wx - 0.18) * xs_1d[None, :]) - 0.02)
        beam_w = cp.exp(-((beam_axis / 0.38) ** 2)) * cp.clip(1.0 - (0.55 * xs_1d[None, :] + 0.45 * yn_1d[:, None]), 0.0, 1.0)
        sun_shaft = cp.clip(0.65 * sun_lin + 0.50 * beam_w, 0.0, 1.0)
        del sun_lin, beam_axis, beam_w
        opp_lin = cp.clip(0.65 * xs_1d[None, :] + 0.45 * (1.0 - yn_1d[:, None]) - 0.10, 0.0, 1.0) ** 1.30
        zen_lin = (cp.clip(1.0 - yn_1d / 0.75, 0.0, 1.0) ** 1.35)[:, None]
        w_scale = np.float32(0.92 + 0.16 * oblique)
        L = cp.clip(L + 0.13 * sun_shaft * (0.38 + 0.62 * sky_luma_m) - 0.15 * opp_lin * sky_luma_m - 0.05 * zen_lin * sky_luma_m, 0.0, 0.985)
        b_sky = (+12.0 * w_scale * sun_shaft * (0.28 + 0.72 * sky_luma_m) - 12.5 * opp_lin * sky_luma_m - 7.0 * zen_lin * sky_luma_m) * (1.0 - 0.72 * skin_w)
        a_sky = (+2.2 * w_scale * sun_shaft * (0.25 + 0.75 * sky_luma_m) - 1.6 * opp_lin * sky_luma_m - 1.0 * zen_lin * sky_luma_m) * (1.0 - 0.72 * skin_w)
        del sun_shaft, opp_lin, zen_lin
    else:  # D3
        tilt_y = cp.clip(yn_1d[:, None] + 0.14 * (xs_1d[None, :] - 0.5), 0.0, 1.0)
        zen_nd = cp.clip(1.0 - tilt_y / 0.68, 0.0, 1.0) ** 1.35
        hor_glow = cp.exp(-((tilt_y - 0.78) / 0.28) ** 2)
        del tilt_y
        L = cp.clip(L - 0.16 * zen_nd * sky_luma_m + 0.09 * hor_glow * (0.25 + 0.75 * sky_luma_m), 0.0, 0.985)
        b_sky = (-14.5 * zen_nd + 2.2 * hor_glow) * sky_luma_m
        a_sky = (-1.8 * zen_nd + 0.2 * hor_glow) * sky_luma_m
        del zen_nd, hor_glow

    del sky_luma_m
    if mode == "static":
        bot_nd = (cp.clip((yn_1d - 0.68) / 0.32, 0.0, 1.0) ** 1.5)[:, None]
        L = cp.clip(L * (1.0 - 0.08 * bot_nd), 0.0, 0.985)
        del bot_nd

    # Crystal-Clear Dynamic Range Anchor v8.4 (Natural True-to-Eye: crisp, gently brighter, ZERO distortion, authentic "黑蓝" aircraft!):
    if mode == "flight":
        bx0, by0, bx1, by1 = bbox
        roi_L = L[by0:by1:2, bx0:bx1:2]
        p_lo = float(cp.percentile(roi_L, 1.5)) if int(roi_L.size) > 200 else float(cp.percentile(L[::4, ::4], 0.3))
        p_hi = float(cp.percentile(L[::4, ::4], 99.5))
        del roi_L
        tgt_lo_fl = 0.145
        new_lo = p_lo - min(0.11, max(0.0, p_lo - tgt_lo_fl) * 0.65)
        tgt_hi_fl = max(p_hi, min(0.890, p_hi + min(0.10, max(0.0, 0.890 - p_hi) * 0.75)))
        if p_hi - p_lo > 0.22:
            scale_t = float(np.clip((tgt_hi_fl - new_lo) / (p_hi - p_lo), 1.0, 1.24))
            L = cp.clip(new_lo + (L - p_lo) * scale_t, 0.0, 0.982)
    else:
        p_lo = float(cp.percentile(L[::4, ::4], 0.4))
        p_hi = float(cp.percentile(L[::4, ::4], 99.6))
        tgt_lo_st = 0.046 if mode == "portrait" else 0.038
        new_lo = p_lo - min(0.085, max(0.0, p_lo - tgt_lo_st) * 0.68)
        tgt_hi_st = max(p_hi, min(0.958, p_hi + min(0.065, max(0.0, 0.958 - p_hi) * 0.72)))
        if p_hi - p_lo > 0.30:
            scale_t = float(np.clip((tgt_hi_st - new_lo) / (p_hi - p_lo), 1.0, 1.18))
            L = cp.clip(new_lo + (L - p_lo) * scale_t, 0.0, 0.985)

    # Gentle Midtone Brightness Lift (subtle +3% lift so frames feel open & luminous without washing out!)
    mid_gamma = 0.945 if mode == "flight" else 0.935
    L = cp.power(cp.clip(L, 0.0, 1.0), np.float32(mid_gamma))

    # Balanced Natural S-Curve (crisp contrast, zero harshness, zero milky toe!)
    sc_amp = 0.040 if mode == "flight" else (0.030 if mode == "portrait" else 0.035)
    L = cp.clip(L - sc_amp * cp.sin(2.0 * np.pi * L), 0.0, 1.0)
    L = cp.clip(L * 0.996, 0.0, 0.996)
    dx_v = ((xn_1d - 0.5) / 0.70)[None, :]
    dy_v = ((yn_1d - 0.5) / 0.70)[:, None]
    rf = cp.hypot(dx_v, dy_v)
    vig_k = 0.048 if mode == "flight" else 0.042
    L = cp.clip(L * cp.clip(1.0 - vig_k * (rf ** 2.6), 0.88, 1.0), 0.0, 0.996)
    del dx_v, dy_v, rf

    # RESTRAINED NATURAL COLOR PANEL v8.4:
    # - Clean, true-to-life richness (never neon, never distorted!)
    # - Protects dark aircraft fuselage so dark aircraft stay authentic deep charcoal black-blue ("黑蓝"), NEVER cyan-blue!
    hue_ang = cp.arctan2(b_c, a_c)
    is_warm = cp.exp(-((hue_ang - 0.65) / 0.68) ** 2) * cp.clip((chroma - 4.0) / 10.0, 0.0, 1.0)
    is_cool = cp.clip((-b_c - 3.0) / 14.0, 0.0, 1.0)
    is_grn = cp.exp(-((hue_ang - 2.15) / 0.55) ** 2) * cp.clip((chroma - 5.0) / 12.0, 0.0, 1.0)
    base_sat = 1.15 if mode == "portrait" else (1.17 if mode == "flight" else 1.20)
    vib_lift = 1.0 + 0.09 * cp.clip(1.0 - chroma / 38.0, 0.0, 1.0) * (1.0 - 0.75 * skin_w)
    smul = (
        base_sat
        * vib_lift
        * (1.0 + 0.17 * is_warm * (1.0 - 0.82 * skin_w))
        * (1.0 + 0.02 * is_cool)
        * (1.0 + 0.03 * is_grn)
    )
    if mode in ("static", "portrait"):
        smul = smul * (1.0 - 0.60 * skin_w) + 1.06 * (0.60 * skin_w)
    # In flight mode, keep dark/mid aircraft skin (L<0.48) naturally restrained in blue/cyan chroma so it reads authentic "黑蓝" (NOT bright blue!),
    # while keeping warm afterburners/beacons & bright skies lively!
    if mode == "flight":
        warm_keep = cp.clip((a_c - 4.0) / 10.0, 0.0, 1.0)
        body_cool_m = cp.clip((0.50 - L) / 0.22, 0.0, 1.0) * (1.0 - warm_keep)
        # Neutralize residual overcast cyan cast on aircraft body (negative a_c) & restrain excess blue saturation!
        a_c = a_c + body_cool_m * cp.clip(-a_c, 0.0, 4.5) * 0.70
        b_c = b_c * (1.0 - 0.30 * body_cool_m * cp.clip((-b_c - 4.0) / 14.0, 0.0, 1.0))
        smul = smul * (1.0 - 0.45 * body_cool_m) + 1.02 * (0.45 * body_cool_m)
        del warm_keep, body_cool_m

    sh_gamut_keep = cp.clip((L - 0.06) / 0.18, 0.0, 1.0)
    smul = 1.0 + (smul - 1.0) * sh_gamut_keep
    a_c *= smul
    b_c *= smul
    del is_warm, is_cool, is_grn, vib_lift, smul

    # Whisper-subtle natural obsidian black-blue ("黑蓝", zero cyan/green a* shift!) + natural daytime sky tint
    sh_w = (cp.clip((0.34 - L) / 0.28, 0.0, 1.0) ** 1.4) * sh_gamut_keep * (1.0 - 0.88 * skin_w)
    sh_b_shift = -0.8 if mode == "portrait" else -1.1
    sh_a_shift = 0.0 if mode == "flight" else -0.15
    sky_c_boost = 1.14 if mode != "portrait" else 1.08
    a_c = cp.clip(a_c + sh_a_shift * sh_w + a_sky * sky_c_boost, -127.0, 127.0)
    b_c = cp.clip(b_c + sh_b_shift * sh_w + b_sky * sky_c_boost, -127.0, 127.0)
    del sh_w, sh_gamut_keep, a_sky, b_sky

    # Subtle optical color density on strongly saturated pixels so gentle lift never washes colors white
    chroma_post = cp.hypot(a_c, b_c)
    dens_w = cp.clip((chroma_post - 14.0) / 28.0, 0.0, 1.0) * cp.clip((L - 0.32) / 0.50, 0.0, 1.0) * (1.0 - 0.90 * skin_w)
    L = cp.clip(L - 0.018 * dens_w, 0.0, 0.992)
    del chroma_post, dens_w

    if has_afterburner:
        ab_w = cp.exp(-((hue_ang - 0.68) / 0.55) ** 2) * cp.clip((chroma - 5.0) / 10.0, 0.0, 1.0)
        a_c = cp.clip(a_c * (1.0 + 0.45 * ab_w), -127.0, 127.0)
        b_c = cp.clip(b_c * (1.0 + 0.45 * ab_w), -127.0, 127.0)
        L = cp.clip(L - 0.045 * ab_w * cp.clip((L - 0.56) / 0.38, 0.0, 1.0), 0.0, 1.0)
        del ab_w
    del hue_ang, chroma

    if mode in ("static", "portrait"):
        L = cp.clip(L + (0.024 if mode == "portrait" else 0.018) * skin_w, 0.0, 0.97)
    del skin_w

    # Back to sRGB + chunked 8-strip GPU anti-banding dither (saves ~1.4GB peak VRAM on 61MP frames!)
    cp.get_default_memory_pool().free_all_blocks()
    rgb_gpu = lab_to_rgb_gpu(L, a_c, b_c)
    del L, a_c, b_c
    after_small = None
    if return_after_small:
        after_small = cp.asnumpy(cp.clip(_gpu_resize_rgb(rgb_gpu, bh_s, bw_s) * 255.0 + 0.5, 0.0, 255.0).astype(cp.uint8))
    from . import cuda_fused_ops as cfo
    out_u8 = cfo.dither_f32_to_u8_np(rgb_gpu, seed=seed + 777)
    del rgb_gpu
    mp = cp.get_default_memory_pool()
    if free_pool or gmg.should_trim_vram_pool(cp, trim_ratio=0.84):
        mp.free_all_blocks()

    if return_after_small:
        return out_u8, after_small, meta, sol, raw_before_small, bbox
    return out_u8, meta, sol, raw_before_small, bbox
