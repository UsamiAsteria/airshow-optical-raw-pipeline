import os
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import cv2
from PIL import Image


def save_before_after_card_pil(before_u8, after_u8, out_path, title_text, after_badge="AFTER (16-bit Optical v10 FineGrain CA-Fix, Zero AI)"):
    """Unicode-safe side-by-side Before/After comparison card (PIL JPEG, works on Linux & Windows)."""
    H, W = after_u8.shape[:2]
    is_vert = H > W
    cell_w = 960 if is_vert else 1280
    cell_h = 1380 if is_vert else 860
    sc = min((cell_w - 20) / max(W, 1), (cell_h - 20) / max(H, 1))
    dw, dh = max(32, int(round(W * sc))), max(32, int(round(H * sc)))
    b_rz = cv2.resize(before_u8, (dw, dh), interpolation=cv2.INTER_AREA)
    a_rz = cv2.resize(after_u8, (dw, dh), interpolation=cv2.INTER_AREA)

    hdr_h = 56
    canvas = np.full((hdr_h + dh + 28, dw * 2 + 36, 3), (18, 20, 24), dtype=np.uint8)
    canvas[hdr_h:hdr_h + dh, 12:12 + dw] = b_rz
    canvas[hdr_h:hdr_h + dh, 24 + dw:24 + dw * 2] = a_rz
    bgr = canvas[:, :, ::-1].copy()
    cv2.putText(bgr, title_text[:115], (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (235, 240, 248), 2, cv2.LINE_AA)
    cv2.putText(bgr, "BEFORE (16-bit Lens-Corrected RAW)", (20, hdr_h + dh + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (180, 188, 198), 1, cv2.LINE_AA)
    cv2.putText(bgr, after_badge, (32 + dw, hdr_h + dh + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (125, 235, 195), 1, cv2.LINE_AA)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    tmp = out_path + ".tmp.jpg"
    Image.fromarray(bgr[:, :, ::-1]).save(tmp, format="JPEG", quality=93, subsampling=0)
    os.replace(tmp, out_path)


def extract_1to1_crop(rgb_u8, is_flight=True, bbox=None, crop_sz=520):
    H, W = rgb_u8.shape[:2]
    if is_flight and bbox is not None:
        x0, y0, x1, y1 = bbox
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    else:
        ds = cv2.resize(rgb_u8, (max(32, W // 4), max(32, H // 4)), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(ds, cv2.COLOR_RGB2GRAY).astype(np.float32)
        mag = cv2.GaussianBlur(
            np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)),
            (0, 0), sigmaX=max(8, (W // 4) * 0.03),
        )
        hs, ws = gray.shape
        my0, my1 = int(hs * 0.14), max(int(hs * 0.14) + 1, int(hs * 0.84))
        mx0, mx1 = int(ws * 0.14), max(int(ws * 0.14) + 1, int(ws * 0.86))
        sub = mag[my0:my1, mx0:mx1]
        iy, ix = np.unravel_index(int(np.argmax(sub)), sub.shape)
        cx, cy = (mx0 + ix) * 4, (my0 + iy) * 4
    half = crop_sz // 2
    x0 = max(0, min(max(0, W - crop_sz), cx - half))
    y0 = max(0, min(max(0, H - crop_sz), cy - half))
    patch = rgb_u8[y0:y0 + crop_sz, x0:x0 + crop_sz]
    if patch.shape[0] != crop_sz or patch.shape[1] != crop_sz:
        patch = cv2.resize(patch, (crop_sz, crop_sz), interpolation=cv2.INTER_AREA)
    return patch


def audit_single_jpg(jpg_path, dng_dir=None):
    """Quantitative CA (Lateral RB_hp p99/p995, Purple, Green) + ICC 3144B + EXIF sRGB + TW% + DNG check."""
    fname = os.path.basename(jpg_path)
    with Image.open(jpg_path) as im:
        W, H = im.size
        icc = im.info.get("icc_profile", b"")
        icc_len = len(icc) if icc else 0
        cs_val = None
        try:
            cs_val = im.getexif().get_ifd(0x8769).get(0xA001, None)
        except Exception:
            cs_val = None
        im.draft("RGB", (W // 2, H // 2))
        rgb_u8 = np.array(im.convert("RGB"), dtype=np.uint8)

    tw_pct = round(float(np.mean(np.min(rgb_u8[::4, ::4], axis=2) >= 250)) * 100.0, 4)
    rgb = rgb_u8.astype(np.float32) * (1.0 / 255.0)
    h, w = rgb.shape[:2]
    R, G, B = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]

    gx = cv2.Sobel(G, cv2.CV_32F, 1, 0, ksize=3) * 0.25
    gy = cv2.Sobel(G, cv2.CV_32F, 0, 1, ksize=3) * 0.25
    gmag = np.hypot(gx, gy)
    edge_band = cv2.dilate((gmag > 0.10).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    if int(edge_band.sum()) < 300:
        rb99 = rb995 = pf99 = gf99 = 0.0
        wx, wy = W // 2, H // 2
    else:
        rg = R - G
        bg = B - G
        pf = np.maximum(0.0, np.minimum(rg, bg))
        gf = np.maximum(0.0, np.minimum(-rg, -bg))
        rb = R - B
        rb_hp = rb - cv2.blur(rb, (11, 11))
        rg_hp = rg - cv2.blur(rg, (11, 11))
        bg_hp = bg - cv2.blur(bg, (11, 11))
        pf99 = round(float(np.percentile(pf[edge_band], 99.0)), 4)
        gf99 = round(float(np.percentile(gf[edge_band], 99.0)), 4)
        rb99 = round(float(np.percentile(np.abs(rb_hp[edge_band]), 99.0)), 4)
        rb995 = round(float(np.percentile(np.abs(rb_hp[edge_band]), 99.5)), 4)
        score_map = (np.abs(rb_hp) + 1.5 * np.maximum(0.0, np.minimum(rg_hp, bg_hp)) + 1.5 * np.maximum(0.0, np.minimum(-rg_hp, -bg_hp))) * edge_band
        m = max(16, int(min(h, w) * 0.02))
        sub_sm = cv2.blur(score_map[m:-m, m:-m], (7, 7))
        iy, ix = np.unravel_index(int(np.argmax(sub_sm)), sub_sm.shape)
        wx = int((ix + m) * (W / float(w)))
        wy = int((iy + m) * (H / float(h)))

    dng_ok = None
    if dng_dir and os.path.isdir(dng_dir):
        stem = os.path.splitext(fname)[0]
        parts = stem.split("_")
        # Match either exact stem or prefix {idx}_{uid}
        cands = [f for f in os.listdir(dng_dir) if f.lower().endswith(".dng") and (f.startswith(stem[:18]) or (len(parts) >= 2 and f.startswith("_".join(parts[:2]) + "_")))]
        dng_ok = len(cands) > 0

    return {
        "filename": fname,
        "path": jpg_path,
        "width": W,
        "height": H,
        "jpg_mb": round(os.path.getsize(jpg_path) / (1024.0 ** 2), 2),
        "icc_bytes": icc_len,
        "exif_srgb": (cs_val == 1),
        "true_white_pct": tw_pct,
        "rb_hp_p99": rb99,
        "rb_hp_p995": rb995,
        "purple_p99": pf99,
        "green_p99": gf99,
        "worst_xy": [wx, wy],
        "dng_present": dng_ok,
    }


def audit_output_directory(output_dir, workers=4):
    """Run complete CA + ICC + EXIF + TW% + DNG integrity audit across an output directory."""
    t0 = time.time()
    jpg_dir = os.path.join(output_dir, "JPG")
    dng_dir = os.path.join(output_dir, "DNG")
    if not os.path.isdir(jpg_dir):
        jpg_dir = output_dir
    jpgs = [os.path.join(jpg_dir, f) for f in sorted(os.listdir(jpg_dir)) if f.lower().endswith(".jpg") and not f.endswith(".tmp.jpg")]
    if not jpgs:
        return {"summary": {"total": 0}, "photos": []}

    rows = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for r in ex.map(lambda p: audit_single_jpg(p, dng_dir=dng_dir if os.path.isdir(dng_dir) else None), jpgs):
            rows.append(r)

    rb99 = [r["rb_hp_p99"] for r in rows]
    pf99 = [r["purple_p99"] for r in rows]
    gf99 = [r["green_p99"] for r in rows]
    summary = {
        "total": len(rows),
        "icc_3144b_ok": sum(1 for r in rows if r["icc_bytes"] == 3144),
        "exif_srgb_ok": sum(1 for r in rows if r["exif_srgb"]),
        "tw_clean_ok": sum(1 for r in rows if r["true_white_pct"] < 0.05),
        "max_tw_pct": max(r["true_white_pct"] for r in rows),
        "dng_dir_files": len([f for f in os.listdir(dng_dir) if f.lower().endswith(".dng")]) if os.path.isdir(dng_dir) else 0,
        "rb_hp_p99_median": round(float(np.median(rb99)), 4),
        "rb_hp_p99_p90": round(float(np.percentile(rb99, 90)), 4),
        "purple_p99_median": round(float(np.median(pf99)), 4),
        "green_p99_median": round(float(np.median(gf99)), 4),
        "elapsed_s": round(time.time() - t0, 2),
    }

    # Generate 200%-zoom QA inspection sheet of top 8 highest edge-chroma spots
    qa_dir = os.path.join(output_dir, "QA")
    os.makedirs(qa_dir, exist_ok=True)
    top8 = sorted(rows, key=lambda r: -(r["rb_hp_p995"] + 1.2 * r["purple_p99"] + 1.2 * r["green_p99"]))[:8]
    tiles = []
    for r in top8:
        with Image.open(r["path"]) as im:
            W, H = im.size
            cw = min(220, W, H)
            wx, wy = r["worst_xy"]
            x0 = max(0, min(W - cw, wx - cw // 2))
            y0 = max(0, min(H - cw, wy - cw // 2))
            crop = np.array(im.crop((x0, y0, x0 + cw, y0 + cw)).convert("RGB"))[:, :, ::-1]
        z = cv2.resize(crop, (440, 440), interpolation=cv2.INTER_NEAREST)
        bar = np.full((38, 440, 3), (24, 44, 30), dtype=np.uint8)
        cv2.putText(bar, r["filename"][:32], (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (235, 245, 255), 1, cv2.LINE_AA)
        cv2.putText(bar, f"RB99:{r['rb_hp_p99']:.3f} P:{r['purple_p99']:.3f} G:{r['green_p99']:.3f} TW:{r['true_white_pct']:.3f}%", (6, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (145, 255, 175), 1, cv2.LINE_AA)
        tiles.append(np.vstack([bar, z]))
    if tiles:
        cols = min(4, len(tiles))
        while len(tiles) % cols != 0:
            tiles.append(np.zeros_like(tiles[0]))
        grid_rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
        proof_path = os.path.join(qa_dir, "CA_Audit_2x_Proof.jpg")
        Image.fromarray(np.vstack(grid_rows)[:, :, ::-1]).save(proof_path, format="JPEG", quality=93, subsampling=0)
        summary["ca_proof_sheet"] = proof_path

    # Also build numbered full-frame QA gallery sheets (12/page) for AI Agent visual QA!
    per_page = 12
    qa_sheets = []
    for p_idx in range(0, len(rows), per_page):
        chunk = rows[p_idx:p_idx + per_page]
        cw, ch, lh = 640, 440, 34
        cols = 4
        nrows = math.ceil(len(chunk) / cols)
        canvas = np.full((44 + nrows * (ch + lh), cols * cw, 3), (18, 20, 24), dtype=np.uint8)
        bgr = canvas[:, :, ::-1].copy()
        page_num = p_idx // per_page + 1
        cv2.putText(bgr, f"QA FULL-FRAME SHEET {page_num:02d} ({len(chunk)} exports | v10 FineGrain CA-Fix Q100 sRGB-ICC)", (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (235, 240, 248), 2, cv2.LINE_AA)
        for i, r in enumerate(chunk):
            with Image.open(r["path"]) as im:
                W, H = im.size
                im.draft("RGB", (cw, ch))
                arr = np.array(im.convert("RGB"))
            ih, iw = arr.shape[:2]
            sc = min((cw - 12) / iw, (ch - 8) / ih)
            dw, dh = int(round(iw * sc)), int(round(ih * sc))
            rz = cv2.resize(arr, (dw, dh), interpolation=cv2.INTER_AREA)[:, :, ::-1]
            col, row = i % cols, i // cols
            cx, cy = col * cw, 44 + row * (ch + lh)
            ox, oy = cx + (cw - dw) // 2, cy + (ch - dh) // 2
            bgr[oy:oy + dh, ox:ox + dw] = rz
            cv2.rectangle(bgr, (cx + 2, cy + 2), (cx + cw - 3, cy + ch + lh - 3), (62, 66, 74), 1)
            lbl = f"{r['filename'][:30]} | RB:{r['rb_hp_p99']:.2f} TW:{r['true_white_pct']:.2f}% {r['jpg_mb']:.1f}MB"
            cv2.putText(bgr, lbl, (cx + 8, cy + ch + 23), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (135, 240, 255), 1, cv2.LINE_AA)
        sp = os.path.join(qa_dir, f"QA_Full_{page_num:02d}.jpg")
        Image.fromarray(bgr[:, :, ::-1]).save(sp, format="JPEG", quality=92, subsampling=0)
        qa_sheets.append(sp)
    summary["qa_full_sheets"] = qa_sheets

    report = {"summary": summary, "photos": rows}
    rep_path = os.path.join(qa_dir, "audit_report.json")
    with open(rep_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    summary["report_path"] = rep_path
    return report
