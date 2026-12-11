import os
import io
import json
import math
import time
import struct
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import cv2
from PIL import Image
import rawpy

RAW_EXTS = {".arw", ".cr2", ".cr3", ".nef", ".nrw", ".raf", ".orf", ".rw2", ".dng", ".pef", ".srw"}


def discover_raw_files(input_dirs):
    """Recursively discover camera RAW files across one or more input directories (videos untouched)."""
    if isinstance(input_dirs, str):
        input_dirs = [input_dirs]
    found = []
    seen_real = set()
    for root_dir in input_dirs:
        root_dir = os.path.abspath(root_dir)
        if not os.path.exists(root_dir):
            continue
        if os.path.isfile(root_dir):
            ext = os.path.splitext(root_dir)[1].lower()
            if ext in RAW_EXTS:
                found.append((os.path.basename(os.path.dirname(root_dir)) or "RAW", root_dir))
            continue
        for cur_root, dirs, files in os.walk(root_dir):
            # Never recurse into trash/output directories
            dirs[:] = sorted(
                d for d in dirs
                if not any(skip in d.lower() for skip in ("待删除", "_trash", "airshow_output", "__pycache__", ".git"))
            )
            rel_tag = os.path.relpath(cur_root, root_dir)
            if rel_tag == ".":
                tag = os.path.basename(root_dir) or "RAW"
            else:
                tag = rel_tag.replace("\\", "_").replace("/", "_")
            tag = "".join(c if (c.isalnum() or c in "_-") else "_" for c in tag)[:24]
            for fn in sorted(files):
                if os.path.splitext(fn)[1].lower() in RAW_EXTS:
                    fp = os.path.join(cur_root, fn)
                    rp = os.path.realpath(fp)
                    if rp not in seen_real:
                        seen_real.add(rp)
                        found.append((tag, fp))
    return found


def _extract_exif_and_preview_fast(path):
    """
    Fast header-only EXIF & embedded JPEG preview extractor for Sony ARW (reads ~400KB vs 80MB RAW),
    with automatic rawpy fallback for Canon/Nikon/Fuji/DNG files.
    """
    orient = 1
    dt_str = ""
    subsec = ""
    iso = 0
    focal = 0.0
    shutter = 0.0
    aperture = 0.0
    lens = ""
    make = ""
    model = ""
    jpg_bytes = b""

    try:
        with open(path, "rb") as f:
            hdr = f.read(131072)
            if len(hdr) >= 16 and hdr[:2] == b"II":
                def u16(o): return struct.unpack_from("<H", hdr, o)[0]
                def u32(o): return struct.unpack_from("<I", hdr, o)[0]
                def rat(o):
                    if o < 0 or o + 8 > len(hdr):
                        return 0.0
                    n, d = struct.unpack_from("<II", hdr, o)
                    return float(n) / d if d else 0.0
                def astr(o, c):
                    if o < 0 or c <= 0 or o + c > len(hdr):
                        return ""
                    return hdr[o:o + c].decode("ascii", errors="ignore").rstrip("\x00 ")

                ifd0 = u32(4)
                n0 = u16(ifd0)
                exif_ifd = 0
                sub_ifd = 0
                jpg_off = 0
                jpg_len = 0
                for i in range(n0):
                    e = ifd0 + 2 + i * 12
                    if e + 12 > len(hdr):
                        break
                    tag, typ, cnt, val = struct.unpack_from("<HHII", hdr, e)
                    if tag == 0x010F: make = astr(val, cnt)
                    elif tag == 0x0110: model = astr(val, cnt)
                    elif tag == 0x0112: orient = val & 0xFFFF
                    elif tag == 0x014A: sub_ifd = val
                    elif tag == 0x8769: exif_ifd = val
                    elif tag == 0x0201: jpg_off = val
                    elif tag == 0x0202: jpg_len = val

                next_off_pos = ifd0 + 2 + n0 * 12
                if next_off_pos + 4 <= len(hdr):
                    ifd1 = u32(next_off_pos)
                    if 0 < ifd1 < len(hdr) - 2:
                        n1 = u16(ifd1)
                        j1_o = j1_l = 0
                        for i in range(n1):
                            e = ifd1 + 2 + i * 12
                            if e + 12 > len(hdr):
                                break
                            tag, typ, cnt, val = struct.unpack_from("<HHII", hdr, e)
                            if tag == 0x0201: j1_o = val
                            elif tag == 0x0202: j1_l = val
                        if j1_l > jpg_len:
                            jpg_off, jpg_len = j1_o, j1_l

                if sub_ifd and sub_ifd + 2 < len(hdr):
                    ns = u16(sub_ifd)
                    js_o = js_l = 0
                    for i in range(ns):
                        e = sub_ifd + 2 + i * 12
                        if e + 12 > len(hdr):
                            break
                        tag, typ, cnt, val = struct.unpack_from("<HHII", hdr, e)
                        if tag == 0x0201: js_o = val
                        elif tag == 0x0202: js_l = val
                    if js_l > jpg_len:
                        jpg_off, jpg_len = js_o, js_l

                if exif_ifd and exif_ifd + 2 < len(hdr):
                    ne = u16(exif_ifd)
                    for i in range(ne):
                        e = exif_ifd + 2 + i * 12
                        if e + 12 > len(hdr):
                            break
                        tag, typ, cnt, val = struct.unpack_from("<HHII", hdr, e)
                        if tag == 0x829A: shutter = rat(val)
                        elif tag == 0x829D: aperture = rat(val)
                        elif tag == 0x8827: iso = val & 0xFFFF
                        elif tag == 0x9003: dt_str = astr(val, cnt)
                        elif tag == 0x9291:
                            subsec = astr(e + 8, cnt) if cnt <= 4 else astr(val, cnt)
                        elif tag == 0x920A: focal = rat(val)
                        elif tag == 0xA434: lens = astr(val, cnt)

                if jpg_off > 0 and 10000 < jpg_len < 18_000_000:
                    f.seek(jpg_off)
                    jpg_bytes = f.read(jpg_len)
    except Exception:
        pass

    rgb = None
    if jpg_bytes:
        try:
            with Image.open(io.BytesIO(jpg_bytes)) as im:
                rgb = np.array(im.convert("RGB"), dtype=np.uint8)
        except Exception:
            rgb = None

    if rgb is None:
        try:
            with rawpy.imread(path) as raw:
                try:
                    th = raw.extract_thumb()
                    if th.format == rawpy.ThumbFormat.JPEG:
                        with Image.open(io.BytesIO(th.data)) as im:
                            rgb = np.array(im.convert("RGB"), dtype=np.uint8)
                    elif th.format == rawpy.ThumbFormat.BITMAP:
                        rgb = np.asarray(th.data, dtype=np.uint8)
                except Exception:
                    rgb = raw.postprocess(use_camera_wb=True, half_size=True, output_bps=8)
        except Exception:
            rgb = None

    if rgb is not None:
        if orient == 6:
            rgb = np.ascontiguousarray(np.rot90(rgb, -1))
        elif orient == 8:
            rgb = np.ascontiguousarray(np.rot90(rgb, 1))
        elif orient == 3:
            rgb = np.ascontiguousarray(np.rot90(rgb, 2))

    ts = 0.0
    if dt_str:
        try:
            dt_obj = datetime.strptime(dt_str[:19], "%Y:%m:%d %H:%M:%S")
            ts = dt_obj.timestamp()
            if subsec.isdigit():
                ts += float("0." + subsec[:3])
        except Exception:
            ts = os.path.getmtime(path)
    else:
        ts = os.path.getmtime(path)

    meta = {
        "make": make,
        "model": model,
        "orient": orient,
        "datetime": dt_str,
        "timestamp": round(ts, 3),
        "iso": int(iso),
        "focal_mm": round(float(focal), 1),
        "shutter": round(float(shutter), 6),
        "aperture": round(float(aperture), 1),
        "lens": lens,
    }
    return rgb, meta


def _analyze_one_raw(args):
    idx_raw, tag, path, thumb_dir, thumb_long = args
    fname = os.path.basename(path)
    stem = os.path.splitext(fname)[0]
    uid = f"{tag}_{stem}"
    rgb, meta = _extract_exif_and_preview_fast(path)
    if rgb is None:
        return {
            "uid": uid, "tag": tag, "filename": fname, "path": path, "ok": False,
            **meta,
        }

    H, W = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) * (1.0 / 255.0)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3) * 0.25
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3) * 0.25
    gmag = np.hypot(gx, gy)
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))

    # Peak local sharpness (focus-plane insensitive to large empty sky!)
    tenengrad_p985 = float(np.percentile(gmag, 98.5))
    tenengrad_p995 = float(np.percentile(gmag, 99.5))
    lap_p99 = float(np.percentile(lap, 99.0))
    sharpness = round(tenengrad_p985 * 100.0 + lap_p99 * 35.0, 2)

    # Exposure & sky/color telemetry for deterministic auto-routing
    p05, p50, p85, p98 = [round(float(v), 3) for v in np.percentile(gray, [5, 50, 85, 98])]
    clipped_hi = round(float(np.mean(gray >= 0.985)) * 100.0, 2)
    clipped_lo = round(float(np.mean(gray <= 0.020)) * 100.0, 2)

    rf = rgb[::4, ::4].astype(np.float32) * (1.0 / 255.0)
    R, G, B = rf[:, :, 0], rf[:, :, 1], rf[:, :, 2]
    blue_sky_mask = (B > R + 0.06) & (B > G + 0.01) & (B > 0.35)
    blue_sky_pct = round(float(np.mean(blue_sky_mask)) * 100.0, 1)
    top_strip = gray[:max(8, H // 4), :]
    top_luma = round(float(np.mean(top_strip)), 3)
    bot_strip = gray[int(H * 0.72):, :]
    bot_luma = round(float(np.mean(bot_strip)), 3)
    green_pct = round(float(np.mean((G > R + 0.03) & (G > B + 0.03) & (G > 0.12))) * 100.0, 1)
    warm_pct = round(float(np.mean((R > B + 0.14) & (R > 0.30))) * 100.0, 1)

    # Save upright compact thumbnail via PIL (100% Unicode-safe!)
    sc = min(1.0, float(thumb_long) / max(H, W))
    tw, th = max(32, int(round(W * sc))), max(32, int(round(H * sc)))
    th_rgb = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_AREA)
    thumb_path = os.path.join(thumb_dir, f"{uid}.jpg")
    Image.fromarray(th_rgb).save(thumb_path, format="JPEG", quality=88, subsampling=0)

    return {
        "uid": uid,
        "tag": tag,
        "filename": fname,
        "path": path,
        "thumb_path": thumb_path,
        "ok": True,
        "size_mb": round(os.path.getsize(path) / (1024.0 ** 2), 1),
        "is_vertical": bool(H > W),
        "sharpness": sharpness,
        "tenengrad_p985": round(tenengrad_p985, 4),
        "tenengrad_p995": round(tenengrad_p995, 4),
        "lap_p99": round(lap_p99, 4),
        "luma_p05": p05,
        "luma_p50": p50,
        "luma_p85": p85,
        "luma_p98": p98,
        "clipped_hi_pct": clipped_hi,
        "clipped_lo_pct": clipped_lo,
        "blue_sky_pct": blue_sky_pct,
        "top_luma": top_luma,
        "bot_luma": bot_luma,
        "green_pct": green_pct,
        "warm_pct": warm_pct,
        **meta,
    }


def _assign_bursts(items, gap_sec=2.5):
    """Cluster chronologically adjacent frames (dt <= gap_sec) into bursts and rank by sharpness."""
    valid = [it for it in items if it.get("ok")]
    valid.sort(key=lambda x: (x.get("timestamp", 0.0), x["filename"]))

    burst_id = 0
    cur_group = []
    prev_ts = None

    def flush(grp, bid):
        if not grp:
            return
        ranked = sorted(grp, key=lambda x: -x.get("sharpness", 0.0))
        sz = len(grp)
        for rank, it in enumerate(ranked, 1):
            it["burst_id"] = bid
            it["burst_size"] = sz
            it["burst_rank"] = rank
            it["is_burst_best"] = (rank == 1)

    for it in valid:
        ts = it.get("timestamp", 0.0)
        if prev_ts is None or abs(ts - prev_ts) > gap_sec:
            if cur_group:
                burst_id += 1
                flush(cur_group, burst_id)
            cur_group = [it]
        else:
            cur_group.append(it)
        prev_ts = ts
    if cur_group:
        burst_id += 1
        flush(cur_group, burst_id)
    return burst_id


def build_contact_sheets(items, out_dir, per_sheet=20, cols=4, cell_w=460, cell_h=320, title_prefix="AIRSHOW SCAN"):
    """Build Unicode-safe visual contact sheets (4x5 = 20 photos/sheet) for AI Agent or human culling."""
    os.makedirs(out_dir, exist_ok=True)
    valid = [it for it in items if it.get("ok") and os.path.exists(it.get("thumb_path", ""))]
    sheets = []
    lh = 36
    for s_idx, start in enumerate(range(0, len(valid), per_sheet), 1):
        chunk = valid[start:start + per_sheet]
        rows = math.ceil(len(chunk) / cols)
        canvas = np.full((46 + rows * (cell_h + lh), cols * cell_w, 3), (18, 20, 24), dtype=np.uint8)
        bgr = canvas[:, :, ::-1].copy()
        cv2.putText(
            bgr,
            f"{title_prefix} SHEET {s_idx:03d} (#{start+1:04d}-#{start+len(chunk):04d} / {len(valid)} RAWs)",
            (14, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (230, 240, 250), 2, cv2.LINE_AA,
        )
        for i, it in enumerate(chunk):
            with Image.open(it["thumb_path"]) as im:
                arr = np.array(im.convert("RGB"))
            ih, iw = arr.shape[:2]
            sc = min((cell_w - 10) / iw, (cell_h - 6) / ih)
            dw, dh = int(round(iw * sc)), int(round(ih * sc))
            rz = cv2.resize(arr, (dw, dh), interpolation=cv2.INTER_AREA)[:, :, ::-1]
            col, row = i % cols, i // cols
            cx, cy = col * cell_w, 46 + row * (cell_h + lh)
            ox, oy = cx + (cell_w - dw) // 2, cy + (cell_h - dh) // 2
            bgr[oy:oy + dh, ox:ox + dw] = rz
            border_c = (85, 220, 125) if it.get("is_burst_best") else (62, 66, 76)
            cv2.rectangle(bgr, (cx + 2, cy + 2), (cx + cell_w - 3, cy + cell_h + lh - 3), border_c, 1)
            sh_s = f"1/{int(round(1.0/it['shutter']))}" if 0 < it.get("shutter", 0) < 1 else f"{it.get('shutter', 0):.1f}s"
            l1 = f"{it['uid'][:26]} | B{it.get('burst_id',0):03d}({it.get('burst_rank',1)}/{it.get('burst_size',1)})"
            l2 = f"{it.get('focal_mm',0):.0f}mm {sh_s} ISO{it.get('iso',0)} | Shp:{it.get('sharpness',0):.1f} SkyB:{it.get('blue_sky_pct',0):.0f}%"
            cv2.putText(bgr, l1, (cx + 7, cy + cell_h + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (130, 240, 255), 1, cv2.LINE_AA)
            cv2.putText(bgr, l2, (cx + 7, cy + cell_h + 31), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (195, 205, 215), 1, cv2.LINE_AA)
        sp = os.path.join(out_dir, f"Sheet_{s_idx:03d}.jpg")
        Image.fromarray(bgr[:, :, ::-1]).save(sp, format="JPEG", quality=90, subsampling=0)
        sheets.append(sp)
    return sheets


def scan_raw_folder(input_dirs, work_dir, workers=None, make_sheets=True, burst_gap_sec=2.5, on_progress=None):
    """End-to-end fast optical scan of all RAW files -> scan_index.json + thumbs + contact sheets."""
    t0 = time.time()
    os.makedirs(work_dir, exist_ok=True)
    thumb_dir = os.path.join(work_dir, "thumbs")
    sheet_dir = os.path.join(work_dir, "contact_sheets")
    os.makedirs(thumb_dir, exist_ok=True)

    raw_list = discover_raw_files(input_dirs)
    if workers is None:
        workers = max(2, min(8, (os.cpu_count() or 4) // 2))

    tasks = [(i, tag, fp, thumb_dir, 480) for i, (tag, fp) in enumerate(raw_list, 1)]
    items = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for i, res in enumerate(ex.map(_analyze_one_raw, tasks), 1):
            items.append(res)
            if on_progress and (i == 1 or i % 20 == 0 or i == len(tasks)):
                on_progress(i, len(tasks), res)

    n_bursts = _assign_bursts(items, gap_sec=burst_gap_sec)
    items.sort(key=lambda x: (x.get("timestamp", 0.0), x["filename"]))

    sheets = []
    if make_sheets and items:
        sheets = build_contact_sheets(items, sheet_dir, per_sheet=20, cols=4)

    ok_items = [x for x in items if x.get("ok")]
    from .engine import camera_db
    seen_cams = sorted({(str(x.get("make", "")).strip(), str(x.get("model", "")).strip()) for x in ok_items if x.get("model")})
    cameras_detected = []
    missing_camera_profiles = []
    for mk, md in seen_cams:
        found, prof = camera_db.lookup_camera_profile(mk, md, warn_if_missing=False)
        entry = {"make": mk, "model": md, "in_database": found, "profile_id": prof.get("profile_id", "")}
        cameras_detected.append(entry)
        if not found:
            missing_camera_profiles.append(f"{mk} {md}".strip())
    if missing_camera_profiles:
        print(
            f"[CAMERA_PROFILE_MISSING] Unregistered camera(s) detected: {missing_camera_profiles}. "
            f"AI Agent: please search the web (Adobe DNG DCP / LibRaw camconst.json / DxOMark / Lensfun) "
            f"for calibrated D65 ColorMatrix & white/black levels and register via "
            f"`airshow-pipeline camera-add` or `airshow_pipeline/assets/camera_profiles.json`!",
            flush=True,
        )

    summary = {
        "total_raws": len(items),
        "valid_raws": len(ok_items),
        "burst_clusters": n_bursts,
        "contact_sheets": len(sheets),
        "cameras_detected": cameras_detected,
        "missing_camera_profiles": missing_camera_profiles,
        "total_gb": round(sum(x.get("size_mb", 0.0) for x in ok_items) / 1024.0, 2),
        "elapsed_s": round(time.time() - t0, 2),
        "input_dirs": [os.path.abspath(d) for d in ([input_dirs] if isinstance(input_dirs, str) else input_dirs)],
        "work_dir": os.path.abspath(work_dir),
    }
    doc = {"summary": summary, "sheets": sheets, "photos": items}
    idx_path = os.path.join(work_dir, "scan_index.json")
    with open(idx_path, "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, indent=2)
    return doc, idx_path
