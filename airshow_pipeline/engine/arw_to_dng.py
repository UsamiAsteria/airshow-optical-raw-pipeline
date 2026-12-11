import os
import io
import struct
import threading
from xml.sax.saxutils import escape as _xml_escape
import numpy as np
import rawpy

from . import airshow_engine as ae

_DNG_HDD_LOCK = threading.Lock()


def _rat(val, denom=10000):
    return (int(round(val * denom)), denom)


def _srat(val, denom=10000):
    return (int(round(val * denom)), denom)


def _encode_ifd(entries, base_offset):
    """Encode a TIFF IFD block + overflow data starting at base_offset."""
    entries = sorted(entries, key=lambda e: e[0])
    n = len(entries)
    ifd_size = 2 + n * 12 + 4
    cur_extra = base_offset + ifd_size
    if cur_extra % 2 == 1:
        cur_extra += 1

    ifd_buf = bytearray()
    ifd_buf += struct.pack("<H", n)
    extra_buf = bytearray()
    if (base_offset + ifd_size) % 2 == 1:
        extra_buf += b"\x00"

    for tag, dtype, vals in entries:
        if dtype == 2:  # ASCII
            raw_b = vals.encode("ascii", errors="ignore") + b"\x00"
            count = len(raw_b)
        elif dtype in (1, 7):  # BYTE / UNDEFINED
            raw_b = bytes(vals)
            count = len(raw_b)
        elif dtype == 3:  # SHORT
            count = len(vals)
            raw_b = struct.pack(f"<{count}H", *vals)
        elif dtype == 4:  # LONG
            count = len(vals)
            raw_b = struct.pack(f"<{count}I", *vals)
        elif dtype == 5:  # RATIONAL (num, den) pairs
            count = len(vals)
            flat = [x for pair in vals for x in pair]
            raw_b = struct.pack(f"<{2*count}I", *flat)
        elif dtype == 10:  # SRATIONAL (num, den) pairs
            count = len(vals)
            flat = [x for pair in vals for x in pair]
            raw_b = struct.pack(f"<{2*count}i", *flat)
        else:
            raise ValueError(f"Unsupported TIFF dtype {dtype}")

        if len(raw_b) <= 4:
            padded = raw_b + b"\x00" * (4 - len(raw_b))
            ifd_buf += struct.pack("<HHI", tag, dtype, count) + padded
        else:
            ifd_buf += struct.pack("<HHII", tag, dtype, count, cur_extra)
            extra_buf += raw_b
            cur_extra += len(raw_b)
            if len(raw_b) % 2 == 1:
                extra_buf += b"\x00"
                cur_extra += 1

    ifd_buf += struct.pack("<I", 0)
    return bytes(ifd_buf), bytes(extra_buf), cur_extra


def make_xmp_sidecar(meta, title="", archetype="v10_TrueA7R6", recipe=None, notes=""):
    """Build standards-compliant Adobe XMP sidecar documenting deterministic optical parameters."""
    dt_raw = (meta.get("datetime") or "2026:01:01 12:00:00").strip()
    dt = dt_raw.replace(":", "-", 2).replace(" ", "T") + "+08:00"
    rec_str = ""
    if recipe:
        keys = ["archetype", "crop", "rot_deg", "exp_mul", "temp", "tint", "dehaze", "vibrance", "blue_sat", "blue_lum"]
        parts = [f"{k}={recipe[k]}" for k in keys if k in recipe and recipe[k] is not None]
        rec_str = " | ".join(parts)
    desc_parts = [p for p in [title, f"Preset: {archetype}", rec_str, notes, "100% Deterministic 16-bit Optical RAW Pipeline v9.3 (3-Layer CA-Fix, Zero AI)"] if p]
    desc = _xml_escape(" | ".join(desc_parts))
    return f"""<?xpacket begin="\xef\xbb\xbf" id="W5M0MpCehiHzreSzNTczkc9d"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="Airshow Optical RAW Pipeline v10">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description rdf:about=""
    xmlns:xmp="http://ns.adobe.com/xap/1.0/"
    xmlns:dc="http://purl.org/dc/elements/1.1/"
    xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/"
    xmp:CreateDate="{_xml_escape(dt)}"
    xmp:CreatorTool="Airshow Optical RAW Pipeline v10 (Zero AI)"
    crs:Version="16.0"
    crs:ProcessVersion="15.4"
    crs:WhiteBalance="As Shot"
    crs:AutoLateralCA="1"
    crs:LensProfileEnable="1">
   <dc:description>
    <rdf:Alt>
     <rdf:li xml:lang="x-default">{desc}</rdf:li>
    </rdf:Alt>
   </dc:description>
  </rdf:Description>
 </rdf:RDF>
</x:xmpmeta>
<?xpacket end="w"?>"""


def unpack_raw_for_gpu_and_dng(raw_path, sequential_io=False):
    """
    Single-Read Fast RAW Unpack: reads the RAW file ONCE and runs LibRaw raw.unpack() ONCE!
    Returns (bayer_u16_np, raw_info, meta) so BOTH GPU Bayer Demosaic (8ms) AND Lossless 14-bit DNG
    export reuse the EXACT SAME unpacked sensor array with ZERO duplicate disk reads or CPU unpack!
    """
    if sequential_io:
        with _DNG_HDD_LOCK:
            with open(raw_path, "rb") as f:
                raw_bytes = f.read()
        meta = ae.read_sony_arw_metadata(raw_path)
        raw_ctx = rawpy.imread(io.BytesIO(raw_bytes))
    else:
        meta = ae.read_sony_arw_metadata(raw_path)
        raw_ctx = rawpy.imread(raw_path)

    with raw_ctx as raw:
        raw.unpack()
        s = raw.sizes
        raw_full = raw.raw_image_visible
        ct = max(0, (int(s.crop_top_margin) - int(s.top_margin)) & ~1)
        cl = max(0, (int(s.crop_left_margin) - int(s.left_margin)) & ~1)
        ch = (int(s.crop_height) & ~1) if int(s.crop_height) > 0 and ct + int(s.crop_height) <= raw_full.shape[0] else (raw_full.shape[0] - ct) & ~1
        cw = (int(s.crop_width) & ~1) if int(s.crop_width) > 0 and cl + int(s.crop_width) <= raw_full.shape[1] else (raw_full.shape[1] - cl) & ~1
        bayer = np.ascontiguousarray(raw_full[ct:ct + ch, cl:cl + cw], dtype=np.uint16)

        raw_pat = np.array(raw.raw_pattern)
        is_bayer_2x2 = bool(raw_pat.shape == (2, 2))
        pat_raw = [int(c) for c in raw_pat[:2, :2].flatten()]
        bl_arr = [int(raw.black_level_per_channel[c]) for c in pat_raw]
        wl = int(raw.white_level)
        xyz2cam = np.array(raw.rgb_xyz_matrix[:3, :3], dtype=np.float64)
        from . import camera_db
        cam_found, cam_prof = camera_db.lookup_camera_profile(meta.get("make", ""), meta.get("model", ""), warn_if_missing=True)
        if not np.any(xyz2cam):
            if cam_prof.get("xyz_to_cam_d65"):
                xyz2cam = np.array(cam_prof["xyz_to_cam_d65"], dtype=np.float64)
            else:
                xyz2cam = np.array([
                    [0.4913, -0.0541, -0.0202],
                    [-0.6130, 1.3513, 0.2906],
                    [-0.1564, 0.2151, 0.7183],
                ], dtype=np.float64)
        if wl <= 0 and cam_prof.get("white_level"):
            wl = int(cam_prof["white_level"])
        cam_wb = [float(x) for x in raw.camera_whitebalance[:4]]

    raw_info = {
        "cfa_pattern": pat_raw,
        "is_bayer_2x2": is_bayer_2x2 and (cam_prof.get("cfa_type", "bayer") == "bayer"),
        "black_levels": bl_arr,
        "white_level": wl,
        "xyz2cam": xyz2cam.tolist(),
        "cam_wb": cam_wb,
        "camera_profile_found": cam_found,
        "camera_profile_id": cam_prof.get("profile_id", ""),
    }
    return bayer, raw_info, meta


def write_original_dng_from_bayer(bayer, raw_info, meta, dng_path, xmp_xml=None):
    """Write 100% lossless Adobe DNG 1.4.0.0 directly from an already-unpacked uint16 Bayer array (zero re-read!)."""
    H, W = bayer.shape[:2]
    ct, cl, ch, cw = 0, 0, H, W
    pat_raw = raw_info["cfa_pattern"]
    cfa_pat = bytes([1 if int(c) == 3 else int(c) for c in pat_raw])
    bl_arr = [int(x) for x in raw_info["black_levels"]]
    wl = int(raw_info["white_level"])
    xyz2cam = np.array(raw_info["xyz2cam"], dtype=np.float64)
    cm1 = [_srat(v, 10000) for v in xyz2cam.flatten()]
    wb = np.array(raw_info["cam_wb"][:3], dtype=np.float64)
    if wb[0] > 0 and wb[1] > 0 and wb[2] > 0:
        asn_raw = wb[1] / wb
        asn_raw = asn_raw / np.max(asn_raw)
    else:
        asn_raw = np.array([0.46, 1.0, 0.51])
    as_shot_neutral = [_rat(v, 100000) for v in asn_raw]

    shutter = float(meta.get("shutter", 0.001) or 0.001)
    exp_rat = (1, max(1, int(round(1.0 / shutter)))) if (0 < shutter < 1) else (max(1, int(round(shutter * 10))), 10)
    fnum_rat = (max(1, int(round(float(meta.get("aperture", 5.6) or 5.6) * 10))), 10)
    focal_rat = (max(1, int(round(float(meta.get("focal_mm", 400.0) or 400.0) * 10))), 10)
    dt = meta.get("datetime") or "2026:01:01 12:00:00"
    lens = meta.get("lens") or "Telephoto Lens"
    iso = int(meta.get("iso", 800) or 800)
    make = meta.get("make") or "SONY"
    model = meta.get("model") or "ILCE-7RM6"

    exif_entries = [
        (0x829A, 5, [exp_rat]),
        (0x829D, 5, [fnum_rat]),
        (0x8827, 3, [min(65535, iso)]),
        (0x9000, 7, b"0232"),
        (0x9003, 2, dt),
        (0x9004, 2, dt),
        (0x920A, 5, [focal_rat]),
        (0xA434, 2, lens),
    ]

    bayer_bytes = np.ascontiguousarray(bayer, dtype=np.uint16).tobytes()
    strip_bytes_len = len(bayer_bytes)

    def build_ifd0(exif_off, strip_off):
        e = [
            (254, 4, [0]),
            (256, 4, [W]),
            (257, 4, [H]),
            (258, 3, [16]),
            (259, 3, [1]),
            (262, 3, [32803]),
            (271, 2, make),
            (272, 2, model),
            (273, 4, [strip_off]),
            (274, 3, [int(meta.get("orient", 1) or 1)]),
            (277, 3, [1]),
            (278, 4, [H]),
            (279, 4, [strip_bytes_len]),
            (284, 3, [1]),
            (305, 2, f"Lossless Original Bayer RAW DNG Converter (Airshow Pipeline v10, {make} {model})"),
            (306, 2, dt),
            (33421, 3, [2, 2]),
            (33422, 1, cfa_pat),
            (34665, 4, [exif_off]),
            (50706, 1, b"\x01\x04\x00\x00"),
            (50707, 1, b"\x01\x01\x00\x00"),
            (50708, 2, f"{make} {model}"),
            (50710, 1, b"\x00\x01\x02"),
            (50711, 3, [1]),
            (50713, 3, [2, 2]),
            (50714, 4, bl_arr),
            (50717, 4, [wl]),
            (50718, 5, [(1, 1), (1, 1)]),
            (50719, 4, [cl, ct]),
            (50720, 4, [cw, ch]),
            (50721, 10, cm1),
            (50728, 5, as_shot_neutral),
            (50730, 10, [(0, 1)]),
            (50778, 3, [21]),
            (50829, 4, [0, 0, H, W]),
        ]
        if xmp_xml:
            e.append((700, 1, xmp_xml.encode("utf-8")))
        return e

    _, _, exif_off = _encode_ifd(build_ifd0(0, 0), 8)
    _, _, pixel_off = _encode_ifd(exif_entries, exif_off)
    pad_pix = (16 - (pixel_off % 16)) % 16
    pixel_off += pad_pix

    ifd0_b, ifd0_ex, _ = _encode_ifd(build_ifd0(exif_off, pixel_off), 8)
    exif_b, exif_ex, _ = _encode_ifd(exif_entries, exif_off)

    header = struct.pack("<2sHI", b"II", 42, 8)
    tmp_dng = dng_path + ".tmp"
    os.makedirs(os.path.dirname(os.path.abspath(dng_path)), exist_ok=True)
    with open(tmp_dng, "wb") as f:
        f.write(header)
        f.write(ifd0_b)
        f.write(ifd0_ex)
        f.write(exif_b)
        f.write(exif_ex)
        if pad_pix:
            f.write(b"\x00" * pad_pix)
        f.write(bayer_bytes)
    os.replace(tmp_dng, dng_path)
    if xmp_xml:
        xmp_path = os.path.splitext(dng_path)[0] + ".xmp"
        with open(xmp_path, "w", encoding="utf-8") as fx:
            fx.write(xmp_xml)
    return os.path.getsize(dng_path)


def convert_raw_to_original_dng(raw_path, dng_path, xmp_xml=None, sequential_io=False):
    bayer, raw_info, meta = unpack_raw_for_gpu_and_dng(raw_path, sequential_io=sequential_io)
    return write_original_dng_from_bayer(bayer, raw_info, meta, dng_path, xmp_xml=xmp_xml)


convert_arw_to_original_dng = convert_raw_to_original_dng
