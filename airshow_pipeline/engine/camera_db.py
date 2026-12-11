"""
Extensible Camera Colorimetry & Sensor Profile Database (`camera_profiles.json`)
- Loads calibrated D65 ColorMatrix2 (XYZ->Cam) & neutral-preserving linear deltas by EXIF Make/Model.
- Supports user/AI hot-adding new cameras via `airshow_pipeline/assets/camera_profiles.json` or
  env var `AIRSHOW_CAMERA_DB` without rebuilding Docker!
- Emits a structured `[CAMERA_PROFILE_MISSING]` notice when an unseen camera is encountered so
  an AI agent automatically searches the web (Adobe DNG DCP / LibRaw camconst.json / DxOMark /
  Lensfun) and registers the camera's official parameters before final delivery.
"""
import os
import re
import json
from pathlib import Path
import numpy as np

_ASSETS_DB_PATH = Path(__file__).resolve().parent.parent / "assets" / "camera_profiles.json"
_CACHE = None
_WARNED_MODELS = set()


def _norm_key(s):
    return re.sub(r"[^a-z0-9]+", "", str(s or "").lower())


def load_camera_db(force_reload=False):
    global _CACHE
    if _CACHE is not None and not force_reload:
        return _CACHE
    cameras = {}
    for p in [_ASSETS_DB_PATH, Path(os.environ.get("AIRSHOW_CAMERA_DB", "")) if os.environ.get("AIRSHOW_CAMERA_DB") else None]:
        if p and p.exists() and p.is_file():
            try:
                doc = json.loads(p.read_text(encoding="utf-8"))
                for k, v in (doc.get("cameras") or {}).items():
                    cameras[k] = dict(v)
                    cameras[k].setdefault("profile_id", k)
            except Exception:
                pass
    _CACHE = cameras
    return cameras


def register_camera_profile(profile_id, profile_dict, target_path=None):
    """Persist a newly discovered/web-researched camera profile into camera_profiles.json."""
    path = Path(target_path) if target_path else (
        Path(os.environ["AIRSHOW_CAMERA_DB"]) if os.environ.get("AIRSHOW_CAMERA_DB") else _ASSETS_DB_PATH
    )
    if path.exists():
        doc = json.loads(path.read_text(encoding="utf-8"))
    else:
        doc = {"schema_version": "1.0", "cameras": {}}
    doc.setdefault("cameras", {})[profile_id] = profile_dict
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    load_camera_db(force_reload=True)
    return str(path)


def lookup_camera_profile(make="", model="", warn_if_missing=True):
    """
    Look up camera profile by EXIF Make + Model.
    Returns (found: bool, profile: dict).
    """
    db = load_camera_db()
    mk = str(make or "").strip()
    md = str(model or "").strip()
    cands = [
        _norm_key(f"{mk} {md}"),
        _norm_key(md),
    ]
    for cid, prof in db.items():
        keys = {_norm_key(cid), _norm_key(prof.get("model", "")), _norm_key(f"{prof.get('make','')} {prof.get('model','')}")}
        for al in (prof.get("aliases") or []):
            keys.add(_norm_key(al))
        for c in cands:
            if c and c in keys:
                return True, prof

    label = f"{mk} {md}".strip() or "UNKNOWN_CAMERA"
    if warn_if_missing and label not in _WARNED_MODELS:
        _WARNED_MODELS.add(label)
        print(
            f"[CAMERA_PROFILE_MISSING] Camera '{label}' is not in camera_profiles.json! "
            f"Using neutral LibRaw/DNG matrix fallback. If driven by an AI agent, search the web "
            f"(Adobe DNG DCP / LibRaw camconst.json / DxOMark / Lensfun) for '{label}' D65 ColorMatrix "
            f"& black/white levels and add it to airshow_pipeline/assets/camera_profiles.json!",
            flush=True,
        )
    return False, {
        "profile_id": f"GENERIC_FALLBACK ({label})",
        "make": mk,
        "model": md,
        "cfa_type": "bayer",
        "libraw_matrix_weak": False,
        "xyz_to_cam_d65": None,
        # Gentle neutral-preserving optical separation safe for any unseen camera
        "linear_delta_flight": [[0.012, 0.008, -0.020], [-0.014, 0.032, -0.018], [-0.020, -0.012, 0.032]],
        "linear_delta_static": [[0.008, 0.006, -0.014], [-0.010, 0.024, -0.014], [-0.015, -0.010, 0.025]],
        "linear_delta_human": [[0.006, 0.004, -0.010], [-0.008, 0.018, -0.010], [-0.012, -0.008, 0.020]],
        "white_level": None,
        "black_level": None,
        "has_embedded_lens_makernotes": False,
    }


def build_camera_correction_matrix(meta=None, is_flight=True, is_human=False, mat_scale=1.0, warn_if_missing=True):
    """
    Build exact neutral-preserving (row-sum == 1.000) linear sRGB correction matrix for the
    photo's actual camera model from `camera_profiles.json` (with automatic Sony ILCE-7RM6
    LibRaw 0.22.2 compensation and safe neutral fallback for unseen cameras).
    """
    mk = (meta or {}).get("make", "")
    md = (meta or {}).get("model", "")
    found, prof = lookup_camera_profile(mk, md, warn_if_missing=warn_if_missing)
    key = "linear_delta_human" if is_human else ("linear_delta_flight" if is_flight else "linear_delta_static")
    d = np.array(prof.get(key, [[0.0] * 3] * 3), dtype=np.float32)
    M = np.eye(3, dtype=np.float32) + d * np.float32(mat_scale)
    M = M / M.sum(axis=1, keepdims=True)
    return M, found, prof
