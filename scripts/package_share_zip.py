import os
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DIST_DIR = REPO_ROOT / "dist"
ZIP_NAME = "Airshow_Pipeline_Offline_Kit_v10.0.zip"

EXCLUDE_DIRS = {".git", "dist", "data", "wheelhouse", "__pycache__", ".venv", "venv", ".pytest_cache"}
EXCLUDE_EXTS = {".pyc", ".pyo", ".arw", ".dng", ".tar", ".gz", ".zst", ".zip"}


def main():
    DIST_DIR.mkdir(parents=True, exist_ok=True)
    out_zip = DIST_DIR / ZIP_NAME
    count = 0
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for root, dirs, files in os.walk(REPO_ROOT):
            dirs[:] = sorted(d for d in dirs if d not in EXCLUDE_DIRS and not d.endswith(".egg-info"))
            for fn in sorted(files):
                fp = Path(root) / fn
                if fp.suffix.lower() in EXCLUDE_EXTS:
                    continue
                rel = fp.relative_to(REPO_ROOT)
                zf.write(fp, arcname=str(Path("Airshow_Pipeline_Docker") / rel))
                count += 1
    sz_kb = out_zip.stat().st_size / 1024.0
    print(f"Packaged {count} files -> {out_zip} ({sz_kb:.1f} KB)")


if __name__ == "__main__":
    main()
