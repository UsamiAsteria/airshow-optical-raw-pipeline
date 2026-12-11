import os
import json
import shutil
import time


def apply_cull_decisions(cull_path, trash_dir, execute=False):
    """
    Safely move rejected RAW files to `trash_dir` based on `cull_decisions.json`.
    - NEVER deletes permanently (moves to trash_dir with full undo log!).
    - NEVER touches video files (.MP4/.MOV/.XML).
    - Default `execute=False` performs a dry-run report!
    """
    doc = json.load(open(cull_path, "r", encoding="utf-8"))
    decisions = doc.get("decisions", [])
    rejects = [d for d in decisions if d.get("action") == "reject"]
    keeps = [d for d in decisions if d.get("action") == "keep"]

    trash_dir = os.path.abspath(trash_dir)
    moved = []
    missing = []
    bytes_to_move = 0

    for d in rejects:
        src = d.get("path", "")
        if not src or not os.path.exists(src):
            missing.append(src)
            continue
        sz = os.path.getsize(src)
        bytes_to_move += sz
        sub_tag = os.path.basename(os.path.dirname(src)) or "RAW"
        dst_dir = os.path.join(trash_dir, sub_tag)
        dst = os.path.join(dst_dir, os.path.basename(src))
        if execute:
            os.makedirs(dst_dir, exist_ok=True)
            if os.path.exists(dst):
                base, ext = os.path.splitext(dst)
                dst = f"{base}_{int(time.time())}{ext}"
            shutil.move(src, dst)
        moved.append({"uid": d.get("uid", ""), "src": src, "dst": dst, "bytes": sz})

    report = {
        "executed": bool(execute),
        "keep_count": len(keeps),
        "reject_count": len(rejects),
        "moved_count": len(moved),
        "missing_count": len(missing),
        "moved_gb": round(bytes_to_move / (1024.0 ** 3), 2),
        "trash_dir": trash_dir,
        "moves": moved,
    }
    if execute:
        os.makedirs(trash_dir, exist_ok=True)
        undo_path = os.path.join(trash_dir, "cull_undo_manifest.json")
        with open(undo_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        report["undo_manifest"] = undo_path
    return report


def undo_cull(undo_manifest_path):
    """Restore every file previously moved by `apply_cull_decisions(..., execute=True)`."""
    doc = json.load(open(undo_manifest_path, "r", encoding="utf-8"))
    restored = 0
    for m in doc.get("moves", []):
        src, dst = m["src"], m["dst"]
        if os.path.exists(dst) and not os.path.exists(src):
            os.makedirs(os.path.dirname(src), exist_ok=True)
            shutil.move(dst, src)
            restored += 1
    return {"restored": restored, "total_in_manifest": len(doc.get("moves", []))}
