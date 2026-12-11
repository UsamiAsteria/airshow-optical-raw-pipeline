import os
import json
import time
import uuid
import threading
from pathlib import Path
from typing import Optional, List, Dict, Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .. import __version__
from .. import scanner, auto_router, culler, qa_auditor
from ..engine import gpu_mem_guard as gmg
from ..engine import solar_style_engine as sse


class ScanRequest(BaseModel):
    input_dirs: List[str]
    work_dir: str
    make_sheets: bool = True
    burst_gap_sec: float = 2.5


class AutoRouteRequest(BaseModel):
    scan_index: str
    keep_ratio: float = 0.333
    heroes_only: bool = True
    style_mode: str = "high_open"
    out_cull_json: Optional[str] = None
    out_recipes_json: Optional[str] = None


class RenderRequest(BaseModel):
    recipes_path: str
    output_dir: str
    raw_dirs: Optional[List[str]] = None
    engine: str = "v10"
    style_mode: str = "high_open"
    export_dng: bool = True
    export_ba: bool = True
    sequential_io: bool = False
    vram_util: float = 0.95
    only_uids: Optional[List[str]] = None


class AuditRequest(BaseModel):
    output_dir: str


class SaveJsonRequest(BaseModel):
    path: str
    content: Dict[str, Any]


def create_app(default_data_dir="/data"):
    app = FastAPI(title="Airshow Optical RAW Pipeline", version=__version__)
    static_dir = Path(__file__).resolve().parent / "static"
    repo_root = Path(__file__).resolve().parent.parent.parent
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    jobs: Dict[str, Dict[str, Any]] = {}
    jobs_lock = threading.Lock()

    def _start_job(kind: str, fn):
        jid = uuid.uuid4().hex[:10]
        rec = {
            "id": jid, "kind": kind, "status": "running",
            "done": 0, "total": 0, "message": f"Starting {kind}...",
            "logs": [], "result": None, "error": None,
            "started_at": time.time(), "finished_at": None,
        }
        with jobs_lock:
            jobs[jid] = rec

        def _prog(done, total, info=None):
            with jobs_lock:
                rec["done"] = int(done)
                rec["total"] = int(total)
                if info:
                    msg = f"[{done}/{total}] {info.get('uid', '')}"
                    if "gpu_s" in info:
                        msg += f" | GPU {info['gpu_s']}s"
                    elif "sharpness" in info:
                        msg += f" | Shp {info['sharpness']}"
                    rec["message"] = msg
                    rec["logs"].append(msg)
                    if len(rec["logs"]) > 200:
                        rec["logs"] = rec["logs"][-200:]

        def _runner():
            try:
                res = fn(_prog)
                with jobs_lock:
                    rec["status"] = "done"
                    rec["result"] = res
                    rec["message"] = f"{kind} completed successfully"
                    rec["finished_at"] = time.time()
            except Exception as exc:
                with jobs_lock:
                    rec["status"] = "error"
                    rec["error"] = str(exc)
                    rec["message"] = f"Error: {exc}"
                    rec["logs"].append(f"ERROR: {exc}")
                    rec["finished_at"] = time.time()

        threading.Thread(target=_runner, daemon=True).start()
        return rec

    @app.get("/", response_class=HTMLResponse)
    def index():
        return (static_dir / "index.html").read_text(encoding="utf-8")

    @app.get("/api/system")
    def system_info():
        from ..engine import camera_db
        avail_ram, tot_ram, ram_pct = gmg.get_ram_gb()
        ginfo = gmg.get_gpu_info()
        dyn_cap_mb = 0.0
        if ginfo.get("backend") in ("cuda", "rocm"):
            try:
                import cupy as cp
                dyn_cap_mb = round(gmg.get_dynamic_vram_cap_bytes(cp) / (1024 ** 2), 1)
            except Exception:
                pass
        icc_len = len(sse.get_srgb_icc_bytes())
        return {
            "version": __version__,
            "default_data_dir": default_data_dir,
            "icc_bytes": icc_len,
            "camera_profiles_count": len(camera_db.load_camera_db()),
            "ram_avail_gb": round(avail_ram, 2),
            "ram_total_gb": round(tot_ram, 2),
            "ram_used_pct": round(ram_pct, 1),
            "gpu": ginfo,
            "dynamic_vram_cap_mb": dyn_cap_mb,
        }

    @app.get("/api/prompts")
    def get_prompts():
        out = {}
        for key, fn in [("cn", "COPY_PASTE_PROMPT_CN.md"), ("en", "COPY_PASTE_PROMPT_EN.md")]:
            p = repo_root / "prompts" / fn
            out[key] = p.read_text(encoding="utf-8") if p.exists() else ""
        skills_dir = repo_root / "skills"
        out["skills"] = sorted([d.name for d in skills_dir.iterdir() if d.is_dir()]) if skills_dir.exists() else []
        return out

    @app.post("/api/scan")
    def api_scan(req: ScanRequest):
        def _run(cb):
            doc, idx_path = scanner.scan_raw_folder(
                req.input_dirs, req.work_dir, make_sheets=req.make_sheets,
                burst_gap_sec=req.burst_gap_sec, on_progress=cb,
            )
            return {"summary": doc["summary"], "scan_index": idx_path, "sheets": doc["sheets"]}
        return _start_job("scan", _run)

    @app.post("/api/auto-route")
    def api_auto_route(req: AutoRouteRequest):
        if not os.path.exists(req.scan_index):
            raise HTTPException(404, f"scan_index not found: {req.scan_index}")
        work_dir = os.path.dirname(os.path.abspath(req.scan_index))
        out_cull = req.out_cull_json or os.path.join(work_dir, "cull_decisions.json")
        out_rec = req.out_recipes_json or os.path.join(work_dir, "recipes.json")

        def _run(cb):
            scan_doc = json.load(open(req.scan_index, "r", encoding="utf-8"))
            cull_doc = auto_router.auto_cull_1_of_3(scan_doc, keep_ratio=req.keep_ratio)
            with open(out_cull, "w", encoding="utf-8") as f:
                json.dump(cull_doc, f, ensure_ascii=False, indent=2)
            rec_doc = auto_router.auto_route_recipes(
                scan_doc, cull_doc=cull_doc, heroes_only=req.heroes_only, style_mode=req.style_mode,
            )
            with open(out_rec, "w", encoding="utf-8") as f:
                json.dump(rec_doc, f, ensure_ascii=False, indent=2)
            cb(rec_doc["total"], rec_doc["total"], {"uid": "auto-route complete"})
            return {"cull_summary": cull_doc["summary"], "cull_json": out_cull, "recipes_json": out_rec, "recipes_count": rec_doc["total"]}

        return _start_job("auto-route", _run)

    @app.post("/api/render")
    def api_render(req: RenderRequest):
        if not os.path.exists(req.recipes_path):
            raise HTTPException(404, f"recipes not found: {req.recipes_path}")

        def _run(cb):
            from .. import renderer
            rep = renderer.render_batch_from_recipes(
                req.recipes_path, req.output_dir, raw_root_dirs=req.raw_dirs,
                engine=req.engine, style_mode=req.style_mode,
                export_dng=req.export_dng, export_ba=req.export_ba,
                sequential_io=req.sequential_io, only_uids=req.only_uids,
                target_vram_util=req.vram_util, on_progress=cb,
            )
            return {k: v for k, v in rep.items() if k != "photos"}

        return _start_job("render", _run)

    @app.post("/api/audit")
    def api_audit(req: AuditRequest):
        if not os.path.isdir(req.output_dir):
            raise HTTPException(404, f"output_dir not found: {req.output_dir}")

        def _run(cb):
            rep = qa_auditor.audit_output_directory(req.output_dir)
            cb(rep["summary"].get("total", 0), rep["summary"].get("total", 0), {"uid": "audit complete"})
            return rep["summary"]

        return _start_job("audit", _run)

    @app.post("/api/save-json")
    def api_save_json(req: SaveJsonRequest):
        os.makedirs(os.path.dirname(os.path.abspath(req.path)), exist_ok=True)
        with open(req.path, "w", encoding="utf-8") as f:
            json.dump(req.content, f, ensure_ascii=False, indent=2)
        return {"ok": True, "path": req.path}

    @app.get("/api/jobs")
    def list_jobs():
        with jobs_lock:
            return sorted(jobs.values(), key=lambda x: -x["started_at"])[:20]

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str):
        with jobs_lock:
            if job_id not in jobs:
                raise HTTPException(404, "Job not found")
            return jobs[job_id]

    @app.get("/api/gallery")
    def list_gallery(output_dir: str = Query(...)):
        jpg_dir = os.path.join(output_dir, "JPG")
        ba_dir = os.path.join(output_dir, "BA")
        dng_dir = os.path.join(output_dir, "DNG")
        qa_rep = os.path.join(output_dir, "QA", "audit_report.json")
        audit_map = {}
        if os.path.exists(qa_rep):
            try:
                for p in json.load(open(qa_rep, "r", encoding="utf-8")).get("photos", []):
                    audit_map[p["filename"]] = p
            except Exception:
                pass
        if not os.path.isdir(jpg_dir):
            return {"items": [], "counts": {"jpg": 0, "ba": 0, "dng": 0}}
        jpgs = sorted(f for f in os.listdir(jpg_dir) if f.lower().endswith(".jpg"))
        bas = sorted(os.listdir(ba_dir)) if os.path.isdir(ba_dir) else []
        dngs = sorted(f for f in os.listdir(dng_dir) if f.lower().endswith(".dng")) if os.path.isdir(dng_dir) else []
        items = []
        for jf in jpgs:
            pref = "_".join(jf.split("_")[:2]) + "_"
            ba_match = next((b for b in bas if b.startswith(pref)), None)
            dng_match = next((d for d in dngs if d.startswith(pref) or d.startswith(jf[:8])), None)
            items.append({
                "filename": jf,
                "jpg_path": os.path.join(jpg_dir, jf),
                "ba_path": os.path.join(ba_dir, ba_match) if ba_match else None,
                "dng_path": os.path.join(dng_dir, dng_match) if dng_match else None,
                "audit": audit_map.get(jf),
            })
        return {"items": items, "counts": {"jpg": len(jpgs), "ba": len(bas), "dng": len(dngs)}}

    @app.get("/api/image")
    def serve_image(path: str = Query(...)):
        p = os.path.abspath(path)
        if not os.path.isfile(p) or os.path.splitext(p)[1].lower() not in (".jpg", ".jpeg", ".png", ".webp"):
            raise HTTPException(404, "Image not found")
        return FileResponse(p)

    return app
