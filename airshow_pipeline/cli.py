import os
import sys
import json
import time
import argparse

from . import __version__
from . import scanner
from . import auto_router
from . import culler
from . import qa_auditor


def cmd_scan(args):
    def _cb(i, tot, res):
        print(f"[SCAN {i:04d}/{tot:04d}] {res.get('uid','')} | Shp={res.get('sharpness',0):.1f} SkyB={res.get('blue_sky_pct',0):.0f}%", flush=True)
    doc, idx_path = scanner.scan_raw_folder(
        args.input, args.work_dir, workers=args.workers,
        make_sheets=(not args.no_sheets), burst_gap_sec=args.burst_gap, on_progress=_cb,
    )
    print(json.dumps(doc["summary"], ensure_ascii=False, indent=2))
    print(f"Scan index written: {idx_path}")


def cmd_cull_auto(args):
    scan_doc = json.load(open(args.scan_index, "r", encoding="utf-8"))
    cull_doc = auto_router.auto_cull_1_of_3(scan_doc, keep_ratio=args.keep_ratio, hero_max=args.hero_max)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(cull_doc, f, ensure_ascii=False, indent=2)
    print(json.dumps(cull_doc["summary"], ensure_ascii=False, indent=2))
    print(f"Cull decisions written: {args.output}")


def cmd_cull_apply(args):
    rep = culler.apply_cull_decisions(args.cull_json, args.trash_dir, execute=args.execute)
    summary = {k: v for k, v in rep.items() if k != "moves"}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if not args.execute:
        print("DRY-RUN ONLY. Re-run with --execute to safely move rejected RAWs to trash folder.")


def cmd_cull_undo(args):
    rep = culler.undo_cull(args.undo_manifest)
    print(json.dumps(rep, ensure_ascii=False, indent=2))


def cmd_auto_route(args):
    scan_doc = json.load(open(args.scan_index, "r", encoding="utf-8"))
    cull_doc = json.load(open(args.cull_json, "r", encoding="utf-8")) if args.cull_json else None
    rec_doc = auto_router.auto_route_recipes(
        scan_doc, cull_doc=cull_doc, heroes_only=args.heroes_only, style_mode=args.style_mode,
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(rec_doc, f, ensure_ascii=False, indent=2)
    print(f"Routed {rec_doc['total']} recipes -> {args.output}")


def cmd_render(args):
    from . import renderer
    only_uids = [u.strip() for u in args.only_uids.split(",") if u.strip()] if args.only_uids else None
    t0 = time.perf_counter()

    def _cb(i, tot, info):
        dt = time.perf_counter() - t0
        rate = i / max(dt, 0.1) * 60.0
        g = info.get("gpu", {})
        vram_s = f"{g.get('used_mb',0):.0f}/{g.get('total_mb',0):.0f}MB" if g.get("available") else "N/A"
        print(f"[GPU {i:03d}/{tot:03d}] {info.get('uid',''):24s} | {info.get('gpu_s',0):.2f}s | {rate:.1f} img/min | VRAM {vram_s}", flush=True)

    rep = renderer.render_batch_from_recipes(
        args.recipes,
        args.output,
        raw_root_dirs=args.raw_dirs,
        engine=args.engine,
        style_mode=args.style_mode,
        export_dng=(not args.no_dng),
        export_ba=(not args.no_ba),
        sequential_io=args.sequential_io,
        only_uids=only_uids,
        target_vram_util=args.vram_util,
        demosaic=args.demosaic,
        on_progress=_cb,
    )
    print(json.dumps({k: v for k, v in rep.items() if k != "photos"}, ensure_ascii=False, indent=2))


def cmd_audit(args):
    rep = qa_auditor.audit_output_directory(args.output, workers=args.workers)
    print(json.dumps(rep["summary"], ensure_ascii=False, indent=2))


def cmd_ui(args):
    import uvicorn
    from .webui.app import create_app
    app = create_app(default_data_dir=args.data_dir)
    print(f"Airshow Optical Pipeline v{__version__} Web Console -> http://{args.host}:{args.port}", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


def cmd_camera_list(args):
    from .engine import camera_db
    db = camera_db.load_camera_db(force_reload=True)
    out = [
        {"profile_id": k, "make": v.get("make", ""), "model": v.get("model", ""), "cfa_type": v.get("cfa_type", "bayer"), "aliases": v.get("aliases", [])}
        for k, v in sorted(db.items())
    ]
    print(json.dumps({"count": len(out), "cameras": out}, ensure_ascii=False, indent=2))


def cmd_camera_add(args):
    from .engine import camera_db
    vals = [float(x.strip()) for x in args.xyz2cam.split(",") if x.strip()]
    if len(vals) != 9:
        raise ValueError("--xyz2cam must provide exactly 9 comma-separated floats (row-major 3x3 D65 ColorMatrix2)")
    mat = [vals[0:3], vals[3:6], vals[6:9]]
    prof = {
        "make": args.make,
        "model": args.model,
        "aliases": [a.strip() for a in (args.aliases or "").split(",") if a.strip()] or [args.model],
        "cfa_type": args.cfa_type,
        "libraw_matrix_weak": bool(args.libraw_weak),
        "xyz_to_cam_d65": mat,
        "linear_delta_flight": [[0.012, 0.008, -0.020], [-0.014, 0.032, -0.018], [-0.020, -0.012, 0.032]],
        "linear_delta_static": [[0.008, 0.006, -0.014], [-0.010, 0.024, -0.014], [-0.015, -0.010, 0.025]],
        "linear_delta_human": [[0.006, 0.004, -0.010], [-0.008, 0.018, -0.010], [-0.012, -0.008, 0.020]],
        "white_level": int(args.white_level),
        "black_level": int(args.black_level),
        "has_embedded_lens_makernotes": bool(args.has_lens_makernotes),
        "notes": args.notes or "Web-researched calibrated camera profile",
    }
    saved_to = camera_db.register_camera_profile(args.id, prof, target_path=args.db_path)
    print(json.dumps({"registered": args.id, "saved_to": saved_to}, ensure_ascii=False, indent=2))


def cmd_self_test(args):
    from .engine import gpu_mem_guard as gmg
    from .engine import solar_style_engine as sse
    from .engine import camera_db
    icc = sse.get_srgb_icc_bytes()
    avail_ram, tot_ram, ram_pct = gmg.get_ram_gb()
    ginfo = gmg.get_gpu_info()
    dyn_cap_mb = 0.0
    if ginfo.get("backend") in ("cuda", "rocm"):
        import cupy as cp
        dyn_cap_mb = round(gmg.get_dynamic_vram_cap_bytes(cp) / (1024 ** 2), 1)
    out = {
        "version": __version__,
        "icc_profile_bytes": len(icc),
        "camera_profiles_count": len(camera_db.load_camera_db()),
        "ram_avail_gb": round(avail_ram, 2),
        "ram_total_gb": round(tot_ram, 2),
        "ram_used_pct": round(ram_pct, 1),
        "gpu": ginfo,
        "dynamic_vram_cap_mb": dyn_cap_mb,
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))
    assert len(icc) == 3144, f"Expected 3144B sRGB ICC, got {len(icc)}"


def main(argv=None):
    ap = argparse.ArgumentParser(prog="airshow-pipeline", description="100% Deterministic 16-bit GPU Airshow Optical RAW Pipeline (Zero AI Generation)")
    ap.add_argument("--version", action="version", version=f"airshow-pipeline {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_scan = sub.add_parser("scan", help="Fast optical RAW scan, burst clustering & visual contact sheets")
    p_scan.add_argument("--input", "-i", nargs="+", required=True, help="One or more RAW folders or files")
    p_scan.add_argument("--work-dir", "-w", required=True, help="Output work directory for scan_index.json, thumbs & contact sheets")
    p_scan.add_argument("--workers", type=int, default=None)
    p_scan.add_argument("--burst-gap", type=float, default=2.5)
    p_scan.add_argument("--no-sheets", action="store_true")
    p_scan.set_defaults(func=cmd_scan)

    p_ca = sub.add_parser("cull-auto", help="Deterministic 1/3 archive cull & hero selection (zero-AI fallback)")
    p_ca.add_argument("--scan-index", "-s", required=True)
    p_ca.add_argument("--output", "-o", required=True)
    p_ca.add_argument("--keep-ratio", type=float, default=0.333)
    p_ca.add_argument("--hero-max", type=int, default=None)
    p_ca.set_defaults(func=cmd_cull_auto)

    p_cap = sub.add_parser("cull-apply", help="Safely move rejected RAWs to trash folder (dry-run unless --execute)")
    p_cap.add_argument("--cull-json", "-c", required=True)
    p_cap.add_argument("--trash-dir", "-t", required=True)
    p_cap.add_argument("--execute", action="store_true")
    p_cap.set_defaults(func=cmd_cull_apply)

    p_cu = sub.add_parser("cull-undo", help="Restore all RAW files moved by cull-apply")
    p_cu.add_argument("--undo-manifest", "-u", required=True)
    p_cu.set_defaults(func=cmd_cull_undo)

    p_ar = sub.add_parser("auto-route", help="Deterministic empirical China Military Bugle archetype auto-router (zero-AI fallback)")
    p_ar.add_argument("--scan-index", "-s", required=True)
    p_ar.add_argument("--cull-json", "-c", default=None)
    p_ar.add_argument("--heroes-only", action="store_true")
    p_ar.add_argument("--style-mode", default="high_open", choices=["standard", "high", "high_open"])
    p_ar.add_argument("--output", "-o", required=True)
    p_ar.set_defaults(func=cmd_auto_route)

    p_ren = sub.add_parser("render", help="16-bit GPU optical RAW render (Q=100 sRGB-ICC JPG + lossless 14-bit DNG + BA + Ledger)")
    p_ren.add_argument("--recipes", "-r", required=True, help="Path to recipes.json (AI-authored or auto-routed)")
    p_ren.add_argument("--output", "-o", required=True, help="Output directory (creates JPG/, DNG/, BA/, 艺术指导台账/)")
    p_ren.add_argument("--raw-dirs", nargs="*", default=None, help="Optional fallback RAW root directories")
    p_ren.add_argument("--engine", default=None, choices=["v10", "v9.4", "v9.3", "v8.4_solar"])
    p_ren.add_argument("--style-mode", default=None, choices=["standard", "high", "high_open"])
    p_ren.add_argument("--demosaic", default="gpu", choices=["gpu", "libraw"], help="16-bit Bayer demosaic engine (gpu=10x Turbo single-read, libraw=CPU AHD)")
    p_ren.add_argument("--no-dng", action="store_true", help="Skip 14-bit original DNG export (NOT recommended; DNG export is ON by default)")
    p_ren.add_argument("--no-ba", action="store_true", help="Skip Before/After comparison cards")
    p_ren.add_argument("--sequential-io", action="store_true", help="Serialize RAW reads for mechanical HDD protection")
    p_ren.add_argument("--only-uids", default=None, help="Comma-separated UIDs or indices to re-render (for fast QA refix loops)")
    p_ren.add_argument("--vram-util", type=float, default=0.95, help="Dynamic GPU VRAM utilization target (default 0.95, auto-scales to any GPU)")
    p_ren.set_defaults(func=cmd_render)

    p_aud = sub.add_parser("audit", help="Quantitative CA, ICC 3144B, EXIF sRGB, TW%, DNG audit + 200% zoom proof sheet")
    p_aud.add_argument("--output", "-o", required=True)
    p_aud.add_argument("--workers", type=int, default=4)
    p_aud.set_defaults(func=cmd_audit)

    p_ui = sub.add_parser("ui", help="Launch 100% offline FastAPI + Zero-CDN Web Console")
    p_ui.add_argument("--host", default="0.0.0.0")
    p_ui.add_argument("--port", type=int, default=8765)
    p_ui.add_argument("--data-dir", default="/data")
    p_ui.set_defaults(func=cmd_ui)

    p_cl = sub.add_parser("camera-list", help="List all calibrated camera color profiles in camera_profiles.json")
    p_cl.set_defaults(func=cmd_camera_list)

    p_cadd = sub.add_parser("camera-add", help="Register a new web-researched camera D65 ColorMatrix profile into camera_profiles.json")
    p_cadd.add_argument("--id", required=True, help="Canonical profile key, e.g. 'NIKON Z 6_3'")
    p_cadd.add_argument("--make", required=True, help="EXIF Make string")
    p_cadd.add_argument("--model", required=True, help="EXIF Model string")
    p_cadd.add_argument("--xyz2cam", required=True, help="9 comma-separated floats for D65 XYZ->Camera ColorMatrix2")
    p_cadd.add_argument("--white-level", type=int, default=16383)
    p_cadd.add_argument("--black-level", type=int, default=512)
    p_cadd.add_argument("--cfa-type", default="bayer", choices=["bayer", "xtrans"])
    p_cadd.add_argument("--aliases", default="")
    p_cadd.add_argument("--libraw-weak", action="store_true")
    p_cadd.add_argument("--has-lens-makernotes", action="store_true")
    p_cadd.add_argument("--notes", default="")
    p_cadd.add_argument("--db-path", default=None)
    p_cadd.set_defaults(func=cmd_camera_add)

    p_st = sub.add_parser("self-test", help="Verify Multi-Vendor GPU (CUDA/ROCm/OpenCL/CPU), dynamic VRAM sizing, camera DB & 3144B sRGB ICC")
    p_st.set_defaults(func=cmd_self_test)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
