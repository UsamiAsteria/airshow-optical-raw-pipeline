import os
import json
import math
from collections import defaultdict


def auto_cull_1_of_3(scan_doc, keep_ratio=0.333, hero_max=None):
    """
    100% Deterministic Optical 1/3 Archive Culling + Hero Selection (Zero AI fallback!).
    - Keeps the sharpest frame from every valid burst first, then fills remaining quota
      by combined optical sharpness + exposure cleanliness + burst diversity.
    - Returns standard `cull_decisions.json` compatible with AI-authored decisions!
    """
    photos = [p for p in scan_doc.get("photos", []) if p.get("ok")]
    n = len(photos)
    if n == 0:
        return {"summary": {"total": 0, "keep": 0, "reject": 0, "heroes": 0}, "decisions": []}

    target_keep = max(1, min(n, int(round(n * float(keep_ratio)))))
    if hero_max is None:
        hero_max = max(1, min(target_keep, max(12, int(round(n * 0.04)))))

    # Normalize optical sharpness score across shoot
    shps = sorted(p.get("sharpness", 0.0) for p in photos)
    p10 = shps[int(0.10 * (n - 1))]
    p95 = max(shps[int(0.95 * (n - 1))], p10 + 1e-3)

    scored = []
    for p in photos:
        s_norm = max(0.0, min(1.0, (p.get("sharpness", 0.0) - p10) / (p95 - p10)))
        exp_pen = 0.0
        if p.get("clipped_hi_pct", 0.0) > 12.0:
            exp_pen += 0.18
        if p.get("luma_p50", 0.4) < 0.06 or p.get("luma_p50", 0.4) > 0.90:
            exp_pen += 0.15
        burst_bonus = 0.25 if p.get("is_burst_best") else (0.06 if p.get("burst_rank", 9) == 2 and p.get("burst_size", 1) >= 6 else 0.0)
        tele_bonus = 0.06 if p.get("focal_mm", 0) >= 200 else 0.0
        total_score = round(max(0.0, min(10.0, 5.5 + 3.8 * s_norm + burst_bonus + tele_bonus - exp_pen)), 2)
        scored.append((total_score, p))

    # Tier 1: sharpest frame of each burst (sorted by score)
    by_burst = defaultdict(list)
    for sc, p in scored:
        by_burst[p.get("burst_id", 0)].append((sc, p))

    keep_set = set()
    # First pick best frame from top bursts (up to target_keep)
    burst_bests = sorted([max(v, key=lambda x: x[0]) for v in by_burst.values()], key=lambda x: -x[0])
    for sc, p in burst_bests:
        if len(keep_set) >= target_keep:
            break
        if p.get("sharpness", 0.0) >= p10 * 0.85:
            keep_set.add(p["uid"])

    # Fill remaining keep quota by highest score across non-selected frames
    for sc, p in sorted(scored, key=lambda x: -x[0]):
        if len(keep_set) >= target_keep:
            break
        keep_set.add(p["uid"])

    # Pick Hero subset (diverse across bursts, sharpest & cleanest)
    hero_set = set()
    seen_hero_bursts = set()
    for sc, p in sorted(scored, key=lambda x: -x[0]):
        if p["uid"] not in keep_set:
            continue
        bid = p.get("burst_id", 0)
        if bid in seen_hero_bursts and len(hero_set) < hero_max:
            continue
        hero_set.add(p["uid"])
        seen_hero_bursts.add(bid)
        if len(hero_set) >= hero_max:
            break

    score_map = {p["uid"]: sc for sc, p in scored}
    decisions = []
    for p in photos:
        uid = p["uid"]
        keep = uid in keep_set
        hero = uid in hero_set
        decisions.append({
            "uid": uid,
            "filename": p["filename"],
            "path": p["path"],
            "action": "keep" if keep else "reject",
            "is_hero": hero,
            "tier": "S" if (hero and score_map[uid] >= 8.8) else ("A" if hero else ("B" if keep else "X")),
            "score": score_map[uid],
            "reason": (
                f"Optical hero (burst #{p.get('burst_id',0)} rank {p.get('burst_rank',1)}/{p.get('burst_size',1)}, shp={p.get('sharpness',0):.1f})"
                if hero else (
                    f"Archive keep (rank {p.get('burst_rank',1)}/{p.get('burst_size',1)}, shp={p.get('sharpness',0):.1f})"
                    if keep else f"Redundant/soft burst frame (rank {p.get('burst_rank',1)}/{p.get('burst_size',1)}, shp={p.get('sharpness',0):.1f})"
                )
            ),
        })

    return {
        "mode": "deterministic_optical_auto",
        "summary": {
            "total": n,
            "keep": len(keep_set),
            "reject": n - len(keep_set),
            "heroes": len(hero_set),
            "keep_ratio_actual": round(len(keep_set) / max(n, 1), 4),
        },
        "decisions": decisions,
    }


def classify_photo_optical(p):
    """
    Deterministic China Military Bugle 100-photo empirical archetype & category router (Zero AI!).
    Uses EXIF focal length, shutter speed, timestamp + thumbnail sky/hill/exposure colorimetry.
    """
    focal = float(p.get("focal_mm", 0.0))
    shutter = float(p.get("shutter", 0.001) or 0.001)
    blue_sky = float(p.get("blue_sky_pct", 0.0))
    top_luma = float(p.get("top_luma", 0.5))
    bot_luma = float(p.get("bot_luma", 0.4))
    green_pct = float(p.get("green_pct", 0.0))
    warm_pct = float(p.get("warm_pct", 0.0))
    luma_p50 = float(p.get("luma_p50", 0.45))
    luma_p85 = float(p.get("luma_p85", 0.72))
    dt = p.get("datetime", "")
    hour = 12
    try:
        if len(dt) >= 13:
            hour = int(dt[11:13])
    except Exception:
        pass

    # Flight vs ground heuristic: telephoto + high sky/top brightness + fast shutter
    is_flight = (
        (blue_sky >= 24.0 and top_luma >= 0.42 and green_pct < 22.0)
        or (focal >= 180.0 and top_luma >= 0.52 and bot_luma >= 0.38 and green_pct < 18.0)
        or (focal >= 300.0 and shutter <= 1.0 / 800.0 and green_pct < 15.0)
    )

    if is_flight:
        category = "flight_jet"
        if blue_sky >= 52.0 and luma_p50 < 0.58:
            arch = "zenith_cobalt_flight"
        elif blue_sky >= 18.0:
            arch = "airy_blue_flight"
        elif luma_p85 < 0.62:
            arch = "storm_vapor_stealth"
        else:
            arch = "highkey_overcast_flight"
    else:
        if green_pct >= 14.0 and focal >= 135.0:
            category = "static_mech"
            arch = "hill_haze_takeoff"
        elif hour >= 16 and warm_pct >= 12.0:
            category = "static_mech"
            arch = "golden_warm_ramp"
        elif p.get("is_vertical") and focal <= 160.0 and warm_pct >= 5.0:
            category = "ground_human"
            arch = "portrait_human"
        else:
            category = "static_mech"
            arch = "tarmac_overcast_equip"

    # Subtle exposure protection if source thumbnail is noticeably dark or bright
    exp_mul = 1.0
    if luma_p50 < 0.22:
        exp_mul = 1.05
    elif luma_p85 > 0.90:
        exp_mul = 0.96

    return category, {
        "archetype": arch,
        "crop": None,
        "rot_deg": 0.0,
        "exp_mul": exp_mul,
        "temp": 0.0,
        "tint": 0.0,
        "dehaze_add": 0.0,
        "vibrance_add": 0.0,
        "blue_sat_add": 0.0,
        "blue_lum_add": 0.0,
        "sh_lift_add": 0.0,
        "whites_add": 0.0,
        "blacks_add": 0.0,
    }


def auto_route_recipes(scan_doc, keep_uids=None, heroes_only=False, cull_doc=None, style_mode="high_open"):
    """Build a complete standardized `recipes.json` using deterministic empirical optical routing."""
    photos = [p for p in scan_doc.get("photos", []) if p.get("ok")]
    if cull_doc is not None:
        dec_map = {d["uid"]: d for d in cull_doc.get("decisions", [])}
        if heroes_only:
            photos = [p for p in photos if dec_map.get(p["uid"], {}).get("is_hero")]
        else:
            photos = [p for p in photos if dec_map.get(p["uid"], {}).get("action") == "keep"]
    elif keep_uids is not None:
        ks = set(keep_uids)
        photos = [p for p in photos if p["uid"] in ks]

    entries = []
    for idx, p in enumerate(photos, 1):
        cat, rec = classify_photo_optical(p)
        tier = "A"
        score = 8.4
        if cull_doc is not None:
            d = next((x for x in cull_doc.get("decisions", []) if x["uid"] == p["uid"]), None)
            if d:
                tier = d.get("tier", "A")
                score = float(d.get("score", 8.4))
        entries.append({
            "idx": idx,
            "uid": p["uid"],
            "filename": p["filename"],
            "path": p["path"],
            "category": cat,
            "tier": tier,
            "score": score,
            "subject": f"{p['uid']} ({p.get('focal_mm', 0):.0f}mm ISO{p.get('iso', 0)})",
            "critique": f"Deterministic optical route: SkyB={p.get('blue_sky_pct',0):.0f}%, L50={p.get('luma_p50',0):.2f}, Grn={p.get('green_pct',0):.0f}%, Shp={p.get('sharpness',0):.1f}.",
            "plan": f"Apply {rec['archetype']} ({style_mode}) with 3-layer optical CA elimination and 14-bit DNG preservation.",
            "recipe": rec,
        })

    return {
        "schema_version": "10.0",
        "engine": "v10",
        "style_mode": style_mode,
        "generated_by": "deterministic_optical_auto_router",
        "total": len(entries),
        "photos": entries,
    }
