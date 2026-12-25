"""
Register repainted orthographic views onto the exact Blender silhouettes and
project them onto the hull's UV atlas.

    blender --background --python blender_scripts/toon_ortho_project.py -- \
        --mesh hull.fbx --guides-dir guides/ \
        (--repainted-sheet coupled_2x2_repainted.png | --repainted-dir tiles/) \
        [--fallback-albedo flat.png] [--crease-mask geo_crease.png] \
        --out out/ [--tex-px 1024] [--angle-power 6] [--emissive]

For every view: foreground extraction (interior white cutouts stay background)
-> (tx, ty, sx, sy) registration onto <view>_mask.png -> clip to the silhouette
-> IoU gate.  Views that pass are projected with BVHTree occlusion, bilateral X
symmetry (starboard side view serves both flanks) and |n.v|^p weighting.
Occluded crevices and any unseen belly come from the fallback albedo.

Writes toon_albedo.png, toon_coverage_diag.png, toon_ortho_stats.json, and with
--emissive toon_emissive.png (plus per-view *_registered.png / *_align_debug.png).
"""
import argparse
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import bmesh  # noqa: E402
import bpy  # noqa: E402
import numpy as np  # noqa: E402
from mathutils import Vector  # noqa: E402
from mathutils.bvhtree import BVHTree  # noqa: E402
from PIL import Image  # noqa: E402

import toon_ortho_common as common  # noqa: E402
import toon_ortho as to  # noqa: E402

OCCLUSION_TOL = 0.014
INK_RGB = np.array([0.02, 0.03, 0.05], dtype=np.float32)
DIAG_COLORS = {
    "top": (0.20, 0.55, 0.95), "side": (0.20, 0.80, 0.38), "rear": (0.96, 0.58, 0.14),
    "front": (0.90, 0.85, 0.20), "bottom": (0.64, 0.36, 0.92), "fallback": (0.92, 0.12, 0.68),
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mesh", required=True)
    p.add_argument("--guides-dir", required=True, help="folder with ortho_rig.json and <view>_mask.png")
    p.add_argument("--repainted-sheet", default=None)
    p.add_argument("--repainted-dir", default=None, help="folder with <view>_repainted.png")
    p.add_argument("--fallback-albedo", default=None)
    p.add_argument("--crease-mask", default=None, help="optional geometry-only crease mask (UV space, grey)")
    p.add_argument("--out", required=True)
    p.add_argument("--tex-px", type=int, default=1024)
    p.add_argument("--angle-power", type=float, default=6.0)
    p.add_argument("--edge-dilate-px", type=int, default=4)
    p.add_argument("--thresholds", default=None, help='JSON, e.g. \'{"rear": 0.9}\'')
    p.add_argument("--allow-failed-views", action="store_true",
                   help="project views that fail the IoU gate anyway (default: they fall back)")
    p.add_argument("--emissive", action="store_true")
    return p.parse_args(common.script_args())


def rasterize_uv_maps(me, tex_px):
    """Per-texel object-space position + normal and a validity mask, from the active UV layer."""
    if not me.uv_layers.active:
        raise SystemExit("mesh has no UV map; the toon projection needs the hull's UV atlas")
    me.calc_loop_triangles()
    n = len(me.vertices)
    pos = np.empty(n * 3, dtype=np.float32)
    me.vertices.foreach_get("co", pos)
    pos = pos.reshape(-1, 3)
    nrm = np.empty(n * 3, dtype=np.float32)
    me.vertices.foreach_get("normal", nrm)
    nrm = nrm.reshape(-1, 3)
    uv = me.uv_layers.active.data

    pos_map = np.zeros((tex_px, tex_px, 3), dtype=np.float32)
    nrm_map = np.zeros((tex_px, tex_px, 3), dtype=np.float32)
    valid = np.zeros((tex_px, tex_px), dtype=bool)

    for tri in me.loop_triangles:
        loops = tri.loops
        uvs = np.array([[uv[l].uv[0], uv[l].uv[1]] for l in loops], dtype=np.float32)
        px = uvs[:, 0] * (tex_px - 1)
        py = (1.0 - uvs[:, 1]) * (tex_px - 1)
        x0 = max(0, int(math.floor(px.min())) - 1)
        x1 = min(tex_px - 1, int(math.ceil(px.max())) + 1)
        y0 = max(0, int(math.floor(py.min())) - 1)
        y1 = min(tex_px - 1, int(math.ceil(py.max())) + 1)
        if x1 < x0 or y1 < y0:
            continue
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1, dtype=np.float32), np.arange(y0, y1 + 1, dtype=np.float32))
        det = (py[1] - py[2]) * (px[0] - px[2]) + (px[2] - px[1]) * (py[0] - py[2])
        if abs(det) < 1e-8:
            continue
        w0 = ((py[1] - py[2]) * (gx - px[2]) + (px[2] - px[1]) * (gy - py[2])) / det
        w1 = ((py[2] - py[0]) * (gx - px[2]) + (px[0] - px[2]) * (gy - py[2])) / det
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -0.015) & (w1 >= -0.015) & (w2 >= -0.015)
        if not inside.any():
            continue
        a = np.clip(w0[inside], 0, 1)
        b = np.clip(w1[inside], 0, 1)
        c = np.clip(w2[inside], 0, 1)
        s = np.maximum(a + b + c, 1e-6)
        a, b, c = a / s, b / s, c / s
        iy, ix = np.where(inside)
        iy = iy + y0
        ix = ix + x0
        vi = tri.vertices
        pos_map[iy, ix] = a[:, None] * pos[vi[0]] + b[:, None] * pos[vi[1]] + c[:, None] * pos[vi[2]]
        nn = a[:, None] * nrm[vi[0]] + b[:, None] * nrm[vi[1]] + c[:, None] * nrm[vi[2]]
        nrm_map[iy, ix] = nn / np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-8)
        valid[iy, ix] = True
    return pos_map, nrm_map, valid


def spread(img, valid, iters):
    """Fill texels outside `valid` from valid neighbours so UV seams never show background."""
    if img.ndim == 2:
        return to.inpaint_nearest(img[:, :, None].repeat(3, axis=2), valid, ~valid & True, iters)[:, :, 0]
    return to.inpaint_nearest(img, valid, ~valid, iters)


def load_flat(path, tex_px, default):
    if path:
        im = Image.open(path).convert("RGB").resize((tex_px, tex_px), Image.Resampling.LANCZOS)
        return np.asarray(im, dtype=np.float32) / 255.0
    return np.full((tex_px, tex_px, 3), default, dtype=np.float32)


def main():
    t0 = time.monotonic()
    args = parse_args()
    out_dir = args.out
    os.makedirs(out_dir, exist_ok=True)

    with open(os.path.join(args.guides_dir, "ortho_rig.json"), encoding="utf-8") as f:
        rig = json.load(f)
    res = int(rig["res"])
    ctr = np.array(rig["mesh_ctr"], dtype=np.float64)
    max_dim = float(rig["mesh_max_dim"])
    rig_views = [v for v in to.ALL_VIEWS if v in rig["views"]]
    thresholds = json.loads(args.thresholds) if args.thresholds else None

    tiles = to.collect_repainted_tiles(rig_views, args.repainted_sheet, args.repainted_dir, tile_px=res)
    if not tiles:
        raise SystemExit("no repainted views found (give --repainted-sheet and/or --repainted-dir)")

    # 1. registration + silhouette clipping + IoU gate, per view
    processed = {}
    for name in rig_views:
        if name not in tiles:
            continue
        mask_ref = np.asarray(Image.open(os.path.join(args.guides_dir, f"{name}_mask.png")).convert("L")) > 127
        pv = to.process_view(name, tiles[name], mask_ref, edge_dilate_px=args.edge_dilate_px)
        processed[name] = pv
        Image.fromarray((np.clip(pv.rgb, 0, 1) * 255 + 0.5).astype(np.uint8)).save(
            os.path.join(out_dir, f"{name}_registered.png"))
        ov = np.zeros((res, res, 3), dtype=np.uint8)
        ov[:, :, 1] = mask_ref * 235
        ov[:, :, 0] = pv.reg_mask * 235
        ov[:, :, 2] = pv.reg_mask * 235
        Image.fromarray(ov).save(os.path.join(out_dir, f"{name}_align_debug.png"))
    gate = to.evaluate_gate({n: p.metrics for n, p in processed.items()}, thresholds)
    for n, v in gate.verdicts.items():
        print(f"[toon_ortho] {n:6s} raw_iou={v.raw_iou:.4f} registered_iou={v.registered_iou:.4f} "
              f"-> {v.action} ({v.reason})", flush=True)
    used = [n for n in processed if gate.verdicts[n].passed or args.allow_failed_views]

    # 2. mesh, UV maps, BVH
    obj = common.import_mesh(args.mesh)
    common.yaw_mesh(obj, float(rig.get("yaw_deg", 0.0)))
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bm.to_mesh(obj.data)
    bm.free()
    me = obj.data
    me.update()
    verts = np.array([[v.co.x, v.co.y, v.co.z] for v in me.vertices], dtype=np.float64)
    tris = [tuple(p.vertices) for p in me.polygons]
    verts_n = (verts - ctr[None, :]) / max_dim
    bvh = BVHTree.FromPolygons([Vector(v) for v in verts_n], tris)
    pos_map, nrm_map, valid = rasterize_uv_maps(me, args.tex_px)
    pos_n = (pos_map.astype(np.float64) - ctr[None, None, :]) / max_dim

    fb = load_flat(args.fallback_albedo, args.tex_px, 0.62)
    crease = None
    if args.crease_mask:
        crease = np.asarray(Image.open(args.crease_mask).convert("L").resize(
            (args.tex_px, args.tex_px), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0

    # 3. projection: per view, vectorised facing/bounds/mask tests, BVH ray only for survivors
    ys, xs = np.where(valid)
    P = pos_n[ys, xs]
    N = nrm_map[ys, xs].astype(np.float64)
    n_tex = len(ys)
    acc_c = np.zeros((n_tex, 3))
    acc_w = np.zeros(n_tex)
    best_w = np.zeros(n_tex)
    best_v = np.full(n_tex, -1, dtype=np.int32)
    max_ndotv = np.zeros(n_tex)

    for vi, name in enumerate(used):
        vd = rig["views"][name]
        vdir = np.array(vd["view_dir"], dtype=np.float64)
        fwd = Vector(vd["fwd"])
        img = processed[name].rgb
        valid_px = processed[name].valid
        # the starboard side view also serves port through bilateral X symmetry
        flips = (1.0, -1.0) if name == "side" else (1.0,)
        view_w = np.zeros(n_tex)
        view_c = np.zeros((n_tex, 3))
        view_n = np.zeros(n_tex)
        for fx in flips:
            Q = P * np.array([fx, 1.0, 1.0])
            NQ = N * np.array([fx, 1.0, 1.0])
            ndotv = NQ @ vdir
            u, v = to.project_points(Q, vd, res)
            ok = (ndotv > to.MIN_FACING) & (u >= 1) & (u < res - 2) & (v >= 1) & (v < res - 2)
            idx = np.flatnonzero(ok)
            if not len(idx):
                continue
            ui = np.rint(u[idx]).astype(int)
            vi_ = np.rint(v[idx]).astype(int)
            keep = valid_px[vi_, ui]
            idx = idx[keep]
            hit_ok = np.zeros(len(idx), dtype=bool)
            for k, t in enumerate(idx):
                q = Vector(Q[t])
                hit, _, _, dist = bvh.ray_cast(q + Vector(vd["view_dir"]) * to.CAMERA_DISTANCE, fwd)
                hit_ok[k] = hit is not None and abs(dist - to.CAMERA_DISTANCE) <= OCCLUSION_TOL
            idx = idx[hit_ok]
            if not len(idx):
                continue
            w = to.facing_weight(ndotv[idx], args.angle_power)
            c = to.bilinear_sample(img, u[idx], v[idx])
            better = w > view_w[idx]
            sel = idx[better]
            view_w[sel] = w[better]
            view_c[sel] = c[better]
            view_n[sel] = ndotv[sel]
        got = view_w > 0
        acc_c[got] += view_w[got, None] * view_c[got]
        acc_w[got] += view_w[got]
        max_ndotv = np.where(got, np.maximum(max_ndotv, view_n), max_ndotv)
        newbest = got & (view_w > best_w)
        best_w[newbest] = view_w[newbest]
        best_v[newbest] = vi

    proj_rgb = np.zeros((args.tex_px, args.tex_px, 3), dtype=np.float32)
    proj_conf = np.zeros((args.tex_px, args.tex_px), dtype=np.float32)
    dom = np.full((args.tex_px, args.tex_px), -1, dtype=np.int32)
    have = acc_w > 1e-8
    proj_rgb[ys[have], xs[have]] = (acc_c[have] / acc_w[have, None]).astype(np.float32)
    # smooth ramp: > ~25 deg facing any passing view -> fully trusted
    proj_conf[ys, xs] = np.where(have, np.clip((max_ndotv - to.MIN_FACING) / 0.28, 0.0, 1.0), 0.0)
    dom[ys, xs] = best_v

    # 4. compose: projection over fallback, optional crevice-gated crease
    w3 = proj_conf[:, :, None]
    albedo = proj_rgb * w3 + fb * (1.0 - w3)
    if crease is not None:
        gate_c = np.clip(1.0 - proj_conf / 0.55, 0.0, 1.0)
        deep = np.clip((crease - 0.72) / 0.28, 0.0, 1.0) * 0.35
        ink = np.where(valid, np.maximum(crease * gate_c, deep), 0.0)
        albedo = albedo * (1.0 - ink[:, :, None]) + INK_RGB[None, None, :] * ink[:, :, None]
    albedo = to.inpaint_nearest(albedo, valid, ~valid, 12)
    to.array_to_png(albedo).save(os.path.join(out_dir, "toon_albedo.png"))
    if args.emissive:
        to.array_to_png(to.cyan_emissive(albedo)).save(os.path.join(out_dir, "toon_emissive.png"))

    diag = np.zeros((args.tex_px, args.tex_px, 3), dtype=np.float32)
    diag[valid & (dom < 0)] = DIAG_COLORS["fallback"]
    for vi, name in enumerate(used):
        diag[valid & (dom == vi)] = DIAG_COLORS[name]
    to.array_to_png(to.inpaint_nearest(diag, valid, ~valid, 6)).save(os.path.join(out_dir, "toon_coverage_diag.png"))

    n_valid = int(valid.sum())
    shares = {n: round(float(((dom == vi) & valid).sum()) / max(1, n_valid), 4) for vi, n in enumerate(used)}
    shares["fallback"] = round(float(((dom < 0) & valid).sum()) / max(1, n_valid), 4)
    cov_any = float((proj_conf[valid] > 0.05).mean()) if n_valid else 0.0
    stats = {
        "views": {n: dict(processed[n].metrics, **{
            "gate_passed": gate.verdicts[n].passed, "gate_action": gate.verdicts[n].action,
            "threshold": gate.verdicts[n].threshold, "used_in_projection": n in used,
        }) for n in processed},
        "gate": gate.to_dict(),
        "views_missing": [v for v in rig_views if v not in processed],
        "views_projected": used,
        "uv_valid_texels": n_valid,
        "uv_covered_frac": round(cov_any, 4),
        "uv_covered_strong_frac": round(float((proj_conf[valid] > 0.5).mean()) if n_valid else 0.0, 4),
        "uv_fallback_frac": round(1.0 - cov_any, 4),
        "dominant_view_shares": shares,
        "angle_power": args.angle_power,
        "tex_px": args.tex_px,
        "total_seconds": round(time.monotonic() - t0, 2),
    }
    with open(os.path.join(out_dir, "toon_ortho_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print("TOON_ORTHO_PROJECT_DONE", json.dumps(stats["gate"]["failed_views"]), flush=True)


if __name__ == "__main__":
    main()
