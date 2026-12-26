"""
Project registered toon views onto the hull's UV atlas.

    blender --background --python blender_scripts/toon_ortho_project.py -- \
        --mesh hull.fbx --rig guides/ortho_rig.json --inputs inputs.npz --out out/ \
        [--views top side ...] [--tex-px 1024] [--angle-power 6]

Run by src/toon_ortho_workflow.py (`project-repainted`), which registers and gates
the repainted views first.  inputs.npz holds <view>_rgb and <view>_valid for each
of --views, `fallback` (RGB atlas) and optionally `crease` (grey atlas).

Views are projected with BVHTree occlusion, bilateral X symmetry (the starboard
side view serves both flanks) and |n.v|^p weighting on the triangles' true normals.
Occluded crevices and any unseen belly come from the fallback albedo.

Writes projection.npz (`albedo`, `diag`) and projection.json (coverage stats).
Needs only what stock Blender ships (numpy).
"""
import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import bmesh  # noqa: E402
import bpy  # noqa: E402
import numpy as np  # noqa: E402
from mathutils import Vector  # noqa: E402
from mathutils.bvhtree import BVHTree  # noqa: E402

import toon_ortho_common as common  # noqa: E402
import toon_ortho as to  # noqa: E402

OCCLUSION_TOL = 0.014
UV_BLEED_PX = 1.0  # texels this close to a UV triangle are painted too, unless another one is closer
UV_TIE_PX = 1e-6  # nearer by less than this is a tie; the first triangle keeps the texel
BORDER_INSET = 1e-3  # least barycentric weight, so occlusion rays start inside the triangle, not on its edge
INK_RGB = np.array([0.02, 0.03, 0.05], dtype=np.float32)
DIAG_COLORS = {
    "top": (0.20, 0.55, 0.95), "side": (0.20, 0.80, 0.38), "rear": (0.96, 0.58, 0.14),
    "front": (0.90, 0.85, 0.20), "bottom": (0.64, 0.36, 0.92), "fallback": (0.92, 0.12, 0.68),
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mesh", required=True)
    p.add_argument("--rig", required=True)
    p.add_argument("--inputs", required=True)
    p.add_argument("--views", nargs="*", default=[])
    p.add_argument("--out", required=True)
    p.add_argument("--tex-px", type=int, default=1024)
    p.add_argument("--angle-power", type=float, default=6.0)
    return p.parse_args(common.script_args())


def rasterize_uv_maps(me, tex_px):
    """Per-texel object-space position + true face normal and a validity mask, from the active UV layer."""
    if not me.uv_layers.active:
        raise SystemExit("mesh has no UV map; the toon projection needs the hull's UV atlas")
    me.calc_loop_triangles()
    n = len(me.vertices)
    pos = np.empty(n * 3, dtype=np.float32)
    me.vertices.foreach_get("co", pos)
    pos = pos.reshape(-1, 3)
    uv = me.uv_layers.active.data

    pos_map = np.zeros((tex_px, tex_px, 3), dtype=np.float32)
    nrm_map = np.zeros((tex_px, tex_px, 3), dtype=np.float32)
    nearest = np.full((tex_px, tex_px), np.inf)

    # mirrored islands share texels: starboard first, so one side owns the whole island
    for tri in sorted(me.loop_triangles, key=lambda t: -t.center.x):
        loops = tri.loops
        uvs = np.array([[uv[l].uv[0], uv[l].uv[1]] for l in loops], dtype=np.float64)
        px = uvs[:, 0] * (tex_px - 1)
        py = (1.0 - uvs[:, 1]) * (tex_px - 1)
        x0 = max(0, int(math.floor(px.min())) - 1)
        x1 = min(tex_px - 1, int(math.ceil(px.max())) + 1)
        y0 = max(0, int(math.floor(py.min())) - 1)
        y1 = min(tex_px - 1, int(math.ceil(py.max())) + 1)
        if x1 < x0 or y1 < y0:
            continue
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1, dtype=np.float64), np.arange(y0, y1 + 1, dtype=np.float64))
        det = (py[1] - py[2]) * (px[0] - px[2]) + (px[2] - px[1]) * (py[0] - py[2])
        if abs(det) < 1e-8:
            continue
        w0 = ((py[1] - py[2]) * (gx - px[2]) + (px[2] - px[1]) * (gy - py[2])) / det
        w1 = ((py[2] - py[0]) * (gx - px[2]) + (px[0] - px[2]) * (gy - py[2])) / det
        w2 = 1.0 - w0 - w1
        w = np.stack([w0, w1, w2], axis=-1)
        off_px = np.where((w >= 0).all(axis=-1), 0.0, np.inf)
        for i, j in ((0, 1), (1, 2), (2, 0)):  # outside: nearest point on the triangle's border
            ex, ey = px[j] - px[i], py[j] - py[i]
            s = np.clip(((gx - px[i]) * ex + (gy - py[i]) * ey) / (ex * ex + ey * ey), 0.0, 1.0)
            dist = np.hypot(px[i] + s * ex - gx, py[i] + s * ey - gy)
            closer = dist < off_px
            off_px[closer] = dist[closer]
            w[closer] = 0.0
            w[closer, i], w[closer, j] = 1.0 - s[closer], s[closer]
        take = (off_px <= UV_BLEED_PX) & (off_px < nearest[y0:y1 + 1, x0:x1 + 1] - UV_TIE_PX)
        iy, ix = np.where(take)
        inset = np.maximum(w[iy, ix], BORDER_INSET)
        a, b, c = (inset / inset.sum(axis=1, keepdims=True)).T
        iy = iy + y0
        ix = ix + x0
        vi = tri.vertices
        pos_map[iy, ix] = a[:, None] * pos[vi[0]] + b[:, None] * pos[vi[1]] + c[:, None] * pos[vi[2]]
        nrm_map[iy, ix] = tri.normal
        nearest[iy, ix] = off_px[take]
    return pos_map, nrm_map, np.isfinite(nearest)


def main():
    args = parse_args()
    out_dir = args.out
    os.makedirs(out_dir, exist_ok=True)

    with open(args.rig, encoding="utf-8") as f:
        rig = json.load(f)
    res = int(rig["res"])
    ctr = np.array(rig["mesh_ctr"], dtype=np.float64)
    max_dim = float(rig["mesh_max_dim"])
    inputs = np.load(args.inputs)
    used = args.views

    # 1. mesh, UV maps, BVH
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

    fb = inputs["fallback"]
    crease = inputs["crease"] if "crease" in inputs else None

    # 2. projection: per view, vectorised facing/bounds/mask tests, BVH ray only for survivors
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
        img = inputs[f"{name}_rgb"]
        valid_px = inputs[f"{name}_valid"]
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
            x0 = np.floor(u[idx]).astype(int)
            y0 = np.floor(v[idx]).astype(int)
            keep = valid_px[y0, x0] & valid_px[y0, x0 + 1] & valid_px[y0 + 1, x0] & valid_px[y0 + 1, x0 + 1]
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
    have = acc_w > 0
    proj_rgb[ys[have], xs[have]] = (acc_c[have] / acc_w[have, None]).astype(np.float32)
    # smooth ramp: > ~25 deg facing any passing view -> fully trusted
    proj_conf[ys, xs] = np.where(have, np.clip((max_ndotv - to.MIN_FACING) / 0.28, 0.0, 1.0), 0.0)
    dom[ys, xs] = best_v

    # 3. compose: projection over fallback, optional crevice-gated crease
    w3 = proj_conf[:, :, None]
    albedo = proj_rgb * w3 + fb * (1.0 - w3)
    if crease is not None:
        gate_c = np.clip(1.0 - proj_conf / 0.55, 0.0, 1.0)
        ink = np.where(valid, crease * gate_c, 0.0)
        albedo = albedo * (1.0 - ink[:, :, None]) + INK_RGB[None, None, :] * ink[:, :, None]
    albedo, _ = to.inpaint_nearest(albedo, valid, ~valid, 12)
    diag = np.zeros((args.tex_px, args.tex_px, 3), dtype=np.float32)
    diag[valid & (dom < 0)] = DIAG_COLORS["fallback"]
    for vi, name in enumerate(used):
        diag[valid & (dom == vi)] = DIAG_COLORS[name]
    diag, _ = to.inpaint_nearest(diag, valid, ~valid, 6)
    np.savez(os.path.join(out_dir, "projection.npz"), albedo=albedo, diag=diag)

    n_valid = int(valid.sum())
    shares = {n: round(float(((dom == vi) & valid).sum()) / max(1, n_valid), 4) for vi, n in enumerate(used)}
    shares["fallback"] = round(float(((dom < 0) & valid).sum()) / max(1, n_valid), 4)
    cov_any = float((proj_conf[valid] > 0.05).mean()) if n_valid else 0.0
    stats = {
        "uv_valid_texels": n_valid,
        "uv_covered_frac": round(cov_any, 4),
        "uv_covered_strong_frac": round(float((proj_conf[valid] > 0.5).mean()) if n_valid else 0.0, 4),
        "uv_fallback_frac": round(1.0 - cov_any, 4),
        "dominant_view_shares": shares,
    }
    with open(os.path.join(out_dir, "projection.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print("TOON_ORTHO_PROJECT_DONE", flush=True)


if __name__ == "__main__":
    main()
