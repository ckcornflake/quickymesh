"""
Render the raw orthographic passes of a symmetrised hull for toon re-texturing.

    blender --background --python blender_scripts/toon_ortho_guides.py -- \
        --mesh hull.fbx --out raw/ [--albedo flat_albedo.png] [--res 1024] \
        [--include-bottom] [--yaw-deg 0]

Views: top (+Z), side (+X starboard), rear (-Y), front (+Y), optional bottom (-Z).
Run by src/toon_ortho_workflow.py (`export-guides`), which turns the passes into
guide images.  Writes ortho_rig.json (exact cameras, extents, mesh normalisation)
and per view <view>.npz with
    rgb     flat albedo over pure white
    mask    exact binary silhouette
    depth   1 = nearest hull point, 0 = farthest
    facing  n . view_dir of the visible surface
Needs only what stock Blender ships (numpy).
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import bpy  # noqa: E402
import numpy as np  # noqa: E402
from mathutils import Matrix, Vector  # noqa: E402

import toon_ortho_common as common  # noqa: E402
import toon_ortho as to  # noqa: E402

GUIDE_GREY = 0.62  # flat hull colour when no albedo is given


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mesh", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--albedo", default=None, help="optional flat base albedo texture")
    p.add_argument("--res", type=int, default=1024)
    p.add_argument("--include-bottom", action="store_true")
    p.add_argument("--yaw-deg", type=float, default=0.0, help="rotate the mesh about +Z so the nose is +Y")
    return p.parse_args(common.script_args())


def _emission_material(name, color=None, image=None):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    emit = nt.nodes.new("ShaderNodeEmission")
    if image is not None:
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = image
        tex.extension = "REPEAT"
        nt.links.new(tex.outputs["Color"], emit.inputs["Color"])
    else:
        emit.inputs["Color"].default_value = (*color, 1.0)
    nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
    return mat


def _geometry_material(near, far):
    """Emission red = 1 at the hull's nearest depth, 0 at its farthest; green = |true normal . view|."""
    mat = bpy.data.materials.new("ortho_geometry")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    cam = nt.nodes.new("ShaderNodeCameraData")
    rng = nt.nodes.new("ShaderNodeMapRange")
    rng.clamp = True
    rng.inputs["From Min"].default_value = near
    rng.inputs["From Max"].default_value = far
    rng.inputs["To Min"].default_value = 1.0
    rng.inputs["To Max"].default_value = 0.0
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    dot = nt.nodes.new("ShaderNodeVectorMath")
    dot.operation = "DOT_PRODUCT"
    absolute = nt.nodes.new("ShaderNodeMath")
    absolute.operation = "ABSOLUTE"
    emit = nt.nodes.new("ShaderNodeEmission")
    comb = nt.nodes.new("ShaderNodeCombineColor")
    nt.links.new(cam.outputs["View Z Depth"], rng.inputs["Value"])
    nt.links.new(rng.outputs["Result"], comb.inputs["Red"])
    nt.links.new(geo.outputs["True Normal"], dot.inputs[0])
    nt.links.new(geo.outputs["Incoming"], dot.inputs[1])
    nt.links.new(dot.outputs["Value"], absolute.inputs[0])
    nt.links.new(absolute.outputs["Value"], comb.inputs["Green"])
    nt.links.new(comb.outputs["Color"], emit.inputs["Color"])
    nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
    return mat


def set_camera_basis(cam, origin, right, up, fwd, ortho_scale):
    r, u, f = Vector(right).normalized(), Vector(up).normalized(), Vector(fwd).normalized()
    z = -f
    cam.matrix_world = Matrix((
        (r.x, u.x, z.x, origin[0]),
        (r.y, u.y, z.y, origin[1]),
        (r.z, u.z, z.z, origin[2]),
        (0.0, 0.0, 0.0, 1.0),
    ))
    cam.data.type = "ORTHO"
    cam.data.ortho_scale = ortho_scale


def render_rgba(scene, path, color_depth="8"):
    """Render and return the stored (straight-alpha) pixel values, top row first."""
    scene.render.filepath = path
    scene.render.image_settings.color_depth = color_depth
    bpy.ops.render.render(write_still=True)
    img = bpy.data.images.load(path, check_existing=False)
    img.colorspace_settings.name = "Non-Color"
    img.alpha_mode = "CHANNEL_PACKED"
    w, h = img.size
    px = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(px)
    bpy.data.images.remove(img)
    os.remove(path)
    return px.reshape(h, w, 4)[::-1]


def main():
    args = parse_args()
    out_dir = args.out
    os.makedirs(out_dir, exist_ok=True)

    obj = common.import_mesh(args.mesh)
    common.yaw_mesh(obj, args.yaw_deg)
    ctr, max_dim = common.normalise(obj)
    lo, hi = common.bbox(obj)
    size = hi - lo

    views = to.GRID_VIEWS + ((to.BOTTOM_VIEW,) if args.include_bottom else ())
    rig_views = to.build_view_rig((size.x, size.y, size.z), views)

    image = None
    if args.albedo:
        image = bpy.data.images.load(os.path.abspath(args.albedo))
        mat_guide = _emission_material("ortho_guide", image=image)
    else:
        mat_guide = _emission_material("ortho_guide", color=(GUIDE_GREY,) * 3)
    obj.data.materials.clear()
    obj.data.materials.append(mat_guide)

    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = 16
    sc.cycles.use_denoising = False
    sc.cycles.transparent_max_bounces = 8
    sc.render.resolution_x = args.res
    sc.render.resolution_y = args.res
    sc.render.resolution_percentage = 100
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGBA"
    sc.render.film_transparent = True
    sc.render.dither_intensity = 0.0
    sc.view_settings.view_transform = "Standard"
    sc.view_settings.look = "None"
    sc.view_settings.exposure = 0.0

    cam_d = bpy.data.cameras.new("ortho_cam")
    cam_d.clip_start = 0.01
    cam_d.clip_end = 20.0
    cam = bpy.data.objects.new("ortho_cam", cam_d)
    sc.collection.objects.link(cam)
    sc.camera = cam

    verts = np.array([[v.co.x, v.co.y, v.co.z] for v in obj.data.vertices], dtype=np.float64)

    rig = {
        "res": args.res,
        "mesh": os.path.basename(args.mesh),
        "yaw_deg": args.yaw_deg,
        "mesh_ctr": [float(ctr.x), float(ctr.y), float(ctr.z)],
        "mesh_max_dim": float(max_dim),
        "norm_bbox_min": [float(lo.x), float(lo.y), float(lo.z)],
        "norm_bbox_max": [float(hi.x), float(hi.y), float(hi.z)],
        "convention": "mesh normalised to unit max dim; nose +Y, dorsal +Z, starboard +X",
        "views": rig_views,
    }

    tmp = os.path.join(out_dir, "_tmp_render.png")
    for name in views:
        vd = rig_views[name]
        set_camera_basis(cam, vd["origin"], vd["right"], vd["up"], vd["fwd"], vd["ortho_scale"])

        # 1. exact binary silhouette
        sc.cycles.samples = 4
        rgba = render_rgba(sc, tmp)
        mask = rgba[:, :, 3] >= 0.5

        # 2. flat albedo over pure white
        sc.cycles.samples = 16
        rgba = render_rgba(sc, tmp)
        a = rgba[:, :, 3:4]
        rgb = rgba[:, :, :3] * a + (1.0 - a)

        # 3. geometry: camera-space depth normalised over the hull's own range, and facing
        fwd = np.array(vd["fwd"])
        depth_along = verts @ fwd + to.CAMERA_DISTANCE  # distance from the camera plane
        mat_geometry = _geometry_material(float(depth_along.min()), float(depth_along.max()))
        obj.data.materials[0] = mat_geometry
        sc.view_settings.view_transform = "Raw"
        sc.cycles.samples = 4
        rgba = render_rgba(sc, tmp, color_depth="16")
        sc.view_settings.view_transform = "Standard"
        obj.data.materials[0] = mat_guide
        np.savez(os.path.join(out_dir, f"{name}.npz"), rgb=rgb, mask=mask,
                 depth=rgba[:, :, 0], facing=rgba[:, :, 1])

        vd["fg_pixel_frac"] = round(float(mask.mean()), 4)
        print(f"[toon_ortho] {name}: ortho_scale={vd['ortho_scale']} fg_frac={vd['fg_pixel_frac']}", flush=True)

    with open(os.path.join(out_dir, "ortho_rig.json"), "w", encoding="utf-8") as f:
        json.dump(rig, f, indent=2)
    print("TOON_ORTHO_GUIDES_DONE", flush=True)


if __name__ == "__main__":
    main()
