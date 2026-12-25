"""
Render exact orthographic guide views of a symmetrised hull for toon re-texturing.

    blender --background --python blender_scripts/toon_ortho_guides.py -- \
        --mesh hull.fbx --out guides/ [--albedo flat_albedo.png] [--res 1024] \
        [--include-bottom] [--yaw-deg 0]

Views: top (+Z), side (+X starboard), rear (-Y), front (+Y), optional bottom (-Z).
Per view, in the output folder:
    <view>_guide.png         flat albedo on pure #FFFFFF, thin outline
    <view>_mask.png          exact binary silhouette (255 = ship)
    <view>_relief.png        depth relief map (128 = flat, darker = recessed)
    <view>_guide_shaded.png  guide with the relief lightly baked in (recesses read clearly)
plus ortho_rig.json (exact cameras, extents, mesh normalisation) and
coupled_2x2_guide.png (top | side / rear | front, shaded guides).
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import bpy  # noqa: E402
import numpy as np  # noqa: E402
from mathutils import Matrix, Vector  # noqa: E402
from PIL import Image  # noqa: E402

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
    p.add_argument("--relief-strength", type=float, default=0.35)
    p.add_argument("--no-outline", action="store_true")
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


def _depth_material(near, far):
    """Emission = 1 at the near plane of the hull, 0 at the far plane (camera-space depth)."""
    mat = bpy.data.materials.new("ortho_depth")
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
    emit = nt.nodes.new("ShaderNodeEmission")
    comb = nt.nodes.new("ShaderNodeCombineColor")
    nt.links.new(cam.outputs["View Z Depth"], rng.inputs["Value"])
    for ch in ("Red", "Green", "Blue"):
        nt.links.new(rng.outputs["Result"], comb.inputs[ch])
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


def render_rgba(scene, path):
    scene.render.filepath = path
    bpy.ops.render.render(write_still=True)
    img = np.asarray(Image.open(path).convert("RGBA"), dtype=np.float32) / 255.0
    os.remove(path)
    return img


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

    guides_shaded = {}
    tmp = os.path.join(out_dir, "_tmp_render.png")
    for name in views:
        vd = rig_views[name]
        set_camera_basis(cam, vd["origin"], vd["right"], vd["up"], vd["fwd"], vd["ortho_scale"])

        # 1. exact binary silhouette
        sc.cycles.samples = 4
        rgba = render_rgba(sc, tmp)
        mask = rgba[:, :, 3] >= 0.5
        Image.fromarray(mask.astype(np.uint8) * 255, mode="L").save(os.path.join(out_dir, f"{name}_mask.png"))

        # 2. flat guide over pure white; the thin ink outline is drawn just inside the
        #    silhouette so it never changes the silhouette itself
        sc.cycles.samples = 16
        rgba = render_rgba(sc, tmp)
        a = rgba[:, :, 3:4]
        guide = rgba[:, :, :3] * a + (1.0 - a)
        if not args.no_outline:
            guide = to.draw_inner_outline(guide, mask, width_px=max(1, round(args.res / 512)))
        Image.fromarray((np.clip(guide, 0, 1) * 255 + 0.5).astype(np.uint8)).save(
            os.path.join(out_dir, f"{name}_guide.png"))

        # 3. depth relief (camera-space depth normalised over the hull's own range)
        fwd = np.array(vd["fwd"])
        depth_along = verts @ fwd + to.CAMERA_DISTANCE  # distance from the camera plane
        mat_depth = _depth_material(float(depth_along.min()), float(depth_along.max()))
        obj.data.materials[0] = mat_depth
        sc.view_settings.view_transform = "Raw"
        sc.cycles.samples = 4
        rgba = render_rgba(sc, tmp)
        sc.view_settings.view_transform = "Standard"
        obj.data.materials[0] = mat_guide
        depth = rgba[:, :, 0]
        relief = to.relief_from_depth(depth, mask)
        to.relief_image(relief).save(os.path.join(out_dir, f"{name}_relief.png"))
        shaded = to.apply_relief_shading(guide.astype(np.float32), relief, mask, args.relief_strength)
        Image.fromarray((np.clip(shaded, 0, 1) * 255 + 0.5).astype(np.uint8)).save(
            os.path.join(out_dir, f"{name}_guide_shaded.png"))
        guides_shaded[name] = shaded

        vd["fg_pixel_frac"] = round(float(mask.mean()), 4)
        print(f"[toon_ortho] {name}: ortho_scale={vd['ortho_scale']} fg_frac={vd['fg_pixel_frac']}", flush=True)

    sheet = to.assemble_grid({v: guides_shaded[v] for v in to.GRID_VIEWS})
    sheet.save(os.path.join(out_dir, "coupled_2x2_guide.png"))
    with open(os.path.join(out_dir, "ortho_rig.json"), "w", encoding="utf-8") as f:
        json.dump(rig, f, indent=2)
    print("TOON_ORTHO_GUIDES_DONE", flush=True)


if __name__ == "__main__":
    main()
