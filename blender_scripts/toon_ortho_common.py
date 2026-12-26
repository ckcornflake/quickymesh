"""
Shared Blender-side helpers for the toon ortho scripts (needs bpy).

Imported by toon_ortho_guides.py / toon_ortho_project.py, which run inside
Blender with `--python`; this folder is added to sys.path by them.  The pure
numpy half lives in src/toon_ortho.py.
"""
import math
import os
import sys

import bpy
from mathutils import Matrix, Vector

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(os.path.dirname(_HERE), "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)


def script_args():
    """Arguments after the first `--` on Blender's command line."""
    return sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []


def import_mesh(path):
    """Import the meshes of a .fbx/.glb/.gltf/.obj into an empty scene, world transforms baked in."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    ext = os.path.splitext(path)[1].lower()
    if ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=path)
    elif ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=path)
    elif ext == ".obj":
        bpy.ops.wm.obj_import(filepath=path)
    else:
        raise SystemExit(f"unsupported mesh format {ext!r} (use .fbx, .glb, .gltf or .obj)")
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if not meshes:
        raise SystemExit(f"no mesh found in {path}")
    bpy.context.view_layer.update()
    worlds = [o.matrix_world.copy() for o in meshes]
    for o, world in zip(meshes, worlds):
        o.animation_data_clear()
        o.parent = None
        o.data = o.data.copy()
        o.data.transform(world)
        if world.determinant() < 0:
            o.data.flip_normals()
        o.matrix_world = Matrix.Identity(4)
    if len(meshes) > 1:
        bpy.ops.object.select_all(action="DESELECT")
        for o in meshes:
            o.select_set(True)
        bpy.context.view_layer.objects.active = meshes[0]
        bpy.ops.object.join()
        meshes = [bpy.context.view_layer.objects.active]
    return meshes[0]


def yaw_mesh(obj, yaw_deg):
    """Rotate the mesh about +Z (to put the nose on +Y) around the world origin."""
    if abs(yaw_deg) < 1e-9:
        return
    rot = Matrix.Rotation(math.radians(yaw_deg), 4, "Z")
    obj.data.transform(rot)
    obj.data.update()


def bbox(obj):
    pts = [v.co for v in obj.data.vertices]
    lo = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    return lo, hi


def normalise(obj):
    """Centre the bbox on the origin and scale to a unit max dimension.  Returns (ctr, max_dim)."""
    lo, hi = bbox(obj)
    ctr = (lo + hi) * 0.5
    max_dim = max((hi - lo).x, (hi - lo).y, (hi - lo).z)
    if max_dim <= 0:
        raise SystemExit("mesh has zero size")
    k = 1.0 / max_dim
    for v in obj.data.vertices:
        v.co = (v.co - ctr) * k
    obj.data.update()
    return ctr, max_dim
