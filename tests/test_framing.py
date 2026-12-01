"""
Preview-render framing (blender_scripts/framing.py) and the game-camera view.
"""
from __future__ import annotations

import ast
import math
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from src.workers.screenshot import DEFAULT_VIEWS, BlenderScreenshotWorker

_SCRIPTS = Path(__file__).parent.parent / "blender_scripts"
sys.path.insert(0, str(_SCRIPTS))

from framing import bbox_corners, frame_camera  # noqa: E402

_FOV = 39.6   # Blender's default 50 mm camera
_MARGIN = 0.08


def _view_angles() -> dict:
    """VIEW_ANGLES from screenshot.py, which cannot be imported without bpy."""
    tree = ast.parse((_SCRIPTS / "screenshot.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "VIEW_ANGLES":
            return ast.literal_eval(node.value)
    raise AssertionError("VIEW_ANGLES not found")


def _sub(a, b):
    return tuple(i - j for i, j in zip(a, b))


def _dot(a, b):
    return sum(i * j for i, j in zip(a, b))


def _cross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _unit(a):
    length = math.sqrt(_dot(a, a))
    return tuple(i / length for i in a)


def _extent(points, location, target) -> float:
    """
    Largest projected |coordinate| of the bounding box, where 1.0 is the edge of
    a square frame.  Built from the camera pose alone, as Blender would see it.
    """
    forward = _unit(_sub(target, location))
    right = _unit(_cross(forward, (0.0, 0.0, 1.0)))
    up = _cross(right, forward)
    half_tan = math.tan(math.radians(_FOV) / 2.0)
    worst = 0.0
    for corner in bbox_corners(points):
        rel = _sub(corner, location)
        depth = _dot(rel, forward)
        assert depth > 0, "corner behind the camera"
        worst = max(
            worst,
            abs(_dot(rel, right)) / depth / half_tan,
            abs(_dot(rel, up)) / depth / half_tan,
        )
    return worst


_SHAPES = {
    "long_hull": [(-0.4, -1.0, -0.35), (0.4, 1.0, 0.35)],
    "tall_rocket": [(-0.15, -0.15, -1.0), (0.15, 0.15, 1.0)],
    "off_centre": [(3.0, 2.0, 1.0), (3.5, 4.0, 1.2)],
    "tiny": [(-0.01, -0.02, -0.005), (0.01, 0.02, 0.005)],
}


@pytest.mark.parametrize("shape", _SHAPES)
@pytest.mark.parametrize("view", DEFAULT_VIEWS)
def test_every_view_fills_the_frame_without_clipping(shape, view):
    points = _SHAPES[shape]
    azimuth, elevation = _view_angles()[view]
    location, target = frame_camera(points, azimuth, elevation, _FOV, _MARGIN)
    assert _extent(points, location, target) == pytest.approx(1.0 - _MARGIN, abs=1e-6)


def test_target_is_the_bounding_box_centre():
    _, target = frame_camera(_SHAPES["off_centre"], 35, 30, _FOV)
    assert target == pytest.approx((3.25, 3.0, 1.1))


def test_game_view_is_high_and_behind():
    azimuth, elevation = _view_angles()["game"]
    location, target = frame_camera(_SHAPES["long_hull"], azimuth, elevation, _FOV)
    dx, dy, dz = _sub(location, target)
    assert dy > 0 and dx == pytest.approx(0.0, abs=1e-9)   # the "back" side
    assert math.degrees(math.atan2(dz, math.hypot(dx, dy))) == pytest.approx(55.0)


def test_worker_renders_game_view_at_configured_elevation(tmp_path):
    worker = BlenderScreenshotWorker(Path("blender"), game_camera_elevation=62.0)
    completed = subprocess.CompletedProcess([], 0, "", "")
    with patch("subprocess.run", return_value=completed) as run:
        worker.take_screenshots(tmp_path / "m.glb", tmp_path / "out")
    cmd = run.call_args.args[0]
    assert cmd[cmd.index("--game_elevation") + 1] == "62.0"
    assert "game" in cmd[cmd.index("--views") + 1].split(",")
