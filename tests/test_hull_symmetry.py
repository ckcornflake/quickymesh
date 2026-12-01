"""
Mirror-plane choice for ship hulls (blender_scripts/hull_symmetry.py).
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from src.workers.screenshot import BlenderScreenshotWorker

sys.path.insert(0, str(Path(__file__).parent.parent / "blender_scripts"))

from hull_symmetry import damages_hull, extents, hull_mirror_axis  # noqa: E402


def test_extents():
    assert extents([(-1, 0, 2), (3, 5, 2.5)]) == (4, 5, 0.5)


@pytest.mark.parametrize("size,axis", [
    ((0.42, 1.0, 0.37), "x-"),    # hull lying along Y
    ((1.0, 0.40, 0.40), "y-"),    # same hull, yawed a quarter turn
    ((1.0, 0.95, 0.30), "x-"),    # no clear long axis
])
def test_mirrors_across_the_shorter_horizontal_axis(size, axis):
    assert hull_mirror_axis(size) == axis


def test_skipped_mirror_is_logged(tmp_path, caplog):
    output = tmp_path / "cleaned.glb"
    output.write_bytes(b"glb")
    stdout = "[cleanup] Done.\n  WARNING: mirroring on 'y-' would damage the hull\n"
    completed = subprocess.CompletedProcess([], 0, stdout, "")
    with patch("subprocess.run", return_value=completed):
        BlenderScreenshotWorker(Path("blender")).cleanup_mesh(
            tmp_path / "in.glb", output, symmetrize=True, symmetry_axis="hull",
        )
    assert "would damage the hull" in caplog.text


class TestDamageGuard:
    def test_narrower_or_wider_hull_is_accepted(self):
        assert not damages_hull((0.42, 1.0, 0.37), (0.34, 1.0, 0.37), "x-")
        assert not damages_hull((1.0, 0.40, 0.40), (1.0, 0.55, 0.39), "y-")

    def test_lost_height_is_rejected(self):
        # The failure seen with a fixed x- mirror: height 0.40 -> 0.16.
        assert damages_hull((1.0, 0.40, 0.40), (1.0, 0.40, 0.16), "y-")

    @pytest.mark.parametrize("axis,after", [
        ("x-", (0.4, 0.7, 0.4)),
        ("y-", (0.7, 0.4, 0.4)),
    ])
    def test_lost_length_is_rejected(self, axis, after):
        before = (0.4, 1.0, 0.4) if axis == "x-" else (1.0, 0.4, 0.4)
        assert damages_hull(before, after, axis)
