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
])
def test_mirrors_across_the_shorter_horizontal_axis(size, axis):
    assert hull_mirror_axis(size) == axis


@pytest.mark.parametrize("size", [
    (1.0, 0.95, 0.30),   # fighter along X, wingspan about equal to its length
    (1.0, 1.30, 0.30),   # fighter along X, wingspan wider than its length
])
def test_no_clear_long_axis_is_not_mirrored(size):
    # Either answer could mirror the nose onto the tail.
    assert hull_mirror_axis(size) is None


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
    def test_trimming_a_one_sided_artefact_is_accepted(self):
        # A bulge on +Y is replaced by the mirrored -Y side: width 0.50 -> 0.42.
        assert not damages_hull((1.0, 0.50, 0.40), (1.0, 0.42, 0.40))
        assert not damages_hull((0.50, 1.0, 0.40), (0.42, 1.0, 0.40))

    def test_wider_hull_is_accepted(self):
        assert not damages_hull((1.0, 0.40, 0.40), (1.0, 0.55, 0.39))

    def test_lost_height_is_rejected(self):
        # The failure seen with a fixed x- mirror: height 0.40 -> 0.16.
        assert damages_hull((1.0, 0.40, 0.40), (1.0, 0.40, 0.16))

    @pytest.mark.parametrize("before,after", [
        ((0.4, 1.0, 0.4), (0.4, 0.5, 0.4)),   # half the length lost along Y
        ((1.0, 0.4, 0.4), (0.5, 0.4, 0.4)),   # half the length lost along X
    ])
    def test_lost_length_is_rejected(self, before, after):
        assert damages_hull(before, after)

    @pytest.mark.parametrize("before,after", [
        ((0.42, 1.0, 0.37), (0.20, 1.0, 0.37)),   # x- mirror kept the thin side
        ((1.0, 0.40, 0.40), (1.0, 0.20, 0.40)),   # y- mirror kept the thin side
    ])
    def test_kept_the_thin_side_is_rejected(self, before, after):
        assert damages_hull(before, after)
