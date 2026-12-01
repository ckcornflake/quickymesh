"""
Choosing and checking the mirror plane for a ship hull (symmetry axis "hull").

Pure Python (no bpy) so it can be unit-tested outside Blender.  Coordinates are
Blender's: Z is up.

Trellis does not give a hull the same heading on every run: its long axis may
come out along X or along Y.  A fixed mirror axis then sometimes cuts across the
length of the ship, so the axis is picked from the mesh itself.
"""

# Horizontal extents closer than this ratio have no clear long axis.
_AMBIGUOUS_RATIO = 1.1
# A left/right mirror leaves length and height alone; losing more than this
# fraction of either means the plane was wrong.
_MAX_SHRINK = 0.10


def extents(points) -> tuple:
    """(x, y, z) size of the axis-aligned bounding box around `points`."""
    return tuple(max(c) - min(c) for c in zip(*points))


def hull_mirror_axis(size) -> str:
    """
    The symmetry axis ("x-" or "y-") that mirrors a hull left to right.

    The mirror runs across the shorter horizontal axis.  If neither axis is
    clearly longer, X is used (a hull heading towards the front view).  The
    negative half is kept: it faces the front view when the hull lies along X.
    """
    x, y, _ = size
    return "y-" if x > y * _AMBIGUOUS_RATIO else "x-"


def damages_hull(before, after, axis: str) -> bool:
    """True if mirroring on `axis` cut away much of the hull's length or height."""
    along_hull = 1 if axis.startswith("x") else 0
    return any(
        after[i] < before[i] * (1.0 - _MAX_SHRINK)
        for i in (along_hull, 2)
    )
