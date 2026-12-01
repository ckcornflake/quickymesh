"""
Choosing and checking the mirror plane for a ship hull (symmetry axis "hull").

Pure Python (no bpy) so it can be unit-tested outside Blender.  Coordinates are
Blender's: Z is up.

Trellis does not give a hull the same heading on every run: its long axis may
come out along X or along Y.  A fixed mirror axis then sometimes cuts across the
length of the ship, so the axis is picked from the mesh itself.
"""

# The longer horizontal extent counts as the hull's length only when it is at
# least this many times the shorter one.  Below that the heading is unclear: a
# fighter whose wingspan is close to or above its length could lie either way.
_LENGTH_RATIO = 1.5
# A left/right mirror may trim a one-sided artefact, but losing this fraction
# of any extent means it kept the thin side or cut across the hull.
_MAX_SHRINK = 0.45


def extents(points) -> tuple:
    """(x, y, z) size of the axis-aligned bounding box around `points`."""
    return tuple(max(c) - min(c) for c in zip(*points))


def hull_mirror_axis(size) -> str | None:
    """
    The symmetry axis ("x-" or "y-") that mirrors a hull left to right, or
    None if neither horizontal axis is clearly the hull's length.

    The mirror runs across the shorter horizontal axis.  The negative half is
    kept: it faces the front view when the hull lies along X.
    """
    x, y, _ = size
    if x > y * _LENGTH_RATIO:
        return "y-"
    if y > x * _LENGTH_RATIO:
        return "x-"
    return None


def damages_hull(before, after) -> bool:
    """True if a mirror cut away about half the hull along any axis."""
    return any(a < b * (1.0 - _MAX_SHRINK) for b, a in zip(before, after))
