"""
Camera framing math for screenshot.py.

Pure Python (no bpy) so it can be unit-tested outside Blender.
Coordinates are Blender's: Z is up, azimuth 0 looks along +Y.
"""

import math

# Review views: (azimuth_deg, elevation_deg)
VIEW_ANGLES = {
    "front":        (0,    15),
    "back":         (180,  15),
    "top":          (0,    88),
    "bottom":       (0,   -88),
    "perspective":  (35,   30),
    "perspective2": (-145, 25),
    # The game's high camera.
    # Azimuth 180 is the "back" side of the review sheet.
    "game":         (180,  55),
}


def camera_direction(azimuth_deg: float, elevation_deg: float) -> tuple:
    """Unit vector pointing from the look-at target towards the camera."""
    az = math.radians(azimuth_deg)
    el = math.radians(elevation_deg)
    return (
        math.cos(el) * math.sin(az),
        -math.cos(el) * math.cos(az),
        math.sin(el),
    )


def bbox_corners(points) -> list:
    """The 8 corners of the axis-aligned bounding box around `points`."""
    xs, ys, zs = zip(*points)
    return [
        (x, y, z)
        for x in (min(xs), max(xs))
        for y in (min(ys), max(ys))
        for z in (min(zs), max(zs))
    ]


def _dot(a, b) -> float:
    return sum(i * j for i, j in zip(a, b))


def frame_camera(
    points,
    azimuth_deg: float,
    elevation_deg: float,
    fov_deg: float,
    margin: float = 0.08,
) -> tuple:
    """
    Place a square-frame perspective camera so the bounding box of `points`
    fits the picture.

    `margin` is the fraction of the half-frame left empty around the box.
    The elevation must be strictly between -90 and 90 degrees.

    Returns (camera_location, target), where target is the box centre.
    """
    corners = bbox_corners(points)
    target = tuple((min(c) + max(c)) / 2.0 for c in zip(*corners))

    to_camera = camera_direction(azimuth_deg, elevation_deg)
    az = math.radians(azimuth_deg)
    el = math.radians(elevation_deg)
    right = (math.cos(az), math.sin(az), 0.0)
    up = (
        -math.sin(el) * math.sin(az),
        math.sin(el) * math.cos(az),
        math.cos(el),
    )

    half_tan = math.tan(math.radians(fov_deg) / 2.0) * (1.0 - margin)
    distance = 0.0
    for corner in corners:
        rel = tuple(c - t for c, t in zip(corner, target))
        # A corner nearer the camera than the target needs extra distance.
        towards = _dot(rel, to_camera)
        offset = max(abs(_dot(rel, right)), abs(_dot(rel, up)))
        distance = max(distance, offset / half_tan + towards)

    location = tuple(t + distance * d for t, d in zip(target, to_camera))
    return location, target
