"""
Coupled orthographic toon re-texturing: the numpy-only core.

A ship hull is rendered from 4 (optionally 5) exact orthographic views, the
views are repainted in a crisp 2-D toon style by an image model (one coupled
2x2 sheet, or one view at a time), and the repainted views are registered back
onto the Blender silhouettes and projected onto the hull's UV atlas.

This module holds everything that does not need Blender, so it can be unit
tested and also imported by the Blender scripts (``blender_scripts/toon_ortho_*.py``
add ``src/`` to ``sys.path`` and ``import toon_ortho``; hence no relative
imports, no ``bpy`` and no Pillow, which stock Blender does not ship; image
files and the 2x2 sheet live in ``toon_ortho_images.py``):

  * the view rig (camera bases, ortho extents) and point projection helpers
  * foreground extraction that keeps the mesh's real cutouts as background
  * 2-D registration (tx, ty, sx, sy) of a repainted view onto a Blender mask
  * silhouette mask-clipping / edge inpainting (no white bleed at the rim)
  * the per-view IoU quality gate
  * relief (depth + surface slope) shading cues for the guides
  * strict silhouette-lock prompt templates

Conventions (Blender world, mesh normalised to a unit max dimension and
centred): nose +Y, dorsal +Z, starboard +X.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Iterable, Mapping

import numpy as np

# ---------------------------------------------------------------------------
# Views and the rig
# ---------------------------------------------------------------------------

#: The four views of the coupled sheet, in grid order.
GRID_VIEWS: tuple[str, ...] = ("top", "side", "rear", "front")
#: The optional fifth view, kept out of the sheet (its own tile).
BOTTOM_VIEW = "bottom"
ALL_VIEWS: tuple[str, ...] = GRID_VIEWS + (BOTTOM_VIEW,)

#: (column, row) of each view in the 2x2 sheet.
GRID_CELLS: dict[str, tuple[int, int]] = {
    "top": (0, 0),
    "side": (1, 0),
    "rear": (0, 1),
    "front": (1, 1),
}

#: Distance of the ortho cameras from the (unit-sized) mesh centre.
CAMERA_DISTANCE = 2.5

# right x up == -fwd for every view (Blender camera: looks down local -Z).
# view_dir points from the surface toward the camera.
_VIEW_BASES: dict[str, dict[str, tuple[float, float, float]]] = {
    # +Z looking down, nose (+Y) up the image
    "top": {"right": (1, 0, 0), "up": (0, 1, 0), "fwd": (0, 0, -1)},
    # +X (starboard) looking toward -X, nose (+Y) to the right
    "side": {"right": (0, 1, 0), "up": (0, 0, 1), "fwd": (-1, 0, 0)},
    # -Y (stern) looking toward +Y, starboard (+X) on the right
    "rear": {"right": (1, 0, 0), "up": (0, 0, 1), "fwd": (0, 1, 0)},
    # +Y (nose) looking toward -Y, starboard (+X) on the left
    "front": {"right": (-1, 0, 0), "up": (0, 0, 1), "fwd": (0, -1, 0)},
    # -Z looking up, nose (+Y) up the image, starboard (+X) on the left
    "bottom": {"right": (-1, 0, 0), "up": (0, 1, 0), "fwd": (0, 0, 1)},
}


def view_spans(size: Iterable[float], margin_wide: float = 1.18, margin_narrow: float = 1.24) -> dict[str, float]:
    """
    Ortho extent (world units across the full image) for each view.

    Rear and front use a tighter, view-specific span: the hull is much narrower
    there than it is long, so the stern/nose detail gets real pixels.
    """
    x, y, z = (float(v) for v in size)
    return {
        "top": max(x, y) * margin_wide,
        "bottom": max(x, y) * margin_wide,
        "side": max(y, z) * margin_wide,
        "rear": max(x, z) * margin_narrow,
        "front": max(x, z) * margin_narrow,
    }


def build_view_rig(size: Iterable[float], views: Iterable[str] = GRID_VIEWS) -> dict[str, dict]:
    """Exact camera description of each requested view for a mesh of bbox `size`."""
    spans = view_spans(size)
    rig: dict[str, dict] = {}
    for name in views:
        if name not in _VIEW_BASES:
            raise ValueError(f"unknown view {name!r} (expected one of {ALL_VIEWS})")
        basis = _VIEW_BASES[name]
        fwd = np.array(basis["fwd"], dtype=float)
        rig[name] = {
            "origin": [float(c) for c in (-fwd * CAMERA_DISTANCE)],
            "right": [float(c) for c in basis["right"]],
            "up": [float(c) for c in basis["up"]],
            "fwd": [float(c) for c in basis["fwd"]],
            "view_dir": [float(c) for c in (-fwd)],
            "ortho_scale": round(float(spans[name]), 5),
        }
    return rig


def project_points(points: np.ndarray, view: Mapping, res: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Orthographic pixel coordinates (u, v) of world `points` (N, 3) in a view.

    Pixel centres sit on integer coordinates; v grows downward.
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    rel = pts - np.asarray(view["origin"], dtype=np.float64)
    scale = float(view["ortho_scale"])
    u = (0.5 + rel @ np.asarray(view["right"], dtype=np.float64) / scale) * res - 0.5
    v = (0.5 - rel @ np.asarray(view["up"], dtype=np.float64) / scale) * res - 0.5
    return u, v


def bilinear_sample(img: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Bilinear samples of `img` (H, W[, C]) at pixel coords; callers keep u, v in range."""
    h, w = img.shape[:2]
    x0 = np.clip(np.floor(u).astype(np.int64), 0, w - 2)
    y0 = np.clip(np.floor(v).astype(np.int64), 0, h - 2)
    fx = np.clip(u - x0, 0.0, 1.0)
    fy = np.clip(v - y0, 0.0, 1.0)
    if img.ndim == 3:
        fx = fx[:, None]
        fy = fy[:, None]
    return (
        (1 - fy) * ((1 - fx) * img[y0, x0] + fx * img[y0, x0 + 1])
        + fy * ((1 - fx) * img[y0 + 1, x0] + fx * img[y0 + 1, x0 + 1])
    )


#: Surfaces facing a view by less than this (n . view_dir) are not sampled.
MIN_FACING = 0.10


def facing_weight(ndotv: np.ndarray, power: float = 6.0) -> np.ndarray:
    """
    Blend weight of a view for surface texels: ((n.v - MIN_FACING)/(1-MIN_FACING))^p.

    A high power keeps the overlap between views narrow so painted panel lines
    from one view are not smeared into the next.
    """
    t = np.clip((np.asarray(ndotv, dtype=np.float64) - MIN_FACING) / (1.0 - MIN_FACING), 0.0, 1.0)
    return t ** power


# ---------------------------------------------------------------------------
# Small morphology helpers (numpy only; no wrap-around)
# ---------------------------------------------------------------------------


def _shift(a: np.ndarray, dy: int, dx: int, fill) -> np.ndarray:
    out = np.full_like(a, fill)
    h, w = a.shape[:2]
    ys, yd = (slice(0, h - dy), slice(dy, h)) if dy >= 0 else (slice(-dy, h), slice(0, h + dy))
    xs, xd = (slice(0, w - dx), slice(dx, w)) if dx >= 0 else (slice(-dx, w), slice(0, w + dx))
    out[yd, xd] = a[ys, xs]
    return out


_NEIGHBOURS = ((-1, 0), (1, 0), (0, -1), (0, 1))


def dilate(mask: np.ndarray, px: int) -> np.ndarray:
    out = mask.copy()
    for _ in range(max(0, px)):
        grown = out.copy()
        for dy, dx in _NEIGHBOURS:
            grown |= _shift(out, dy, dx, False)
        out = grown
    return out


def erode(mask: np.ndarray, px: int) -> np.ndarray:
    out = mask.copy()
    for _ in range(max(0, px)):
        shrunk = out.copy()
        for dy, dx in _NEIGHBOURS:
            # outside the image counts as background, so edges erode too
            shrunk &= _shift(out, dy, dx, False)
        out = shrunk
    return out


def box_blur(a: np.ndarray, radius: int) -> np.ndarray:
    """Mean over a (2r+1)^2 window with edge clamping (2-D float array)."""
    if radius <= 0:
        return a.astype(np.float32)
    k = 2 * radius + 1
    p = np.pad(a.astype(np.float64), radius, mode="edge")
    c = np.cumsum(np.cumsum(p, axis=0), axis=1)
    c = np.pad(c, ((1, 0), (1, 0)))
    h, w = a.shape
    s = c[k:k + h, k:k + w] - c[0:h, k:k + w] - c[k:k + h, 0:w] + c[0:h, 0:w]
    return (s / (k * k)).astype(np.float32)


def inpaint_nearest(rgb: np.ndarray, known: np.ndarray, region: np.ndarray, max_iters: int = 64) -> np.ndarray:
    """
    Spread the colours of `known` pixels outward into `region` (4-neighbour
    average per step).  Pixels of `region` never reached keep their value.
    """
    out = rgb.astype(np.float32).copy()
    have = known.copy()
    for _ in range(max_iters):
        want = region & ~have
        if not want.any():
            break
        acc = np.zeros_like(out)
        cnt = np.zeros(have.shape, dtype=np.float32)
        for dy, dx in _NEIGHBOURS:
            sh_have = _shift(have, dy, dx, False)
            acc += _shift(out, dy, dx, 0.0) * sh_have[:, :, None]
            cnt += sh_have
        fill = want & (cnt > 0)
        if not fill.any():
            break
        out[fill] = acc[fill] / cnt[fill, None]
        have |= fill
    return out


# ---------------------------------------------------------------------------
# Foreground extraction
# ---------------------------------------------------------------------------


def _to_float_rgb(img) -> np.ndarray:
    arr = np.asarray(img)
    if arr.dtype == np.uint8:
        return arr[:, :, :3].astype(np.float32) / 255.0
    return arr[:, :, :3].astype(np.float32)


def _flood(passable: np.ndarray, seeds: np.ndarray) -> np.ndarray:
    """4-connected flood fill of `passable` from `seeds`."""
    h, w = passable.shape
    flat_pass = passable.ravel()
    seen = (seeds & passable).ravel().copy()
    q = deque(np.flatnonzero(seen).tolist())
    while q:
        i = q.popleft()
        y, x = divmod(i, w)
        if y > 0 and flat_pass[i - w] and not seen[i - w]:
            seen[i - w] = True
            q.append(i - w)
        if y < h - 1 and flat_pass[i + w] and not seen[i + w]:
            seen[i + w] = True
            q.append(i + w)
        if x > 0 and flat_pass[i - 1] and not seen[i - 1]:
            seen[i - 1] = True
            q.append(i - 1)
        if x < w - 1 and flat_pass[i + 1] and not seen[i + 1]:
            seen[i + 1] = True
            q.append(i + 1)
    return seen.reshape(h, w)


def _border_connected(passable: np.ndarray) -> np.ndarray:
    border = np.zeros(passable.shape, dtype=bool)
    border[0, :] = border[-1, :] = True
    border[:, 0] = border[:, -1] = True
    return _flood(passable, border)


def interior_holes(mask: np.ndarray) -> np.ndarray:
    """Background pixels of a silhouette mask that are enclosed by the silhouette."""
    return ~mask & ~_border_connected(~mask)


def _whitish(rgb: np.ndarray, bg_thresh: float = 0.935) -> np.ndarray:
    minc = rgb.min(axis=2)
    return (minc >= bg_thresh) & ((rgb.max(axis=2) - minc) <= 0.06)


def _white_cutouts(rgb: np.ndarray, ref_holes: np.ndarray) -> np.ndarray:
    """
    Whitish pixels of a view that show a real hole of the mesh.

    A cutout may overlap the reference hole's edge by under 1% of the tile
    (drawing tolerance); whitish paint anywhere else is hull.
    """
    if not ref_holes.any():
        return np.zeros(ref_holes.shape, dtype=bool)
    near = dilate(ref_holes, max(1, round(max(ref_holes.shape) / 128)))
    return _flood(_whitish(rgb) & near, ref_holes)


def extract_foreground_mask(img, mask_ref: np.ndarray) -> np.ndarray:
    """
    Boolean foreground (ship) mask of a repainted view on a white background.

    Background is the whitish region connected to the image border, plus white
    cutouts (a hollow spoiler arch, wing struts) where the Blender silhouette
    `mask_ref` has an interior hole.  Any other enclosed white is painted hull.
    """
    rgb = _to_float_rgb(img)
    return ~_border_connected(_whitish(rgb)) & ~_white_cutouts(rgb, interior_holes(mask_ref))


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    if union == 0:
        return 1.0
    return float(inter) / float(union)


def _mask_bbox(m: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.where(m)
    if len(xs) == 0:
        return 0, 0, m.shape[1] - 1, m.shape[0] - 1
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


# ---------------------------------------------------------------------------
# 2-D registration
# ---------------------------------------------------------------------------


def warp_affine(arr: np.ndarray, tx: float, ty: float, sx: float, sy: float,
                cx: float, cy: float, fill_val: float = 1.0) -> np.ndarray:
    """
    Resample `arr` under dst(x, y) = src((x-cx-tx)/sx + cx, (y-cy-ty)/sy + cy):
    the content is scaled by (sx, sy) about (cx, cy) and then moved by (tx, ty).
    """
    h, w = arr.shape[:2]
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    src_x = (gx - cx - tx) / sx + cx
    src_y = (gy - cy - ty) / sy + cy
    inside = (src_x >= 0.0) & (src_x <= w - 1.001) & (src_y >= 0.0) & (src_y <= h - 1.001)
    sampled = bilinear_sample(arr.astype(np.float32), src_x.ravel(), src_y.ravel())
    sampled = sampled.reshape(arr.shape)
    keep = inside if arr.ndim == 2 else inside[:, :, None]
    return np.where(keep, sampled, fill_val)


#: Largest per-axis rescale registration may apply; more is a wrong silhouette, not drift.
MIN_SCALE, MAX_SCALE = 0.75, 1.35


def _shrink_mask(mask: np.ndarray, n: int) -> np.ndarray:
    """Nearest-neighbour n x n copy of a mask."""
    h, w = mask.shape
    ys = ((np.arange(n) + 0.5) * h / n).astype(int)
    xs = ((np.arange(n) + 0.5) * w / n).astype(int)
    return mask[np.ix_(ys, xs)]


def register_to_mask(rgb: np.ndarray, mask_ref: np.ndarray):
    """
    Snap a repainted view onto the exact Blender silhouette.

    Finds (tx, ty, sx, sy) maximising the IoU of the warped outer silhouette with
    that of `mask_ref` (coarse-to-fine search on a 256 px copy, bbox alignment as
    one of the starting points) and applies it to the image.  Interior cutouts are
    read after the warp, where they line up with the reference holes.  Registration
    is dropped when it does not improve the full-resolution IoU.

    Returns (registered_rgb, registered_mask, metrics) with `raw_iou`,
    `registered_iou`, `tx_px`, `ty_px`, `sx`, `sy`.
    """
    h, w = mask_ref.shape
    ref_holes = interior_holes(mask_ref)
    outer_ref = mask_ref | ref_holes
    outer_gen = ~_border_connected(_whitish(rgb))
    raw_mask = outer_gen & ~_white_cutouts(rgb, ref_holes)
    raw_iou = mask_iou(raw_mask, mask_ref)

    rx0, ry0, rx1, ry1 = _mask_bbox(outer_ref)
    gx0, gy0, gx1, gy1 = _mask_bbox(outer_gen)
    sx0 = min(MAX_SCALE, max(MIN_SCALE, (rx1 - rx0 + 1.0) / (gx1 - gx0 + 1.0)))
    sy0 = min(MAX_SCALE, max(MIN_SCALE, (ry1 - ry0 + 1.0) / (gy1 - gy0 + 1.0)))
    cx, cy = 0.5 * w, 0.5 * h
    tx0 = 0.5 * (rx0 + rx1) - cx - (0.5 * (gx0 + gx1) - cx) * sx0
    ty0 = 0.5 * (ry0 + ry1) - cy - (0.5 * (gy0 + gy1) - cy) * sy0

    n = 256
    k = n / float(w)
    ref_s = _shrink_mask(outer_ref, n)
    gen_s = _shrink_mask(outer_gen, n).astype(np.float32)

    def score(p) -> float:
        tx, ty, sx, sy = p
        warped = warp_affine(gen_s, tx * k, ty * k, sx, sy, n / 2.0, n / 2.0, fill_val=0.0) > 0.5
        return mask_iou(warped, ref_s)

    cur = [tx0, ty0, sx0, sy0]
    if score([0.0, 0.0, 1.0, 1.0]) > score(cur):
        cur = [0.0, 0.0, 1.0, 1.0]
    cur_iou = score(cur)
    for steps in ([16.0, 16.0, 0.04, 0.04], [6.0, 6.0, 0.015, 0.015],
                  [2.0, 2.0, 0.005, 0.005], [0.7, 0.7, 0.002, 0.002]):
        for _ in range(4):
            improved = False
            for idx, st in enumerate(steps):
                for sgn in (-1.0, 1.0):
                    cand = list(cur)
                    cand[idx] += sgn * st
                    if idx >= 2 and not MIN_SCALE <= cand[idx] <= MAX_SCALE:
                        continue
                    v = score(cand)
                    if v > cur_iou + 1e-5:
                        cur, cur_iou, improved = cand, v, True
            if not improved:
                break

    tx, ty, sx, sy = cur
    reg_rgb = warp_affine(rgb, tx, ty, sx, sy, cx, cy, fill_val=1.0)
    reg_mask = warp_affine(outer_gen.astype(np.float32), tx, ty, sx, sy, cx, cy, fill_val=0.0) > 0.5
    reg_mask &= ~_white_cutouts(reg_rgb, ref_holes)
    reg_iou = mask_iou(reg_mask, mask_ref)
    if reg_iou < raw_iou:
        tx, ty, sx, sy = 0.0, 0.0, 1.0, 1.0
        reg_rgb, reg_mask, reg_iou = rgb.copy(), raw_mask, raw_iou

    return reg_rgb, reg_mask, {
        "raw_iou": round(raw_iou, 4),
        "registered_iou": round(reg_iou, 4),
        "tx_px": round(float(tx), 2),
        "ty_px": round(float(ty), 2),
        "sx": round(float(sx), 4),
        "sy": round(float(sy), 4),
    }


# ---------------------------------------------------------------------------
# Silhouette mask-clipping
# ---------------------------------------------------------------------------


def clip_to_silhouette(reg_rgb: np.ndarray, reg_mask: np.ndarray, mask_ref: np.ndarray,
                       edge_dilate_px: int = 4, core_erode_px: int = 2):
    """
    Clip a registered view strictly to the Blender silhouette.

    * Colour trusted for sampling = the registered foreground, eroded a little so
      anti-aliased / haloed rim pixels are not trusted, inside the silhouette.
    * That colour is spread outward over the silhouette dilated by
      `edge_dilate_px`, so texels at grazing angles near the rim sample hull
      colour and never the white background.
    * Everything beyond the dilated silhouette (stray overhang from the image
      model) is reset to pure white.

    Returns (clean_rgb float32 (H, W, 3) in 0..1, valid_mask) where `valid_mask`
    is the dilated silhouette the projector may sample.
    """
    region = dilate(mask_ref, edge_dilate_px)
    core = erode(reg_mask & mask_ref, core_erode_px)
    if not core.any():
        core = reg_mask & mask_ref
    if not core.any():
        return np.ones_like(reg_rgb, dtype=np.float32), region
    filled = inpaint_nearest(reg_rgb, core, region)
    clean = np.where(region[:, :, None], filled, 1.0).astype(np.float32)
    return clean, region


# ---------------------------------------------------------------------------
# IoU quality gate
# ---------------------------------------------------------------------------

#: Per-view registered-IoU thresholds: solid views are strict, narrow/hollow
#: views (rear/front: thin silhouettes, engine openings, arches) a little looser.
DEFAULT_IOU_THRESHOLDS: dict[str, float] = {
    "top": 0.94,
    "bottom": 0.94,
    "side": 0.94,
    "rear": 0.88,
    "front": 0.88,
}
#: Below this the image model clearly ignored the guide: retrying a single view
#: is unlikely to help, so the verdict is "fallback" instead of "retry".
FALLBACK_IOU = 0.60


@dataclass
class ViewVerdict:
    view: str
    raw_iou: float
    registered_iou: float
    threshold: float
    passed: bool
    action: str          # "accept" | "retry" | "fallback"
    reason: str


@dataclass
class GateReport:
    verdicts: dict[str, ViewVerdict] = field(default_factory=dict)
    views_missing: list[str] = field(default_factory=list)  # exported views nobody repainted

    @property
    def passed(self) -> bool:
        return all(v.passed for v in self.verdicts.values())

    @property
    def failed_views(self) -> list[str]:
        return [n for n, v in self.verdicts.items() if not v.passed]

    @property
    def retry_views(self) -> list[str]:
        return [n for n, v in self.verdicts.items() if v.action == "retry"]

    @property
    def fallback_views(self) -> list[str]:
        return [n for n, v in self.verdicts.items() if v.action == "fallback"]

    def to_dict(self) -> dict:
        return {
            "passed": self.passed,
            "failed_views": self.failed_views,
            "retry_views": self.retry_views,
            "fallback_views": self.fallback_views,
            "views_missing": self.views_missing,
            "views": {n: vars(v).copy() for n, v in self.verdicts.items()},
        }


def resolve_thresholds(overrides: Mapping[str, float] | None = None) -> dict[str, float]:
    """`DEFAULT_IOU_THRESHOLDS` with per-view overrides; rejects unknown views and values outside 0..1."""
    limits = dict(DEFAULT_IOU_THRESHOLDS)
    for view, value in (overrides or {}).items():
        if view not in limits:
            raise ValueError(f"unknown view {view!r} in IoU thresholds (expected one of {ALL_VIEWS})")
        number = float(value)
        if not (math.isfinite(number) and 0.0 <= number <= 1.0):
            raise ValueError(f"IoU threshold for {view!r} must be within 0..1, got {value!r}")
        limits[view] = number
    return limits


def evaluate_gate(metrics: Mapping[str, Mapping], thresholds: Mapping[str, float] | None = None,
                  expected_views: Iterable[str] = ()) -> GateReport:
    """
    Pass/retry/fallback verdict per view from `register_to_mask` metrics.

    `thresholds` overrides `DEFAULT_IOU_THRESHOLDS` per view (partial dicts ok).
    Views in `expected_views` without metrics are listed as missing.
    """
    limits = resolve_thresholds(thresholds)
    report = GateReport(views_missing=[v for v in expected_views if v not in metrics])
    for view, m in metrics.items():
        thr = limits[view]
        reg = float(m["registered_iou"])
        raw = float(m.get("raw_iou", reg))
        if reg >= thr:
            verdict = ViewVerdict(view, raw, reg, thr, True, "accept",
                                  f"registered IoU {reg:.3f} >= {thr:.2f}")
        elif reg >= FALLBACK_IOU:
            verdict = ViewVerdict(view, raw, reg, thr, False, "retry",
                                  f"registered IoU {reg:.3f} < {thr:.2f}: silhouette drifted, repaint this view again")
        else:
            verdict = ViewVerdict(view, raw, reg, thr, False, "fallback",
                                  f"registered IoU {reg:.3f} < {FALLBACK_IOU:.2f}: guide ignored, use the fallback albedo")
        report.verdicts[view] = verdict
    return report


@dataclass
class ProcessedView:
    view: str
    rgb: np.ndarray            # cleaned, clipped, 0..1 float32
    valid: np.ndarray          # sampleable silhouette (dilated Blender mask)
    reg_mask: np.ndarray
    metrics: dict


def process_view(view: str, tile, mask_ref: np.ndarray) -> ProcessedView:
    """Foreground extraction -> registration -> silhouette clipping for one view (tile and mask same size)."""
    reg_rgb, reg_mask, metrics = register_to_mask(_to_float_rgb(tile), mask_ref)
    clean, valid = clip_to_silhouette(reg_rgb, reg_mask, mask_ref)
    return ProcessedView(view, clean, valid, reg_mask, metrics)


# ---------------------------------------------------------------------------
# Relief (depth + slope) cues for the guides
# ---------------------------------------------------------------------------

#: High-pass radii as fractions of the tile: crisp steps, gun housings.
EDGE_SCALES = (1 / 170, 1 / 40)
#: Widths, as fractions of the tile, up to which an enclosed opening counts as a recess.
RECESS_SCALES = (0.12, 0.65)
#: Depth difference (fraction of the hull's depth range) that already reads as strong relief.
RELIEF_DEPTH = 0.03
RAISED_GAIN = 0.35
SLOPE_GAIN = 0.8


def _slide_max(a: np.ndarray, k: int) -> np.ndarray:
    """Maximum over every full k x k window; each side shrinks by k - 1."""
    for _ in range(2):
        n, s = a.shape[0] - k + 1, 1
        while 2 * s <= k:
            a = np.maximum(a[:-s], a[s:])
            s *= 2
        a = np.maximum(a[:n], a[k - s:k - s + n]).T
    return a


def recess_depth(depth: np.ndarray, width_px: int) -> np.ndarray:
    """
    How far each pixel sits below the surface around it, for openings narrower
    than `width_px` (morphological closing minus depth).  The whole floor of an
    opening gets its full depth; slopes and outer steps get zero.
    """
    k = max(2, width_px)
    padded = np.pad(depth, ((k - 1, k - 1), (k - 1, k - 1)))
    return -_slide_max(-_slide_max(padded, k), k) - depth


def relief_from_depth(depth: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """
    Signed relief in [-1, 1] from a depth image (0 = farthest hull point, 1 =
    nearest): negative where a pixel is recessed (engine openings, visor wells),
    positive where it stands proud.  All scales follow the tile size.
    """
    res = max(mask.shape)
    m = mask.astype(np.float32)
    d = depth.astype(np.float32) * m
    total = np.zeros(mask.shape, dtype=np.float32)
    for frac in EDGE_SCALES:
        # normalised blur so the background does not pollute the hull's rim
        radius = max(1, round(frac * res))
        total += d - box_blur(d, radius) / np.maximum(box_blur(m, radius), 1e-4)
    for frac in RECESS_SCALES:
        total -= recess_depth(d, round(frac * res))
    return np.tanh(total / RELIEF_DEPTH) * m


def guide_relief(depth: np.ndarray, facing: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """
    Relief map in [-1, 1] for a guide: depth relief plus a surface-slope term.

    `facing` is n . view_dir of the visible surface, so a uniformly tilted panel
    (a bridge visor) is darker than hull that faces the camera.
    """
    rel = relief_from_depth(depth, mask)
    slope = np.sqrt(1.0 - np.clip(facing, 0.0, 1.0) ** 2)
    return np.clip(np.where(rel < 0, rel, RAISED_GAIN * rel) - SLOPE_GAIN * slope, -1.0, 1.0) * mask


def apply_relief_shading(guide_rgb: np.ndarray, relief: np.ndarray, mask: np.ndarray,
                         strength: float = 0.35) -> np.ndarray:
    """
    Lightly bake a relief map into a guide (float RGB 0..1): recesses and slopes
    go darker, raised edges a touch lighter.  The white background is untouched.
    """
    shaded = np.clip(guide_rgb * (1.0 + strength * relief[:, :, None]), 0.0, 1.0)
    return np.where(mask[:, :, None], shaded, guide_rgb).astype(np.float32)


def draw_inner_outline(rgb: np.ndarray, mask: np.ndarray, width_px: int = 2,
                       ink: tuple[float, float, float] = (0.04, 0.05, 0.07)) -> np.ndarray:
    """Thin dark outline on the inside rim of `mask`, leaving the silhouette untouched."""
    rim = mask & ~erode(mask, width_px)
    out = rgb.copy()
    out[rim] = np.asarray(ink, dtype=out.dtype)
    return out


# ---------------------------------------------------------------------------
# Silhouette-lock prompt templates
# ---------------------------------------------------------------------------

_VIEW_LABELS = {
    "top": "TOP view (looking straight down, nose up the image)",
    "side": "STARBOARD SIDE view (nose to the right)",
    "rear": "REAR view (looking at the stern, starboard on the right)",
    "front": "FRONT view (looking at the nose, starboard on the left)",
    "bottom": "BOTTOM view (looking straight up at the belly, nose up the image)",
}

_VIEW_DETAIL = {
    "top": "Keep every wing, hardpoint and gun barrel exactly where the guide has it; "
           "weapons stay centred on their mounts.",
    "side": "Keep the hull profile, the spoiler/fin and every hardpoint exactly where the guide has it.",
    "rear": "The darker shaded recesses are real engine openings in the 3D mesh. Paint the engine "
            "interior, glow and vents INSIDE those openings only. Never make the stern wider, "
            "taller or differently shaped than the guide.",
    "front": "The shaded sloped area is the real bridge visor and the shaded pockets are real gun "
             "housings. Paint them in place at the guide's size. Never reshape the nose.",
    "bottom": "Paint the belly panels and trim inside the guide's silhouette only.",
}

#: Rules repeated in every prompt (sheet, single view and retry).
SILHOUETTE_LOCK_RULES: tuple[str, ...] = (
    "The first attached image is an exact orthographic render of the 3D model. Its silhouette is law: "
    "repaint INSIDE it, pixel for pixel on the outline.",
    "Do NOT move, resize, widen, narrow or reshape the silhouette, and do not add anything outside it.",
    "Do NOT override the stern engine width, the nose, wing span or any opening from the style reference; "
    "details must fit inside the actual 3D mesh opening shown in the guide.",
    "Do NOT add spoiler stripes, fins, antennas or trim that are not in the guide.",
    "Keep a pure #FFFFFF background everywhere outside the ship, and keep any white hole that is "
    "inside the silhouette (arches, struts) pure white too.",
    "Do NOT draw drop shadows, cast shadows, ground, glow halos, gradients or lighting on the background.",
)

_STYLE_BLOCK = (
    "Style: a crisp 2D drawn cartoon. Flat colour panels, thin dark panel ink lines, smooth clean trim, "
    "no photographic texture, no noise, no soft airbrushing."
)

_COUPLED_SHEET_BLOCK = (
    "The second attached image is the already repainted 2x2 sheet of the SAME ship (top | side over "
    "rear | front). Match its palette, trim, stripe colours, panel spacing and line weight so this view "
    "belongs to the same ship. Never take the silhouette or layout from it."
)

_STYLE_REFERENCE_BLOCK = (
    "The last attached image is a STYLE REFERENCE ONLY. Take its palette, line weight and material look from it. "
    "Never take its shape, proportions, engine width or any silhouette from it."
)


def _common_tail(description: str, style_notes: str, has_style_reference: bool) -> list[str]:
    lines = [_STYLE_BLOCK]
    if has_style_reference:
        lines.append(_STYLE_REFERENCE_BLOCK)
    if description.strip():
        lines.append(f"Subject: {description.strip()}")
    if style_notes.strip():
        lines.append(f"Extra style notes: {style_notes.strip()}")
    lines.append("Rules:")
    lines += [f"- {r}" for r in SILHOUETTE_LOCK_RULES]
    return lines


def build_sheet_prompt(description: str = "", style_notes: str = "", has_style_reference: bool = False) -> str:
    """Prompt to repaint the whole coupled 2x2 sheet in one pass."""
    layout = [
        "Repaint this 2x2 sheet of four orthographic views of ONE spaceship as a consistent toon illustration.",
        "Layout (each cell is one view of the same ship, keep every cell exactly where it is):",
    ]
    for v in GRID_VIEWS:
        col, row = GRID_CELLS[v]
        pos = f"{'top' if row == 0 else 'bottom'}-{'left' if col == 0 else 'right'}"
        layout.append(f"- {pos}: {_VIEW_LABELS[v]}. {_VIEW_DETAIL[v]}")
    layout.append("Panel lines, trim, stripe colours and panel spacing must match across all four views; "
                  "the same part has the same colour and the same markings in every cell.")
    layout.append("Keep the thin grey divider lines between cells.")
    return "\n".join(layout + _common_tail(description, style_notes, has_style_reference))


def build_view_prompt(view: str, description: str = "", style_notes: str = "", has_style_reference: bool = False) -> str:
    """
    Prompt to repaint a single orthographic view so it matches the coupled sheet.

    Attach the view's guide, the repainted 2x2 sheet, then the style reference if any.
    """
    if view not in _VIEW_LABELS:
        raise ValueError(f"unknown view {view!r}")
    head = [
        f"Repaint this orthographic {_VIEW_LABELS[view]} of a spaceship as a toon illustration.",
        _VIEW_DETAIL[view],
        _COUPLED_SHEET_BLOCK,
    ]
    return "\n".join(head + _common_tail(description, style_notes, has_style_reference))


def build_retry_prompt(view: str, verdict: ViewVerdict | None = None, description: str = "",
                       style_notes: str = "", has_style_reference: bool = False) -> str:
    """Single-view prompt for a retry after the IoU gate rejected the view."""
    base = build_view_prompt(view, description, style_notes, has_style_reference)
    if verdict is None:
        why = "The previous attempt drifted away from the guide silhouette."
    else:
        why = (f"The previous attempt drifted away from the guide silhouette "
               f"(silhouette overlap {verdict.registered_iou:.2f}, needed {verdict.threshold:.2f}).")
    return (f"{why} Stay strictly on the outline of the guide (the first image) this time: copy its outline exactly "
            f"and only paint inside it.\n{base}")
