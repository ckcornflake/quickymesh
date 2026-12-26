"""
Host-side image half of the toon ortho pipeline (needs Pillow; never imported in Blender).

  * 8-bit image conversion helpers
  * coupled 2x2 grid assembly / slicing (+ optional separate bottom tile)
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np
from PIL import Image, ImageDraw

from src.toon_ortho import GRID_CELLS, GRID_VIEWS

#: Strip along the sheet's seams (fraction of a tile) blanked when slicing, so the
#: divider is never read as hull.  The guides leave at least 7% margin around the ship.
SEAM_FRAC = 0.02


def array_to_png(arr: np.ndarray) -> Image.Image:
    """float 0..1 RGB (or L) -> 8-bit PIL image."""
    return Image.fromarray((np.clip(arr, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8))


def relief_image(relief: np.ndarray) -> Image.Image:
    """8-bit grey view of a relief map (128 = flat and facing the camera)."""
    return array_to_png(relief * 0.5 + 0.5)


def load_mask(path: str | Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L")) > 127


def load_texture(path: str | Path, tex_px: int, mode: str = "RGB") -> np.ndarray:
    """Image file as a float 0..1 array resized to `tex_px` square."""
    im = Image.open(path).convert(mode).resize((tex_px, tex_px), Image.Resampling.LANCZOS)
    return np.asarray(im, dtype=np.float32) / 255.0


def cell_box(view: str, tile_px: int) -> tuple[int, int, int, int]:
    """(left, top, right, bottom) of a view's cell in a sheet of 2*tile_px."""
    if view not in GRID_CELLS:
        raise ValueError(f"view {view!r} is not part of the 2x2 sheet {GRID_VIEWS}")
    col, row = GRID_CELLS[view]
    return col * tile_px, row * tile_px, (col + 1) * tile_px, (row + 1) * tile_px


def assemble_grid(
    tiles: Mapping[str, Image.Image],
    divider_px: int = 2,
    divider_rgb: tuple[int, int, int] = (205, 205, 205),
) -> Image.Image:
    """
    Pack the `top`, `side`, `rear`, `front` tiles into one 2x2 sheet.

    Cell coordinates are deterministic (`cell_box`).  A thin divider is drawn
    across the seams (`divider_px` = 0 disables it).  Extra tiles such as
    `bottom` are not part of the sheet.
    """
    missing = [v for v in GRID_VIEWS if v not in tiles]
    if missing:
        raise ValueError(f"missing tiles for the 2x2 sheet: {missing}")
    sizes = {tiles[v].size for v in GRID_VIEWS}
    if len(sizes) != 1:
        raise ValueError(f"all tiles must be the same size, got {sorted(sizes)}")
    w, h = sizes.pop()
    if w != h:
        raise ValueError(f"tiles must be square, got {w}x{h}")
    sheet = Image.new("RGB", (2 * w, 2 * h))
    for view in GRID_VIEWS:
        sheet.paste(tiles[view], cell_box(view, w)[:2])
    if divider_px > 0:
        draw = ImageDraw.Draw(sheet)
        lo = w - divider_px // 2
        draw.rectangle([lo, 0, lo + divider_px - 1, 2 * h - 1], fill=divider_rgb)
        draw.rectangle([0, lo, 2 * w - 1, lo + divider_px - 1], fill=divider_rgb)
    return sheet


def slice_grid(sheet: Image.Image, tile_px: int | None = None) -> dict[str, Image.Image]:
    """
    Cut a (repainted) 2x2 sheet back into its four tiles.

    The sheet is split into equal quadrants whatever its size, since an image
    model rarely returns exactly the pixels it was sent; the tiles are resized
    to `tile_px` when given.  A `SEAM_FRAC` strip along the seams becomes white.
    """
    im = sheet.convert("RGB")
    w, h = im.size
    if w < 2 or h < 2:
        raise ValueError(f"sheet too small to slice: {w}x{h}")
    cw, ch = w // 2, h // 2
    bx, by = math.ceil(SEAM_FRAC * cw), math.ceil(SEAM_FRAC * ch)
    out: dict[str, Image.Image] = {}
    for view, (col, row) in GRID_CELLS.items():
        x0, y0 = (w - cw) * col, (h - ch) * row
        tile = im.crop((x0, y0, x0 + cw, y0 + ch))
        tile.paste((255, 255, 255), (0, 0, bx, ch) if col else (cw - bx, 0, cw, ch))
        tile.paste((255, 255, 255), (0, 0, cw, by) if row else (0, ch - by, cw, ch))
        if tile_px is not None and tile.size != (tile_px, tile_px):
            tile = tile.resize((tile_px, tile_px), Image.Resampling.LANCZOS)
        out[view] = tile
    return out


def collect_repainted_tiles(
    views: Iterable[str],
    sheet_path: str | Path | None = None,
    tiles_dir: str | Path | None = None,
    tile_px: int | None = None,
) -> dict[str, Image.Image]:
    """
    Gather repainted tiles: from a repainted 2x2 sheet and/or per-view files.

    Per-view files (`<view>_repainted.png` in `tiles_dir`) win over the sheet, so
    a single view can be re-done and dropped in.  `bottom` is only ever a file.
    """
    found: dict[str, Image.Image] = {}
    if sheet_path is not None:
        sliced = slice_grid(Image.open(sheet_path), tile_px)
        found.update({v: t for v, t in sliced.items() if v in set(views)})
    if tiles_dir is not None:
        for view in views:
            p = Path(tiles_dir) / f"{view}_repainted.png"
            if p.exists():
                im = Image.open(p).convert("RGB")
                if tile_px is not None and im.size != (tile_px, tile_px):
                    im = im.resize((tile_px, tile_px), Image.Resampling.LANCZOS)
                found[view] = im
    return found
