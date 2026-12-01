"""
Mesh settings for a pipeline: polygon target, texture size and symmetry.

A pipeline may name a ship class, which supplies defaults for all of them
(see generation.ship_classes in defaults.yaml).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from src.config import Config

ShipClass = Literal["fighter", "destroyer", "capital"]


def resolve_mesh_settings(
    cfg: "Config",
    *,
    ship_class: str | None = None,
    num_polys: int | None = None,
    symmetrize: bool | None = None,
    symmetry_axis: str | None = None,
    source: Any = None,
) -> dict:
    """
    Return the mesh fields to store on a new pipeline state.

    Precedence, highest first:
      1. values passed explicitly;
      2. the source 2D pipeline's values, if it has a ship class and the caller
         did not choose a different one;
      3. the ship class budget;
      4. global defaults (no symmetry, texturing workflow's texture size).

    Raises ValueError for a ship class that is not configured.
    """
    defaults: dict = {}
    if (
        source is not None
        and source.ship_class
        and ship_class in (None, source.ship_class)
    ):
        ship_class = source.ship_class
        defaults = {
            "num_polys": source.num_polys,
            "texture_size": source.texture_size,
            "symmetrize": source.symmetrize,
            "symmetry_axis": source.symmetry_axis,
        }
    elif ship_class:
        defaults = cfg.ship_class_settings(ship_class)

    if symmetrize is None:
        symmetrize = defaults.get("symmetrize", False)
    if symmetry_axis is None:
        symmetry_axis = defaults.get("symmetry_axis", "x-")

    return {
        "ship_class": ship_class,
        "num_polys": num_polys or defaults.get("num_polys") or cfg.num_polys,
        "texture_size": defaults.get("texture_size"),
        "symmetrize": symmetrize,
        "symmetry_axis": symmetry_axis,
    }
