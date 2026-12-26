"""
Coupled orthographic toon pipeline: grid, foreground extraction, registration,
silhouette clipping, IoU gate, relief, prompts, workflow and CLI.

Pure numpy/Pillow; Blender is only touched in the (skipped-if-absent) smoke test.
"""
from __future__ import annotations

import base64
import importlib.util
import io
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from src import toon_ortho as to
from src import toon_ortho_images as ti
from src import toon_ortho_workflow as wf

_REPO = Path(__file__).parent.parent
_cli_spec = importlib.util.spec_from_file_location("toon_ortho_cli", _REPO / "scripts" / "toon_ortho.py")
cli = importlib.util.module_from_spec(_cli_spec)
_cli_spec.loader.exec_module(cli)

HULL = (40, 70, 120)


def ship_image(res=256, dx=0.0, dy=0.0, s=1.0, arch=True, fringe=False):
    """A hull with a hollow spoiler arch (pure-white hole) and ivory trim, on white."""
    im = Image.new("RGB", (res, res), (255, 255, 255))
    d = ImageDraw.Draw(im)
    k = res / 256.0
    cx, cy = res / 2 + dx * k, res / 2 + dy * k
    q = s * k
    d.ellipse([cx - 45 * q, cy - 100 * q, cx + 45 * q, cy + 100 * q], fill=HULL)
    d.rectangle([cx - 60 * q, cy + 30 * q, cx + 60 * q, cy + 50 * q], fill=HULL)
    d.rectangle([cx - 10 * q, cy - 60 * q, cx + 10 * q, cy - 30 * q], fill=(239, 238, 228))  # ivory trim
    if arch:
        d.rectangle([cx - 20 * q, cy + 35 * q, cx + 20 * q, cy + 45 * q], fill=(255, 255, 255))
    if fringe:
        d.ellipse([cx - 51 * q, cy - 106 * q, cx + 51 * q, cy + 106 * q], outline=(250, 250, 250), width=2)
    return im


def ship_mask(res=256, arch=True):
    """Silhouette of the undrifted `ship_image`, from its known colours (only white is background)."""
    return np.asarray(ship_image(res, arch=arch)).min(axis=2) < 255


@pytest.fixture(autouse=True)
def _no_api_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)


# ---------------------------------------------------------------------------
# rig
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("view", to.ALL_VIEWS)
def test_view_bases_are_right_handed(view):
    v = to.build_view_rig((0.4, 1.0, 0.3), to.ALL_VIEWS)[view]
    r, u, f = (np.array(v[k]) for k in ("right", "up", "fwd"))
    assert np.allclose(np.cross(r, u), -f)
    assert np.allclose(v["view_dir"], -f)
    assert np.allclose(np.array(v["origin"]), -f * to.CAMERA_DISTANCE)


def test_projection_puts_the_nose_where_the_convention_says():
    rig = to.build_view_rig((0.4, 1.0, 0.3), to.ALL_VIEWS)
    nose = np.array([[0.0, 0.5, 0.0]])
    stern = np.array([[0.0, -0.5, 0.0]])
    # top: nose up the image; side (starboard): nose to the right
    assert to.project_points(nose, rig["top"], 512)[1][0] < 256 < to.project_points(stern, rig["top"], 512)[1][0]
    assert to.project_points(nose, rig["side"], 512)[0][0] > 256 > to.project_points(stern, rig["side"], 512)[0][0]
    # rear: starboard (+X) on the right; front: on the left
    star = np.array([[0.2, 0.0, 0.0]])
    assert to.project_points(star, rig["rear"], 512)[0][0] > 256
    assert to.project_points(star, rig["front"], 512)[0][0] < 256


def test_rear_and_front_use_tight_spans():
    spans = to.view_spans((0.4, 1.0, 0.3))
    assert spans["rear"] == spans["front"] < spans["top"]


def test_unknown_view_rejected():
    with pytest.raises(ValueError):
        to.build_view_rig((1, 1, 1), ["port"])


def test_facing_weight_is_sharp_and_bounded():
    w = to.facing_weight(np.array([0.05, 0.1, 0.55, 1.0]), 6.0)
    assert w[0] == 0 and w[1] == 0 and w[3] == 1.0
    assert 0 < w[2] < 0.05


# ---------------------------------------------------------------------------
# grid
# ---------------------------------------------------------------------------


def _tiles(n=64):
    rng = np.random.default_rng(3)
    return {v: Image.fromarray(rng.integers(0, 255, (n, n, 3), dtype=np.uint8)) for v in to.GRID_VIEWS}


def test_grid_round_trip_is_exact_away_from_the_seams():
    tiles = _tiles()
    sheet = ti.assemble_grid(tiles, divider_px=0)
    assert sheet.size == (128, 128)
    back = ti.slice_grid(sheet)
    for v in to.GRID_VIEWS:
        assert np.array_equal(np.asarray(back[v])[4:-4, 4:-4], np.asarray(tiles[v])[4:-4, 4:-4])


@pytest.mark.parametrize("divider_px", [2, 8])
def test_sheet_divider_does_not_disturb_a_slim_drifted_view(divider_px):
    res = 512

    def slim(dx=0, dy=0):
        im = Image.new("RGB", (res, res), (255, 255, 255))
        ImageDraw.Draw(im).rectangle([60 + dx, 240 + dy, 420 + dx, 280 + dy], fill=HULL)
        return im

    mask = np.asarray(slim()).min(axis=2) < 255
    sheet = ti.assemble_grid({v: slim(30, 45) for v in to.GRID_VIEWS}, divider_px=divider_px)
    for v, tile in ti.slice_grid(sheet, res).items():
        assert to.process_view(v, tile, mask).metrics["registered_iou"] > 0.97, v


def test_grid_cells_are_deterministic():
    assert ti.cell_box("top", 1024) == (0, 0, 1024, 1024)
    assert ti.cell_box("side", 1024) == (1024, 0, 2048, 1024)
    assert ti.cell_box("rear", 1024) == (0, 1024, 1024, 2048)
    assert ti.cell_box("front", 1024) == (1024, 1024, 2048, 2048)
    with pytest.raises(ValueError):
        ti.cell_box("bottom", 1024)


def test_grid_divider_only_touches_the_seams():
    tiles = _tiles()
    sheet = np.asarray(ti.assemble_grid(tiles, divider_px=2))
    ref = np.asarray(ti.assemble_grid(tiles, divider_px=0))
    diff = np.any(sheet != ref, axis=2)
    assert diff.any()
    ys, xs = np.where(diff)
    assert all(abs(x - 64) <= 1 or abs(y - 64) <= 1 for x, y in zip(xs, ys))


def test_slice_resizes_a_repainted_sheet_of_another_size():
    sheet = ti.assemble_grid(_tiles(), divider_px=0).resize((300, 300))
    tiles = ti.slice_grid(sheet, tile_px=100)
    assert {v: t.size for v, t in tiles.items()} == {v: (100, 100) for v in to.GRID_VIEWS}


def test_grid_rejects_missing_mismatched_and_non_square_tiles():
    tiles = _tiles()
    with pytest.raises(ValueError, match="missing"):
        ti.assemble_grid({k: v for k, v in tiles.items() if k != "rear"})
    bad = dict(tiles, front=tiles["front"].resize((32, 32)))
    with pytest.raises(ValueError, match="same size"):
        ti.assemble_grid(bad)
    with pytest.raises(ValueError, match="square"):
        ti.assemble_grid({v: Image.new("RGB", (8, 4)) for v in to.GRID_VIEWS})


def test_bottom_tile_stays_out_of_the_sheet_but_loads_from_a_file(tmp_path):
    tiles = _tiles()
    sheet = ti.assemble_grid(dict(tiles, bottom=tiles["top"]), divider_px=0)
    assert sheet.size == (128, 128)
    sheet.save(tmp_path / "sheet.png")
    tiles["top"].save(tmp_path / "bottom_repainted.png")
    got = ti.collect_repainted_tiles(to.ALL_VIEWS, tmp_path / "sheet.png", tmp_path, tile_px=64)
    assert set(got) == set(to.ALL_VIEWS)
    assert np.array_equal(np.asarray(got["bottom"]), np.asarray(tiles["top"]))


def test_per_view_file_overrides_the_sheet(tmp_path):
    tiles = _tiles()
    ti.assemble_grid(tiles, divider_px=0).save(tmp_path / "sheet.png")
    redo = Image.new("RGB", (64, 64), (1, 2, 3))
    redo.save(tmp_path / "rear_repainted.png")
    got = ti.collect_repainted_tiles(to.GRID_VIEWS, tmp_path / "sheet.png", tmp_path, 64)
    assert np.array_equal(np.asarray(got["rear"]), np.asarray(redo))
    assert np.array_equal(np.asarray(got["top"])[4:-4, 4:-4], np.asarray(tiles["top"])[4:-4, 4:-4])


# ---------------------------------------------------------------------------
# foreground extraction
# ---------------------------------------------------------------------------


def test_white_cutout_is_background_where_the_mesh_has_a_hole():
    mask = to.process_view("top", ship_image(256), ship_mask()).reg_mask
    assert not mask[128 + 40, 128]          # centre of the spoiler arch hole
    assert mask[128 - 45, 128]              # ivory trim inside the silhouette
    assert mask[128, 128 - 30]              # hull
    assert not mask[2, 2]                   # border background


@pytest.mark.parametrize("arch", [False, True])
def test_white_panel_on_solid_hull_is_kept(arch):
    im = ship_image(256, dx=6, dy=-4, arch=arch)
    ImageDraw.Draw(im).rectangle([128 + 6 - 20, 128 - 4 - 15, 128 + 6 + 20, 128 - 4 + 15], fill=(255, 255, 255))
    pv = to.process_view("top", im, ship_mask(arch=arch))
    assert pv.metrics["registered_iou"] > 0.97
    assert pv.rgb[128, 128].min() > 0.98
    assert np.allclose(pv.rgb[128, 128 - 35], np.array(HULL) / 255.0, atol=0.03)


def test_float_and_uint8_inputs_agree():
    im, ref = ship_image(128), ship_mask(128)
    a = to.process_view("top", im, ref).reg_mask
    b = to.process_view("top", np.asarray(im, dtype=np.float32) / 255.0, ref).reg_mask
    assert np.array_equal(a, b)


# ---------------------------------------------------------------------------
# registration + gate
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dx,dy,s", [(0, 0, 1.0), (14, -9, 1.0), (-10, 12, 1.06), (6, 4, 0.94)])
def test_registration_recovers_synthetic_drift(dx, dy, s):
    ref = ship_mask()
    drifted = ship_image(256, dx=dx, dy=dy, s=s)
    pv = to.process_view("top", drifted, ref)
    m = pv.metrics
    assert m["registered_iou"] >= 0.97
    if (dx, dy, s) != (0, 0, 1.0):
        assert m["raw_iou"] < m["registered_iou"]
    # the recovered transform undoes the drift (content moved by +d, so t ~ -d for s ~ 1)
    assert abs(m["sx"] * s - 1.0) < 0.04


def test_registration_is_dropped_when_it_does_not_help():
    ref = ship_mask()
    rgb = np.asarray(ship_image(256), dtype=np.float32) / 255.0
    _, _, m = to.register_to_mask(rgb, ref)
    assert m["raw_iou"] == m["registered_iou"] == 1.0
    assert (m["tx_px"], m["ty_px"], m["sx"], m["sy"]) == (0.0, 0.0, 1.0, 1.0)


def test_registration_cannot_stretch_a_wrong_shape_onto_the_reference():
    ref = np.zeros((256, 256), bool)
    ref[103:153, 40:215] = True                                     # wide 175 x 50
    wrong = Image.new("RGB", (256, 256), (255, 255, 255))
    ImageDraw.Draw(wrong).rectangle([103, 28, 152, 227], fill=HULL)  # tall 50 x 200
    m = to.process_view("rear", wrong, ref).metrics
    assert 0.75 <= m["sx"] <= 1.35 and 0.75 <= m["sy"] <= 1.35
    assert to.evaluate_gate({"rear": m}).failed_views == ["rear"]


@pytest.mark.parametrize("bad", [{"reer": 0.95}, {"rear": 90}, {"rear": -0.1}, {"rear": float("nan")}])
def test_gate_rejects_unknown_views_and_out_of_range_thresholds(bad):
    with pytest.raises(ValueError, match="threshold"):
        to.evaluate_gate({"rear": {"raw_iou": 0.9, "registered_iou": 0.9}}, bad)


def test_gate_lists_views_that_were_not_supplied():
    rep = to.evaluate_gate({"top": {"raw_iou": 0.99, "registered_iou": 0.99}}, expected_views=("top", "bottom")).to_dict()
    assert rep["views_missing"] == ["bottom"] and rep["failed_views"] == []


def test_mask_iou_basics():
    a = np.zeros((4, 4), bool)
    a[:2] = True
    assert to.mask_iou(a, a) == 1.0
    assert to.mask_iou(a, ~a) == 0.0
    assert to.mask_iou(np.zeros((2, 2), bool), np.zeros((2, 2), bool)) == 1.0


def test_gate_default_thresholds_and_verdicts():
    assert {v: to.DEFAULT_IOU_THRESHOLDS[v] for v in ("top", "bottom", "side")} == {
        "top": 0.94, "bottom": 0.94, "side": 0.94}
    assert to.DEFAULT_IOU_THRESHOLDS["rear"] == to.DEFAULT_IOU_THRESHOLDS["front"] == 0.88
    rep = to.evaluate_gate({
        "top": {"raw_iou": 0.9, "registered_iou": 0.95},
        "side": {"raw_iou": 0.8, "registered_iou": 0.93},
        "rear": {"raw_iou": 0.5, "registered_iou": 0.89},
        "front": {"raw_iou": 0.3, "registered_iou": 0.40},
    })
    assert not rep.passed
    assert rep.failed_views == ["side", "front"]
    assert rep.verdicts["rear"].passed
    d = rep.to_dict()
    assert d["failed_views"] == ["side", "front"] and d["views"]["side"]["threshold"] == 0.94
    json.dumps(d)


def test_gate_threshold_override_is_per_view():
    m = {"rear": {"raw_iou": 0.8, "registered_iou": 0.89}, "top": {"raw_iou": 0.9, "registered_iou": 0.95}}
    assert to.evaluate_gate(m, {"rear": 0.92}).failed_views == ["rear"]
    assert to.evaluate_gate(m, {"rear": 0.92}).verdicts["top"].threshold == 0.94


def test_a_badly_drifted_view_fails_and_a_clean_one_passes():
    ref = ship_mask()
    ok = to.process_view("side", ship_image(256, dx=5, dy=3), ref)
    wrong = Image.new("RGB", (256, 256), (255, 255, 255))
    ImageDraw.Draw(wrong).rectangle([20, 20, 120, 80], fill=HULL)   # unrelated silhouette
    bad = to.process_view("side", wrong, ref)
    rep = to.evaluate_gate({"side": ok.metrics})
    assert rep.passed
    rep = to.evaluate_gate({"side": bad.metrics})
    assert rep.failed_views == ["side"]


# ---------------------------------------------------------------------------
# silhouette clipping
# ---------------------------------------------------------------------------


def test_clip_leaves_no_white_bleed_and_no_overhang():
    ref = ship_mask()
    # repaint with a bright halo just inside the rim and stray junk outside the mask
    im = ship_image(256, fringe=True)
    d = ImageDraw.Draw(im)
    d.rectangle([2, 2, 40, 14], fill=(200, 30, 30))        # stray overhang in a corner
    d.arc([128 - 60, 128 - 112, 128 + 60, 128 + 112], 20, 340, fill=(10, 200, 10), width=3)  # halo stroke outside
    rgb = np.asarray(im, dtype=np.float32) / 255.0
    reg_rgb, reg_mask, _ = to.register_to_mask(rgb, ref)
    clean, valid = to.clip_to_silhouette(reg_rgb, reg_mask, ref)

    assert valid[ref].all()                       # whole Blender silhouette is sampleable
    assert np.all(clean[~valid] == 1.0)           # everything beyond the dilated silhouette is reset to white
    # no white background colour inside the silhouette or on its dilated rim
    near_white = clean[valid].min(axis=1) > 0.93
    ivory_ok = (np.abs(clean[valid] - np.array([239, 238, 228]) / 255.0).max(axis=1) < 0.05)
    assert not (near_white & ~ivory_ok).any()


def test_clip_of_an_empty_repaint_offers_nothing_to_sample():
    ref = ship_mask(64)
    clean, valid = to.clip_to_silhouette(np.ones((64, 64, 3), np.float32), np.zeros((64, 64), bool), ref)
    assert np.all(clean == 1.0) and not valid.any()


def _hull_with_barrel(res, width, colour):
    """A 60% x 40% hull block with a thin part of `width` sticking 23% out of its nose; None leaves it out."""
    im = Image.new("RGB", (res, res), (255, 255, 255))
    d = ImageDraw.Draw(im)
    top = int(res * 0.4)
    d.rectangle([int(res * 0.2), top, int(res * 0.8), int(res * 0.8)], fill=HULL)
    if colour:
        d.rectangle([res // 2, top - int(res * 0.23), res // 2 + width - 1, top - 1], fill=colour)
    return im, top


@pytest.mark.parametrize("res", [256, 1024])
def test_a_part_the_repaint_left_out_is_not_sampled_as_white(res):
    width = res * 12 // 1024
    full, top = _hull_with_barrel(res, width, HULL)
    ref = np.asarray(full).min(axis=2) < 255
    pv = to.process_view("top", _hull_with_barrel(res, width, None)[0], ref)
    assert to.evaluate_gate({"top": pv.metrics}).passed
    assert not pv.valid[top - int(res * 0.2):top - int(res * 0.05), res // 2:res // 2 + width].any()
    assert np.allclose(pv.rgb[pv.valid], np.array(HULL) / 255.0, atol=0.03)


@pytest.mark.parametrize("res,width", [(1024, 3), (1024, 4), (256, 1), (256, 2)])
def test_a_thin_barrel_keeps_its_own_colour(res, width):
    red = (200, 40, 40)
    im, top = _hull_with_barrel(res, width, red)
    pv = to.process_view("top", im, np.asarray(im).min(axis=2) < 255)
    barrel = slice(top - int(res * 0.22), top - 6), slice(res // 2, res // 2 + width)
    assert pv.valid[barrel].all()
    assert np.allclose(pv.rgb[barrel], np.array(red) / 255.0, atol=0.03)


def test_inpaint_nearest_spreads_colour_only_into_the_region():
    rgb = np.zeros((8, 8, 3), np.float32)
    rgb[3, 3] = (1, 0, 0)
    known = np.zeros((8, 8), bool)
    known[3, 3] = True
    region = np.zeros((8, 8), bool)
    region[2:5, 2:5] = True
    out, reached = to.inpaint_nearest(rgb, known, region, 64)
    assert np.array_equal(reached, region)
    assert np.allclose(out[2:5, 2:5], (1, 0, 0))
    assert np.all(out[0] == 0)


def test_morphology_helpers_do_not_wrap():
    m = np.zeros((6, 6), bool)
    m[0, 0] = True
    assert not to.dilate(m, 1)[5, 5] and not to.dilate(m, 1)[0, 5]
    assert to.erode(np.ones((5, 5), bool), 1).sum() == 9


def test_box_blur_matches_a_direct_mean():
    a = np.arange(36, dtype=np.float32).reshape(6, 6)
    out = to.box_blur(a, 1)
    assert out[3, 3] == pytest.approx(a[2:5, 2:5].mean())


# ---------------------------------------------------------------------------
# relief
# ---------------------------------------------------------------------------


def _shade(depth, facing, mask):
    guide = np.where(mask[:, :, None], 0.6, 1.0).astype(np.float32) * np.ones(3, np.float32)
    return to.apply_relief_shading(guide, to.guide_relief(depth, facing, mask), mask)[:, :, 0]


def _square_hull(res):
    mask = np.zeros((res, res), bool)
    mask[res // 10:-(res // 10), res // 10:-(res // 10)] = True
    return mask


@pytest.mark.parametrize("res", [256, 1024])
@pytest.mark.parametrize("width", [0.05, 0.16, 0.5])
def test_whole_floor_of_a_recess_is_shaded_at_any_width_and_resolution(res, width):
    mask = _square_hull(res)
    depth = np.where(mask, 0.8, 0.0).astype(np.float32)
    c, h = res // 2, int(res * width / 2)
    depth[c - h:c + h, c - h:c + h] = 0.75              # 5% of the hull's depth range
    shaded = _shade(depth, np.ones_like(depth), mask)
    hull = shaded[int(res * 0.15), int(res * 0.15)]
    floor = shaded[c - h + 1:c + h - 1, c - h + 1:c + h - 1]
    assert floor.max() < 0.85 * hull
    assert np.all(shaded[~mask] == 1.0)


def test_recess_stays_shaded_beside_a_much_deeper_wing():
    mask = _square_hull(256)
    depth = np.where(mask, 0.3, 0.0).astype(np.float32)
    depth[26:230, 90:166] = 1.0                         # stern block between two far-away wings
    depth[108:148, 110:146] = 0.95                      # engine opening in it
    shaded = _shade(depth, np.ones_like(depth), mask)
    assert shaded[128, 128] < 0.85 * shaded[60, 128]


def test_uniform_slope_is_darker_than_hull_facing_the_camera():
    res = 256
    mask = _square_hull(res)
    depth = np.where(mask, 0.8, 0.0).astype(np.float32)
    facing = np.ones((res, res), np.float32)
    ramp = slice(100, 156)
    depth[ramp, 60:196] = np.linspace(0.8, 0.5, 56, dtype=np.float32)[:, None]
    depth[156:res - res // 10, 60:196] = 0.5
    facing[ramp, 60:196] = np.cos(np.radians(40))
    shaded = _shade(depth, facing, mask)
    assert shaded[128, 128] < 0.9 * shaded[40, 40]


def test_flat_hull_facing_the_camera_has_no_relief():
    mask = np.ones((64, 64), bool)
    mask[:8] = mask[-8:] = False
    depth = np.where(mask, 0.5, 0.0).astype(np.float32)
    relief = to.guide_relief(depth, np.ones((64, 64), np.float32), mask)
    assert np.allclose(relief, 0.0, atol=1e-3)
    assert ti.relief_image(relief).getpixel((32, 32)) == 128


def test_inner_outline_does_not_change_the_silhouette():
    mask = np.zeros((32, 32), bool)
    mask[8:24, 8:24] = True
    rgb = np.where(mask[:, :, None], 0.6, 1.0).astype(np.float32).repeat(1, axis=2)
    rgb = np.broadcast_to(rgb, (32, 32, 3)).copy()
    out = to.draw_inner_outline(rgb, mask, 2)
    assert np.array_equal(out.min(axis=2) < 0.99, mask)
    assert out[8, 8].max() < 0.1 and np.allclose(out[16, 16], 0.6)


# ---------------------------------------------------------------------------
# prompts
# ---------------------------------------------------------------------------

_MUST = ["silhouette", "#FFFFFF", "drop shadow", "engine width", "spoiler stripes"]


@pytest.mark.parametrize("prompt", [
    to.build_sheet_prompt(),
    to.build_sheet_prompt("a wedge fighter", "teal trim", True),
    *[to.build_view_prompt(v) for v in to.ALL_VIEWS],
    *[to.build_retry_prompt(v, verdict) for v, verdict in to.evaluate_gate(
        {v: {"raw_iou": 0.5, "registered_iou": 0.7} for v in to.ALL_VIEWS}).verdicts.items()],
])
def test_every_prompt_carries_the_silhouette_lock(prompt):
    low = prompt.lower()
    for token in _MUST:
        assert token.lower() in low, token
    assert "inside" in low


def test_style_reference_is_palette_and_line_weight_only():
    with_ref = to.build_sheet_prompt(has_style_reference=True)
    without = to.build_sheet_prompt()
    assert "STYLE REFERENCE ONLY" in with_ref and "palette, line weight" in with_ref
    assert "STYLE REFERENCE" not in without


def test_sheet_prompt_lays_out_all_four_cells():
    p = to.build_sheet_prompt()
    for pos, view in (("top-left", "TOP"), ("top-right", "SIDE"), ("bottom-left", "REAR"), ("bottom-right", "FRONT")):
        assert pos in p and view in p


def test_rear_and_front_prompts_lock_openings_and_visor():
    assert "engine openings" in to.build_view_prompt("rear")
    front = to.build_view_prompt("front")
    assert "bridge visor" in front and "gun" in front


def test_retry_prompt_reports_the_drift():
    verdict = to.evaluate_gate({"rear": {"raw_iou": 0.6, "registered_iou": 0.8}}).verdicts["rear"]
    p = to.build_retry_prompt("rear", verdict)
    assert "0.80" in p and "0.88" in p and "drifted" in p


def test_unknown_view_prompt_rejected():
    with pytest.raises(ValueError):
        to.build_view_prompt("port")


def test_user_text_is_included_verbatim():
    p = to.build_view_prompt("top", "a red wedge", "chunky ink")
    assert "a red wedge" in p and "chunky ink" in p


# ---------------------------------------------------------------------------
# workflow: Gemini repaint loop (fake worker) and prompt files
# ---------------------------------------------------------------------------


def _png(img: Image.Image) -> bytes:
    b = io.BytesIO()
    img.save(b, format="PNG")
    return b.getvalue()


def _write_guides(tmp_path, res=128, views=to.GRID_VIEWS):
    g = tmp_path / "guides"
    g.mkdir()
    ref = ship_image(res)
    mask = ship_mask(res)
    tiles = {}
    for v in views:
        Image.fromarray(mask.astype(np.uint8) * 255).save(g / f"{v}_mask.png")
        ref.save(g / f"{v}_guide.png")
        ref.save(g / f"{v}_guide_shaded.png")
        tiles[v] = ref
    ti.assemble_grid({v: tiles[v] for v in to.GRID_VIEWS}).save(g / "coupled_2x2_guide.png")
    (g / "ortho_rig.json").write_text(json.dumps({"res": res, "views": {v: {} for v in views}}))
    return g


class FakeWorker:
    """Returns the guide it was given, except the first attempt at `bad` views which drifts."""

    def __init__(self, bad=(), res=128):
        self.bad = set(bad)
        self.calls = []
        self.res = res

    def modify_images(self, images, instruction):
        self.calls.append((images, instruction))
        return self._answer(images[0], instruction)

    def _answer(self, image_bytes, instruction):
        im = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        if im.width == 2 * self.res:                       # the coupled sheet
            tiles = ti.slice_grid(im, self.res)
            for v in self.bad:
                tiles[v] = Image.new("RGB", (self.res, self.res), (255, 255, 255))
                ImageDraw.Draw(tiles[v]).rectangle([10, 10, 60, 40], fill=HULL)
            return _png(ti.assemble_grid(tiles))
        return _png(im)


def test_repaint_gemini_passes_clean_repaint_without_retries(tmp_path):
    g = _write_guides(tmp_path)
    w = FakeWorker()
    rep = wf.repaint_gemini(g, tmp_path / "rep", w, description="wedge")
    assert rep["passed"] and rep["failed_views"] == []
    assert len(w.calls) == 1
    assert (tmp_path / "rep" / "coupled_2x2_repainted.png").exists()
    for v in to.GRID_VIEWS:
        assert (tmp_path / "rep" / f"{v}_repainted.png").exists()
    saved = json.loads((tmp_path / "rep" / "repaint_report.json").read_text())
    assert saved["attempts"] == {v: 1 for v in to.GRID_VIEWS}


def test_repaint_gemini_retries_only_the_drifted_view_with_a_retry_prompt(tmp_path):
    g = _write_guides(tmp_path)
    w = FakeWorker(bad=["rear"])
    rep = wf.repaint_gemini(g, tmp_path / "rep", w)
    assert rep["passed"], rep
    assert rep["attempts"]["rear"] == 2 and rep["attempts"]["top"] == 1
    assert len(w.calls) == 2
    assert "drifted" in w.calls[1][1] and "REAR" in w.calls[1][1]
    # the retry sees the view's guide first and the repainted sheet second
    assert w.calls[1][0] == [(g / "rear_guide_shaded.png").read_bytes(),
                             (tmp_path / "rep" / "coupled_2x2_repainted.png").read_bytes()]


class Scripted(FakeWorker):
    """Answers single-view calls from a list of images; an exception in the list is raised."""

    def __init__(self, answers, bad=()):
        super().__init__(bad)
        self.answers = list(answers)

    def _answer(self, image_bytes, instruction):
        if Image.open(io.BytesIO(image_bytes)).width == 2 * self.res:
            return super()._answer(image_bytes, instruction)
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return _png(answer)


def _box(x0, y0, x1, y1):
    im = Image.new("RGB", (128, 128), (255, 255, 255))
    ImageDraw.Draw(im).rectangle([x0, y0, x1, y1], fill=HULL)
    return im


def test_repaint_gemini_keeps_the_best_attempt(tmp_path):
    g = _write_guides(tmp_path)
    better, worse = _box(42, 14, 86, 114), _box(2, 60, 126, 64)
    rep = wf.repaint_gemini(g, tmp_path / "rep", Scripted([better, worse], bad=["rear"]), thresholds={"rear": 0.99})
    assert rep["failed_views"] == ["rear"] and rep["attempts"]["rear"] == 3
    assert np.array_equal(np.asarray(Image.open(tmp_path / "rep" / "rear_repainted.png")), np.asarray(better))


def test_repaint_gemini_api_error_keeps_paid_tiles_and_drops_stale_ones(tmp_path):
    g = _write_guides(tmp_path, views=to.ALL_VIEWS)
    out = tmp_path / "rep"
    out.mkdir()
    for v in ("top", "bottom"):
        _box(0, 0, 5, 5).save(out / f"{v}_repainted.png")
    with pytest.raises(RuntimeError, match="quota"):
        wf.repaint_gemini(g, out, Scripted([RuntimeError("quota")]))
    assert not (out / "bottom_repainted.png").exists()
    assert np.array_equal(np.asarray(Image.open(out / "top_repainted.png"))[4:-4, 4:-4],
                          np.asarray(ship_image(128))[4:-4, 4:-4])
    saved = json.loads((out / "repaint_report.json").read_text())
    assert saved["views_missing"] == ["bottom"] and set(saved["views"]) == set(to.GRID_VIEWS)


def test_repaint_gemini_failed_first_call_leaves_the_folder_untouched(tmp_path):
    g = _write_guides(tmp_path)
    out = tmp_path / "rep"
    wf.repaint_gemini(g, out, FakeWorker())
    before = {p.name: p.read_bytes() for p in out.iterdir()}

    class NoQuota:
        def modify_images(self, images, instruction):
            raise RuntimeError("quota")

    with pytest.raises(RuntimeError, match="quota"):
        wf.repaint_gemini(g, out, NoQuota())
    assert "rear_repainted.png" in before
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before


def test_repaint_gemini_rejects_bad_thresholds_before_paying(tmp_path):
    w = FakeWorker()
    with pytest.raises(ValueError):
        wf.repaint_gemini(_write_guides(tmp_path), tmp_path / "rep", w, thresholds={"reer": 0.9})
    assert w.calls == []


def test_repaint_gemini_reports_views_that_never_converge(tmp_path):
    g = _write_guides(tmp_path)

    class Stubborn(FakeWorker):
        def _answer(self, image_bytes, instruction):
            im = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            if im.width == 2 * self.res:
                return super()._answer(image_bytes, instruction)
            junk = Image.new("RGB", im.size, (255, 255, 255))
            ImageDraw.Draw(junk).rectangle([5, 5, 30, 30], fill=HULL)
            return _png(junk)

    w = Stubborn(bad=["front"])
    rep = wf.repaint_gemini(g, tmp_path / "rep", w, max_retries=2)
    assert not rep["passed"] and rep["failed_views"] == ["front"]
    assert rep["attempts"]["front"] == 3
    assert len(w.calls) == 3


def test_repaint_gemini_repaints_bottom_separately_and_passes_style_reference(tmp_path):
    g = _write_guides(tmp_path, views=to.ALL_VIEWS)
    style = tmp_path / "style.png"
    Image.new("RGB", (32, 32), (10, 20, 30)).save(style)
    w = FakeWorker()
    rep = wf.repaint_gemini(g, tmp_path / "rep", w, style_reference=style)
    assert rep["passed"] and (tmp_path / "rep" / "bottom_repainted.png").exists()
    style_png = _png(Image.open(style))
    assert w.calls[0][0] == [(g / "coupled_2x2_guide.png").read_bytes(), style_png]
    assert w.calls[1][0] == [(g / "bottom_guide_shaded.png").read_bytes(),
                             (tmp_path / "rep" / "coupled_2x2_repainted.png").read_bytes(), style_png]
    assert "STYLE REFERENCE ONLY" in w.calls[0][1]


def test_write_prompts_writes_a_file_per_view(tmp_path):
    paths = wf.write_prompts(tmp_path, ["top", "bottom"], "a wedge")
    names = sorted(p.name for p in paths)
    assert names == ["repaint_prompt_bottom.txt", "repaint_prompt_coupled_2x2.txt", "repaint_prompt_top.txt"]
    assert "a wedge" in (tmp_path / "repaint_prompt_top.txt").read_text()


def test_project_needs_something_to_project(tmp_path):
    with pytest.raises(ValueError):
        wf.project_repainted(tmp_path / "m.fbx", tmp_path, tmp_path / "out")


def test_run_blender_reports_failures(tmp_path, monkeypatch):
    class R:
        returncode = 1
        stdout = "out"
        stderr = "boom"

    monkeypatch.setattr(wf.subprocess, "run", lambda *a, **k: R())
    with pytest.raises(RuntimeError, match="boom"):
        wf.run_blender(Path("x.py"), [], "blender")


def test_export_guides_checks_the_mesh_exists(tmp_path):
    with pytest.raises(FileNotFoundError):
        wf.export_guides(tmp_path / "nope.fbx", tmp_path / "g", blender_path="blender")


def test_export_guides_writes_prompts_after_blender(tmp_path, monkeypatch):
    mesh = tmp_path / "m.fbx"
    mesh.write_bytes(b"x")
    seen = {}

    def fake_blender(script, args, blender_path=None, timeout=None):
        seen["script"], seen["args"] = Path(script).name, args
        out = Path(args[args.index("--out") + 1])
        (out / "ortho_rig.json").write_text(json.dumps({"res": 64, "views": {v: {} for v in to.ALL_VIEWS}}))
        mask = ship_mask(64)
        for v in to.ALL_VIEWS:
            np.savez(out / f"{v}.npz", rgb=np.asarray(ship_image(64), np.float32) / 255.0, mask=mask,
                     depth=mask.astype(np.float32), facing=mask.astype(np.float32))
        return "TOON_ORTHO_GUIDES_DONE"

    monkeypatch.setattr(wf, "run_blender", fake_blender)
    rig = wf.export_guides(mesh, tmp_path / "g", include_bottom=True, res=64, description="d")
    assert seen["script"] == "toon_ortho_guides.py" and "--include-bottom" in seen["args"]
    assert (tmp_path / "g" / "repaint_prompt_bottom.txt").exists()
    assert set(rig["views"]) == set(to.ALL_VIEWS)
    assert np.array_equal(ti.load_mask(tmp_path / "g" / "rear_mask.png"), ship_mask(64))
    assert Image.open(tmp_path / "g" / "coupled_2x2_guide.png").size == (128, 128)


def test_blender_exit_zero_without_marker_is_an_error(tmp_path, monkeypatch):
    mesh = tmp_path / "m.fbx"
    mesh.write_bytes(b"x")
    monkeypatch.setattr(wf, "run_blender", lambda *a, **k: "nothing happened")
    with pytest.raises(RuntimeError, match="TOON_ORTHO_GUIDES_DONE"):
        wf.export_guides(mesh, tmp_path / "g")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def test_cli_parser_export_guides_defaults():
    a = cli.build_parser().parse_args(["export-guides", "hull.fbx", "out"])
    assert a.command == "export-guides" and a.res == 1024 and not a.include_bottom and a.albedo is None
    assert a.yaw_deg == 0.0


def test_cli_parser_project_repainted():
    a = cli.build_parser().parse_args(["project-repainted", "m.fbx", "g", "o", "--repainted-sheet", "s.png",
                                       "--thresholds", '{"rear": 0.9}', "--crease-mask", "c.png"])
    assert a.repainted_sheet == Path("s.png") and a.thresholds == {"rear": 0.9} and a.crease_mask == Path("c.png")
    assert a.angle_power == 6.0 and a.tex_px == 1024


def test_cli_rejects_bad_thresholds_and_unknown_commands():
    for bad in ("not json", "[1]", '{"reer": 0.95}', '{"rear": 90}', '{"rear": null}', '{"rear": NaN}'):
        with pytest.raises(SystemExit):
            cli.build_parser().parse_args(["project-repainted", "m", "g", "o", "--thresholds", bad])
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["bogus"])
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args([])


def test_cli_project_without_repainted_input_is_a_usage_error(capsys):
    assert cli.main(["project-repainted", "m.fbx", "g", "o"]) == 2
    assert "--repainted" in capsys.readouterr().err


def test_cli_repaint_gemini_without_a_key_explains_the_free_workflow(capsys, monkeypatch, tmp_path):
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: False)
    assert cli.main(["repaint-gemini", str(tmp_path), str(tmp_path / "o")]) == 2
    err = capsys.readouterr().err
    assert "GEMINI_API_KEY" in err and "project" in err


@pytest.mark.parametrize("failed,code", [([], 0), (["rear"], 2)])
def test_cli_project_exit_code_and_missing_views(monkeypatch, tmp_path, capsys, failed, code):
    monkeypatch.setattr(wf, "project_repainted", lambda *a, **k: {
        "gate": {"failed_views": failed, "views_missing": ["bottom"]}, "views_projected": ["top"],
        "uv_covered_frac": 0.9})
    assert cli.main(["project-repainted", "m.fbx", str(tmp_path), str(tmp_path / "o"),
                     "--repainted-dir", str(tmp_path)]) == code
    out = capsys.readouterr()
    assert "bottom" in out.out and all(v in out.err for v in failed)


@pytest.mark.parametrize("failed,code", [([], 0), (["rear"], 2)])
def test_cli_repaint_gemini_exit_code_follows_the_gate(monkeypatch, tmp_path, capsys, failed, code):
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setattr(wf, "repaint_gemini", lambda *a, **k: {"passed": not failed, "failed_views": failed})
    assert cli.main(["repaint-gemini", str(tmp_path), str(tmp_path / "o")]) == code
    assert all(v in capsys.readouterr().err for v in failed)


def test_cli_repaint_gemini_api_errors_are_reported_not_raised(monkeypatch, capsys, tmp_path):
    monkeypatch.setenv("GEMINI_API_KEY", "k")

    def boom(*a, **k):
        raise RuntimeError("quota")

    monkeypatch.setattr(wf, "repaint_gemini", boom)
    assert cli.main(["repaint-gemini", str(tmp_path), str(tmp_path / "o")]) == 1
    assert "quota" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# Gemini worker: multi-image call (guide + style reference)
# ---------------------------------------------------------------------------


def test_gemini_modify_images_sends_every_image_then_the_instruction():
    from unittest.mock import MagicMock
    from src.workers.concept_art import GeminiConceptArtWorker

    worker = GeminiConceptArtWorker(api_key="k", model="m")
    worker._client = MagicMock()
    types = MagicMock()
    types.Part.from_bytes.side_effect = lambda data, mime_type: ("img", data)
    types.Part.from_text.side_effect = lambda text: ("txt", text)
    worker._types = types
    worker._extract_image_bytes = lambda response: b"out"
    assert worker.modify_images([b"a", b"b"], "go") == b"out"
    contents = worker._client.models.generate_content.call_args.kwargs["contents"]
    assert contents == [("img", b"a"), ("img", b"b"), ("txt", "go")]


# ---------------------------------------------------------------------------
# Blender smoke (optional): box hull through both scripts
# ---------------------------------------------------------------------------


def _blender():
    try:
        from src.config import config
        p = Path(config.blender_path)
    except Exception:
        return None
    return p if p.exists() else (Path(shutil.which("blender")) if shutil.which("blender") else None)


def _box_faces():
    """
    Box 0.4 x 1.0 x 0.3 (X, Y, Z), every face on its own UV island.

    Yields (name, corners counter-clockwise seen from outside, their UVs, island
    centre as a fraction of the texture (column, row)).
    """
    x, y, z = 0.2, 0.5, 0.15
    faces = {
        "top": [(-x, -y, z), (x, -y, z), (x, y, z), (-x, y, z)],
        "bottom": [(-x, y, -z), (x, y, -z), (x, -y, -z), (-x, -y, -z)],
        "starboard": [(x, -y, -z), (x, y, -z), (x, y, z), (x, -y, z)],
        "port": [(-x, y, -z), (-x, -y, -z), (-x, -y, z), (-x, y, z)],
        "front": [(x, y, -z), (-x, y, -z), (-x, y, z), (x, y, z)],
        "rear": [(-x, -y, -z), (x, -y, -z), (x, -y, z), (-x, -y, z)],
    }
    for n, (name, quad) in enumerate(faces.items()):
        u0, v0 = (n % 3) / 3 + 0.04, (n // 3) / 2 + 0.05
        u1, v1 = u0 + 0.25, v0 + 0.4
        yield name, quad, [(u0, v0), (u1, v0), (u1, v1), (u0, v1)], ((u0 + u1) / 2, 1 - (v0 + v1) / 2)


def _write_box_obj(folder):
    """OBJ files are Y-up, so hull (x, y, z) is written as (x, z, -y)."""
    lines = []
    for n, (_, quad, uvs, _) in enumerate(_box_faces()):
        lines += [f"v {a} {c} {-b}" for a, b, c in quad] + [f"vt {u} {v}" for u, v in uvs]
        lines.append("f " + " ".join(f"{4 * n + k}/{4 * n + k}" for k in range(1, 5)))
    path = folder / "hull.obj"
    path.write_text("\n".join(lines) + "\n")
    return path


def _write_parented_box_gltf(folder):
    """
    The same box in two mesh nodes (three faces each) under a root node that turns
    it 90 degrees about the up axis, doubles its size and mirrors it.

    glTF is Y-up: hull (x, y, z) is world (x, z, -y) = R * S * local with R the
    quarter turn (a, b, c) -> (c, b, -a) and S = (-2, 2, 2).  Corner order is
    reversed because glTF fronts are counter-clockwise in local space.
    """
    faces = list(_box_faces())
    blob, views, accessors, meshes = b"", [], [], []

    def add(array, kind, **extra):
        nonlocal blob
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": array.nbytes})
        accessors.append({"bufferView": len(views) - 1, "count": len(array), "type": kind,
                          "componentType": 5126 if array.dtype == np.float32 else 5125, **extra})
        blob += array.tobytes()
        return len(accessors) - 1

    for part in (faces[:3], faces[3:]):
        pos = np.array([(-y / 2, z / 2, x / 2) for _, q, _, _ in part for x, y, z in q],
                       dtype=np.float32)
        uv = np.array([(u, 1 - v) for _, _, uvs, _ in part for u, v in uvs], dtype=np.float32)
        idx = np.array([4 * f + k for f in range(3) for k in (0, 2, 1, 0, 3, 2)], dtype=np.uint32)
        meshes.append({"primitives": [{
            "attributes": {"POSITION": add(pos, "VEC3", min=pos.min(0).tolist(), max=pos.max(0).tolist()),
                           "TEXCOORD_0": add(uv, "VEC2")},
            "indices": add(idx, "SCALAR")}]})
    half = 0.5 ** 0.5
    path = folder / "hull.gltf"
    path.write_text(json.dumps({
        "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}],
        "nodes": [{"children": [1, 2], "rotation": [0, half, 0, half], "scale": [-2, 2, 2],
                   "translation": [3, 1, 0]}, {"mesh": 0}, {"mesh": 1}],
        "meshes": meshes, "accessors": accessors, "bufferViews": views,
        "buffers": [{"byteLength": len(blob),
                     "uri": "data:application/octet-stream;base64," + base64.b64encode(blob).decode()}]}))
    return path


@pytest.fixture
def stock_blender(tmp_path, monkeypatch):
    """The configured Blender without the user's startup scripts, which may add packages such as Pillow."""
    (tmp_path / "blender_user").mkdir()        # Blender ignores the variable if the folder does not exist
    monkeypatch.setenv("BLENDER_USER_RESOURCES", str(tmp_path / "blender_user"))
    probe = tmp_path / "probe.py"
    probe.write_text("import importlib.util\nprint('PIL', importlib.util.find_spec('PIL'))\n")
    assert "PIL None" in wf.run_blender(probe, [], _blender())
    return _blender()


@pytest.mark.skipif(_blender() is None, reason="Blender not available")
@pytest.mark.parametrize("write_mesh", [_write_box_obj, _write_parented_box_gltf])
def test_blender_round_trip_paints_every_face_from_its_own_view(tmp_path, stock_blender, write_mesh):
    guides, tiles, out = (tmp_path / n for n in ("guides", "tiles", "out"))
    obj = write_mesh(tmp_path)
    centres = {name: centre for name, _, _, centre in _box_faces()}
    wf.export_guides(obj, guides, res=128, include_bottom=True, blender_path=stock_blender)

    # silhouette sizes follow from the box and the documented margins (1.18 wide, 1.24 narrow)
    for view, (w, h) in {"top": (0.4 / 1.18, 1 / 1.18), "side": (1 / 1.18, 0.3 / 1.18),
                         "rear": (1 / 1.24, 0.75 / 1.24), "front": (1 / 1.24, 0.75 / 1.24)}.items():
        ys, xs = np.where(ti.load_mask(guides / f"{view}_mask.png"))
        assert abs(np.ptp(xs) + 1 - 128 * w) <= 2 and abs(np.ptp(ys) + 1 - 128 * h) <= 2, view
        # a flat face square to the camera carries no relief
        assert abs(Image.open(guides / f"{view}_relief.png").getpixel((64, 64)) - 128) <= 1, view

    paint = {"top": (200, 40, 40), "side": (40, 160, 60), "rear": (220, 140, 30), "front": (50, 70, 200)}
    tiles.mkdir()
    for view, colour in paint.items():
        mask = ti.load_mask(guides / f"{view}_mask.png")
        Image.fromarray(np.where(mask[:, :, None], colour, 255).astype(np.uint8)).save(tiles / f"{view}_repainted.png")
    fallback = (120, 20, 140)
    Image.new("RGB", (8, 8), fallback).save(tmp_path / "fallback.png")
    expected = dict(top=paint["top"], starboard=paint["side"], port=paint["side"], rear=paint["rear"],
                    front=paint["front"], bottom=fallback)

    def project_and_check(**kwargs):
        stats = wf.project_repainted(obj, guides, out, repainted_dir=tiles, tex_px=96,
                                     fallback_albedo=tmp_path / "fallback.png", blender_path=stock_blender, **kwargs)
        albedo = np.asarray(Image.open(out / "toon_albedo.png")).astype(int)
        for face, colour in expected.items():
            cx, cy = (int(c * 96) for c in centres[face])
            island = albedo[cy - 14:cy + 15, cx - 9:cx + 10]      # reaches close to the face's corners
            assert np.abs(island - np.array(colour)).max() <= 3, face
        return stats

    stats = project_and_check()
    assert stats["gate"]["failed_views"] == [] and stats["gate"]["views_missing"] == ["bottom"]
    assert (out / "toon_coverage_diag.png").exists()

    # a full-strength crease mask inks only the face no view painted
    Image.new("L", (8, 8), 255).save(tmp_path / "crease.png")
    expected["bottom"] = (5, 8, 13)
    project_and_check(crease_mask=tmp_path / "crease.png")


def _paint_and_project(tmp_path, blender, faces, paint, tex_px, **kwargs):
    """
    Export guides for `faces` (lists of (hull position, uv) corners), fill each view's silhouette
    with its `paint` (a colour or an image array) and project.  Returns (albedo, stats).
    """
    guides, tiles, out, obj = (tmp_path / n for n in ("guides", "tiles", "out", "faces.obj"))
    corners = [c for face in faces for c in face]
    lines = [f"v {x} {z} {-y}" for (x, y, z), _ in corners] + [f"vt {u} {v}" for _, (u, v) in corners]
    first = 1
    for face in faces:
        lines.append("f " + " ".join(f"{k}/{k}" for k in range(first, first + len(face))))
        first += len(face)
    obj.write_text("\n".join(lines) + "\n")
    wf.export_guides(obj, guides, res=256, blender_path=blender)
    tiles.mkdir()
    for view, colour in paint.items():
        mask = ti.load_mask(guides / f"{view}_mask.png")
        Image.fromarray(np.where(mask[:, :, None], colour, 255).astype(np.uint8)).save(tiles / f"{view}_repainted.png")
    stats = wf.project_repainted(obj, guides, out, repainted_dir=tiles, tex_px=tex_px, blender_path=blender, **kwargs)
    return np.asarray(Image.open(out / "toon_albedo.png")).astype(int), stats


@pytest.mark.skipif(_blender() is None, reason="Blender not available")
def test_blender_large_uv_triangles_do_not_paint_over_their_neighbours(tmp_path, stock_blender):
    """A triangle facing up and one facing starboard share the diagonal of a big UV square."""
    a, b, c, d = (((-.4, -.5, 0), (.1, .9)), ((.4, -.5, 0), (.1, .1)), ((.4, .5, 0), (.9, .9)),
                  ((.4, -.5, -.6), (.9, .1)))
    paint = {"top": (200, 40, 40), "side": (40, 160, 60)}
    albedo, _ = _paint_and_project(tmp_path, stock_blender, [[a, b, c], [d, c, b]], paint, 512)
    row, col = np.mgrid[0:512, 0:512]
    square = (np.minimum(row, col) > 56) & (np.maximum(row, col) < 455)
    past_diagonal = (row + col - 511) / 2 ** 0.5
    for colour, side in ((paint["top"], past_diagonal < -1.5), (paint["side"], past_diagonal > 1.5)):
        assert np.abs(albedo[square & side] - np.array(colour)).max() <= 3


@pytest.mark.skipif(_blender() is None, reason="Blender not available")
def test_blender_mirrored_faces_sharing_an_island_are_painted_from_starboard(tmp_path, stock_blender):
    """Symmetrised hulls reuse port UVs for starboard; the shared island must not mix the two."""
    starboard = [((.1, -.5, 0), (.13, .11)), ((.4, -.5, 0), (.87, .17)), ((.4, .5, 0), (.81, .93)),
                 ((.1, .5, 0), (.19, .83))]
    port = [((-x, y, z), uv) for (x, y, z), uv in reversed(starboard)]
    red, blue = (200, 40, 40), (50, 70, 200)
    top = np.zeros((256, 256, 3), int)
    top[:, :128], top[:, 128:] = red, blue
    albedo, stats = _paint_and_project(tmp_path, stock_blender, [starboard, port], {"top": top}, 128)
    assert stats["views_projected"] == ["top"] and stats["uv_covered_frac"] == 1.0
    reds, blues = (int((np.abs(albedo - np.array(colour)).max(axis=2) <= 3).sum()) for colour in (red, blue))
    assert reds == 0 and blues > 5000


@pytest.mark.skipif(_blender() is None, reason="Blender not available")
def test_blender_high_angle_power_keeps_sloped_surfaces_covered(tmp_path, stock_blender):
    """A panel with n.v = 0.4 is fully trusted, so blending sharpness must not send it to the fallback."""
    drop = 0.3 * (1 - 0.4 ** 2) ** 0.5 / 0.4
    slope = [((0, -.5, 0), (.1, .1)), ((.3, -.5, -drop), (.9, .1)), ((.3, .5, -drop), (.9, .9)), ((0, .5, 0), (.1, .9))]
    red = (200, 40, 40)
    albedo, stats = _paint_and_project(tmp_path, stock_blender, [slope], {"top": red}, 64, angle_power=24.0)
    assert np.abs(albedo[10:54, 10:54] - np.array(red)).max() <= 3
    assert stats["dominant_view_shares"] == {"top": 1.0, "fallback": 0.0}


@pytest.mark.skipif(_blender() is None, reason="Blender not available")
def test_blender_island_borders_on_hull_edges_are_painted(tmp_path, stock_blender):
    """Every texel up to an island's border shows the paint, even where that border is a silhouette edge."""
    turn = np.radians(25)
    faces, islands = [], {}
    for name, quad, uvs, _ in _box_faces():
        faces.append([((x * np.cos(turn) - y * np.sin(turn), x * np.sin(turn) + y * np.cos(turn), z), uv)
                      for (x, y, z), uv in zip(quad, uvs)])
        islands[name] = np.array([(255 * (1 - v), 255 * u) for u, v in uvs])
    red = (200, 40, 40)
    albedo, _ = _paint_and_project(tmp_path, stock_blender, faces, dict.fromkeys(to.GRID_VIEWS, red), 256)
    for name in ("top", "starboard", "rear", "front"):
        (y0, x0), (y1, x1) = np.floor(islands[name].min(0)).astype(int), np.ceil(islands[name].max(0)).astype(int)
        assert np.abs(albedo[y0:y1 + 1, x0:x1 + 1] - np.array(red)).max() <= 3, name


@pytest.mark.skipif(_blender() is None, reason="Blender not available")
def test_blender_projection_still_writes_stats_when_every_view_fails(tmp_path, stock_blender):
    guides, tiles, out = (tmp_path / n for n in ("guides", "tiles", "out"))
    obj = _write_box_obj(tmp_path)
    wf.export_guides(obj, guides, res=64, blender_path=stock_blender)
    tiles.mkdir()
    _box(0, 0, 9, 9).save(tiles / "rear_repainted.png")
    code = cli.main(["project-repainted", str(obj), str(guides), str(out), "--repainted-dir", str(tiles),
                     "--tex-px", "32", "--blender", str(stock_blender)])
    assert code == 2
    stats = json.loads((out / "toon_ortho_stats.json").read_text())
    assert stats["gate"]["failed_views"] == ["rear"] and stats["views_projected"] == []
    assert stats["uv_covered_frac"] == 0.0
