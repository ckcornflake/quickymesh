"""
Coupled orthographic toon pipeline: grid, foreground extraction, registration,
silhouette clipping, IoU gate, relief, prompts, workflow and CLI.

Pure numpy/Pillow; Blender is only touched in the (skipped-if-absent) smoke test.
"""
from __future__ import annotations

import importlib.util
import io
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from src import toon_ortho as to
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


def test_grid_round_trip_is_exact_without_divider():
    tiles = _tiles()
    sheet = to.assemble_grid(tiles, divider_px=0)
    assert sheet.size == (128, 128)
    back = to.slice_grid(sheet)
    for v in to.GRID_VIEWS:
        assert np.array_equal(np.asarray(back[v]), np.asarray(tiles[v]))


def test_grid_cells_are_deterministic():
    assert to.cell_box("top", 1024) == (0, 0, 1024, 1024)
    assert to.cell_box("side", 1024) == (1024, 0, 2048, 1024)
    assert to.cell_box("rear", 1024) == (0, 1024, 1024, 2048)
    assert to.cell_box("front", 1024) == (1024, 1024, 2048, 2048)
    with pytest.raises(ValueError):
        to.cell_box("bottom", 1024)


def test_grid_divider_only_touches_the_seams():
    tiles = _tiles()
    sheet = np.asarray(to.assemble_grid(tiles, divider_px=2))
    ref = np.asarray(to.assemble_grid(tiles, divider_px=0))
    diff = np.any(sheet != ref, axis=2)
    assert diff.any()
    ys, xs = np.where(diff)
    assert all(abs(x - 64) <= 1 or abs(y - 64) <= 1 for x, y in zip(xs, ys))


def test_slice_resizes_a_repainted_sheet_of_another_size():
    sheet = to.assemble_grid(_tiles(), divider_px=0).resize((300, 300))
    tiles = to.slice_grid(sheet, tile_px=100)
    assert {v: t.size for v, t in tiles.items()} == {v: (100, 100) for v in to.GRID_VIEWS}


def test_grid_rejects_missing_mismatched_and_non_square_tiles():
    tiles = _tiles()
    with pytest.raises(ValueError, match="missing"):
        to.assemble_grid({k: v for k, v in tiles.items() if k != "rear"})
    bad = dict(tiles, front=tiles["front"].resize((32, 32)))
    with pytest.raises(ValueError, match="same size"):
        to.assemble_grid(bad)
    with pytest.raises(ValueError, match="square"):
        to.assemble_grid({v: Image.new("RGB", (8, 4)) for v in to.GRID_VIEWS})


def test_bottom_tile_stays_out_of_the_sheet_but_loads_from_a_file(tmp_path):
    tiles = _tiles()
    sheet = to.assemble_grid(dict(tiles, bottom=tiles["top"]), divider_px=0)
    assert sheet.size == (128, 128)
    sheet.save(tmp_path / "sheet.png")
    tiles["top"].save(tmp_path / "bottom_repainted.png")
    got = to.collect_repainted_tiles(to.ALL_VIEWS, tmp_path / "sheet.png", tmp_path, tile_px=64)
    assert set(got) == set(to.ALL_VIEWS)
    assert np.array_equal(np.asarray(got["bottom"]), np.asarray(tiles["top"]))


def test_per_view_file_overrides_the_sheet(tmp_path):
    tiles = _tiles()
    to.assemble_grid(tiles, divider_px=0).save(tmp_path / "sheet.png")
    redo = Image.new("RGB", (64, 64), (1, 2, 3))
    redo.save(tmp_path / "rear_repainted.png")
    got = to.collect_repainted_tiles(to.GRID_VIEWS, tmp_path / "sheet.png", tmp_path, 64)
    assert np.array_equal(np.asarray(got["rear"]), np.asarray(redo))
    assert np.array_equal(np.asarray(got["top"]), np.asarray(tiles["top"]))


# ---------------------------------------------------------------------------
# foreground extraction
# ---------------------------------------------------------------------------


def test_interior_white_cutout_is_background_but_ivory_trim_is_hull():
    im = ship_image(256)
    mask = to.extract_foreground_mask(im)
    assert not mask[128 + 40, 128]          # centre of the spoiler arch hole
    assert mask[128 - 45, 128]              # ivory trim inside the silhouette
    assert mask[128, 128 - 30]              # hull
    assert not mask[2, 2]                   # border background


def test_tiny_white_glints_stay_foreground():
    im = ship_image(256, arch=False)
    ImageDraw.Draw(im).rectangle([100, 120, 101, 121], fill=(255, 255, 255))
    assert to.extract_foreground_mask(im)[121, 101]


def test_float_and_uint8_inputs_agree():
    im = ship_image(128)
    a = to.extract_foreground_mask(im)
    b = to.extract_foreground_mask(np.asarray(im, dtype=np.float32) / 255.0)
    c = to.extract_foreground_mask(np.asarray(im))
    assert np.array_equal(a, b) and np.array_equal(a, c)


# ---------------------------------------------------------------------------
# registration + gate
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dx,dy,s", [(0, 0, 1.0), (14, -9, 1.0), (-10, 12, 1.06), (6, 4, 0.94)])
def test_registration_recovers_synthetic_drift(dx, dy, s):
    ref = to.extract_foreground_mask(ship_image(256))
    drifted = ship_image(256, dx=dx, dy=dy, s=s)
    pv = to.process_view("top", drifted, ref)
    m = pv.metrics
    assert m["registered_iou"] >= 0.97
    if (dx, dy, s) != (0, 0, 1.0):
        assert m["raw_iou"] < m["registered_iou"]
    # the recovered transform undoes the drift (content moved by +d, so t ~ -d for s ~ 1)
    assert abs(m["sx"] * s - 1.0) < 0.04


def test_registration_is_dropped_when_it_does_not_help():
    ref = to.extract_foreground_mask(ship_image(256))
    rgb = np.asarray(ship_image(256), dtype=np.float32) / 255.0
    _, _, m = to.register_to_mask(rgb, ref.copy(), ref)
    assert m["raw_iou"] == m["registered_iou"] == 1.0
    assert (m["tx_px"], m["ty_px"], m["sx"], m["sy"]) == (0.0, 0.0, 1.0, 1.0)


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
    assert rep.retry_views == ["side"]
    assert rep.fallback_views == ["front"]
    assert rep.verdicts["rear"].passed and rep.verdicts["rear"].action == "accept"
    d = rep.to_dict()
    assert d["failed_views"] == ["side", "front"] and d["views"]["side"]["threshold"] == 0.94
    json.dumps(d)


def test_gate_threshold_override_is_per_view():
    m = {"rear": {"raw_iou": 0.8, "registered_iou": 0.89}, "top": {"raw_iou": 0.9, "registered_iou": 0.95}}
    assert to.evaluate_gate(m, {"rear": 0.92}).failed_views == ["rear"]
    assert to.evaluate_gate(m, {"rear": 0.92}).verdicts["top"].threshold == 0.94


def test_a_badly_drifted_view_fails_and_a_clean_one_passes():
    ref = to.extract_foreground_mask(ship_image(256))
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
    ref = to.extract_foreground_mask(ship_image(256))
    # repaint with a bright halo just inside the rim and stray junk outside the mask
    im = ship_image(256, fringe=True)
    d = ImageDraw.Draw(im)
    d.rectangle([2, 2, 40, 14], fill=(200, 30, 30))        # stray overhang in a corner
    d.ellipse([128 - 60, 128 - 112, 128 + 60, 128 + 112], outline=(10, 200, 10), width=3)  # halo ring outside
    rgb = np.asarray(im, dtype=np.float32) / 255.0
    gen = to.extract_foreground_mask(rgb)
    reg_rgb, reg_mask, _ = to.register_to_mask(rgb, gen, ref)
    clean, valid = to.clip_to_silhouette(reg_rgb, reg_mask, ref, edge_dilate_px=4)

    assert valid[ref].all()                       # whole Blender silhouette is sampleable
    assert np.all(clean[~valid] == 1.0)           # everything beyond the dilated silhouette is reset to white
    # no white background colour inside the silhouette or on its dilated rim
    near_white = clean[valid].min(axis=1) > 0.93
    ivory_ok = (np.abs(clean[valid] - np.array([239, 238, 228]) / 255.0).max(axis=1) < 0.05)
    assert not (near_white & ~ivory_ok).any()


def test_clip_of_an_empty_repaint_is_white():
    ref = to.extract_foreground_mask(ship_image(64))
    clean, valid = to.clip_to_silhouette(np.ones((64, 64, 3), np.float32), np.zeros((64, 64), bool), ref)
    assert np.all(clean == 1.0) and valid[ref].all()


def test_inpaint_nearest_spreads_colour_only_into_the_region():
    rgb = np.zeros((8, 8, 3), np.float32)
    rgb[3, 3] = (1, 0, 0)
    known = np.zeros((8, 8), bool)
    known[3, 3] = True
    region = np.zeros((8, 8), bool)
    region[2:5, 2:5] = True
    out = to.inpaint_nearest(rgb, known, region)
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
# relief + emissive
# ---------------------------------------------------------------------------


def test_relief_marks_recesses_dark_and_leaves_background_alone():
    depth = np.full((64, 64), 0.8, np.float32)
    depth[28:36, 28:36] = 0.3                      # recessed pocket
    mask = np.zeros((64, 64), bool)
    mask[8:56, 8:56] = True
    relief = to.relief_from_depth(depth, mask, radius=5)
    assert relief[32, 32] < -0.3
    assert np.all(relief[~mask] == 0)
    guide = np.full((64, 64, 3), 0.6, np.float32)
    guide[~mask] = 1.0
    shaded = to.apply_relief_shading(guide, relief, mask, 0.35)
    assert shaded[32, 32].max() < 0.6
    assert np.all(shaded[~mask] == 1.0)
    img = to.relief_image(relief)
    assert img.mode == "L" and img.getpixel((2, 2)) == 128 and img.getpixel((32, 32)) < 128


def test_flat_depth_gives_zero_relief():
    mask = np.ones((16, 16), bool)
    assert not to.relief_from_depth(np.full((16, 16), 0.5, np.float32), mask).any()


def test_inner_outline_does_not_change_the_silhouette():
    mask = np.zeros((32, 32), bool)
    mask[8:24, 8:24] = True
    rgb = np.where(mask[:, :, None], 0.6, 1.0).astype(np.float32).repeat(1, axis=2)
    rgb = np.broadcast_to(rgb, (32, 32, 3)).copy()
    out = to.draw_inner_outline(rgb, mask, 2)
    assert np.array_equal(out.min(axis=2) < 0.99, mask)
    assert out[8, 8].max() < 0.1 and np.allclose(out[16, 16], 0.6)


def test_cyan_emissive_keeps_glow_and_drops_hull():
    img = np.zeros((2, 1, 3), np.float32)
    img[0, 0] = (0.1, 0.9, 0.95)    # cyan glow
    img[1, 0] = (0.3, 0.4, 0.5)     # slate hull
    out = to.cyan_emissive(img)
    assert out[0, 0].max() > 0.5 and out[1, 0].max() == 0


# ---------------------------------------------------------------------------
# prompts
# ---------------------------------------------------------------------------

_MUST = ["silhouette", "#FFFFFF", "drop shadow", "engine width", "spoiler stripes"]


@pytest.mark.parametrize("prompt", [
    to.build_sheet_prompt(),
    to.build_sheet_prompt("a wedge fighter", "teal trim", True),
    *[to.build_view_prompt(v) for v in to.ALL_VIEWS],
    *[to.build_retry_prompt(v) for v in to.GRID_VIEWS],
])
def test_every_prompt_carries_the_silhouette_lock(prompt):
    low = prompt.lower()
    for token in _MUST:
        assert token.lower() in low, token
    assert "inside" in low


def test_prompts_are_deterministic():
    assert to.build_sheet_prompt("x", "y", True) == to.build_sheet_prompt("x", "y", True)
    assert to.build_view_prompt("rear", "x") == to.build_view_prompt("rear", "x")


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
    mask = to.extract_foreground_mask(ref)
    tiles = {}
    for v in views:
        Image.fromarray(mask.astype(np.uint8) * 255).save(g / f"{v}_mask.png")
        ref.save(g / f"{v}_guide.png")
        ref.save(g / f"{v}_guide_shaded.png")
        tiles[v] = ref
    to.assemble_grid({v: tiles[v] for v in to.GRID_VIEWS}).save(g / "coupled_2x2_guide.png")
    (g / "ortho_rig.json").write_text(json.dumps({"res": res, "views": {v: {} for v in views}}))
    return g


class FakeWorker:
    """Returns the guide it was given, except the first attempt at `bad` views which drifts."""

    def __init__(self, bad=(), res=128):
        self.bad = set(bad)
        self.calls = []
        self.res = res

    def modify_image(self, image_bytes, instruction):
        self.calls.append((1, instruction))
        return self._answer(image_bytes, instruction)

    def modify_images(self, images, instruction):
        self.calls.append((len(images), instruction))
        return self._answer(images[0], instruction)

    def _answer(self, image_bytes, instruction):
        im = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        if im.width == 2 * self.res:                       # the coupled sheet
            tiles = to.slice_grid(im, self.res)
            for v in self.bad:
                tiles[v] = Image.new("RGB", (self.res, self.res), (255, 255, 255))
                ImageDraw.Draw(tiles[v]).rectangle([10, 10, 60, 40], fill=HULL)
            return _png(to.assemble_grid(tiles))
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
    assert [n for n, _ in w.calls] == [2, 2]                  # sheet + bottom, each with the style image
    assert "STYLE REFERENCE ONLY" in w.calls[0][1]


def test_style_reference_needs_a_multi_image_worker(tmp_path):
    g = _write_guides(tmp_path)
    style = tmp_path / "style.png"
    Image.new("RGB", (8, 8)).save(style)

    class Single:
        def modify_image(self, b, i):
            return b

    with pytest.raises(RuntimeError, match="style reference"):
        wf.repaint_gemini(g, tmp_path / "rep", Single(), style_reference=style)


def test_write_prompts_writes_a_file_per_view(tmp_path):
    paths = wf.write_prompts(tmp_path, ["top", "bottom"], "a wedge")
    names = sorted(p.name for p in paths)
    assert names == ["repaint_prompt_bottom.txt", "repaint_prompt_coupled_2x2.txt", "repaint_prompt_top.txt"]
    assert "a wedge" in (tmp_path / "repaint_prompt_top.txt").read_text()


def test_project_needs_something_to_project(tmp_path):
    with pytest.raises(ValueError):
        wf.project(tmp_path / "m.fbx", tmp_path, tmp_path / "out")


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
        (out / "ortho_rig.json").write_text(json.dumps({"res": 64, "views": {"top": {}, "side": {}, "bottom": {}}}))
        return "TOON_ORTHO_GUIDES_DONE"

    monkeypatch.setattr(wf, "run_blender", fake_blender)
    rig = wf.export_guides(mesh, tmp_path / "g", include_bottom=True, res=64, description="d")
    assert seen["script"] == "toon_ortho_guides.py" and "--include-bottom" in seen["args"]
    assert (tmp_path / "g" / "repaint_prompt_bottom.txt").exists()
    assert set(rig["views"]) == {"top", "side", "bottom"}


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


def test_cli_parser_project_and_alias():
    for name in ("project", "project-repainted"):
        a = cli.build_parser().parse_args([name, "m.fbx", "g", "o", "--repainted-sheet", "s.png",
                                           "--thresholds", '{"rear": 0.9}', "--emissive"])
        assert a.repainted_sheet == Path("s.png") and a.thresholds == {"rear": 0.9}
        assert a.angle_power == 6.0 and a.tex_px == 1024 and a.emissive


def test_cli_rejects_bad_thresholds_and_unknown_commands():
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["project", "m", "g", "o", "--thresholds", "not json"])
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["bogus"])
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args([])


def test_cli_project_without_repainted_input_is_a_usage_error(capsys):
    assert cli.main(["project", "m.fbx", "g", "o"]) == 2
    assert "--repainted" in capsys.readouterr().err


def test_cli_prompt_needs_no_key_or_blender(capsys):
    assert cli.main(["prompt", "--view", "rear", "--description", "a wedge"]) == 0
    out = capsys.readouterr().out
    assert "REAR" in out and "a wedge" in out
    assert cli.main(["prompt"]) == 0
    assert "2x2" in capsys.readouterr().out


def test_cli_repaint_gemini_without_a_key_explains_the_free_workflow(capsys, monkeypatch, tmp_path):
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: False)
    assert cli.main(["repaint-gemini", str(tmp_path), str(tmp_path / "o")]) == 2
    err = capsys.readouterr().err
    assert "GEMINI_API_KEY" in err and "project" in err


def test_cli_export_guides_and_project_run_without_any_key(monkeypatch, tmp_path, capsys):
    calls = []
    monkeypatch.setattr(wf, "export_guides", lambda *a, **k: calls.append("export") or {"views": {"top": {}}})
    monkeypatch.setattr(wf, "project", lambda *a, **k: calls.append("project") or {
        "gate": {"failed_views": ["rear"]}, "views_projected": ["top"], "uv_covered_frac": 0.9})
    assert cli.main(["export-guides", "m.fbx", str(tmp_path)]) == 0
    assert cli.main(["project", "m.fbx", str(tmp_path), str(tmp_path / "o"), "--repainted-dir", str(tmp_path)]) == 0
    assert calls == ["export", "project"]
    assert "rear" in capsys.readouterr().out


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
# Blender smoke (optional): synthetic cube hull through both scripts
# ---------------------------------------------------------------------------


def _blender():
    try:
        from src.config import config
        p = Path(config.blender_path)
    except Exception:
        return None
    return p if p.exists() else (Path(shutil.which("blender")) if shutil.which("blender") else None)


@pytest.mark.skipif(_blender() is None, reason="Blender not available")
def test_blender_round_trip_on_a_synthetic_hull(tmp_path):
    obj = tmp_path / "hull.obj"
    # a wedge-ish hull: box 0.4 x 1.0 x 0.3 with a UV unwrap covering the unit square
    v = [(-.2, -.5, -.15), (.2, -.5, -.15), (.2, .5, -.15), (-.2, .5, -.15),
         (-.2, -.5, .15), (.2, -.5, .15), (.2, .5, .15), (-.2, .5, .15)]
    f = [(1, 2, 3, 4), (5, 8, 7, 6), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 8, 4), (4, 8, 5, 1)]
    uv = [(0.05, 0.05), (0.45, 0.05), (0.45, 0.45), (0.05, 0.45),
          (0.55, 0.05), (0.95, 0.05), (0.95, 0.45), (0.55, 0.45)]
    lines = [f"v {a} {b} {c}" for a, b, c in v] + [f"vt {a} {b}" for a, b in uv]
    for q in f:
        lines.append("f " + " ".join(f"{i}/{((k) % 8) + 1}" for k, i in enumerate(q)))
    obj.write_text("\n".join(lines) + "\n")
    guides = tmp_path / "guides"
    wf.export_guides(obj, guides, res=128, include_bottom=True, blender_path=_blender())
    for name in ("coupled_2x2_guide.png", "ortho_rig.json", "rear_relief.png", "rear_guide_shaded.png", "front_mask.png"):
        assert (guides / name).exists()
    sheet = Image.open(guides / "coupled_2x2_guide.png")
    assert sheet.size == (256, 256)
    stats = wf.project(obj, guides, tmp_path / "out", repainted_sheet=guides / "coupled_2x2_guide.png",
                       repainted_dir=guides, tex_px=64, blender_path=_blender())
    assert (tmp_path / "out" / "toon_albedo.png").exists()
    assert (tmp_path / "out" / "toon_coverage_diag.png").exists()
    assert stats["views"]["top"]["registered_iou"] > 0.9
