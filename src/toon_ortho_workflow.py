"""
Orchestration of the coupled orthographic toon pipeline (no bpy; Blender runs as a subprocess).

    export_guides      render exact guides + rig + coupled 2x2 sheet, and write the
                       silhouette-lock prompts for an external image tool ($0 workflow)
    project_repainted  register repainted views, IoU gate, project onto the UV atlas
    repaint_gemini     optional: repaint the sheet with Gemini Flash, gate every view and
                       re-repaint the ones that drifted (needs GEMINI_API_KEY)

All image files are read and written here with Pillow; Blender only exchanges numpy
arrays with this module, so a stock Blender install is enough.
"""
from __future__ import annotations

import io
import json
import logging
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Mapping, Protocol

import numpy as np
from PIL import Image

from src import toon_ortho as to
from src import toon_ortho_images as ti

log = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parent.parent
GUIDES_SCRIPT = _REPO_ROOT / "blender_scripts" / "toon_ortho_guides.py"
PROJECT_SCRIPT = _REPO_ROOT / "blender_scripts" / "toon_ortho_project.py"

FALLBACK_GREY = 0.62  # occluded/unseen texels when no fallback albedo is given


class ImageRepainter(Protocol):
    """What `repaint_gemini` needs from a worker (GeminiConceptArtWorker fits)."""

    def modify_images(self, images: list[bytes], instruction: str) -> bytes: ...


# ---------------------------------------------------------------------------
# Blender
# ---------------------------------------------------------------------------


def run_blender(script: Path, script_args: list[str], blender_path: Path | str | None = None,
                timeout: float | None = 1800) -> str:
    """Run a Blender script headless; returns stdout, raises RuntimeError on failure."""
    if blender_path is None:
        from src.config import config  # lazy: not needed for the pure steps
        blender_path = config.blender_path
    cmd = [str(blender_path), "--background", "--python", str(script), "--", *script_args]
    result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                            errors="replace", timeout=timeout)
    if result.returncode != 0:
        raise RuntimeError(f"Blender failed (exit {result.returncode}) running {Path(script).name}:\n"
                           f"{(result.stdout + result.stderr)[-2500:]}")
    return result.stdout


def _need_marker(stdout: str, marker: str, what: str) -> None:
    if marker not in stdout:
        raise RuntimeError(f"Blender exited 0 but {what} did not finish (no {marker}):\n{stdout[-2000:]}")


def write_prompts(out_dir: Path, views: list[str], description: str = "", style_notes: str = "",
                  has_style_reference: bool = False) -> list[Path]:
    """Silhouette-lock prompts for the external repaint step, next to the guides."""
    out_dir = Path(out_dir)
    written = []
    sheet = out_dir / "repaint_prompt_coupled_2x2.txt"
    sheet.write_text(to.build_sheet_prompt(description, style_notes, has_style_reference) + "\n", encoding="utf-8")
    written.append(sheet)
    for v in views:
        p = out_dir / f"repaint_prompt_{v}.txt"
        p.write_text(to.build_view_prompt(v, description, style_notes, has_style_reference) + "\n", encoding="utf-8")
        written.append(p)
    return written


def _write_guide_images(raw_dir: Path, out_dir: Path, views: list[str], res: int) -> None:
    """Turn Blender's raw passes into the guide, mask, relief and shaded-guide PNGs + the 2x2 sheet."""
    shaded = {}
    for v in views:
        with np.load(raw_dir / f"{v}.npz") as raw:
            rgb, mask, depth, facing = (raw[k] for k in ("rgb", "mask", "depth", "facing"))
        ti.array_to_png(mask.astype(np.float32)).save(out_dir / f"{v}_mask.png")
        # the outline is drawn just inside the silhouette, so it never changes the silhouette itself
        guide = to.draw_inner_outline(rgb, mask, width_px=max(1, round(res / 512)))
        ti.array_to_png(guide).save(out_dir / f"{v}_guide.png")
        relief = to.guide_relief(depth, facing, mask)
        ti.relief_image(relief).save(out_dir / f"{v}_relief.png")
        shaded[v] = ti.array_to_png(to.apply_relief_shading(guide, relief, mask))
        shaded[v].save(out_dir / f"{v}_guide_shaded.png")
    ti.assemble_grid(shaded).save(out_dir / "coupled_2x2_guide.png")


def export_guides(mesh: Path, out_dir: Path, albedo: Path | None = None, res: int = 1024,
                  include_bottom: bool = False, yaw_deg: float = 0.0, description: str = "",
                  style_notes: str = "", has_style_reference: bool = False,
                  blender_path: Path | str | None = None) -> dict:
    """Render the guides with Blender and write the repaint prompts. Returns the rig dict."""
    mesh, out_dir = Path(mesh).resolve(), Path(out_dir).resolve()
    if not mesh.is_file():
        raise FileNotFoundError(f"mesh not found: {mesh}")
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="toon_ortho_") as tmp:
        args = ["--mesh", str(mesh), "--out", tmp, "--res", str(res), "--yaw-deg", str(yaw_deg)]
        if albedo:
            args += ["--albedo", str(Path(albedo).resolve())]
        if include_bottom:
            args.append("--include-bottom")
        stdout = run_blender(GUIDES_SCRIPT, args, blender_path)
        _need_marker(stdout, "TOON_ORTHO_GUIDES_DONE", "guide export")
        rig_text = (Path(tmp) / "ortho_rig.json").read_text(encoding="utf-8")
        rig = json.loads(rig_text)
        views = [v for v in to.ALL_VIEWS if v in rig["views"]]
        _write_guide_images(Path(tmp), out_dir, views, res)
    (out_dir / "ortho_rig.json").write_text(rig_text, encoding="utf-8")
    write_prompts(out_dir, views, description, style_notes, has_style_reference)
    return rig


def _write_registration_images(out_dir: Path, pv: to.ProcessedView, mask_ref: np.ndarray) -> None:
    ti.array_to_png(pv.rgb).save(out_dir / f"{pv.view}_registered.png")
    overlay = np.stack([pv.reg_mask, mask_ref, pv.reg_mask], axis=2).astype(np.uint8) * 235
    Image.fromarray(overlay).save(out_dir / f"{pv.view}_align_debug.png")


def project_repainted(mesh: Path, guides_dir: Path, out_dir: Path, repainted_sheet: Path | None = None,
                      repainted_dir: Path | None = None, fallback_albedo: Path | None = None,
                      crease_mask: Path | None = None, tex_px: int = 1024, angle_power: float = 6.0,
                      thresholds: Mapping[str, float] | None = None,
                      blender_path: Path | str | None = None) -> dict:
    """
    Register + gate repainted views, then project the passing ones with Blender.

    Views that fail the gate or were not supplied are covered by the fallback
    albedo.  Writes the textures and `toon_ortho_stats.json`; returns the stats.
    """
    if repainted_sheet is None and repainted_dir is None:
        raise ValueError("give a repainted 2x2 sheet and/or a folder of <view>_repainted.png tiles")
    t0 = time.monotonic()
    guides_dir, out_dir = Path(guides_dir).resolve(), Path(out_dir).resolve()
    rig_path = guides_dir / "ortho_rig.json"
    rig = json.loads(rig_path.read_text(encoding="utf-8"))
    views = [v for v in to.ALL_VIEWS if v in rig["views"]]
    tiles = ti.collect_repainted_tiles(views, repainted_sheet, repainted_dir, tile_px=int(rig["res"]))
    if not tiles:
        raise ValueError(f"no <view>_repainted.png tiles found in {repainted_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    processed = {}
    for v in views:
        if v in tiles:
            mask_ref = ti.load_mask(guides_dir / f"{v}_mask.png")
            processed[v] = to.process_view(v, tiles[v], mask_ref)
            _write_registration_images(out_dir, processed[v], mask_ref)
    gate = to.evaluate_gate({v: p.metrics for v, p in processed.items()}, thresholds, views)
    used = [v for v in processed if gate.verdicts[v].passed]

    arrays = {"fallback": ti.load_texture(fallback_albedo, tex_px) if fallback_albedo
              else np.full((tex_px, tex_px, 3), FALLBACK_GREY, dtype=np.float32)}
    if crease_mask:
        arrays["crease"] = ti.load_texture(crease_mask, tex_px, "L")
    for v in used:
        arrays[f"{v}_rgb"], arrays[f"{v}_valid"] = processed[v].rgb, processed[v].valid
    with tempfile.TemporaryDirectory(prefix="toon_ortho_") as tmp:
        inputs = Path(tmp) / "inputs.npz"
        np.savez(inputs, **arrays)
        stdout = run_blender(PROJECT_SCRIPT, [
            "--mesh", str(Path(mesh).resolve()), "--rig", str(rig_path), "--inputs", str(inputs), "--out", tmp,
            "--tex-px", str(tex_px), "--angle-power", str(angle_power), "--views", *used], blender_path)
        _need_marker(stdout, "TOON_ORTHO_PROJECT_DONE", "projection")
        with np.load(Path(tmp) / "projection.npz") as result:
            ti.array_to_png(result["albedo"]).save(out_dir / "toon_albedo.png")
            ti.array_to_png(result["diag"]).save(out_dir / "toon_coverage_diag.png")
        coverage = json.loads((Path(tmp) / "projection.json").read_text(encoding="utf-8"))

    stats = {
        "views": {v: dict(p.metrics, gate_passed=gate.verdicts[v].passed, gate_action=gate.verdicts[v].action,
                          threshold=gate.verdicts[v].threshold) for v, p in processed.items()},
        "gate": gate.to_dict(),
        "views_projected": used,
        **coverage,
        "angle_power": angle_power,
        "tex_px": tex_px,
        "total_seconds": round(time.monotonic() - t0, 2),
    }
    (out_dir / "toon_ortho_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


# ---------------------------------------------------------------------------
# Optional Gemini repaint with the IoU gate in the loop
# ---------------------------------------------------------------------------


def _png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _call(worker: ImageRepainter, images: list[bytes], prompt: str) -> Image.Image:
    return Image.open(io.BytesIO(worker.modify_images(images, prompt))).convert("RGB")


def repaint_gemini(guides_dir: Path, out_dir: Path, worker: ImageRepainter,
                   style_reference: Path | None = None, description: str = "", style_notes: str = "",
                   max_retries: int = 2, thresholds: Mapping[str, float] | None = None) -> dict:
    """
    Repaint the coupled sheet (and the bottom tile, if exported) with an image model,
    slice it, gate every view and retry drifted views one at a time.  Single-view
    calls also get the repainted sheet, so they keep its palette and trim.

    Writes `coupled_2x2_repainted.png`, the best-scoring `<view>_repainted.png` per
    view and `repaint_report.json` into `out_dir` as soon as each is known, so an API
    error never loses finished views; earlier results in `out_dir` are cleared first.
    `out_dir` is then a valid `--repainted-dir` for `project-repainted`.
    """
    to.resolve_thresholds(thresholds)
    guides_dir, out_dir = Path(guides_dir), Path(out_dir)
    rig = json.loads((guides_dir / "ortho_rig.json").read_text(encoding="utf-8"))
    views = [v for v in to.ALL_VIEWS if v in rig["views"]]
    res = int(rig["res"])
    masks = {v: ti.load_mask(guides_dir / f"{v}_mask.png") for v in views}
    sheet_guide = (guides_dir / "coupled_2x2_guide.png").read_bytes()
    style_bytes = [_png_bytes(Image.open(style_reference).convert("RGB"))] if style_reference else []
    has_style = bool(style_bytes)

    out_dir.mkdir(parents=True, exist_ok=True)
    sheet_path, report_path = out_dir / "coupled_2x2_repainted.png", out_dir / "repaint_report.json"
    for stale in (sheet_path, report_path, *(out_dir / f"{v}_repainted.png" for v in to.ALL_VIEWS)):
        stale.unlink(missing_ok=True)

    metrics: dict[str, dict] = {}
    attempts = dict.fromkeys(views, 0)

    def record(view: str, tile: Image.Image) -> None:
        attempts[view] += 1
        _, _, m = to.register_to_mask(np.asarray(tile, dtype=np.float32) / 255.0, masks[view])
        if view not in metrics or m["registered_iou"] > metrics[view]["registered_iou"]:
            metrics[view] = m
            tile.save(out_dir / f"{view}_repainted.png")
        out = dict(to.evaluate_gate(metrics, thresholds, views).to_dict(), attempts=attempts)
        report_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    def repaint_view(view: str, prompt: str) -> None:
        guide = (guides_dir / f"{view}_guide_shaded.png").read_bytes()
        tile = _call(worker, [guide, sheet_bytes, *style_bytes], prompt)
        record(view, tile.resize((res, res), Image.Resampling.LANCZOS))

    sheet = _call(worker, [sheet_guide, *style_bytes], to.build_sheet_prompt(description, style_notes, has_style))
    sheet.save(sheet_path)
    sheet_bytes = _png_bytes(sheet)
    for v, tile in ti.slice_grid(sheet, res).items():
        record(v, tile)
    if to.BOTTOM_VIEW in views:
        repaint_view(to.BOTTOM_VIEW, to.build_view_prompt(to.BOTTOM_VIEW, description, style_notes, has_style))

    for _ in range(max(0, max_retries)):
        report = to.evaluate_gate(metrics, thresholds)
        for v in report.failed_views:
            log.info("toon_ortho: retrying %s (%s)", v, report.verdicts[v].reason)
            repaint_view(v, to.build_retry_prompt(v, report.verdicts[v], description, style_notes, has_style))
    return json.loads(report_path.read_text(encoding="utf-8"))
