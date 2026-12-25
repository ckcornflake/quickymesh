"""
Orchestration of the coupled orthographic toon pipeline (no bpy; Blender runs as a subprocess).

    export_guides   Blender: render exact guides + rig + coupled 2x2 sheet, and write
                    the silhouette-lock prompts for an external image tool ($0 workflow)
    project         Blender: register repainted views, IoU gate, project onto the UV atlas
    repaint_gemini  optional: repaint the sheet with Gemini Flash, gate every view and
                    re-repaint the ones that drifted (needs GEMINI_API_KEY)
"""
from __future__ import annotations

import io
import json
import logging
import subprocess
from pathlib import Path
from typing import Mapping, Protocol

import numpy as np
from PIL import Image

from src import toon_ortho as to

log = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parent.parent
GUIDES_SCRIPT = _REPO_ROOT / "blender_scripts" / "toon_ortho_guides.py"
PROJECT_SCRIPT = _REPO_ROOT / "blender_scripts" / "toon_ortho_project.py"


class ImageRepainter(Protocol):
    """What `repaint_gemini` needs from a worker (GeminiConceptArtWorker fits)."""

    def modify_image(self, image_bytes: bytes, instruction: str) -> bytes: ...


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


def export_guides(mesh: Path, out_dir: Path, albedo: Path | None = None, res: int = 1024,
                  include_bottom: bool = False, yaw_deg: float = 0.0, description: str = "",
                  style_notes: str = "", has_style_reference: bool = False,
                  blender_path: Path | str | None = None) -> dict:
    """Render the guides with Blender and write the repaint prompts. Returns the rig dict."""
    mesh, out_dir = Path(mesh).resolve(), Path(out_dir).resolve()
    if not mesh.is_file():
        raise FileNotFoundError(f"mesh not found: {mesh}")
    out_dir.mkdir(parents=True, exist_ok=True)
    args = ["--mesh", str(mesh), "--out", str(out_dir), "--res", str(res), "--yaw-deg", str(yaw_deg)]
    if albedo:
        args += ["--albedo", str(Path(albedo).resolve())]
    if include_bottom:
        args.append("--include-bottom")
    stdout = run_blender(GUIDES_SCRIPT, args, blender_path)
    _need_marker(stdout, "TOON_ORTHO_GUIDES_DONE", "guide export")
    rig = json.loads((out_dir / "ortho_rig.json").read_text(encoding="utf-8"))
    views = [v for v in to.ALL_VIEWS if v in rig["views"]]
    write_prompts(out_dir, views, description, style_notes, has_style_reference)
    return rig


def project(mesh: Path, guides_dir: Path, out_dir: Path, repainted_sheet: Path | None = None,
            repainted_dir: Path | None = None, fallback_albedo: Path | None = None,
            crease_mask: Path | None = None, tex_px: int = 1024, angle_power: float = 6.0,
            thresholds: Mapping[str, float] | None = None, allow_failed_views: bool = False,
            emissive: bool = False, blender_path: Path | str | None = None) -> dict:
    """Register + gate + project repainted views with Blender. Returns the stats dict."""
    if repainted_sheet is None and repainted_dir is None:
        raise ValueError("give a repainted 2x2 sheet and/or a folder of <view>_repainted.png tiles")
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    args = ["--mesh", str(Path(mesh).resolve()), "--guides-dir", str(Path(guides_dir).resolve()),
            "--out", str(out_dir), "--tex-px", str(tex_px), "--angle-power", str(angle_power)]
    for flag, val in (("--repainted-sheet", repainted_sheet), ("--repainted-dir", repainted_dir),
                      ("--fallback-albedo", fallback_albedo), ("--crease-mask", crease_mask)):
        if val:
            args += [flag, str(Path(val).resolve())]
    if thresholds:
        args += ["--thresholds", json.dumps(dict(thresholds))]
    if allow_failed_views:
        args.append("--allow-failed-views")
    if emissive:
        args.append("--emissive")
    stdout = run_blender(PROJECT_SCRIPT, args, blender_path)
    _need_marker(stdout, "TOON_ORTHO_PROJECT_DONE", "projection")
    return json.loads((out_dir / "toon_ortho_stats.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Optional Gemini repaint with the IoU gate in the loop
# ---------------------------------------------------------------------------


def _png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _call(worker: ImageRepainter, images: list[bytes], prompt: str) -> Image.Image:
    if len(images) > 1:
        multi = getattr(worker, "modify_images", None)
        if multi is None:
            raise RuntimeError("this worker cannot take a style reference image (no modify_images)")
        data = multi(images, prompt)
    else:
        data = worker.modify_image(images[0], prompt)
    return Image.open(io.BytesIO(data)).convert("RGB")


def _gate_tile(tile: Image.Image, mask_ref: np.ndarray) -> dict:
    """IoU metrics of one repainted tile against its Blender mask (no clipping needed here)."""
    h, w = mask_ref.shape
    rgb = np.asarray(tile.convert("RGB").resize((w, h), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    _, _, metrics = to.register_to_mask(rgb, to.extract_foreground_mask(rgb), mask_ref)
    return metrics


def repaint_gemini(guides_dir: Path, out_dir: Path, worker: ImageRepainter,
                   style_reference: Path | None = None, description: str = "", style_notes: str = "",
                   max_retries: int = 2, thresholds: Mapping[str, float] | None = None) -> dict:
    """
    Repaint the coupled sheet (and the bottom tile, if exported) with an image model,
    slice it, gate every view and retry drifted views one at a time.

    Writes `coupled_2x2_repainted.png`, `<view>_repainted.png` tiles and
    `repaint_report.json` into `out_dir`; `out_dir` is then a valid `--repainted-dir`
    for `project`.  Views still failing after the retries are reported (and `project`
    will fall back for them).
    """
    guides_dir, out_dir = Path(guides_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rig = json.loads((guides_dir / "ortho_rig.json").read_text(encoding="utf-8"))
    views = [v for v in to.ALL_VIEWS if v in rig["views"]]
    res = int(rig["res"])
    masks = {v: np.asarray(Image.open(guides_dir / f"{v}_mask.png").convert("L")) > 127 for v in views}
    style_bytes = [_png_bytes(Image.open(style_reference).convert("RGB"))] if style_reference else []
    has_style = bool(style_bytes)

    sheet_prompt = to.build_sheet_prompt(description, style_notes, has_style)
    sheet = _call(worker, [(guides_dir / "coupled_2x2_guide.png").read_bytes(), *style_bytes], sheet_prompt)
    sheet.save(out_dir / "coupled_2x2_repainted.png")
    tiles = to.slice_grid(sheet, res)
    attempts = {v: 1 for v in tiles}

    if to.BOTTOM_VIEW in views:
        guide = guides_dir / "bottom_guide_shaded.png"
        tiles[to.BOTTOM_VIEW] = _call(worker, [guide.read_bytes(), *style_bytes],
                                      to.build_view_prompt(to.BOTTOM_VIEW, description, style_notes, has_style)
                                      ).resize((res, res), Image.Resampling.LANCZOS)
        attempts[to.BOTTOM_VIEW] = 1

    metrics = {v: _gate_tile(t, masks[v]) for v, t in tiles.items()}
    report = to.evaluate_gate(metrics, thresholds)
    for _ in range(max(0, max_retries)):
        todo = report.failed_views
        if not todo:
            break
        for v in todo:
            log.info("toon_ortho: retrying %s (%s)", v, report.verdicts[v].reason)
            prompt = to.build_retry_prompt(v, report.verdicts[v], description, style_notes, has_style)
            guide = (guides_dir / f"{v}_guide_shaded.png").read_bytes()
            tiles[v] = _call(worker, [guide, *style_bytes], prompt).resize((res, res), Image.Resampling.LANCZOS)
            attempts[v] += 1
            metrics[v] = _gate_tile(tiles[v], masks[v])
        report = to.evaluate_gate(metrics, thresholds)

    for v, t in tiles.items():
        t.save(out_dir / f"{v}_repainted.png")
    out = report.to_dict()
    out["attempts"] = attempts
    (out_dir / "repaint_report.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out
