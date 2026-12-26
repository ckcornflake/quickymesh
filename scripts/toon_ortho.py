"""
Coupled orthographic toon re-texturing for TRELLIS.2 starships.

    python scripts/toon_ortho.py export-guides  hull.fbx guides/ [--albedo flat.png] [--include-bottom]
    #   ...repaint guides/coupled_2x2_guide.png in any image tool (prompts are in guides/)...
    python scripts/toon_ortho.py project-repainted hull.fbx guides/ out/ --repainted-sheet repainted.png
    python scripts/toon_ortho.py repaint-gemini guides/ repainted/ [--style-ref concept.png]   # optional

Only repaint-gemini needs an API key (GEMINI_API_KEY).  Exit code 2 means a usage
error or views that failed the IoU gate.  See CLI_MANUAL.md.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO))

from src import toon_ortho as to  # noqa: E402


def _thresholds(text: str | None) -> dict[str, float] | None:
    if not text:
        return None
    try:
        data = json.loads(text)
        to.resolve_thresholds(data)
        return data
    except (ValueError, TypeError, AttributeError) as exc:
        raise argparse.ArgumentTypeError(f'--thresholds must be JSON like \'{{"rear": 0.9}}\': {exc}')


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="toon_ortho.py", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    def common(sp):
        sp.add_argument("--blender", default=None, help="Blender executable (default: BLENDER_PATH / defaults.yaml)")

    g = sub.add_parser("export-guides", help="render exact orthographic guides + the coupled 2x2 sheet")
    g.add_argument("mesh", type=Path, help="symmetrised low-poly mesh (.fbx/.glb/.gltf/.obj)")
    g.add_argument("out", type=Path, help="guides output folder")
    g.add_argument("--albedo", type=Path, default=None, help="optional flat base albedo texture")
    g.add_argument("--res", type=int, default=1024, help="tile size in px (sheet is 2x this)")
    g.add_argument("--include-bottom", action="store_true", help="also render the -Z bottom view")
    g.add_argument("--yaw-deg", type=float, default=0.0, help="rotate the hull about +Z so the nose is +Y")
    g.add_argument("--description", default="", help="what the ship is, for the repaint prompts")
    g.add_argument("--style-notes", default="", help="extra style notes for the repaint prompts")
    g.add_argument("--style-ref", action="store_true", help="prompts mention a style-reference image")
    common(g)

    pr = sub.add_parser("project-repainted",
                        help="register repainted views, run the IoU gate, project onto the UV atlas")
    pr.add_argument("mesh", type=Path)
    pr.add_argument("guides", type=Path, help="folder written by export-guides")
    pr.add_argument("out", type=Path, help="output folder (toon_albedo.png, toon_ortho_stats.json, ...)")
    pr.add_argument("--repainted-sheet", type=Path, default=None, help="repainted coupled 2x2 sheet")
    pr.add_argument("--repainted-dir", type=Path, default=None, help="folder of <view>_repainted.png tiles")
    pr.add_argument("--fallback-albedo", type=Path, default=None, help="flat albedo for occluded/unseen texels")
    pr.add_argument("--crease-mask", type=Path, default=None, help="optional geometry-only crease mask")
    pr.add_argument("--tex-px", type=int, default=1024)
    pr.add_argument("--angle-power", type=float, default=6.0)
    pr.add_argument("--thresholds", type=_thresholds, default=None, help='IoU gate overrides, JSON')
    common(pr)

    rg = sub.add_parser("repaint-gemini", help="optional: repaint with Gemini Flash (needs GEMINI_API_KEY)")
    rg.add_argument("guides", type=Path, help="folder written by export-guides")
    rg.add_argument("out", type=Path, help="folder for the repainted tiles (use as --repainted-dir)")
    rg.add_argument("--style-ref", type=Path, default=None, help="style reference image (palette/line weight only)")
    rg.add_argument("--description", default="")
    rg.add_argument("--style-notes", default="")
    rg.add_argument("--max-retries", type=int, default=2)
    rg.add_argument("--thresholds", type=_thresholds, default=None)
    rg.add_argument("--model", default=None, help="Gemini model (default: defaults.yaml / GEMINI_MODEL)")

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cmd = args.command

    from src import toon_ortho_workflow as wf

    if cmd == "export-guides":
        rig = wf.export_guides(args.mesh, args.out, args.albedo, args.res, args.include_bottom, args.yaw_deg,
                               args.description, args.style_notes, args.style_ref, args.blender)
        print(f"guides written to {args.out} (views: {', '.join(rig['views'])})")
        print(f"coupled sheet: {args.out / 'coupled_2x2_guide.png'}; prompts: {args.out}/repaint_prompt_*.txt")
        return 0

    if cmd == "project-repainted":
        if args.repainted_sheet is None and args.repainted_dir is None:
            print("error: give --repainted-sheet and/or --repainted-dir", file=sys.stderr)
            return 2
        stats = wf.project_repainted(args.mesh, args.guides, args.out, args.repainted_sheet, args.repainted_dir,
                                     args.fallback_albedo, args.crease_mask, args.tex_px, args.angle_power,
                                     args.thresholds, args.blender)
        failed, missing = stats["gate"]["failed_views"], stats["gate"]["views_missing"]
        print(f"projected views: {', '.join(stats['views_projected']) or 'none'}; "
              f"UV coverage {stats['uv_covered_frac']:.1%}")
        if missing:
            print(f"no repaint supplied for: {', '.join(missing)} (covered by the fallback albedo)")
        if failed:
            print(f"IoU gate failed for: {', '.join(failed)} (covered by the fallback albedo; see "
                  f"toon_ortho_stats.json and repaint those views again)", file=sys.stderr)
            return 2
        return 0

    if cmd == "repaint-gemini":
        key = os.environ.get("GEMINI_API_KEY", "")
        if not key:
            try:
                from dotenv import load_dotenv
                load_dotenv(_REPO / ".env")
                key = os.environ.get("GEMINI_API_KEY", "")
            except ImportError:
                pass
        if not key:
            print("error: repaint-gemini needs GEMINI_API_KEY (set it in .env or the environment). "
                  "Without a key, repaint guides/coupled_2x2_guide.png in an external image tool and use "
                  "`project-repainted`.", file=sys.stderr)
            return 2
        from src.config import config
        from src.workers.concept_art import GeminiConceptArtWorker
        worker = GeminiConceptArtWorker(api_key=key, model=args.model or config.gemini_model)
        try:
            report = wf.repaint_gemini(args.guides, args.out, worker, args.style_ref, args.description,
                                       args.style_notes, args.max_retries, args.thresholds)
        except Exception as exc:  # API/network/quota errors: report, don't dump a traceback
            print(f"error: Gemini repaint failed: {exc}", file=sys.stderr)
            return 1
        print(f"repainted tiles in {args.out}; gate passed: {report['passed']}")
        if report["failed_views"]:
            print(f"still failing the IoU gate: {', '.join(report['failed_views'])}", file=sys.stderr)
            return 2
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
