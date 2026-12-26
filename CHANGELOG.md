# Changelog

All notable changes to this project will be documented in this file.

The format is loosely based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added

- `scripts/toon_ortho.py`: coupled 4/5-view mesh-locked orthographic toon re-texturing
  (`export-guides`, `project-repainted`, optional `repaint-gemini`) with a 2x2 guide
  sheet, silhouette-lock prompts, depth and slope shading cues and a per-view silhouette IoU gate.
  See CLI_MANUAL.md.
- `ship_class` (`fighter` / `destroyer` / `capital`) on pipelines, setting polygon
  budget, texture size and symmetry.
- A high game-camera view in the mesh review renders.
- Symmetry axis `hull`, the destroyer and capital default: mirrors left to
  right whatever heading the mesh came out with, and skips the mirror (with a
  warning) when the hull has no clear long axis. Fighters default to no
  symmetry; pass an axis per run.
- FLUX.2 klein 4B (Apache-2.0) local concept art workflow.

### Changed

- The local concept art backend uses FLUX.2 klein 4B by default; FLUX.1-dev
  remains selectable with `LOCAL_CONCEPT_MODEL=flux1_dev`. Run
  `download_models.sh flux` to get the new weights.
- Default Gemini model is `gemini-3.1-flash-image`; the alternative is
  `gemini-3-pro-image`.
- The concept art prompt suffix asks for a white seamless background with no
  ground, shadow or scenery and the whole object in frame.
- Review cameras are framed to the mesh's bounding box.
- ComfyUI starts with `--disable-pinned-memory`.
- Mesh generation and texturing use the TRELLIS.2 nodes built into ComfyUI
  v0.50.0 instead of `visualbruno/ComfyUI-Trellis2`, which removes the
  non-commercial `nvdiffrast` dependency. **Upgrading:** weights no longer
  download on first run, so run `download_models.sh trellis` before starting the
  container. If you share models through `extra_model_paths.yaml`, add a
  `background_removal` entry. For a 3D pipeline that was between meshing and
  texturing, delete its folder under `pipeline_root/pipelines/` and submit it
  again; cancelling it does not free the name.
- The Docker image uses CUDA 13.0 and PyTorch cu130, as ComfyUI v0.50.0 requires.
  The host needs NVIDIA driver 580 or newer.

### Fixed

- The API server no longer starts before ComfyUI accepts connections, so queued
  tasks no longer fail at boot.
- `python api_server.py` no longer starts two sets of worker threads, which ran
  queued tasks twice and let two GPU jobs overlap.
- A second API server now refuses to start if it shares an OS with the first
  (lock on a fixed file) or finds a quickymesh API answering on localhost port
  8000 or its own port, and `python api_server.py --reload` refuses to start
  instead of running two sets of workers; use `uvicorn api_server:app --reload`.

## [0.1.0] — Initial public release

First public release of quickymesh — a local AI pipeline that turns text prompts or
reference images into game-ready 3D assets.

### Features

- **Two-process architecture.** FastAPI server (`api_server.py`) runs the pipeline
  agent and worker threads in-process; `main.py` is an interactive HTTP CLI client
  that can connect to a local or remote server.
- **Concept art generation.** Two interchangeable backends:
  - Gemini Flash 2.5 (cloud, supports image-based prompts and in-place modification)
  - FLUX.1-dev (local, runs inside the ComfyUI container)
- **ControlNet restyling** of concept art via a local Juggernaut-XL + Canny workflow.
- **3D mesh generation** via Trellis (running inside ComfyUI) with separate
  `mesh_generate` and `mesh_texture` passes.
- **Blender post-processing.** Headless mesh cleanup, symmetrization, 6-angle
  screenshot rendering, and interactive Three.js HTML preview generation.
- **Per-pipeline FIFO task queue** backed by SQLite (`tasks.db`) — crash-safe and
  survives server restarts.
- **VRAM arbiter** (mutex) prevents concurrent GPU-heavy tasks from OOMing the card.
- **2D / 3D pipeline separation.** Users can either start a full 2D→3D pipeline from a
  text prompt, or submit their own image directly for 3D mesh generation.
- **Concept art versioning.** Modify/restyle preserves history; older versions can be
  used as the source for further edits or resubmitted for 3D generation.
- **Unified Docker runtime.** Single container bundles ComfyUI, Blender, and the
  quickymesh API server. CLI runs on the host.
- **Optional bearer-token auth** on the API server.
- **600 unit tests**, fully mocked — no GPU or external API access required to run
  the suite.

### Known limitations

- Server requires an NVIDIA GPU with CUDA 12.x. macOS is not supported.
- Docker is the supported install path; native (non-Docker) installs are best-effort.
- Gemini concept art backend requires a `GEMINI_API_KEY` and incurs per-image cost.
- Phase 2 (web UI), Phase 3 (proxy), and Phase 4 (hosted deployment) are planned but
  not yet implemented.

[Unreleased]: https://github.com/ckcornflake/quickymesh/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/ckcornflake/quickymesh/releases/tag/v0.1.0
