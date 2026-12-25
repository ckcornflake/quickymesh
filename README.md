# quickymesh

Generate game-ready 3-D assets from a text description — or an existing image — using a local AI pipeline.

**Status:** v0.1.0 — usable, single-user. quickymesh runs as a REST API server (`api_server.py`) backed by worker threads, with an interactive CLI client (`main.py`) that talks to it over HTTP. A single Docker container runs ComfyUI, Trellis, and Blender; the CLI runs on the host. See the [roadmap](#roadmap) for what's next.

---

## What it does

1. You describe a 3-D object (or point to an existing image).
2. Gemini 3.1 Flash Image (or FLUX.2 klein 4B locally) generates several concept art images.
3. You approve the ones you like.
4. Trellis (running in Docker via ComfyUI) turns each approved image into a textured 3-D mesh.
5. Blender renders screenshots from 7 angles (including a high game-camera view) and generates an interactive HTML preview.
6. You approve or reject each mesh, then export the winners as `.glb` (or `.obj`).

Queue up as many pipelines as you want — background worker threads drain them while you keep using the CLI. GPU-heavy tasks are serialized by a VRAM arbiter (no OOM), so pipelines mostly run one after another on the GPU, with some CPU-bound overlap.

---

## System requirements

| Component | Requirement |
|---|---|
| OS | Windows 10/11 or Linux. macOS not supported (CUDA required). |
| Python | **3.12+** (for the server and CLI) |
| NVIDIA GPU | **8 GB+ VRAM** for FLUX / restyle; **16 GB+ VRAM** for Trellis. RTX 3000 series or newer recommended. |
| NVIDIA driver | **580+** (CUDA 13.0 or newer) |
| Docker | Docker Desktop (Windows) or Docker Engine (Linux) with GPU passthrough |
| WSL 2 | Required on Windows for Docker with NVIDIA GPU support |
| Blender | Included in the Docker image. Only the standalone [toon re-texturing tool](CLI_MANUAL.md#toon-re-texturing-from-orthographic-views-scriptstoon_orthopy) needs it on the host. |
| Disk | **~50 GB** free for Docker image (~20 GB) + model weights (~29 GB) |

**Windows users:** Install [Docker Desktop](https://www.docker.com/products/docker-desktop/) and enable the WSL 2 backend. Install the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html) for GPU passthrough inside Docker.

---

## Concept art backends

Two backends are available for concept art generation:

| | Gemini 3.1 Flash Image | FLUX.2 klein 4B (local) |
|---|---|---|
| **Runs on** | Google Cloud API | Local GPU (Docker) |
| **Models to download** | None | ~12.5 GB (diffusion model, Qwen3 text encoder, VAE) |
| **VRAM required** | 0 (cloud) | ~15 GB observed on a 32 GB card |
| **Speed** | ~10–30 s per image | ~1 s per image on an RTX 5090, after a ~60 s first model load |
| **Cost** | ~$0.07 per 1K image (~$0.13 with `gemini-3-pro-image`) | Free (electricity) |
| **Image quality** | Excellent — follows prompts precisely | Very good |
| **Image modification** | Yes (`modify` command) | No |
| **Use existing image as base** | Yes | No |
| **API key required** | Yes | No |
| **License** | Google API ToS (commercial OK) | Apache-2.0 |

The Gemini model is set by `gemini.model` (default `gemini-3.1-flash-image`);
set `GEMINI_MODEL=gemini-3-pro-image` for the larger alternative.

> **FLUX.1-dev is still available** by setting `LOCAL_CONCEPT_MODEL=flux1_dev`
> (download it with `download_models.sh flux-dev`). Its weights are released under
> a **non-commercial** license: research, personal projects, and evaluation are
> fine; commercial use requires a paid license from
> [Black Forest Labs](https://blackforestlabs.ai/). See the full terms at
> [huggingface.co/black-forest-labs/FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev).

**To get a Gemini API key:** Visit [aistudio.google.com](https://aistudio.google.com/), sign in, go to API keys, and click "Create API key". Image generation is billed per request, and these image models have no free API tier — see [Google AI pricing](https://ai.google.dev/pricing).

> **Gemini request failures?** If your concept art requests come back with auth
> or quota errors even though the key is valid, the most common fix is enabling
> billing on the key's Google Cloud project. Image generation models are often
> gated behind a billing-enabled project. Open the key in AI Studio, click through to its Cloud project, and
> attach a billing account.

---

## Installation

### 1. Clone the repo

```bash
git clone https://github.com/ckcornflake/quickymesh
cd quickymesh
```

### 2. Install Python dependencies (for the CLI only)

```bash
pip install -r requirements.txt
```

The server, Blender, and ComfyUI all run inside Docker — nothing else is needed on the host for the main pipeline.

---

## Docker setup

The Docker container is the complete runtime — ComfyUI, the quickymesh API server, and Blender all run inside one image. The main pipeline needs nothing else on the host beyond Python for the CLI client (`main.py`).

> **Time warning:** The first build downloads PyTorch, ComfyUI, model dependencies, and Blender. Expect **15–30 minutes** on a typical connection. Subsequent builds use the Docker layer cache and finish in seconds unless the Dockerfile changes.

### Step 1 — Configure

```bash
cp docker/.env.example docker/.env          # bash / WSL / Linux
```

```powershell
Copy-Item docker\.env.example docker\.env   # PowerShell
```

Edit `docker/.env` and fill in at minimum:

```
GEMINI_API_KEY=your_gemini_key      # only needed for the Gemini concept art backend
```

See the comments in `docker/.env.example` for the full list of variables you can
override (model paths, pipeline root, etc.) — defaults are sensible for a
repo-relative setup.

> **Auth is off by default.** Set `API_KEY` in `docker/.env` to enable
> single-user bearer-token auth, or mount a `users.yaml` file (see
> [users.yaml.example](users.yaml.example) and the commented volume line in
> [docker-compose.yml](docker/docker-compose.yml)) for multi-user mode. With
> neither set, every request is treated as a local admin — fine for localhost,
> not fine if you expose port 8000.

### Step 2 — Build the image

From the repo root:

```powershell
# PowerShell (Windows)
.\docker\build_run.ps1 build
```

```bash
# Bash / WSL / Linux
bash docker/build_run.sh build
```

### Step 3 — Download model weights

Models are not bundled in the image (~29 GB total). Run once:

```bash
# Download everything (FLUX.2 klein + restyle + Trellis)
bash docker/download_models.sh

# Or selectively:
bash docker/download_models.sh flux      # FLUX.2 klein 4B (~12.5 GB)
bash docker/download_models.sh flux-dev  # optional: FLUX.1-dev FP8 (~17 GB, non-commercial)
bash docker/download_models.sh restyle   # ControlNet Canny + Juggernaut-XL (~8 GB)
bash docker/download_models.sh trellis   # Native Trellis2 + DINOv3 + BiRefNet (~8.5 GB)
```

> **FLUX.1-dev** (optional) requires accepting the license at [huggingface.co/black-forest-labs/FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev) and logging in with `hf auth login` first.

### Step 4 — Start the container

```powershell
.\docker\build_run.ps1 start
```

```bash
bash docker/build_run.sh start
```

Once running:

| Service | URL |
|---|---|
| quickymesh API | `http://localhost:8000` |
| API docs (Swagger) | `http://localhost:8000/docs` |
| ComfyUI (for debugging) | `http://localhost:8190` |

The API server starts only after ComfyUI is accepting connections, so tasks
left in the queue survive a restart.

**Run one instance per machine.** The compose file fixes the container name and
ports, so a second container cannot run alongside the first. Running `start`
from another checkout of this repo *replaces* the running container. To share a
GPU between several users or scripts, point them all at the same API server.
The API server also refuses to start, before starting any workers, if another
one is running. It takes an OS lock on a fixed file
(`C:\ProgramData\quickymesh.lock` on Windows, `/tmp/quickymesh.lock` elsewhere),
which catches a second server under the same OS. It also checks whether a
quickymesh API already answers on localhost port 8000 or on its own `--port`,
which catches the Docker container from a native server on the host. A server
on some other port in a separate OS (a container or WSL) is not detected. For
hot reload use `uvicorn api_server:app --reload`; `python api_server.py
--reload` refuses to start, because it would run two sets of workers.

Watch startup logs with:

```powershell
.\docker\build_run.ps1 logs
```

```bash
bash docker/build_run.sh logs
```

### Just want a working Trellis2 + ComfyUI?

ComfyUI (`v0.50.0+`) includes native pure-PyTorch TRELLIS.2 support (no custom
extension wheels or non-commercial `nvdiffrast` dependencies). If you don't care
about the quickymesh pipeline and just want a ComfyUI instance with Trellis2
working out of the box, this container is a reasonable way to get there:

1. Follow the Docker setup above through Step 4 (you can leave `GEMINI_API_KEY`
   blank in `docker/.env`).
2. Skip `main.py` entirely.
3. Open ComfyUI directly at [http://localhost:8190](http://localhost:8190) and
   use it like any other ComfyUI install — your own workflows, your own nodes,
   your own models dropped into `docker/models/trellis/`.
4. The quickymesh API server will also be running on `:8000` but you can ignore
   it, or disable it by editing [docker/comfyui-trellis/startup.sh](docker/comfyui-trellis/startup.sh).

The `comfyui_workflows/trellis_generate.json` and `trellis_texture.json`
workflows in this repo are also usable as standalone ComfyUI workflows if you
want a working starting point.

---

## Stability settings (Windows / WSL 2)

On Windows the container runs inside the WSL 2 VM, which by default gets half of
the host's RAM. Set the memory and swap limits explicitly in
`%USERPROFILE%\.wslconfig` (quickymesh does not edit this file):

```ini
[wsl2]
memory=40GB
swap=16GB
```

These values suit a 64 GB host; on a smaller one, leave at least 16 GB for
Windows. Apply them by quitting Docker Desktop, running `wsl --shutdown`, and
starting Docker Desktop again.

The repo already applies two related settings:

- ComfyUI starts with `--disable-pinned-memory`, so it does not lock most of the
  VM's RAM. Override with `COMFYUI_EXTRA_ARGS` in `docker/.env`.
- quickymesh asks ComfyUI to unload its models when switching between Trellis and
  concept art, so the two are not held in memory together.

---

## Using the CLI

quickymesh is a two-process app. Start the API server (inside Docker, or via `python api_server.py`), then launch the CLI client in a separate terminal:

```bash
python main.py
```

Connects to `http://localhost:8000` by default. To connect elsewhere:

```bash
python main.py --server http://10.0.0.5:8000 --api-key your-api-key
```

**Authentication is off by default.** To require a bearer token, either start
the server with `--auth-file path/to/users.yaml` (see
[users.yaml.example](users.yaml.example) for the expected format), or set the
`API_KEY` env var for a single-user fallback. In Docker, set `API_KEY` in
`docker/.env`.

Once enabled, the CLI picks the token up from (in order):

1. `--api-key` command-line flag
2. `QUICKYMESH_API_KEY` environment variable
3. Saved token file at `~/.config/quickymesh/token` (Linux/macOS) or `%APPDATA%/quickymesh/token` (Windows) — you currently need to create this file manually; the CLI does not prompt to save a token on first connect.

The server URL can also be set via `QUICKYMESH_SERVER`.

See [CLI_MANUAL.md](CLI_MANUAL.md) for a full walkthrough of all commands and flows.

---

## Configuration reference

All defaults live in `defaults.yaml`. Key settings and their environment overrides:

| Setting | Default | Env variable |
|---|---|---|
| `infrastructure.comfyui_url` | `http://localhost:8190` | `COMFYUI_URL` |
| `infrastructure.blender_path` | `C:/Program Files/Blender Foundation/Blender 4.5/blender.exe` | `BLENDER_PATH` |
| `infrastructure.comfyui_output_dir` | _(required for Docker)_ | `COMFYUI_OUTPUT_DIR` |
| `generation.num_concept_arts` | `4` | `NUM_CONCEPT_ARTS` |
| `generation.num_polys` | `8000` | `NUM_POLYS` |
| `generation.ship_classes` | see [Ship classes](#ship-classes) | — |
| `generation.local_concept_model` | `flux2_klein` | `LOCAL_CONCEPT_MODEL` |
| `gemini.model` | `gemini-3.1-flash-image` | `GEMINI_MODEL` |
| `output.root` | `pipeline_root/` | `OUTPUT_ROOT` |

When using the Docker container, set `COMFYUI_OUTPUT_DIR` in `.env` to the host path that is volume-mounted into the container as `/app/output`. This allows the Python server (running on the host) to read generated files.

### Ship classes

A pipeline for a ship hull can name a `ship_class` (the CLI asks; the API takes a
field of that name). The class sets these defaults:

| Class | Triangles | Texture | Symmetrize |
|---|---|---|---|
| `fighter` | 1,500 | 1024 | off |
| `destroyer` | 5,000 | 2048 | `hull` |
| `capital` | 9,000 | 2048 | `hull` |

`num_polys`, `symmetrize` and `symmetry_axis` sent with the request override the
class. A 3-D pipeline spawned from a classed 2-D pipeline inherits its settings.
Pipelines without a class use `num_polys`, the texturing workflow's texture size,
and no symmetry.

Trellis does not give a hull the same heading on every run, so the `hull` axis
mirrors across the shorter horizontal axis when the longer one is at least 1.5
times as long. Otherwise (a hull lying diagonally, or one about as wide as it is
long) nothing is mirrored and the server log carries a warning; set an explicit
axis for such hulls. Fighters are often that wide, so their class default is no
symmetry: pass an axis per run. The mirror is also skipped, with a warning, if
it would cut away more than 45% of the hull along any axis (it kept the thin side
or cut across the hull); trimming a smaller one-sided artefact is accepted.

---

## Workflow tuning

The ComfyUI workflow JSONs live in `comfyui_workflows/`. Most settings are fixed at sensible defaults, but the following are worth knowing about if you want to tune quality, speed, or VRAM usage. Edit the JSON files directly and rebuild the container.

### Mesh generation (`trellis_generate.json`)

| Setting | Node | Default | Notes |
|---|---|---|---|
| `steps` | KSampler (`13`) | `12` | Structure sampling steps. Lower = faster, less accurate overall shape. |
| `steps` | KSampler (`18`, `20`) | `20`, `12` | Shape sampling steps, before and after upsampling. Lower = faster, less surface detail. |
| `target_resolution` | Trellis2UpsampleStage | `1024` | Voxel resolution of the upsampled shape, `1024`–`2048`. Higher = more detail, more VRAM. |
| `resolution` | RemeshMesh | `512` | Remesh grid resolution. Lower (e.g. `256`) = faster and less memory, less detail before decimation. |
| `target_face_count` | DecimateMesh | `8000` | Set per pipeline from `num_polys`; the value in the file is overridden. |

### Texturing (`trellis_texture.json`)

| Setting | Node | Default | Notes |
|---|---|---|---|
| `resolution` | UnwrapMesh | `4096` | Atlas size the UV charts are packed for. Keep equal to `texture_size`. A pipeline's ship class overrides both. |
| `texture_size` | BakeTextureFromVoxel | `4096` | Output texture resolution. Lower = faster, smaller file. |
| `steps` | KSampler (`24`) | `12` | Texture sampling steps. Lower = faster but lower quality. |

Nodes `1`–`21` are the same in both files, and quickymesh runs both with the same
seed: the texturing pass re-creates the generated shape and bakes its colours onto
the mesh. If you change one of these nodes in one file, make the same change in the
other, or the texture will not line up with the mesh.

### VRAM notes

ComfyUI loads and offloads the Trellis models itself. When the next GPU task is a different kind (for example concept art after meshing), quickymesh asks ComfyUI to unload its models first. If you still run out of memory while meshing, lower the RemeshMesh `resolution` and keep `target_resolution` at `1024`.

---

## Output layout

```
pipeline_root/
  tasks.db                               — SQLite task queue (crash-safe)
  pipelines/
    <name>/                              — 2D pipeline: concept art → N child 3D pipelines
      state.json                         — pipeline state (Pydantic)
      concept_art/                       — generated PNGs + review sheet
    <name>_<i>/                          — 3D pipeline spawned from concept art index i
      state.json
      meshes/
        textured_mesh.glb                — final textured mesh from Trellis
        screenshots/                     — 7-angle Blender renders
      preview.html                       — interactive Three.js viewer
  final_game_ready_assets/
    <asset_name>_v<N>.glb                — exported game-ready mesh (flat files)
```

2D pipelines (`[n]` in the CLI) go through concept art review and then spawn
one or more 3D child pipelines (one per approved image). 3D-only pipelines
(`[3]` in the CLI, starting from a local image) skip concept art entirely and
use the same `<name>_<i>` directory layout.

---

## Testing

All tests are fully mocked — no real API or GPU needed:

```bash
python -m pytest tests/ -v
```

---

## Architecture overview

```
┌──────────────────────────────────────── Docker: quickymesh-runtime ──┐
│                                                                        │
│  startup.sh                                                            │
│  ├── ComfyUI (:8190)          FLUX / ControlNet / Trellis workflows   │
│  └── api_server.py (:8000)                                            │
│      ├── FastAPI app          REST API, OpenAPI docs at /docs          │
│      └── PipelineAgent                                                 │
│          ├── ConceptArtWorkerThread   — Gemini or FLUX concept art     │
│          ├── TrellisWorkerThread      — mesh generation + texturing  ┐ │
│          └── ScreenshotWorkerThread   — Blender screenshots          ┘ │
│                                       VRAM lock (one GPU task at once) │
│  Blender 4.3.2 (headless)     screenshots, mesh cleanup, export        │
│                                                                        │
│  Volumes:                                                              │
│    /app/models      — model weights (FLUX, Juggernaut, Trellis)        │
│    /app/output      — ComfyUI output (images, meshes)                  │
│    /quickymesh/pipeline_root  — pipeline state, assets                 │
│    /quickymesh/logs           — API server logs                        │
└────────────────────────────────────────────────────────────────────────┘

         ▲ HTTP :8000
         │
┌────────┴──────────┐
│   main.py (CLI)   │  runs anywhere with network access (host, LAN, etc.)
└───────────────────┘

Broker (SQLite tasks.db)     — crash-safe task queue, survives process crashes
VRAMArbiter (threading.Lock) — prevents concurrent GPU-heavy tasks (OOM guard)
PipelineState (state.json)   — Pydantic model, saved to disk after every mutation
```

---

## Further reading

- [CLI_MANUAL.md](CLI_MANUAL.md) — full CLI user guide, including toon re-texturing (`scripts/toon_ortho.py`)
- [API.md](API.md) — HTTP API reference for building frontends or integrations
- [examples/prompts.md](examples/prompts.md) — sample descriptions that produce good results
- [CONTRIBUTING.md](CONTRIBUTING.md) — development setup and PR workflow
- [CHANGELOG.md](CHANGELOG.md) — release notes

- ### Advanced: native Windows install (not officially supported)

Docker is the **supported install path** for quickymesh — everything below is at
your own risk and is not covered by issue triage. That said, if you'd rather run
ComfyUI + Trellis natively on Windows (no Docker), install ComfyUI `v0.50.0` with a
cu130 build of PyTorch. TRELLIS.2 support is built in, so no Trellis custom nodes
are needed. You'll still need to install Blender separately, set `BLENDER_PATH` and
`COMFYUI_OUTPUT_DIR` in your environment, download the model weights (see
`docker/download_models.sh` for the URLs and target paths), and run
`python api_server.py` yourself.


---

## License and third-party components

quickymesh itself (the Python code in this repository) is released under the
[MIT License](LICENSE). You can use, modify, and redistribute the code freely,
including for commercial purposes, subject to the terms of that license.

**However, quickymesh orchestrates a number of third-party tools and models, each
with its own license.** The MIT license on this project's code does **not** cover
those dependencies. If you plan to use quickymesh in a commercial context, review
each of the following and make sure your use complies with its terms:

| Component | Used for | License | Commercial use |
|---|---|---|---|
| **FLUX.2 klein 4B** (weights) and VAE | Local concept art backend (default) | Apache-2.0 | ✅ |
| **Qwen3-4B** (weights) | Text encoder for FLUX.2 klein | Apache-2.0 | ✅ |
| **FLUX.1-dev** (weights) | Optional local concept art backend | FLUX.1 [dev] Non-Commercial License | ❌ Not permitted without a paid license from [Black Forest Labs](https://blackforestlabs.ai/) |
| **TRELLIS.2** (weights & VAEs via `Comfy-Org/TRELLIS.2`, `Comfy-Org/Pixal3D`) | 3D mesh generation & texturing | MIT | ✅ |
| **DINOv3** (`dino_v3_L_naf_fp32.safetensors`) | Vision encoder for TRELLIS.2 conditioning | [Meta DINOv3 License](https://ai.meta.com/resources/models-and-libraries/dinov3-license/) | Permitted with use-based restrictions: no military or warfare use, among others. If you redistribute the DINO materials, include the license and display "Built with DINOv3" |
| **BiRefNet** (`Comfy-Org/BiRefNet`) | Background removal for 3D conditioning | MIT | ✅ |
| **Juggernaut-XL** (weights) | ControlNet restyle | CreativeML Open RAIL++-M | Permitted with use-based restrictions |
| **ControlNet Canny SDXL** (weights) | ControlNet restyle | OpenRAIL / Apache-2.0 (varies by variant) | Verify variant before use |
| **ComfyUI** | Workflow runtime in the Docker image | GPL-3.0 | ✅ (invoked as a separate process) |
| **Blender** | Headless mesh cleanup, screenshots | GPL-3.0 | ✅ (invoked as a subprocess, not linked) |
| **Gemini API** | Cloud concept art backend | Google API Terms of Service + Gemini additional terms | ✅ subject to Google's terms and per-request billing |
| **PyTorch, FastAPI, Pydantic, and other Python deps** | Runtime | Various permissive (BSD / MIT / Apache-2.0) | ✅ |

The most important item above is **FLUX.1-dev**, which is the only dependency with
an outright non-commercial restriction. It is not used unless you select it with
`LOCAL_CONCEPT_MODEL=flux1_dev`. Native ComfyUI TRELLIS.2 runs on pure PyTorch
with zero `nvdiffrast` or `nvdiffrec_render` dependencies.

This list is provided in good faith but is **not legal advice**. License terms for
model weights in particular change over time — verify the current terms on each
project's page before relying on them.

---

## Roadmap

| Phase | Status |
|---|---|
| 1 — FastAPI + CLI HTTP client | **Complete** |
| 1.5 — Unified runtime Docker container (API + Blender + ComfyUI) | **Complete** |
| 2 — Svelte web UI | Planned |
| 3 — Local proxy server (Nginx + WireGuard) | Planned |
| 4 — Public cloud deployment (quickymesh.ai) | Planned |
