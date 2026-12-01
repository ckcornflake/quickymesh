"""
Configuration loader for quickymesh.

Loads defaults from defaults.yaml and secrets from .env.
Environment variables take precedence over defaults.yaml for all settings.

Usage:
    from src.config import config
    print(config.gemini_model)
    print(config.output_root)
"""

import os
from pathlib import Path

import yaml
from dotenv import load_dotenv

# Repo root is one level up from this file (src/config.py → repo root)
_REPO_ROOT = Path(__file__).parent.parent
_DEFAULTS_PATH = _REPO_ROOT / "defaults.yaml"
_ENV_PATH = _REPO_ROOT / ".env"

# local_concept_model → ComfyUI workflow file
_LOCAL_CONCEPT_WORKFLOWS = {
    "flux2_klein": "flux2_klein_4b.json",
    "flux1_dev": "flux_dev_fp8.json",
}


def _load_defaults(path: Path = _DEFAULTS_PATH) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"defaults.yaml not found at {path}")
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


class Config:
    """
    Merged configuration.  Attribute access is the public API — do not access
    the raw _data dict directly in application code.
    """

    def __init__(self, defaults_path: Path = _DEFAULTS_PATH, env_path: Path = _ENV_PATH):
        load_dotenv(env_path)
        self._data = _load_defaults(defaults_path)

    # ------------------------------------------------------------------
    # Gemini
    # ------------------------------------------------------------------

    @property
    def gemini_api_key(self) -> str:
        key = os.getenv("GEMINI_API_KEY", "")
        if not key:
            raise EnvironmentError(
                "GEMINI_API_KEY is not set. Add it to .env or export it as an environment variable."
            )
        return key

    @property
    def gemini_model(self) -> str:
        return os.getenv("GEMINI_MODEL", self._data["gemini"]["model"])

    @property
    def gemini_alternative_model(self) -> str:
        return self._data["gemini"]["alternative_model"]

    # ------------------------------------------------------------------
    # Generation defaults
    # ------------------------------------------------------------------

    @property
    def num_concept_arts(self) -> int:
        return int(os.getenv("NUM_CONCEPT_ARTS", self._data["generation"]["num_concept_arts"]))

    @property
    def num_polys(self) -> int:
        return int(os.getenv("NUM_POLYS", self._data["generation"]["num_polys"]))

    @property
    def ship_classes(self) -> dict:
        """Mesh budgets per ship class, from generation.ship_classes."""
        classes = self._data["generation"].get("ship_classes") or {}
        return {name: dict(settings) for name, settings in classes.items()}

    def ship_class_settings(self, ship_class: str) -> dict:
        """Mesh budget for one ship class.  Raises ValueError if not configured."""
        classes = self.ship_classes
        if ship_class not in classes:
            raise ValueError(
                f"Unknown ship class '{ship_class}'. "
                f"Configured classes: {', '.join(classes) or 'none'}"
            )
        return classes[ship_class]

    @property
    def game_camera_elevation(self) -> float:
        return float(self._data["generation"].get("game_camera_elevation", 55.0))

    @property
    def local_concept_model(self) -> str:
        # An empty env var (as passed through docker-compose) means "not set".
        return os.getenv("LOCAL_CONCEPT_MODEL") or self._data["generation"].get(
            "local_concept_model", "flux2_klein"
        )

    @property
    def review_sheet_thumb_size(self) -> int:
        return int(
            os.getenv(
                "REVIEW_SHEET_THUMB_SIZE",
                self._data["generation"]["review_sheet_thumb_size"],
            )
        )

    @property
    def html_preview_size(self) -> int:
        return int(
            os.getenv("HTML_PREVIEW_SIZE", self._data["generation"]["html_preview_size"])
        )

    @property
    def export_format(self) -> str:
        return os.getenv("EXPORT_FORMAT", self._data["generation"]["export_format"])

    @property
    def background_suffix(self) -> str:
        return self._data["generation"]["background_suffix"]

    @property
    def concept_art_image_size(self) -> int:
        """Side length (px) for locally generated (FLUX) concept art images."""
        return int(
            os.getenv(
                "CONCEPT_ART_IMAGE_SIZE",
                self._data["generation"].get("concept_art_image_size", 1024),
            )
        )

    # ------------------------------------------------------------------
    # Infrastructure
    # ------------------------------------------------------------------

    @property
    def comfyui_url(self) -> str:
        return os.getenv("COMFYUI_URL", self._data["infrastructure"]["comfyui_url"])

    @property
    def comfyui_output_dir(self) -> Path:
        raw = os.getenv(
            "COMFYUI_OUTPUT_DIR",
            self._data["infrastructure"].get("comfyui_output_dir", ""),
        )
        if not raw:
            raise EnvironmentError(
                "COMFYUI_OUTPUT_DIR is not set.\n"
                "Docker users: this should be set automatically — check docker/.env.\n"
                "Non-Docker users: add COMFYUI_OUTPUT_DIR=/path/to/ComfyUI/output to .env"
            )
        return Path(raw)

    @property
    def comfyui_poll_interval(self) -> float:
        return float(
            os.getenv(
                "COMFYUI_POLL_INTERVAL",
                self._data["infrastructure"]["comfyui_poll_interval"],
            )
        )

    @property
    def comfyui_timeout(self) -> float:
        return float(
            os.getenv(
                "COMFYUI_TIMEOUT", self._data["infrastructure"]["comfyui_timeout"]
            )
        )

    @property
    def blender_path(self) -> Path:
        raw = os.getenv("BLENDER_PATH", self._data["infrastructure"]["blender_path"])
        return Path(raw)

    @property
    def vram_lock_timeout(self) -> float:
        return float(
            os.getenv(
                "VRAM_LOCK_TIMEOUT",
                self._data["infrastructure"].get("vram_lock_timeout", 1800.0),
            )
        )

    # ------------------------------------------------------------------
    # Output paths
    # ------------------------------------------------------------------

    @property
    def output_root(self) -> Path:
        raw = os.getenv("OUTPUT_ROOT", self._data["output"]["root"])
        p = Path(raw)
        if not p.is_absolute():
            p = _REPO_ROOT / p
        return p

    @property
    def final_assets_dir(self) -> Path:
        return self.output_root / "final_game_ready_assets"

    @property
    def pipelines_dir(self) -> Path:
        """Unified directory for all 2D and 3D pipelines."""
        return self.output_root / "pipelines"

    # ------------------------------------------------------------------
    # ComfyUI workflow paths
    # ------------------------------------------------------------------

    @property
    def workflow_generate(self) -> Path:
        return _REPO_ROOT / "comfyui_workflows" / "trellis_generate.json"

    @property
    def workflow_texture(self) -> Path:
        return _REPO_ROOT / "comfyui_workflows" / "trellis_texture.json"

    @property
    def workflow_flux_generate(self) -> Path:
        """Workflow for the local concept art backend (see local_concept_model)."""
        model = self.local_concept_model
        if model not in _LOCAL_CONCEPT_WORKFLOWS:
            raise ValueError(
                f"Unknown local_concept_model '{model}'. "
                f"Options: {', '.join(_LOCAL_CONCEPT_WORKFLOWS)}"
            )
        return _REPO_ROOT / "comfyui_workflows" / _LOCAL_CONCEPT_WORKFLOWS[model]

    @property
    def workflow_controlnet_restyle(self) -> Path:
        return _REPO_ROOT / "comfyui_workflows" / "controlnet_restyle.json"


# Module-level singleton — import this in application code
config = Config()
