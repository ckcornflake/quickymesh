"""
The settings the repo ships: defaults.yaml and the ComfyUI workflows.
"""
from __future__ import annotations

import json

import pytest

from src.concept_art_pipeline import build_prompt
from src.config import Config
from src.workers.concept_art import _inject_flux_params
from src.workers.trellis import _inject_generate_params, _inject_texture_params


@pytest.fixture
def cfg(tmp_path, monkeypatch) -> Config:
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.delenv("LOCAL_CONCEPT_MODEL", raising=False)
    return Config(env_path=tmp_path / ".env")


def _nodes(path) -> list[dict]:
    workflow = json.loads(path.read_text(encoding="utf-8"))
    return [n for n in workflow.values() if isinstance(n, dict) and "class_type" in n]


def test_gemini_models(cfg):
    assert cfg.gemini_model == "gemini-3.1-flash-image"
    assert cfg.gemini_alternative_model == "gemini-3-pro-image"


@pytest.mark.parametrize("phrase", [
    "white seamless background", "no ground", "no cast shadow", "no scenery",
    "fully in frame",
])
def test_concept_art_prompt_asks_for_a_clean_isolated_object(cfg, phrase):
    # The prompt the concept art workers receive.
    assert phrase in build_prompt("a light fighter", cfg.background_suffix)


@pytest.mark.parametrize("attr", ["workflow_generate", "workflow_texture"])
def test_trellis_workflows_use_native_comfyui_nodes(cfg, attr):
    path = getattr(cfg, attr)
    raw = path.read_text(encoding="utf-8")
    assert "nvdiffrast" not in raw.lower()
    assert "nvdiffrec" not in raw.lower()
    workflow = json.loads(raw)
    nodes = _nodes(path)
    legacy_types = {
        "Trellis2LoadModel",
        "Trellis2LoadImageWithTransparency",
        "Trellis2MeshWithVoxelAdvancedGenerator",
        "Trellis2SimplifyMesh",
        "Trellis2LoadMesh",
        "Trellis2MeshTexturingMultiView",
        "Trellis2ExportMesh",
    }
    assert not any(n["class_type"] in legacy_types for n in nodes)
    for node in nodes:
        for value in node["inputs"].values():
            if isinstance(value, list):
                assert value[0] in workflow


def test_shipped_trellis_generate_injection(cfg):
    workflow = json.loads(cfg.workflow_generate.read_text(encoding="utf-8"))
    result = _inject_generate_params(
        workflow, image_name="img.png", num_polys=5000, seed=42, filename_prefix="job1",
    )
    nodes = [n for n in result.values() if isinstance(n, dict) and "class_type" in n]
    assert [n["inputs"]["image"] for n in nodes if n["class_type"] == "LoadImage"] == ["img.png"]
    assert all(n["inputs"]["seed"] == 42 for n in nodes if n["class_type"] == "KSampler")
    assert [n["inputs"]["target_face_count"] for n in nodes if n["class_type"] == "DecimateMesh"] == [5000]
    assert [n["inputs"]["filename_prefix"] for n in nodes if n["class_type"] == "SaveGLB"] == ["3D/job1"]


def test_shipped_trellis_texture_injection(cfg):
    workflow = json.loads(cfg.workflow_texture.read_text(encoding="utf-8"))
    result = _inject_texture_params(
        workflow,
        image_name="img.png",
        glb_path="job1__mesh.glb",
        seed=77,
        filename_prefix="job1_tex",
        texture_size=2048,
    )
    nodes = [n for n in result.values() if isinstance(n, dict) and "class_type" in n]
    assert [n["inputs"]["image"] for n in nodes if n["class_type"] == "LoadImage"] == ["img.png"]
    assert [n["inputs"]["model_file"] for n in nodes if n["class_type"] == "Load3DAdvanced"] == ["job1__mesh.glb"]
    assert all(n["inputs"]["seed"] == 77 for n in nodes if n["class_type"] == "KSampler")
    assert [n["inputs"]["resolution"] for n in nodes if n["class_type"] == "UnwrapMesh"] == [2048]
    assert [n["inputs"]["texture_size"] for n in nodes if n["class_type"] == "BakeTextureFromVoxel"] == [2048]
    assert [n["inputs"]["filename_prefix"] for n in nodes if n["class_type"] == "SaveGLB"] == ["3D/job1_tex"]


def test_dockerfile_has_no_nvdiffrast_or_custom_trellis2_wheels():
    from pathlib import Path
    dockerfile = (Path(__file__).resolve().parents[1] / "docker" / "comfyui-trellis" / "Dockerfile").read_text(encoding="utf-8")
    lower = dockerfile.lower()
    assert "nvdiffrast" not in lower
    assert "nvdiffrec" not in lower
    assert "visualbruno/comfyui-trellis2" not in lower


class TestLocalConceptModel:
    def test_default_is_flux2_klein(self, cfg):
        assert cfg.workflow_flux_generate.name == "flux2_klein_4b.json"

    def test_flux1_dev_is_still_selectable(self, cfg, monkeypatch):
        monkeypatch.setenv("LOCAL_CONCEPT_MODEL", "flux1_dev")
        assert cfg.workflow_flux_generate.name == "flux_dev_fp8.json"

    def test_empty_env_var_uses_the_default(self, cfg, monkeypatch):
        monkeypatch.setenv("LOCAL_CONCEPT_MODEL", "")
        assert cfg.local_concept_model == "flux2_klein"

    def test_unknown_model_rejected(self, cfg, monkeypatch):
        monkeypatch.setenv("LOCAL_CONCEPT_MODEL", "sdxl")
        with pytest.raises(ValueError, match="Unknown local_concept_model"):
            cfg.workflow_flux_generate

    def test_klein_workflow_loads_only_the_apache_weights(self, cfg):
        # The three Apache-2.0 files `download_models.sh flux` fetches.
        loaders = {
            n["class_type"]: n["inputs"]
            for n in _nodes(cfg.workflow_flux_generate)
            if "Loader" in n["class_type"]
        }
        assert {
            kind: next(v for k, v in inputs.items() if k.endswith("_name"))
            for kind, inputs in loaders.items()
        } == {
            "UNETLoader": "flux-2-klein-4b-fp8.safetensors",
            "CLIPLoader": "qwen_3_4b.safetensors",
            "VAELoader": "flux2-vae.safetensors",
        }

    def test_klein_node_links_resolve(self, cfg):
        workflow = json.loads(cfg.workflow_flux_generate.read_text(encoding="utf-8"))
        for node in _nodes(cfg.workflow_flux_generate):
            for value in node["inputs"].values():
                if isinstance(value, list):
                    assert value[0] in workflow

    def test_klein_runtime_values_injected(self, cfg):
        workflow = json.loads(cfg.workflow_flux_generate.read_text(encoding="utf-8"))
        result = _inject_flux_params(
            workflow, prompt="a hull", job_id="job", image_size=768, seed=42,
        )
        by_type = {
            n["class_type"]: n["inputs"]
            for n in result.values() if isinstance(n, dict) and "class_type" in n
        }
        assert by_type["CLIPTextEncode"]["text"] == "a hull"
        assert by_type["RandomNoise"]["noise_seed"] == 42
        assert by_type["SaveImage"]["filename_prefix"] == "job"
        for node_type in ("EmptyFlux2LatentImage", "Flux2Scheduler"):
            assert (by_type[node_type]["width"], by_type[node_type]["height"]) == (768, 768)
        assert by_type["Flux2Scheduler"]["steps"] == 4
