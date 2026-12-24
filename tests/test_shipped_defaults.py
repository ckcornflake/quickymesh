"""
The settings the repo ships: defaults.yaml and the ComfyUI workflows.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.concept_art_pipeline import build_prompt
from src.config import Config
from src.workers.concept_art import _inject_flux_params
from src.workers.trellis import _inject_generate_params, _inject_texture_params

_COMFYUI_NODES = Path(__file__).parent / "fixtures" / "comfyui_v0_50_0_nodes.json"
_LITERAL_TYPES = {
    "INT": (int,), "FLOAT": (int, float), "BOOLEAN": (bool,),
    "STRING": (str,), "COLOR": (str,), "LOAD_3D": (dict,),
}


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


def _comfyui_errors(workflow: dict) -> list[str]:
    """Problems ComfyUI v0.50.0 would have with an API-format workflow."""
    schemas = json.loads(_COMFYUI_NODES.read_text(encoding="utf-8"))["nodes"]
    nodes = {k: n for k, n in workflow.items() if isinstance(n, dict) and "class_type" in n}
    errors = []

    def check_value(where, spec, value):
        kind = spec["type"]
        if isinstance(value, list):
            source, slot = value
            outputs = schemas.get(nodes.get(source, {}).get("class_type"), {}).get("output", [])
            if slot >= len(outputs):
                errors.append(f"{where}: link to missing output {value}")
            elif not set(outputs[slot].split(",")) & set(kind.split(",")):
                errors.append(f"{where}: {outputs[slot]} linked to {kind}")
        elif kind == "COMBO":
            if not isinstance(value, str) or value not in spec.get("options", [value]):
                errors.append(f"{where}: {value!r} is not an option")
        elif kind in _LITERAL_TYPES:
            if type(value) not in _LITERAL_TYPES[kind]:
                errors.append(f"{where}: {value!r} is not {kind}")
            elif ("min" in spec and value < spec["min"]) or ("max" in spec and value > spec["max"]):
                errors.append(f"{where}: {value!r} is out of range")
        else:
            errors.append(f"{where}: {kind} needs a link")

    def check_group(where, group, inputs, prefix, known):
        for section in ("required", "optional"):
            for name, spec in group.get(section, {}).items():
                key = prefix + name
                known.add(key)
                if key not in inputs:
                    if section == "required":
                        errors.append(f"{where}.{key}: missing")
                elif spec["type"] == "COMFY_DYNAMICCOMBO_V3":
                    value = inputs[key]
                    if not isinstance(value, str) or value not in spec["options"]:
                        errors.append(f"{where}.{key}: {value!r} is not an option")
                    else:
                        check_group(where, spec["options"][value], inputs, f"{key}.", known)
                else:
                    check_value(f"{where}.{key}", spec, inputs[key])

    for node_id, node in nodes.items():
        where = f"{node_id}:{node['class_type']}"
        if node["class_type"] not in schemas:
            errors.append(f"{where}: unknown node")
            continue
        known = set()
        check_group(where, schemas[node["class_type"]], node["inputs"], "", known)
        errors += [f"{where}.{key}: unknown input" for key in node["inputs"].keys() - known]
    return errors


class TestTrellisWorkflowsMatchComfyUI:
    """The submitted workflows against the node schemas of the pinned ComfyUI."""

    @pytest.fixture
    def generate(self, cfg) -> dict:
        return _inject_generate_params(
            json.loads(cfg.workflow_generate.read_text(encoding="utf-8")),
            image_name="img.png", num_polys=5000, seed=42, filename_prefix="job1",
        )

    def test_generate_is_accepted(self, generate):
        assert _comfyui_errors(generate) == []

    @pytest.mark.parametrize("texture_size", [None, 1024, 2048])
    def test_texture_is_accepted(self, cfg, texture_size):
        workflow = _inject_texture_params(
            json.loads(cfg.workflow_texture.read_text(encoding="utf-8")),
            image_name="img.png", glb_path="mesh.glb", seed=42,
            filename_prefix="job1_tex", texture_size=texture_size,
        )
        assert _comfyui_errors(workflow) == []

    def test_both_passes_sample_the_same_shape(self, cfg, generate):
        texture = _inject_texture_params(
            json.loads(cfg.workflow_texture.read_text(encoding="utf-8")),
            image_name="img.png", glb_path="mesh.glb", seed=42, filename_prefix="job1_tex",
        )

        def upstream(workflow, node_id):
            node = workflow[node_id]
            return node["class_type"], {
                key: (upstream(workflow, value[0]), value[1]) if isinstance(value, list) else value
                for key, value in node["inputs"].items()
            }

        def shape(workflow):
            return next(
                upstream(workflow, node_id) for node_id, node in workflow.items()
                if isinstance(node, dict) and node["class_type"] == "VaeDecodeShapeTrellis"
            )

        assert shape(texture) == shape(generate)

    def test_bake_projects_onto_the_shape_the_colours_were_decoded_for(self, cfg):
        workflow = json.loads(cfg.workflow_texture.read_text(encoding="utf-8"))
        bake = next(
            n["inputs"] for n in _nodes(cfg.workflow_texture)
            if n["class_type"] == "BakeTextureFromVoxel"
        )
        dense_shape = workflow[bake["voxel_colors"][0]]["inputs"]["shape_subdivides"][0]
        assert bake["reference_mesh"] == [dense_shape, 0]

    @pytest.mark.parametrize("node_type,changes,problem", [
        ("RemeshMesh", {"sign_mode": {"sign_mode": "solid", "fill": 20.0, "qef": False}},
         "is not an option"),
        ("DecimateMesh", {"placement_mode": {"placement_mode": "midpoint"}}, "is not an option"),
        ("RemeshMesh", {"sign_mode": "sdf"}, "sign_mode.manifold: missing"),
        ("UNETLoader", {"low_vram": True}, "low_vram: unknown input"),
        ("KSampler", {"scheduler": "nonsense"}, "is not an option"),
        ("SaveGLB", {"mesh": ["5", 0]}, "IMAGE linked to"),
    ])
    def test_invalid_inputs_are_reported(self, generate, node_type, changes, problem):
        node = next(
            n for n in generate.values()
            if isinstance(n, dict) and n["class_type"] == node_type
        )
        node["inputs"].update(changes)
        assert any(problem in error for error in _comfyui_errors(generate))

    def test_custom_extension_node_is_reported(self, generate):
        generate["1"]["class_type"] = "Trellis2LoadModel"
        assert "1:Trellis2LoadModel: unknown node" in _comfyui_errors(generate)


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
