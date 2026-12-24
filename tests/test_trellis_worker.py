"""
Tests for src/workers/trellis.py
"""

import copy
import json
import time
from pathlib import Path
from unittest.mock import ANY, MagicMock, patch

import pytest

from src.workers.trellis import (
    ComfyUITrellisWorker,
    MockTrellisWorker,
    _find_trellis_output,
    _inject_generate_params,
    _inject_texture_params,
    _make_minimal_glb,
)


# ---------------------------------------------------------------------------
# Minimal GLB
# ---------------------------------------------------------------------------


class TestMakeMinimalGlb:
    def test_returns_bytes(self):
        data = _make_minimal_glb()
        assert isinstance(data, bytes)
        assert len(data) > 0

    def test_starts_with_gltf_magic(self):
        data = _make_minimal_glb()
        # GLB magic = 0x46546C67 little-endian = b"glTF"
        assert data[:4] == b"glTF"

    def test_trimesh_can_load_it(self):
        import io
        import trimesh
        data = _make_minimal_glb()
        scene = trimesh.load(io.BytesIO(data), file_type="glb")
        assert scene is not None


# ---------------------------------------------------------------------------
# _inject_generate_params
# ---------------------------------------------------------------------------


@pytest.fixture
def generate_workflow():
    return {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "trellis_2_int8_convrot.safetensors"}},
        "5": {"class_type": "LoadImage", "inputs": {"image": "old.png"}},
        "13": {"class_type": "KSampler", "inputs": {"seed": 0}},
        "18": {"class_type": "KSampler", "inputs": {"seed": 0}},
        "23": {"class_type": "DecimateMesh", "inputs": {"target_face_count": 8000}},
        "26": {"class_type": "SaveGLB", "inputs": {"filename_prefix": "old"}},
    }


class TestInjectGenerateParams:
    def test_image_name_injected(self, generate_workflow):
        wf = _inject_generate_params(generate_workflow, "new.png", 5000, 42, "my_job")
        assert wf["5"]["inputs"]["image"] == "new.png"

    def test_num_polys_injected(self, generate_workflow):
        wf = _inject_generate_params(generate_workflow, "img.png", 5000, 42, "job")
        assert wf["23"]["inputs"]["target_face_count"] == 5000

    def test_seed_injected(self, generate_workflow):
        wf = _inject_generate_params(generate_workflow, "img.png", 8000, 999, "job")
        assert wf["13"]["inputs"]["seed"] == 999
        assert wf["18"]["inputs"]["seed"] == 999

    def test_filename_prefix_set(self, generate_workflow):
        wf = _inject_generate_params(generate_workflow, "img.png", 8000, 0, "myjob")
        assert wf["26"]["inputs"]["filename_prefix"] == "3D/myjob"

    def test_does_not_mutate_original(self, generate_workflow):
        original = copy.deepcopy(generate_workflow)
        _inject_generate_params(generate_workflow, "new.png", 1000, 1, "j")
        assert generate_workflow["5"]["inputs"]["image"] == original["5"]["inputs"]["image"]


# ---------------------------------------------------------------------------
# _inject_texture_params
# ---------------------------------------------------------------------------


@pytest.fixture
def texture_workflow():
    return {
        "1": {"class_type": "UNETLoader", "inputs": {}},
        "5": {"class_type": "LoadImage", "inputs": {"image": "old.png"}},
        "24": {"class_type": "KSampler", "inputs": {"seed": 0}},
        "26": {"class_type": "Load3DAdvanced", "inputs": {"model_file": ""}},
        "28": {"class_type": "UnwrapMesh", "inputs": {"resolution": 4096}},
        "29": {"class_type": "BakeTextureFromVoxel", "inputs": {"texture_size": 4096}},
        "32": {"class_type": "SaveGLB", "inputs": {"filename_prefix": "old"}},
    }


class TestInjectTextureParams:
    def test_image_name_injected(self, texture_workflow):
        wf = _inject_texture_params(texture_workflow, "ref.png", "mesh.glb", 0, "job_tex")
        assert wf["5"]["inputs"]["image"] == "ref.png"

    def test_glb_path_injected(self, texture_workflow):
        wf = _inject_texture_params(texture_workflow, "ref.png", "my__mesh.glb", 0, "job_tex")
        assert wf["26"]["inputs"]["model_file"] == "my__mesh.glb"

    def test_seed_injected(self, texture_workflow):
        wf = _inject_texture_params(texture_workflow, "ref.png", "m.glb", 77, "job")
        assert wf["24"]["inputs"]["seed"] == 77

    def test_texture_size_injected(self, texture_workflow):
        wf = _inject_texture_params(texture_workflow, "ref.png", "m.glb", 0, "job", texture_size=2048)
        assert wf["28"]["inputs"]["resolution"] == 2048
        assert wf["29"]["inputs"]["texture_size"] == 2048

    def test_filename_prefix_set(self, texture_workflow):
        wf = _inject_texture_params(texture_workflow, "r.png", "m.glb", 0, "myjob_tex")
        assert wf["32"]["inputs"]["filename_prefix"] == "3D/myjob_tex"

    def test_does_not_mutate_original(self, texture_workflow):
        original = copy.deepcopy(texture_workflow)
        _inject_texture_params(texture_workflow, "new.png", "m.glb", 0, "j")
        assert texture_workflow["5"]["inputs"]["image"] == original["5"]["inputs"]["image"]


# ---------------------------------------------------------------------------
# _find_trellis_output
# ---------------------------------------------------------------------------


class TestFindTrellisOutput:
    def test_finds_fresh_glb(self, tmp_path):
        output_dir = tmp_path / "output"
        three_d = output_dir / "3D"
        three_d.mkdir(parents=True)
        glb = three_d / "myjob_00001_.glb"
        t0 = time.time()
        glb.write_bytes(b"fake")
        result = _find_trellis_output(output_dir, "myjob", t0 - 1)
        assert result == glb

    def test_returns_none_if_no_match(self, tmp_path):
        output_dir = tmp_path / "output"
        (output_dir / "3D").mkdir(parents=True)
        result = _find_trellis_output(output_dir, "myjob", time.time())
        assert result is None

    def test_ignores_files_with_wrong_prefix(self, tmp_path):
        output_dir = tmp_path / "output"
        three_d = output_dir / "3D"
        three_d.mkdir(parents=True)
        (three_d / "other_job.glb").write_bytes(b"x")
        result = _find_trellis_output(output_dir, "myjob", 0)
        assert result is None

    def test_returns_none_if_3d_dir_missing(self, tmp_path):
        result = _find_trellis_output(tmp_path, "myjob", 0)
        assert result is None

    def test_falls_back_to_most_recent_if_nothing_is_fresh(self, tmp_path):
        output_dir = tmp_path / "output"
        three_d = output_dir / "3D"
        three_d.mkdir(parents=True)
        glb = three_d / "myjob_00001_.glb"
        glb.write_bytes(b"old")
        # Claim the job started far in the future so nothing looks "fresh"
        result = _find_trellis_output(output_dir, "myjob", time.time() + 9999)
        assert result == glb


# ---------------------------------------------------------------------------
# MockTrellisWorker
# ---------------------------------------------------------------------------


class TestMockTrellisWorker:
    def _make_image(self, tmp_path) -> Path:
        from PIL import Image
        p = tmp_path / "img.png"
        Image.new("RGB", (64, 64), (200, 100, 50)).save(str(p))
        return p

    def test_generate_creates_glb_file(self, tmp_path):
        worker = MockTrellisWorker()
        img = self._make_image(tmp_path)
        dest_dir = tmp_path / "meshes"
        result = worker.generate_mesh(img, dest_dir, num_polys=8000, job_id="test_0", seed=7)
        assert result.exists()
        assert result.suffix == ".glb"

    def test_generate_returns_path_inside_dest_dir(self, tmp_path):
        worker = MockTrellisWorker()
        img = self._make_image(tmp_path)
        dest_dir = tmp_path / "meshes"
        result = worker.generate_mesh(img, dest_dir, num_polys=8000, job_id="test_0", seed=7)
        assert result.parent == dest_dir

    def test_generate_creates_valid_glb(self, tmp_path):
        import io
        import trimesh
        worker = MockTrellisWorker()
        img = self._make_image(tmp_path)
        result = worker.generate_mesh(img, tmp_path / "m", 8000, "j", seed=7)
        data = result.read_bytes()
        assert data[:4] == b"glTF"

    def test_generate_records_call(self, tmp_path):
        worker = MockTrellisWorker()
        img = self._make_image(tmp_path)
        worker.generate_mesh(img, tmp_path / "m", 5000, "job_1", seed=7)
        assert len(worker.generate_calls) == 1
        assert worker.generate_calls[0]["num_polys"] == 5000
        assert worker.generate_calls[0]["job_id"] == "job_1"

    def test_texture_creates_glb_file(self, tmp_path):
        worker = MockTrellisWorker()
        img = self._make_image(tmp_path)
        mesh = tmp_path / "mesh.glb"
        mesh.write_bytes(_make_minimal_glb())
        result = worker.texture_mesh(img, mesh, tmp_path / "tex", "job_1", seed=7)
        assert result.exists()
        assert result.suffix == ".glb"

    def test_texture_records_call(self, tmp_path):
        worker = MockTrellisWorker()
        img = self._make_image(tmp_path)
        mesh = tmp_path / "mesh.glb"
        mesh.write_bytes(_make_minimal_glb())
        worker.texture_mesh(img, mesh, tmp_path / "tex", "job_1", seed=7)
        assert len(worker.texture_calls) == 1
        assert worker.texture_calls[0]["job_id"] == "job_1"

    def test_fail_on_generate(self, tmp_path):
        worker = MockTrellisWorker(fail_on_generate=True)
        img = self._make_image(tmp_path)
        with pytest.raises(RuntimeError, match="simulated generate_mesh failure"):
            worker.generate_mesh(img, tmp_path / "m", 8000, "j", seed=7)

    def test_fail_on_texture(self, tmp_path):
        worker = MockTrellisWorker(fail_on_texture=True)
        img = self._make_image(tmp_path)
        mesh = tmp_path / "mesh.glb"
        mesh.write_bytes(_make_minimal_glb())
        with pytest.raises(RuntimeError, match="simulated texture_mesh failure"):
            worker.texture_mesh(img, mesh, tmp_path / "tex", "j", seed=7)


# ---------------------------------------------------------------------------
# ComfyUITrellisWorker (mocked client)
# ---------------------------------------------------------------------------


def _write_workflow(path: Path, workflow: dict) -> None:
    path.write_text(json.dumps(workflow))


def _sample_generate_workflow() -> dict:
    return {
        "5": {"class_type": "LoadImage", "inputs": {"image": ""}},
        "13": {"class_type": "KSampler", "inputs": {"seed": 0}},
        "23": {"class_type": "DecimateMesh", "inputs": {"target_face_count": 8000}},
        "26": {"class_type": "SaveGLB", "inputs": {"filename_prefix": ""}},
    }


def _sample_texture_workflow() -> dict:
    return {
        "5": {"class_type": "LoadImage", "inputs": {"image": ""}},
        "24": {"class_type": "KSampler", "inputs": {"seed": 0}},
        "26": {"class_type": "Load3DAdvanced", "inputs": {"model_file": ""}},
        "28": {"class_type": "UnwrapMesh", "inputs": {"resolution": 4096}},
        "29": {"class_type": "BakeTextureFromVoxel", "inputs": {"texture_size": 4096}},
        "32": {"class_type": "SaveGLB", "inputs": {"filename_prefix": ""}},
    }


class TestComfyUITrellisWorker:
    def _setup(self, tmp_path):
        wf_gen = tmp_path / "gen.json"
        wf_tex = tmp_path / "tex.json"
        _write_workflow(wf_gen, _sample_generate_workflow())
        _write_workflow(wf_tex, _sample_texture_workflow())

        output_dir = tmp_path / "comfyui_output"
        three_d = output_dir / "3D"
        three_d.mkdir(parents=True)

        mock_client = MagicMock()
        mock_client.upload_image.return_value = "uploaded.png"
        mock_client.run_workflow.return_value = None

        return mock_client, output_dir, wf_gen, wf_tex, three_d

    def _place_output_glb(self, three_d: Path, prefix: str) -> Path:
        glb = three_d / f"{prefix}_00001_.glb"
        glb.write_bytes(_make_minimal_glb())
        return glb

    def test_generate_uploads_image(self, tmp_path):
        from PIL import Image
        img = tmp_path / "img.png"
        Image.new("RGB", (64, 64)).save(str(img))

        mock_client, output_dir, wf_gen, wf_tex, three_d = self._setup(tmp_path)
        self._place_output_glb(three_d, "test_job")

        worker = ComfyUITrellisWorker(mock_client, output_dir, wf_gen, wf_tex)
        worker.generate_mesh(img, tmp_path / "dest", num_polys=5000, job_id="test_job", seed=7)
        # Uploads are job-scoped so different pipelines can't collide on
        # ComfyUI's shared /input directory.
        mock_client.upload_image.assert_called_once_with(
            img, server_name="test_job__img.png",
        )

    def test_generate_calls_run_workflow(self, tmp_path):
        from PIL import Image
        img = tmp_path / "img.png"
        Image.new("RGB", (64, 64)).save(str(img))

        mock_client, output_dir, wf_gen, wf_tex, three_d = self._setup(tmp_path)
        self._place_output_glb(three_d, "myjob")

        worker = ComfyUITrellisWorker(mock_client, output_dir, wf_gen, wf_tex)
        worker.generate_mesh(img, tmp_path / "dest", num_polys=8000, job_id="myjob", seed=7)
        mock_client.run_workflow.assert_called_once()

    def test_generate_injects_num_polys(self, tmp_path):
        from PIL import Image
        img = tmp_path / "img.png"
        Image.new("RGB", (64, 64)).save(str(img))

        mock_client, output_dir, wf_gen, wf_tex, three_d = self._setup(tmp_path)
        self._place_output_glb(three_d, "myjob")

        worker = ComfyUITrellisWorker(mock_client, output_dir, wf_gen, wf_tex)
        worker.generate_mesh(img, tmp_path / "dest", num_polys=3000, job_id="myjob", seed=7)

        submitted = mock_client.run_workflow.call_args[0][0]
        # Find DecimateMesh node
        decimate = next(
            v for v in submitted.values()
            if isinstance(v, dict) and v.get("class_type") == "DecimateMesh"
        )
        assert decimate["inputs"]["target_face_count"] == 3000

    def test_generate_saves_glb_to_dest_dir(self, tmp_path):
        from PIL import Image
        img = tmp_path / "img.png"
        Image.new("RGB", (64, 64)).save(str(img))

        mock_client, output_dir, wf_gen, wf_tex, three_d = self._setup(tmp_path)
        self._place_output_glb(three_d, "myjob")

        dest_dir = tmp_path / "dest"
        worker = ComfyUITrellisWorker(mock_client, output_dir, wf_gen, wf_tex)
        result = worker.generate_mesh(img, dest_dir, num_polys=8000, job_id="myjob", seed=7)
        assert result.parent == dest_dir
        assert result.exists()

    def test_generate_raises_after_max_retries_if_no_output(self, tmp_path):
        from PIL import Image
        img = tmp_path / "img.png"
        Image.new("RGB", (64, 64)).save(str(img))

        mock_client, output_dir, wf_gen, wf_tex, three_d = self._setup(tmp_path)
        # Do NOT place output GLB → worker should retry and fail

        worker = ComfyUITrellisWorker(mock_client, output_dir, wf_gen, wf_tex)
        with pytest.raises(RuntimeError, match="generate_mesh failed"):
            worker.generate_mesh(img, tmp_path / "dest", num_polys=8000, job_id="myjob", seed=7)

    def test_texture_injects_glb_path(self, tmp_path):
        from PIL import Image
        img = tmp_path / "img.png"
        Image.new("RGB", (64, 64)).save(str(img))
        mesh = tmp_path / "mesh.glb"
        mesh.write_bytes(_make_minimal_glb())

        mock_client, output_dir, wf_gen, wf_tex, three_d = self._setup(tmp_path)
        self._place_output_glb(three_d, "myjob_tex")

        worker = ComfyUITrellisWorker(mock_client, output_dir, wf_gen, wf_tex)
        worker.texture_mesh(img, mesh, tmp_path / "dest", job_id="myjob", seed=7)

        submitted = mock_client.run_workflow.call_args[0][0]
        load_mesh = next(
            v for v in submitted.values()
            if isinstance(v, dict) and v.get("class_type") == "Load3DAdvanced"
        )
        # GLB is uploaded via ComfyUI API with a job-scoped server name so
        # different pipelines can't collide on /input (every 3D pipeline
        # produces an `initial_mesh.glb` with an identical basename).
        mock_client.upload_image.assert_any_call(
            mesh, server_name=ANY,
        )
        assert load_mesh["inputs"]["model_file"] == "uploaded.png"

    @pytest.mark.parametrize("step", ["generate", "texture"])
    def test_seed_reaches_the_submitted_samplers(self, tmp_path, step):
        img = tmp_path / "img.png"
        img.write_bytes(b"png")
        mesh = tmp_path / "mesh.glb"
        mesh.write_bytes(b"mesh")
        mock_client, output_dir, wf_gen, wf_tex, three_d = self._setup(tmp_path)
        self._place_output_glb(three_d, "myjob_tex")

        worker = ComfyUITrellisWorker(mock_client, output_dir, wf_gen, wf_tex)
        if step == "generate":
            worker.generate_mesh(img, tmp_path / "dest", num_polys=8000, job_id="myjob", seed=1234)
        else:
            worker.texture_mesh(img, mesh, tmp_path / "dest", job_id="myjob", seed=1234)

        submitted = mock_client.run_workflow.call_args[0][0]
        seeds = [n["inputs"]["seed"] for n in submitted.values() if n["class_type"] == "KSampler"]
        assert seeds == [1234]

    def test_regenerated_mesh_is_loaded_under_a_new_name(self, tmp_path):
        # ComfyUI caches Load3DAdvanced by file name, not by content.
        img = tmp_path / "img.png"
        img.write_bytes(b"png")
        mesh = tmp_path / "initial_mesh.glb"
        mock_client, output_dir, wf_gen, wf_tex, three_d = self._setup(tmp_path)
        mock_client.upload_image.side_effect = lambda path, server_name: server_name
        self._place_output_glb(three_d, "myjob_tex")
        worker = ComfyUITrellisWorker(mock_client, output_dir, wf_gen, wf_tex)

        loaded = []
        for job_id, content in [("myjob", b"a"), ("myjob", b"b"), ("myjob", b"a")]:
            mesh.write_bytes(content)
            worker.texture_mesh(img, mesh, tmp_path / "dest", job_id=job_id, seed=7)
            submitted = mock_client.run_workflow.call_args[0][0]
            loaded.append(submitted["26"]["inputs"]["model_file"])

        assert loaded[0] != loaded[1]
        assert loaded[0] == loaded[2]
        assert all(n.startswith("myjob__") and n.endswith(".glb") for n in loaded)
