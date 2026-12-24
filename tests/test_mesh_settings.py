"""
Ship-class mesh budgets and symmetry defaults, from the shipped defaults.yaml
through the agent, the API and the texturing workflow.
"""
from __future__ import annotations

import json
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from src.agent.pipeline_agent import PipelineAgent
from src.api.app import create_app
from src.broker import Broker
from src.config import Config
from src.mesh_pipeline import run_mesh_texturing
from src.mesh_settings import resolve_mesh_settings
from src.state import Pipeline3DStatus, SymmetryAxis
from src.vram_arbiter import VRAMArbiter
from src.workers.concept_art import MockConceptArtWorker
from src.workers.screenshot import MockScreenshotWorker
from src.workers.trellis import MockTrellisWorker, _inject_texture_params

# (class, polygons, texture size)
_BUDGETS = [
    ("fighter", 1500, 1024, False),
    ("destroyer", 5000, 2048, True),
    ("capital", 9000, 2048, True),
]


@pytest.fixture
def cfg(tmp_path, monkeypatch) -> Config:
    """The repo's real defaults.yaml, writing output under tmp_path."""
    monkeypatch.setenv("OUTPUT_ROOT", str(tmp_path / "output"))
    monkeypatch.delenv("NUM_POLYS", raising=False)
    return Config(env_path=tmp_path / ".env")


@pytest.fixture
def agent(cfg):
    cfg.output_root.mkdir(parents=True, exist_ok=True)
    broker = Broker(cfg.output_root / "tasks.db")
    yield PipelineAgent(
        broker=broker,
        arbiter=VRAMArbiter(),
        cfg=cfg,
        concept_worker=MockConceptArtWorker(),
        trellis_worker=MockTrellisWorker(),
        screenshot_worker=MockScreenshotWorker(),
    )
    broker.close()


@pytest.fixture
def api(agent, cfg):
    app = create_app(
        agent=agent,
        cfg=cfg,
        concept_worker=MockConceptArtWorker(),
        restyle_worker=None,
        users_file=None,
    )
    from src.api.auth import set_auth_enabled

    set_auth_enabled(False)
    with TestClient(app) as client:
        yield client


class TestResolveMeshSettings:
    @pytest.mark.parametrize("ship_class,polys,texture,symmetrize", _BUDGETS)
    def test_class_budget_and_symmetry_defaults(
        self, cfg, ship_class, polys, texture, symmetrize,
    ):
        settings = resolve_mesh_settings(cfg, ship_class=ship_class)
        assert settings["ship_class"] == ship_class
        assert settings["num_polys"] == polys
        assert settings["texture_size"] == texture
        assert settings["symmetrize"] is symmetrize
        if symmetrize:
            assert settings["symmetry_axis"] == "hull"

    def test_fighter_takes_an_explicit_axis(self, cfg):
        settings = resolve_mesh_settings(
            cfg, ship_class="fighter", symmetrize=True, symmetry_axis="y-",
        )
        assert (settings["symmetrize"], settings["symmetry_axis"]) == (True, "y-")

    def test_no_class_keeps_previous_defaults(self, cfg):
        assert resolve_mesh_settings(cfg) == {
            "ship_class": None,
            "num_polys": 8000,
            "texture_size": None,
            "symmetrize": False,
            "symmetry_axis": "x-",
        }

    def test_explicit_values_beat_class_defaults(self, cfg):
        settings = resolve_mesh_settings(
            cfg, ship_class="fighter", num_polys=2000,
            symmetrize=False, symmetry_axis="y+",
        )
        assert settings["num_polys"] == 2000
        assert settings["symmetrize"] is False
        assert settings["symmetry_axis"] == "y+"
        assert settings["texture_size"] == 1024

    def test_unknown_class_rejected(self, cfg):
        with pytest.raises(ValueError, match="Unknown ship class"):
            resolve_mesh_settings(cfg, ship_class="frigate")


class TestAgentSpawns3D:
    def test_3d_inherits_the_2d_ship_settings(self, agent):
        agent.start_pipeline(
            "hull", "a hull", ship_class="destroyer", num_polys=6000, symmetrize=False,
        )
        state = agent.start_3d_pipeline("hull_1_0", "img.png", source_2d_pipeline="hull")
        assert state.ship_class == "destroyer"
        assert state.num_polys == 6000
        assert state.texture_size == 2048
        assert state.symmetrize is False

    def test_choosing_another_class_uses_that_budget(self, agent):
        agent.start_pipeline("hull", "a hull", ship_class="destroyer", num_polys=6000)
        state = agent.start_3d_pipeline(
            "hull_1_0", "img.png", source_2d_pipeline="hull", ship_class="fighter",
        )
        assert (state.num_polys, state.texture_size) == (1500, 1024)

    def test_classless_2d_settings_are_not_inherited(self, agent):
        agent.start_pipeline("thing", "a thing", num_polys=3000, symmetrize=True)
        state = agent.start_3d_pipeline("thing_1_0", "img.png", source_2d_pipeline="thing")
        assert state.num_polys == 8000
        assert state.symmetrize is False


class TestApi:
    def test_ship_class_applies_budget_and_symmetry(self, api):
        resp = api.post("/api/v1/pipelines", json={
            "name": "hull", "description": "d", "ship_class": "capital",
        })
        assert resp.status_code == 201
        body = resp.json()
        assert body["num_polys"] == 9000
        assert body["texture_size"] == 2048
        assert body["symmetrize"] is True
        assert body["symmetry_axis"] == SymmetryAxis.HULL.value

    def test_3d_upload_accepts_ship_class(self, api):
        resp = api.post(
            "/api/v1/3d-pipelines/from-upload",
            params={"name": "f", "ship_class": "fighter"},
            files={"image": ("a.png", b"png", "image/png")},
        )
        assert resp.status_code == 201
        assert resp.json()["num_polys"] == 1500
        assert resp.json()["symmetrize"] is False

    def test_2d_upload_accepts_ship_class(self, api):
        resp = api.post(
            "/api/v1/pipelines/from-upload",
            data={"name": "u", "description": "d", "ship_class": "destroyer"},
            files={"image": ("a.png", b"png", "image/png")},
        )
        assert resp.status_code == 201
        assert resp.json()["texture_size"] == 2048
        assert resp.json()["symmetrize"] is True

    def test_unknown_ship_class_is_422(self, api):
        resp = api.post("/api/v1/pipelines", json={
            "name": "bad", "description": "d", "ship_class": "frigate",
        })
        assert resp.status_code == 422

    def test_config_exposes_budgets(self, api):
        classes = api.get("/api/v1/config").json()["ship_classes"]
        assert classes["fighter"]["num_polys"] == 1500


class TestTextureSize:
    def test_texturing_passes_the_state_texture_size(self, agent, cfg, tmp_path):
        state = agent.start_3d_pipeline("u_f", "img.png", ship_class="fighter")
        state.status = Pipeline3DStatus.MESH_DONE
        state.mesh_path = "mesh.glb"
        state.generation_seed = 1
        worker = MockTrellisWorker()
        run_mesh_texturing(state, worker, tmp_path, cfg)
        assert worker.texture_calls[0]["texture_size"] == 1024

    @pytest.mark.parametrize("texture_size,expected", [(1024, 1024), (None, 4096)])
    def test_injected_into_shipped_workflow(self, cfg, texture_size, expected):
        workflow = json.loads(cfg.workflow_texture.read_text(encoding="utf-8"))
        result = _inject_texture_params(
            workflow, image_name="i.png", glb_path="m.glb", seed=1,
            filename_prefix="j", texture_size=texture_size,
        )
        node = next(
            n for n in result.values()
            if isinstance(n, dict) and n.get("class_type") == "BakeTextureFromVoxel"
        )
        assert node["inputs"]["texture_size"] == expected


class TestCli:
    def _cfg(self, cfg):
        return {"num_polys_default": 8000, "ship_classes": cfg.ship_classes}

    def _ask(self, cfg, answers):
        from src.cli.main import _ask_mesh_settings
        from src.prompt_interface.mock import MockPromptInterface

        ui = MockPromptInterface(answers)
        return _ask_mesh_settings(ui, self._cfg(cfg)), ui

    def test_blank_answers_defer_to_class_defaults(self, cfg):
        settings, _ = self._ask(cfg, ["destroyer", "", ""])
        assert settings == {
            "ship_class": "destroyer", "num_polys": None,
            "symmetrize": None, "symmetry_axis": None,
        }

    def test_symmetry_can_be_turned_off_for_a_class(self, cfg):
        settings, _ = self._ask(cfg, ["fighter", "", "off"])
        assert settings["symmetrize"] is False

    def test_no_class_leaves_symmetry_off(self, cfg):
        settings, _ = self._ask(cfg, ["", "", ""])
        assert settings == {
            "num_polys": None, "symmetrize": False, "symmetry_axis": "x-",
        }

    def test_client_omits_unchosen_settings(self):
        from src.cli.client import QuickymeshClient

        client = QuickymeshClient.__new__(QuickymeshClient)
        client._request = MagicMock()
        client.create_pipeline("p", "d", ship_class="fighter")
        payload = client._request.call_args.kwargs["json"]
        assert payload["ship_class"] == "fighter"
        assert "symmetrize" not in payload
        assert "symmetry_axis" not in payload
