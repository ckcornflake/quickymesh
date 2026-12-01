"""
`python api_server.py` must run exactly one set of workers.
"""
from __future__ import annotations

import runpy
import sys
from pathlib import Path

import uvicorn
from fastapi import FastAPI

import src.api.auth
import src.logging_config
from src.agent.pipeline_agent import PipelineAgent

_SERVER = Path(__file__).parent.parent / "api_server.py"


def test_main_serves_the_app_it_already_built(tmp_path, monkeypatch):
    monkeypatch.setenv("OUTPUT_ROOT", str(tmp_path / "out"))
    monkeypatch.setenv("COMFYUI_OUTPUT_DIR", str(tmp_path / "comfy"))
    monkeypatch.delenv("API_KEY", raising=False)
    monkeypatch.delenv("QUICKYMESH_AUTH_FILE", raising=False)
    monkeypatch.setattr(sys, "argv", ["api_server.py"])
    monkeypatch.setattr(src.logging_config, "configure_logging", lambda *a, **k: None)
    monkeypatch.setattr(src.api.auth, "_auth_enabled", False, raising=False)

    started: list = []
    served: list = []
    monkeypatch.setattr(PipelineAgent, "start_workers", lambda self: started.append(self))
    monkeypatch.setattr(uvicorn, "run", lambda app, **kwargs: served.append(app))

    runpy.run_path(str(_SERVER), run_name="__main__")

    assert len(started) == 1
    # An app object, so uvicorn has nothing to import (and build) a second time.
    assert len(served) == 1 and isinstance(served[0], FastAPI)
    assert served[0].state.agent is started[0]
