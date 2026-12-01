"""
`python api_server.py` must run exactly one set of workers, and only one
server may run per host.
"""
from __future__ import annotations

import json
import runpy
import socket
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
import uvicorn
from fastapi import FastAPI

import src.api.auth
import src.instance_lock
import src.logging_config
from src.agent.pipeline_agent import PipelineAgent
from src.instance_lock import (
    AlreadyRunning,
    acquire_instance_lock,
    quickymesh_answering,
)

_REPO = Path(__file__).parent.parent
_SERVER = _REPO / "api_server.py"


@pytest.fixture
def server(tmp_path, monkeypatch):
    """Run api_server.py as __main__ with workers and uvicorn stubbed out."""
    monkeypatch.setenv("OUTPUT_ROOT", str(tmp_path / "out"))
    monkeypatch.setenv("COMFYUI_OUTPUT_DIR", str(tmp_path / "comfy"))
    monkeypatch.delenv("API_KEY", raising=False)
    monkeypatch.delenv("QUICKYMESH_AUTH_FILE", raising=False)
    monkeypatch.setattr(src.logging_config, "configure_logging", lambda *a, **k: None)
    monkeypatch.setattr(src.api.auth, "_auth_enabled", False, raising=False)
    monkeypatch.setattr(src.instance_lock, "LOCK_PATH", tmp_path / "quickymesh.lock")
    probed: list = []
    monkeypatch.setattr(
        src.instance_lock, "quickymesh_answering",
        lambda port: probed.append(port) or port in run.answering,
    )

    started: list = []
    served: list = []
    monkeypatch.setattr(PipelineAgent, "start_workers", lambda self: started.append(self))
    monkeypatch.setattr(uvicorn, "run", lambda app, **kwargs: served.append(app))

    def run(*args: str):
        monkeypatch.setattr(sys, "argv", ["api_server.py", *args])
        runpy.run_path(str(_SERVER), run_name="__main__")

    run.answering = set()
    run.probed = probed
    run.started = started
    run.served = served
    run.lock_path = tmp_path / "quickymesh.lock"
    return run


def test_main_serves_the_app_it_already_built(server):
    server()
    assert len(server.started) == 1
    # An app object, so uvicorn has nothing to import (and build) a second time.
    assert len(server.served) == 1 and isinstance(server.served[0], FastAPI)
    assert server.served[0].state.agent is server.started[0]


def test_reload_is_refused_before_any_workers_start(server):
    with pytest.raises(SystemExit, match=r"uvicorn api_server:app --reload"):
        server("--reload")
    assert server.started == [] and server.served == []


def test_second_server_is_refused_before_any_workers_start(server):
    held = acquire_instance_lock(server.lock_path)
    try:
        with pytest.raises(SystemExit, match="already running"):
            server()
    finally:
        held.close()
    assert server.started == [] and server.served == []


@pytest.mark.parametrize("args,answering", [
    ((), 8000),                      # e.g. the Docker container's published port
    (("--port", "8001"), 8001),
    (("--port", "8001"), 8000),
])
def test_server_answering_on_a_probed_port_is_refused(server, args, answering):
    server.answering = {answering}
    with pytest.raises(SystemExit, match=f"already answering on port {answering}"):
        server(*args)
    assert server.started == [] and server.served == []


def test_probes_the_default_and_the_configured_port(server):
    server("--port", "8001")
    assert sorted(server.probed) == [8000, 8001]
    assert len(server.started) == 1


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _serve_openapi(title: str):
    body = json.dumps({"openapi": "3.1.0", "info": {"title": title}}).encode()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200 if self.path == "/openapi.json" else 404)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


class TestPortProbe:
    def test_running_quickymesh_api_is_found(self):
        # The title FastAPI publishes for quickymesh (src/api/app.py).
        httpd = _serve_openapi("quickymesh API")
        try:
            assert quickymesh_answering(httpd.server_address[1])
        finally:
            httpd.shutdown()

    def test_some_other_service_is_not_quickymesh(self):
        httpd = _serve_openapi("Some Other API")
        try:
            assert not quickymesh_answering(httpd.server_address[1])
        finally:
            httpd.shutdown()

    def test_closed_port_is_not_quickymesh(self):
        assert not quickymesh_answering(_free_port())


class TestInstanceLock:
    _TRY_LOCK = (
        "import sys; from src.instance_lock import AlreadyRunning, acquire_instance_lock\n"
        "try:\n    acquire_instance_lock(sys.argv[1])\nexcept AlreadyRunning:\n    sys.exit(3)\n"
    )

    def _other_process(self, path: Path) -> int:
        return subprocess.run(
            [sys.executable, "-c", self._TRY_LOCK, str(path)], cwd=_REPO,
        ).returncode

    def test_another_process_cannot_take_a_held_lock(self, tmp_path):
        path = tmp_path / "quickymesh.lock"
        held = acquire_instance_lock(path)
        try:
            assert self._other_process(path) == 3
        finally:
            held.close()

    def test_lock_is_free_once_the_holder_lets_go(self, tmp_path):
        path = tmp_path / "quickymesh.lock"
        acquire_instance_lock(path).close()
        assert self._other_process(path) == 0
        acquire_instance_lock(path).close()

    def test_a_stale_lock_file_does_not_block(self, tmp_path):
        path = tmp_path / "quickymesh.lock"
        path.write_text("left behind by a crashed server")
        acquire_instance_lock(path).close()

    def test_same_process_cannot_take_it_twice(self, tmp_path):
        path = tmp_path / "quickymesh.lock"
        held = acquire_instance_lock(path)
        try:
            with pytest.raises(AlreadyRunning):
                acquire_instance_lock(path)
        finally:
            held.close()
