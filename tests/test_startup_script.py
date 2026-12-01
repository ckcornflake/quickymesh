"""
docker/comfyui-trellis/startup.sh, run against stand-in `python` and `curl`
commands: the API server must start only once ComfyUI answers.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

_REPO = Path(__file__).parent.parent
_STARTUP = _REPO / "docker" / "comfyui-trellis" / "startup.sh"

_BASH = shutil.which("bash")
# On Windows, System32's bash.exe is WSL, which cannot see these paths.
pytestmark = pytest.mark.skipif(
    _BASH is None or "system32" in _BASH.lower(),
    reason="needs a native bash",
)

# main.py = ComfyUI: becomes "ready" after COMFY_DELAY seconds, or exits.
_FAKE_PYTHON = """#!/usr/bin/env bash
case "$1" in
  main.py)
    echo "comfyui $*" >> "$LOG"
    [ -n "$COMFY_EXITS" ] && exit 3
    sleep "$COMFY_DELAY"
    touch "$READY"
    exec sleep 20 >/dev/null 2>&1
    ;;
  api_server.py)
    if [ -f "$READY" ]; then echo "api ready=yes" >> "$LOG"
    else echo "api ready=no" >> "$LOG"; fi
    ;;
esac
"""

_FAKE_CURL = """#!/usr/bin/env bash
[ -f "$READY" ]
"""


def _run(tmp_path: Path, **env_overrides) -> tuple[subprocess.CompletedProcess, list[str]]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, body in (("python", _FAKE_PYTHON), ("curl", _FAKE_CURL)):
        path = bin_dir / name
        path.write_bytes(body.encode())
        path.chmod(0o755)

    log = tmp_path / "log.txt"
    env = {k: v for k, v in os.environ.items() if not k.startswith("COMFYUI_")}
    env.update(
        FAKEBIN=bin_dir.as_posix(),
        SCRIPT=_STARTUP.as_posix(),
        LOG=log.as_posix(),
        READY=(tmp_path / "ready").as_posix(),
        COMFYUI_DIR=tmp_path.as_posix(),
        QUICKYMESH_DIR=tmp_path.as_posix(),
        COMFY_DELAY="3",
        COMFY_EXITS="",
    )
    env.update(env_overrides)
    result = subprocess.run(
        # Prepend inside bash: some Windows bash launchers reorder PATH.
        [_BASH, "-c", 'PATH="$(cd "$FAKEBIN" && pwd):$PATH" exec "$BASH" "$SCRIPT"'],
        env=env, capture_output=True, text=True,
        encoding="utf-8", errors="replace", timeout=60,
    )
    lines = log.read_text().splitlines() if log.exists() else []
    return result, lines


def test_script_has_unix_line_endings():
    assert b"\r\n" not in _STARTUP.read_bytes()


def test_api_server_waits_for_comfyui(tmp_path):
    result, log = _run(tmp_path)
    assert "api ready=yes" in log, result.stdout + result.stderr
    assert "api ready=no" not in log


def test_pinned_memory_disabled_by_default(tmp_path):
    _, log = _run(tmp_path, COMFY_DELAY="0")
    assert log[0].endswith("--port 8190 --disable-pinned-memory")


def test_extra_args_can_be_cleared(tmp_path):
    _, log = _run(tmp_path, COMFY_DELAY="0", COMFYUI_EXTRA_ARGS="")
    assert log[0].endswith("--port 8190")


def test_fails_if_comfyui_exits_during_startup(tmp_path):
    result, log = _run(tmp_path, COMFY_EXITS="1")
    assert result.returncode == 1
    assert not any(line.startswith("api") for line in log)


def test_fails_if_comfyui_never_becomes_ready(tmp_path):
    result, log = _run(tmp_path, COMFY_DELAY="20", COMFYUI_STARTUP_TIMEOUT="2")
    assert result.returncode == 1
    assert "not ready" in result.stdout
    assert not any(line.startswith("api") for line in log)
