"""
docker/download_models.sh, run against a stand-in HuggingFace CLI.

huggingface_hub 1.0 ships only `hf`; earlier releases may ship only
`huggingface-cli`.  Trellis weights are not fetched on first use, so the script
has to work with either.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

_REPO = Path(__file__).parent.parent
_SCRIPT = _REPO / "docker" / "download_models.sh"

_BASH = shutil.which("bash")
# On Windows, System32's bash.exe is WSL, which cannot see these paths.
pytestmark = pytest.mark.skipif(
    _BASH is None or "system32" in _BASH.lower(),
    reason="needs a native bash",
)

# `<cli> download REPO FILE --local-dir DIR` stores FILE under DIR, keeping its
# repo sub-folders.
_FAKE_CLI = """#!/usr/bin/env bash
[ "$1" = download ] && [ "$4" = --local-dir ] || exit 2
mkdir -p "$(dirname "$5/$3")"
echo "$2" > "$5/$3"
"""

# Folders ComfyUI's loader nodes read, and the repo each file is published in.
_EXPECTED = {
    "diffusion_models/trellis_2_int8_convrot.safetensors": "Comfy-Org/TRELLIS.2",
    "vae/trellis_2_shape_vae_bf16.safetensors": "Comfy-Org/Pixal3D",
    "vae/trellis_2_texture_vae_bf16.safetensors": "Comfy-Org/Pixal3D",
    "clip_vision/dino_v3_L_naf_fp32.safetensors": "Comfy-Org/Pixal3D",
    "background_removal/birefnet.safetensors": "Comfy-Org/BiRefNet",
}


@pytest.mark.parametrize("cli", ["hf", "huggingface-cli"])
def test_trellis_weights_download_with_either_cli(tmp_path, cli):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    # A failing pip keeps the test offline if no CLI is recognised.
    for name, body in ((cli, _FAKE_CLI), ("pip", "#!/usr/bin/env bash\nexit 1\n")):
        path = bin_dir / name
        path.write_bytes(body.encode())
        path.chmod(0o755)

    models = tmp_path / "models"
    env = dict(
        os.environ,
        FAKEBIN=bin_dir.as_posix(),
        SCRIPT=_SCRIPT.as_posix(),
        TRELLIS_MODELS_DIR=models.as_posix(),
    )
    # Only the stand-ins and the core utilities are on PATH, so a CLI installed
    # on the host cannot be picked up.
    result = subprocess.run(
        [
            _BASH,
            "-c",
            'command -v cygpath >/dev/null && FAKEBIN="$(cygpath "$FAKEBIN")"\n'
            'mkdir -p "$FAKEBIN/core"\n'
            "for t in bash dirname mkdir mv; do\n"
            '  printf \'#!%s\\nexec "%s" "$@"\\n\' "$(command -v bash)" "$(command -v $t)"'
            ' > "$FAKEBIN/core/$t"; chmod +x "$FAKEBIN/core/$t"\n'
            "done\n"
            'BASH_BIN="$(command -v bash)"\n'
            'PATH="$FAKEBIN:$FAKEBIN/core" exec "$BASH_BIN" "$SCRIPT" trellis',
        ],
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    fetched = {rel: (models / rel).read_text().strip() for rel in _EXPECTED}
    assert fetched == _EXPECTED
