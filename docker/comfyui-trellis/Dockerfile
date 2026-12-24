# quickymesh runtime image
#
# Contains:
#   - ComfyUI (native TRELLIS.2)       (port 8190)
#   - quickymesh FastAPI server         (port 8000)
#   - Blender 4.3.2                    (headless, for screenshots + mesh cleanup)
#
# Build context: repo root  (set in docker-compose.yml)
# Dockerfile location: docker/comfyui-trellis/Dockerfile
#
# Base: CUDA 13.0 runtime on Ubuntu 24.04 (Python 3.12)

FROM nvidia/cuda:13.0.2-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PIP_NO_CACHE_DIR=1
# Ubuntu 24.04 marks system Python as externally managed — this flag lets pip install anyway.
ENV PIP_BREAK_SYSTEM_PACKAGES=1
ENV PATH="/home/comfy/.local/bin:${PATH}"

# System dependencies
# build-essential + cmake compile any pip package that has no prebuilt wheel
# libx11-6 + libxi6 + libxxf86vm1 etc. needed for Blender headless rendering
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    python-is-python3 \
    python3-dev \
    build-essential \
    cmake \
    git \
    git-lfs \
    wget \
    curl \
    xz-utils \
    ffmpeg \
    ca-certificates \
    libgl1 \
    libopengl0 \
    libglib2.0-0 \
    libegl1 \
    libsm6 \
    libxrender1 \
    libxext6 \
    libx11-6 \
    libxi6 \
    libxxf86vm1 \
    libxfixes3 \
    libxkbcommon0 \
    && rm -rf /var/lib/apt/lists/*

# ---- Blender 4.3.2 (headless) -----------------------------------------------
# Installed as root into /opt/blender before switching to the comfy user.
# Fetched from a mirror because download.blender.org can answer wget with HTTP 403;
# the pinned SHA-256 fails the build if the archive ever differs.
RUN wget -q -O /tmp/blender.tar.xz \
        "https://mirror.clarkson.edu/blender/release/Blender4.3/blender-4.3.2-linux-x64.tar.xz" && \
    echo "4da1c956673c0485e63054e563ee69198cc8f80d8157dd7592dffc8a6a5592e6  /tmp/blender.tar.xz" | sha256sum -c - && \
    mkdir -p /opt/blender && \
    tar -xf /tmp/blender.tar.xz -C /opt/blender && \
    rm /tmp/blender.tar.xz

# Run as non-root (avoids permission headaches with mounted volumes)
RUN useradd -m -s /bin/bash comfy
USER comfy
WORKDIR /app

# ---- PyTorch ---
RUN pip uninstall torch torchvision torchaudio
RUN pip install --upgrade pip && \
    pip install torch==2.9.1+cu130 torchvision==0.24.1+cu130 torchaudio==2.9.1+cu130 \
        --index-url https://download.pytorch.org/whl/cu130

# ---- Core Python dependencies (ComfyUI + quickymesh + ControlNet aux) ---
RUN pip install \
    pillow \
    imageio \
    imageio-ffmpeg \
    tqdm \
    easydict \
    opencv-python-headless \
    trimesh \
    "transformers==4.57.1" \
    zstandard \
    kornia \
    timm \
    scipy \
    onnxruntime-gpu \
    requests \
    plyfile

# ---- quickymesh API server dependencies ---
# Pillow, requests, trimesh, numpy already installed above.
RUN pip install \
    "pydantic>=2.7.0" \
    "python-dotenv>=1.0.0" \
    "PyYAML>=6.0" \
    "fastapi>=0.115.0" \
    "uvicorn[standard]>=0.30.0" \
    "sse-starlette>=2.1.0" \
    "python-multipart>=0.0.9" \
    "httpx>=0.27.0" \
    "google-genai>=1.10.0" \
    "python-json-logger>=3.2.0"

# ---- ComfyUI (pinned release with native core TRELLIS.2, pure PyTorch) ---
RUN git clone --depth 1 --branch v0.50.0 https://github.com/comfyanonymous/ComfyUI.git . && \
    pip install -r requirements.txt

# ---- Install ControlNet Auxiliary Preprocessors ---
RUN git clone --depth 1 https://github.com/Fannovel16/comfyui_controlnet_aux.git \
    /app/custom_nodes/comfyui_controlnet_aux

# Install requirements
RUN pip install --no-cache-dir -r /app/custom_nodes/comfyui_controlnet_aux/requirements.txt

# Re-pin torchvision — requirements.txt installs above can override it with a CPU-only build
RUN pip install --force-reinstall torchvision==0.24.1+cu130 \
    --index-url https://download.pytorch.org/whl/cu130

# Create placeholder dirs so ComfyUI starts cleanly even without volume mounts
RUN mkdir -p models output input

# ---- quickymesh source code --------------------------------------------------
# Build context is the repo root — copy source and config files.
COPY --chown=comfy:comfy src /quickymesh/src
COPY --chown=comfy:comfy api_server.py /quickymesh/api_server.py
COPY --chown=comfy:comfy main.py /quickymesh/main.py
COPY --chown=comfy:comfy defaults.yaml /quickymesh/defaults.yaml
COPY --chown=comfy:comfy comfyui_workflows /quickymesh/comfyui_workflows
COPY --chown=comfy:comfy blender_scripts /quickymesh/blender_scripts

# Persistent data directories (overridden by volume mounts at runtime)
RUN mkdir -p /quickymesh/pipeline_root /quickymesh/logs

# ---- Startup script ----------------------------------------------------------
COPY --chown=comfy:comfy docker/comfyui-trellis/startup.sh /startup.sh
RUN chmod +x /startup.sh

# ---- Runtime environment variables ------------------------------------------
# These are defaults; all can be overridden via docker-compose environment:.
ENV BLENDER_PATH=/opt/blender/blender-4.3.2-linux-x64/blender
ENV COMFYUI_URL=http://localhost:8190
ENV COMFYUI_OUTPUT_DIR=/app/output
ENV OUTPUT_ROOT=/quickymesh/pipeline_root

EXPOSE 8190 8000

CMD ["/startup.sh"]
