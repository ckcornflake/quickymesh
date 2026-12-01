#!/bin/bash
# startup.sh — Start ComfyUI and the quickymesh API server in the same container.
#
# ComfyUI runs in the background on :8190.
# quickymesh API server runs in the background on :8000.  It is started only
# once ComfyUI answers, so queued tasks do not fail at boot.
# If either process exits, both are stopped and the container exits.
#
# Optional environment variables:
#   COMFYUI_EXTRA_ARGS       extra ComfyUI launch flags
#                            (default: --disable-pinned-memory)
#   COMFYUI_STARTUP_TIMEOUT  seconds to wait for ComfyUI (default: 600)

set -e

COMFYUI_DIR="${COMFYUI_DIR:-/app}"
QUICKYMESH_DIR="${QUICKYMESH_DIR:-/quickymesh}"
# Unset means the default; set-but-empty means no extra flags.
COMFYUI_EXTRA_ARGS="${COMFYUI_EXTRA_ARGS---disable-pinned-memory}"
COMFYUI_STARTUP_TIMEOUT="${COMFYUI_STARTUP_TIMEOUT:-600}"

# ---- signal handler ----------------------------------------------------------
# Forward SIGTERM/SIGINT to both children so they can shut down gracefully.
_shutdown() {
    echo "[startup] Received shutdown signal. Stopping children..."
    [ -n "$COMFYUI_PID" ] && kill "$COMFYUI_PID" 2>/dev/null || true
    [ -n "$QM_PID"      ] && kill "$QM_PID"      2>/dev/null || true
    wait
    exit 0
}
trap _shutdown SIGTERM SIGINT

# ---- ComfyUI -----------------------------------------------------------------
echo "[startup] Starting ComfyUI on :8190 ${COMFYUI_EXTRA_ARGS} ..."
cd "$COMFYUI_DIR"
# shellcheck disable=SC2086  # word splitting of the extra flags is intended
python main.py --listen 0.0.0.0 --port 8190 $COMFYUI_EXTRA_ARGS &
COMFYUI_PID=$!

# ---- wait for ComfyUI --------------------------------------------------------
echo "[startup] Waiting for ComfyUI to accept connections ..."
SECONDS=0
until curl -sf -o /dev/null --max-time 5 http://localhost:8190/system_stats; do
    if ! kill -0 "$COMFYUI_PID" 2>/dev/null; then
        echo "[startup] ComfyUI exited during startup."
        exit 1
    fi
    if [ "$SECONDS" -ge "$COMFYUI_STARTUP_TIMEOUT" ]; then
        echo "[startup] ComfyUI not ready after ${COMFYUI_STARTUP_TIMEOUT}s. Giving up."
        kill "$COMFYUI_PID" 2>/dev/null || true
        exit 1
    fi
    sleep 2
done
echo "[startup] ComfyUI is ready (after ${SECONDS}s)."

# ---- quickymesh API server ---------------------------------------------------
echo "[startup] Starting quickymesh API server on :8000 ..."
cd "$QUICKYMESH_DIR"
python api_server.py --host 0.0.0.0 --port 8000 &
QM_PID=$!

echo "[startup] Both services started."
echo "[startup]   ComfyUI      PID=$COMFYUI_PID  →  http://localhost:8190"
echo "[startup]   quickymesh   PID=$QM_PID        →  http://localhost:8000"

# ---- wait for either child to exit -------------------------------------------
# bash 5+ (Ubuntu 24.04 ships bash 5.2): wait -n exits when any child exits.
wait -n "$COMFYUI_PID" "$QM_PID"
EXIT_CODE=$?

echo "[startup] A child process exited (code=$EXIT_CODE). Stopping all..."
kill "$COMFYUI_PID" "$QM_PID" 2>/dev/null || true
wait
exit $EXIT_CODE
