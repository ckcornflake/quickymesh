"""
One quickymesh server at a time.

Two checks run before any workers start:

* An exclusive OS lock on a file at a fixed path (``LOCK_PATH``).  It stops a
  second server under the same OS, whatever its temp dir, checkout or port.
  The OS drops the lock when the process exits, even if it crashes, so a stale
  file never blocks a restart.  A server in a Docker container or under WSL has
  its own filesystem and does not see this lock.
* A probe of the local API ports.  It catches a server the lock cannot see,
  such as the Docker container publishing port 8000 to the host.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import IO

import requests

LOCK_PATH = Path(
    "C:/ProgramData/quickymesh.lock" if os.name == "nt" else "/tmp/quickymesh.lock"
)
DEFAULT_PORT = 8000
_API_TITLE = "quickymesh API"


class AlreadyRunning(RuntimeError):
    """Another quickymesh server is already running."""


def acquire_instance_lock(path: Path | None = None) -> IO:
    """
    Take the server lock and return the open file that holds it.
    Keep the file open for the life of the process.
    """
    path = Path(path or LOCK_PATH)
    handle = open(path, "a+")
    try:
        if os.name == "nt":
            import msvcrt
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        raise AlreadyRunning(
            f"Another quickymesh server is already running (lock held on "
            f"{path}). The host cannot run two; point every client at the "
            f"running server instead."
        ) from None
    return handle


def quickymesh_answering(port: int) -> bool:
    """True if a quickymesh API answers on localhost:`port`."""
    try:
        response = requests.get(f"http://127.0.0.1:{port}/openapi.json", timeout=2)
        return response.json()["info"]["title"] == _API_TITLE
    except (requests.RequestException, ValueError, KeyError, TypeError):
        return False


def refuse_if_running(ports) -> None:
    """Raise AlreadyRunning if a quickymesh API answers on any of `ports`."""
    for port in sorted(set(ports)):
        if quickymesh_answering(port):
            raise AlreadyRunning(
                f"A quickymesh server is already answering on port {port}. "
                f"The host cannot run two; point every client at it instead."
            )
