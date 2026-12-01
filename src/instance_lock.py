"""
One quickymesh server per host.

The server holds an exclusive OS lock on a file in the system temp directory
for as long as it runs.  The OS drops the lock when the process exits, even if
it crashes, so a stale file never blocks a restart.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import IO

LOCK_PATH = Path(tempfile.gettempdir()) / "quickymesh.lock"


class AlreadyRunning(RuntimeError):
    """Another quickymesh server on this host holds the lock."""


def acquire_instance_lock(path: Path | None = None) -> IO:
    """
    Take the host-wide server lock and return the open file that holds it.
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
            f"Another quickymesh server is already running on this host "
            f"(lock held on {path}). The host cannot run two; point every "
            f"client at the running server instead."
        ) from None
    return handle
