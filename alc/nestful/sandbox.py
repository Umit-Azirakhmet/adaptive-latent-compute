"""Thread-safe, timeout-enforcing execution of NESTful tool functions.

Replaces the Task A ``SIGALRM`` timeout, which only works in the main thread (in a
worker thread every call failed with ``ValueError: signal only works in main thread``).

Each call runs in a persistent worker subprocess (:mod:`alc.nestful._tool_worker`)
checked out from a pool, so concurrent RL rollout threads never share a worker. A
call that exceeds ``timeout_s`` kills its worker (a fresh one is spawned on demand)
and raises :class:`ToolTimeout`. Tool modules are re-executed on every call (as upstream).
"""

from __future__ import annotations

import os
import pickle
import select
import struct
import subprocess
import sys
import threading
import time
from typing import Any, List, Optional, Sequence

from alc.paths import REPO_ROOT


class ToolTimeout(TimeoutError):
    pass


class ToolCrash(RuntimeError):
    pass


class ToolError(RuntimeError):
    """The tool raised; message is ``"Type: message"`` from inside the worker."""


class _Worker:
    def __init__(self) -> None:
        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
        self.proc = subprocess.Popen(
            [sys.executable, "-u", "-m", "alc.nestful._tool_worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=env,
            cwd=str(REPO_ROOT),
        )

    def alive(self) -> bool:
        return self.proc.poll() is None

    def kill(self) -> None:
        try:
            self.proc.kill()
            self.proc.wait(timeout=5)
        except Exception:
            pass

    def _read(self, n: int, deadline: float) -> bytes:
        out = b""
        fd = self.proc.stdout.fileno()
        while len(out) < n:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ToolTimeout("Time limit exceeded!")
            ready, _, _ = select.select([fd], [], [], remaining)
            if not ready:
                raise ToolTimeout("Time limit exceeded!")
            chunk = os.read(fd, n - len(out))
            if not chunk:
                raise ToolCrash("tool worker exited")
            out += chunk
        return out

    def call(self, path: str, mod_name: str, func_name: str, args: Sequence[Any], timeout_s: float) -> Any:
        payload = pickle.dumps((path, mod_name, func_name, list(args)))
        try:
            self.proc.stdin.write(struct.pack(">Q", len(payload)) + payload)
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError) as e:
            raise ToolCrash(f"tool worker unavailable: {e}") from e
        deadline = time.monotonic() + timeout_s
        (n,) = struct.unpack(">Q", self._read(8, deadline))
        status, value = pickle.loads(self._read(n, deadline))
        if status == "err":
            raise ToolError(value)
        return value


class ToolSandbox:
    """Pool of tool workers; safe to call from many threads at once."""

    def __init__(self, max_idle: int = 8) -> None:
        self._idle: List[_Worker] = []
        self._lock = threading.Lock()
        self.max_idle = max_idle

    def _acquire(self) -> _Worker:
        with self._lock:
            while self._idle:
                w = self._idle.pop()
                if w.alive():
                    return w
        return _Worker()

    def _release(self, w: _Worker) -> None:
        with self._lock:
            if w.alive() and len(self._idle) < self.max_idle:
                self._idle.append(w)
                return
        w.kill()

    def call(self, path: str, mod_name: str, func_name: str, args: Sequence[Any], timeout_s: float = 10.0) -> Any:
        w = self._acquire()
        try:
            value = w.call(path, mod_name, func_name, args, timeout_s)
        except (ToolTimeout, ToolCrash):
            w.kill()
            raise
        except ToolError:
            self._release(w)
            raise
        self._release(w)
        return value

    def close(self) -> None:
        with self._lock:
            workers, self._idle = self._idle, []
        for w in workers:
            w.kill()


_DEFAULT: Optional[ToolSandbox] = None
_DEFAULT_LOCK = threading.Lock()


def default_sandbox() -> ToolSandbox:
    global _DEFAULT
    with _DEFAULT_LOCK:
        if _DEFAULT is None:
            _DEFAULT = ToolSandbox()
            import atexit

            atexit.register(_DEFAULT.close)
        return _DEFAULT
