"""Run a generator in its own Python interpreter and talk to it.

Some generators need an environment that cannot share a process with this
package, for example an older Python with pinned packages. Their wrapper starts a
small worker script with that interpreter once, keeps it running while variants
are generated and closes it afterwards, so the model is loaded only once.

Worker protocol, one line per message:

* The wrapper writes one JSON object per line to the worker's stdin.
* The worker answers each request with one line ``REPLY_PREFIX + json``. Every
  other line it prints is log output and kept for error messages.
* After loading, the worker sends ``{"status": "ready", ...}`` without a request.
* A request ``{"command": ...}`` is answered with ``{"status": "ok", ...}`` or
  ``{"status": "error", "message": ...}``.
* ``{"command": "quit"}`` ends the worker.

Arrays are exchanged through files that the wrapper names in its requests.
"""

from __future__ import annotations

import json
import os
import queue
import subprocess
import threading
from collections import deque
from collections.abc import Mapping, Sequence
from typing import Any

REPLY_PREFIX = "[worker] "


class ExternalProcessError(RuntimeError):
    """The worker reported an error, ended or did not answer in time."""


class ExternalProcess:
    """A worker script running in another interpreter, started on first use."""

    def __init__(
        self,
        command: Sequence[str],
        *,
        cwd: str | os.PathLike | None = None,
        env: Mapping[str, str] | None = None,
        name: str = "worker",
        start_timeout: float | None = None,
        request_timeout: float | None = None,
        log_lines: int = 40,
    ) -> None:
        self.command = [os.fspath(part) for part in command]
        self.cwd = cwd
        self.env = None if env is None else {**os.environ, **env}
        self.name = name
        self.start_timeout = start_timeout
        self.request_timeout = request_timeout
        self.ready_info: dict[str, Any] | None = None
        self._log: deque[str] = deque(maxlen=log_lines)
        self._process: subprocess.Popen | None = None
        self._lines: queue.Queue[str | None] | None = None

    @property
    def running(self) -> bool:
        return self._process is not None and self._process.poll() is None

    def start(self) -> dict[str, Any]:
        """Start the worker if needed and return what it reported when ready."""
        if self.running:
            return self.ready_info or {}
        self.close()
        self._log.clear()
        self._process = subprocess.Popen(
            self.command,
            cwd=self.cwd,
            env=self.env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        self._lines = queue.Queue()
        threading.Thread(
            target=_read_lines,
            args=(self._process.stdout, self._lines),
            daemon=True,
        ).start()
        reply = self._reply(self.start_timeout, "start")
        if reply.get("status") != "ready":
            self._fail(f"sent {reply!r} instead of ready")
        self.ready_info = reply
        return reply

    def request(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Send one request, starting the worker first if it is not running."""
        self.start()
        try:
            self._process.stdin.write(json.dumps(dict(payload)) + "\n")
            self._process.stdin.flush()
        except (BrokenPipeError, OSError):
            self._fail("ended before the request could be sent")
        reply = self._reply(self.request_timeout, "answer")
        if reply.get("status") == "error":
            raise ExternalProcessError(
                f"{self.name} failed: {reply.get('message', reply)}"
                + self._log_tail()
            )
        if reply.get("status") != "ok":
            self._fail(f"sent an unexpected reply {reply!r}")
        return reply

    def close(self, timeout: float = 30.0) -> None:
        """Ask the worker to quit and wait for it; kill it if it does not."""
        process, self._process = self._process, None
        if process is None:
            return
        if process.poll() is None:
            try:
                process.stdin.write(json.dumps({"command": "quit"}) + "\n")
                process.stdin.flush()
            except (BrokenPipeError, OSError):
                pass
            try:
                process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        for stream in (process.stdin, process.stdout):
            if stream is not None:
                try:
                    stream.close()
                except (BrokenPipeError, OSError):
                    pass  # A worker that just died cannot take the buffered quit.

    def __enter__(self) -> "ExternalProcess":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def _reply(self, timeout: float | None, waiting_for: str) -> dict[str, Any]:
        while True:
            try:
                line = self._lines.get(timeout=timeout)
            except queue.Empty:
                self.close(timeout=0)
                raise ExternalProcessError(
                    f"{self.name} did not {waiting_for} within {timeout} s."
                    + self._log_tail()
                ) from None
            if line is None:
                self._fail("ended unexpectedly")
            if line.startswith(REPLY_PREFIX):
                try:
                    return json.loads(line[len(REPLY_PREFIX):])
                except json.JSONDecodeError:
                    self._fail(f"sent an unreadable reply {line!r}")
            self._log.append(line)

    def _fail(self, problem: str):
        self.close(timeout=0)
        raise ExternalProcessError(f"{self.name} {problem}." + self._log_tail())

    def _log_tail(self) -> str:
        if not self._log:
            return ""
        return "\nLast output:\n" + "\n".join(self._log)


def _read_lines(stream, lines: queue.Queue) -> None:
    try:
        for line in stream:
            lines.put(line.rstrip("\n"))
    except (OSError, ValueError):
        pass  # The stream was closed while the worker was being stopped.
    lines.put(None)


__all__ = ["REPLY_PREFIX", "ExternalProcess", "ExternalProcessError"]
