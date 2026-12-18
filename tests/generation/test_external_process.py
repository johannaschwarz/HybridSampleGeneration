"""Tests for running a worker script in its own interpreter."""

import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest.mock import Mock

from hybrid_sample_generator.generation.external_process import (
    REPLY_PREFIX,
    ExternalProcess,
    ExternalProcessError,
)


WORKER = textwrap.dedent(
    f"""
    import json, sys, time
    PREFIX = {REPLY_PREFIX!r}
    mode = sys.argv[1]

    def reply(**values):
        print(PREFIX + json.dumps(values), flush=True)

    print("loading model", flush=True)
    if mode == "crash_on_start":
        sys.exit(3)
    if mode == "not_ready":
        reply(status="busy")
    elif mode == "unreadable":
        print(PREFIX + "no json", flush=True)
    elif mode == "silent":
        time.sleep(30)
    else:
        reply(status="ready", device="cpu")
    # "stubborn" workers ignore quit and must be killed.
    for line in sys.stdin:
        request = json.loads(line)
        if request["command"] == "quit":
            if mode == "stubborn":
                continue
            break
        if request["command"] == "fail":
            print("Traceback: something broke", flush=True)
            reply(status="error", message="something broke")
        elif request["command"] == "crash":
            sys.exit(4)
        elif request["command"] == "odd":
            reply(status="maybe")
        elif request["command"] == "hang":
            time.sleep(30)
        else:
            print("working on", request["value"], flush=True)
            reply(status="ok", value=request["value"] * 2)
    """
)


class ExternalProcessTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.script = Path(folder.name) / "worker.py"
        self.script.write_text(WORKER)

    def _process(self, mode="normal", **kwargs):
        process = ExternalProcess(
            [sys.executable, self.script, mode], name="test worker", **kwargs
        )
        self.addCleanup(process.close)
        return process

    def test_requests_start_the_worker_once_and_get_answers(self):
        process = self._process(env={"EXAMPLE": "1"})
        self.assertFalse(process.running)
        self.assertEqual(process.request({"command": "double", "value": 2})["value"], 4)
        self.assertEqual(process.ready_info, {"status": "ready", "device": "cpu"})
        self.assertEqual(process.start(), process.ready_info)
        self.assertEqual(process.request({"command": "double", "value": 5})["value"], 10)
        self.assertTrue(process.running)
        process.close()
        self.assertFalse(process.running)
        process.close()

    def test_a_closed_worker_is_started_again(self):
        with self._process() as process:
            process.request({"command": "double", "value": 1})
            process.close()
            self.assertEqual(process.request({"command": "double", "value": 3})["value"], 6)

    def test_reported_errors_include_the_worker_output(self):
        process = self._process()
        with self.assertRaises(ExternalProcessError) as raised:
            process.request({"command": "fail"})
        self.assertIn("something broke", str(raised.exception))
        self.assertIn("Traceback", str(raised.exception))
        self.assertTrue(process.running)

    def test_a_worker_that_ends_is_reported(self):
        for mode, command, problem in (
            ("crash_on_start", None, "ended unexpectedly"),
            ("not_ready", None, "instead of ready"),
            ("unreadable", None, "unreadable reply"),
            ("normal", "crash", "ended unexpectedly"),
            ("normal", "odd", "unexpected reply"),
        ):
            with self.subTest(mode=mode, command=command):
                process = self._process(mode)
                with self.assertRaisesRegex(ExternalProcessError, problem) as raised:
                    if command is None:
                        process.start()
                    else:
                        process.request({"command": command})
                self.assertIn("loading model", str(raised.exception))
                self.assertFalse(process.running)

    def test_a_worker_that_died_is_started_again(self):
        process = self._process()
        process.start()
        process._process.kill()
        process._process.wait()
        self.assertEqual(process.request({"command": "double", "value": 4})["value"], 8)

    def test_a_broken_pipe_is_reported(self):
        process = self._process()
        process.start()
        stdin = process._process.stdin
        process._process.stdin = Mock(write=Mock(side_effect=BrokenPipeError))
        self.addCleanup(stdin.close)
        with self.assertRaisesRegex(ExternalProcessError, "before the request"):
            process.request({"command": "double", "value": 1})

    def test_closing_a_worker_whose_pipe_broke_does_not_hide_the_error(self):
        process = self._process()
        process.start()
        worker, stdin = process._process, process._process.stdin
        self.addCleanup(stdin.close)
        broken = Mock(side_effect=BrokenPipeError)
        worker.stdin = Mock(write=Mock(), flush=broken, close=broken)
        process.close(timeout=0.1)
        self.assertFalse(process.running)
        self.assertIsNotNone(worker.poll())

    def test_timeouts_stop_the_worker(self):
        process = self._process("silent", start_timeout=0.5)
        with self.assertRaisesRegex(ExternalProcessError, "did not start within"):
            process.start()
        self.assertFalse(process.running)

        process = self._process(request_timeout=0.5)
        with self.assertRaisesRegex(ExternalProcessError, "did not answer within"):
            process.request({"command": "hang"})
        self.assertFalse(process.running)

    def test_a_worker_that_ignores_quit_is_killed(self):
        process = self._process("stubborn")
        process.start()
        process.close(timeout=0.2)
        self.assertFalse(process.running)


if __name__ == "__main__":
    unittest.main()
