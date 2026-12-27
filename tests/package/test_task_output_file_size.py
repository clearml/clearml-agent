"""
A task's captured console output file stays bounded, and none of the output is lost on the way to the backend
"""
import logging
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

from clearml_agent.commands.worker import Worker

CHILD = """
import sys, time
for i in range(300):
    sys.stdout.write("line %04d %s\\n" % (i, "x" * 90))
    if i % 30 == 29:
        sys.stdout.flush()
        time.sleep(0.2)
"""


def _worker(max_size):
    worker = Worker.__new__(Worker)
    worker._truncate_task_output_files = False
    worker._task_output_file_max_size = max_size
    worker._suppress_cr = True
    worker._services_mode = False
    worker._polling_interval = 0.05
    worker._task_ping_interval_sec = None
    worker._session = SimpleNamespace(debug_mode=False)
    worker._service_outputs = []
    return worker


CONTINUOUS = """
import sys, time
for b in range(60):
    for i in range(300):
        sys.stdout.write("line %05d %s\\n" % (b * 300 + i, "x" * 90))
    sys.stdout.flush()
    time.sleep(0.02)
"""


def _run(tmp_path, max_size, child=CHILD):
    worker = _worker(max_size)
    stdout_path = str(tmp_path / ".clearml_agent_out.test.txt")
    sent, sizes, heads = [], [], []

    def send_logs(task_id, lines, session=None, **_):
        sent.extend(lines)
        if os.path.exists(stdout_path):
            sizes.append(os.path.getsize(stdout_path))
            with open(stdout_path, "rb") as f:
                heads.append(f.readline())
        return len(lines)

    worker.send_logs = send_logs
    cmd = SimpleNamespace(call_subprocess=lambda func, **kw: func([sys.executable, "-c", child], **kw))
    status, _ = worker._log_command_output(task_id="t", cmd=cmd, stdout_path=stdout_path)
    assert status == 0
    return "".join(sent), sizes, heads


def test_capture_file_is_capped_without_losing_output(tmp_path):
    output, sizes, heads = _run(tmp_path, max_size=5000)
    # the truncation marker at the head of the file is never sent
    assert output.splitlines() == ["line %04d %s" % (i, "x" * 90) for i in range(300)]
    markers = [h for h in heads if h.startswith(b"[clearml-agent] ")]
    assert markers and markers[-1].endswith(b"the full output is in the task's console log\n")
    # about 3 KB lands between polls and the file is truncated once a poll finds it past 5 KB, so it stays far
    # below the 30 KB total (a write racing a poll can postpone the truncate to the next one)
    assert sizes and max(sizes) < 15000


def test_marker_not_sent_when_every_poll_truncates(tmp_path):
    # 30 KB every 20 ms against a 50 KB cap: the read after a truncation (from offset 0) holds that marker and
    # truncates again, writing a marker with a larger total
    output, sizes, heads = _run(tmp_path, max_size=50 * 1024, child=CONTINUOUS)
    # a write racing a truncate is lost (the cap's known gap), which continuous writing hits now and then
    assert "[clearml-agent]" not in output
    assert len(output.splitlines()) > 17000
    totals = [float(h.split()[1]) for h in heads if h.startswith(b"[clearml-agent] ")]
    assert len(set(totals)) > 1 and totals == sorted(totals)


def test_capture_file_grows_when_cap_disabled(tmp_path):
    output, sizes, _ = _run(tmp_path, max_size=0)
    assert len(output.splitlines()) == 300
    assert max(sizes) > 25000


def test_leading_nuls_from_a_non_append_writer_are_dropped(tmp_path):
    worker = _worker(max_size=0)
    stdout_path = str(tmp_path / ".clearml_agent_out.test.txt")
    sent = []
    worker.send_logs = lambda task_id, lines, **_: sent.extend(lines) or len(lines)
    child = "import sys; sys.stdout.buffer.write(b'\\x00' * 50 + b'hello\\n')"
    cmd = SimpleNamespace(call_subprocess=lambda func, **kw: func([sys.executable, "-c", child], **kw))
    worker._log_command_output(task_id="t", cmd=cmd, stdout_path=stdout_path)
    assert sent == ["hello\n"]


@pytest.mark.parametrize("value, expected", [
    (100, 100 * 1024 * 1024), (0.5, 512 * 1024), (0, 0), (None, 0), (-1, 0), ("100MB", 100 * 1024 * 1024),
])
def test_max_size_config(monkeypatch, value, expected):
    import clearml_agent.commands.worker as worker_module
    monkeypatch.setattr(worker_module, "is_windows_platform", lambda: False)
    worker = Worker.__new__(Worker)
    worker._session = SimpleNamespace(config={"agent.task_output_file_max_size_mb": value})
    worker.log = logging.getLogger(__name__)
    assert worker._get_task_output_file_max_size() == expected


def test_handed_over_service_output_truncated_then_removed(tmp_path):
    worker = _worker(max_size=100)
    big, small = tmp_path / "big.txt", tmp_path / "small.txt"
    big.write_bytes(b"x" * 1000)
    small.write_bytes(b"x" * 10)
    running = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        worker._service_outputs = [
            (running, str(p), {"writer": open(str(p), "at"), "bytes": 0, "first": None, "marker": b""})
            for p in (big, small)
        ]
        worker._trim_service_outputs()
        truncation = worker._service_outputs[0][2]
        assert truncation["bytes"] == 1000
        assert big.read_bytes() == truncation["marker"]
        assert truncation["marker"].startswith(b"[clearml-agent] 0.0 MB of earlier output removed from this file ")
        assert small.stat().st_size == 10
        assert len(worker._service_outputs) == 2

        # the running total excludes the previous marker
        with open(str(big), "ab") as f:
            f.write(b"y" * 500)
        worker._trim_service_outputs()
        assert truncation["bytes"] == 1500
        assert big.read_bytes() == truncation["marker"]

        running.kill()
        running.wait()
        worker._trim_service_outputs()
        assert not big.exists() and not small.exists()
        assert worker._service_outputs == []
    finally:
        running.kill()
        running.wait()
