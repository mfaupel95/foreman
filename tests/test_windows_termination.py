import asyncio
import os
import subprocess
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from foreman.models import WorkerStatus
from foreman.workers.hermes import HermesWorker


class DyingProcess:
    """A process that dies only after `delay` seconds, with a real `wait()` method.

    `wait()` must be a method: the run coroutine and `terminate()` both await it,
    and a shared coroutine object cannot be awaited twice.
    """

    def __init__(self, delay: float) -> None:
        self.pid = 123
        self.returncode = None
        self.stdout = asyncio.StreamReader()
        self.stderr = asyncio.StreamReader()
        self.delay = delay

    async def wait(self) -> int:
        await asyncio.sleep(self.delay)
        return -1


@pytest.mark.skipif(os.name != "nt", reason="Windows taskkill path")
@pytest.mark.asyncio
@pytest.mark.parametrize("returncode", [1, 0])
async def test_unconfirmed_windows_termination_is_bounded(returncode):
    worker = HermesWorker(probe_capabilities=False, graceful_termination_seconds=0.05)
    never = asyncio.Event()
    worker.process = SimpleNamespace(
        pid=123, returncode=None, wait=AsyncMock(side_effect=never.wait)
    )
    with patch(
        "subprocess.run", return_value=subprocess.CompletedProcess(["taskkill"], returncode)
    ):
        with pytest.raises(RuntimeError, match="Hermes process termination"):
            await asyncio.wait_for(worker.terminate("worker_timeout"), timeout=0.5)


@pytest.mark.skipif(os.name != "nt", reason="Windows taskkill path")
@pytest.mark.asyncio
async def test_run_does_not_wait_for_open_pipes_after_failed_taskkill(tmp_path):
    from test_hermes import make_emit, make_record

    worker = HermesWorker(probe_capabilities=False, graceful_termination_seconds=0.05)
    never = asyncio.Event()
    process = SimpleNamespace(
        pid=123, returncode=None, wait=AsyncMock(side_effect=never.wait),
        stdout=asyncio.StreamReader(), stderr=asyncio.StreamReader(),
    )
    with (
        patch("asyncio.create_subprocess_exec", return_value=process),
        patch("subprocess.run", return_value=subprocess.CompletedProcess(["taskkill"], 1)),
        pytest.raises(RuntimeError, match="Hermes process termination"),
    ):
        await asyncio.wait_for(worker.run(make_record(), tmp_path, make_emit([]), 0.05), 0.5)


@pytest.mark.skipif(os.name != "nt", reason="Windows taskkill path")
@pytest.mark.asyncio
async def test_cancelled_run_keeps_cancellation_when_taskkill_fails(tmp_path):
    from test_hermes import make_emit, make_record

    worker = HermesWorker(probe_capabilities=False)
    waiting = asyncio.Event()

    async def wait():
        waiting.set()
        await asyncio.Event().wait()

    process = SimpleNamespace(
        pid=123, returncode=None, wait=wait,
        stdout=asyncio.StreamReader(), stderr=asyncio.StreamReader(),
    )
    record = make_record()
    with (
        patch("asyncio.create_subprocess_exec", return_value=process),
        patch("subprocess.run", return_value=subprocess.CompletedProcess(["taskkill"], 1)),
    ):
        task = asyncio.create_task(worker.run(record, tmp_path, make_emit([]), 30))
        await asyncio.wait_for(waiting.wait(), 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 2)
    assert "taskkill exited 1" in record.stderr
    assert record.finished_at is not None


@pytest.mark.skipif(os.name != "nt", reason="Windows taskkill path")
@pytest.mark.asyncio
async def test_successful_taskkill_maps_timeout_to_timed_out(tmp_path):
    """The happy path of the taskkill branch: process dies, status is TIMED_OUT."""
    from test_hermes import make_emit, make_record

    worker = HermesWorker(probe_capabilities=False, graceful_termination_seconds=0.5)
    # Dies after the 0.05 s run budget, so the timeout branch is the one taken.
    process = DyingProcess(delay=0.2)
    with (
        patch("asyncio.create_subprocess_exec", return_value=process),
        patch("subprocess.run", return_value=subprocess.CompletedProcess(["taskkill"], 0)),
    ):
        result = await asyncio.wait_for(
            worker.run(make_record(), tmp_path, make_emit([]), 0.05), 5
        )

    assert result.status is WorkerStatus.TIMED_OUT
    assert result.termination_reason == "worker_timeout"


@pytest.mark.skipif(os.name != "nt", reason="Windows taskkill path")
@pytest.mark.asyncio
async def test_successful_taskkill_maps_stop_request_to_stopped(tmp_path):
    """A stop request over the taskkill branch ends as STOPPED, not FINISHED."""
    from test_hermes import make_emit, make_record

    worker = HermesWorker(probe_capabilities=False, graceful_termination_seconds=0.5)
    reached_wait = asyncio.Event()
    process = DyingProcess(delay=0.2)
    inner_wait = process.wait

    async def wait_signals_start() -> int:
        reached_wait.set()
        return await inner_wait()

    process.wait = wait_signals_start
    record = make_record()
    with (
        patch("asyncio.create_subprocess_exec", return_value=process),
        patch("subprocess.run", return_value=subprocess.CompletedProcess(["taskkill"], 0)),
    ):
        task = asyncio.create_task(worker.run(record, tmp_path, make_emit([]), 30))
        await asyncio.wait_for(reached_wait.wait(), 2)
        await asyncio.wait_for(worker.terminate("stop_requested"), 2)
        result = await asyncio.wait_for(task, 2)

    assert result.status is WorkerStatus.STOPPED
    assert result.termination_reason == "stop_requested"
