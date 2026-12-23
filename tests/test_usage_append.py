"""Concurrent usage-ledger appends must not lose or merge records.

Hooks append to one ledger from separate processes; on Windows a plain
``O_APPEND`` open is seek-based, so two handles can overwrite each other. These
tests run real child processes (no mocks) because that is the failing case.
"""

from __future__ import annotations

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from foreman.request_budget import JevRequestBudget
from foreman.usage import DecisionUsageRecorder

CHILD = """
import sys
from foreman.request_budget import JevRequestBudget
from foreman.usage import DecisionUsageRecorder

path, start, count = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
recorder = DecisionUsageRecorder(__import__("pathlib").Path(path))
request = JevRequestBudget().fit({"work": "job"}, {"check": "Check"})
for index in range(start, start + count):
    recorder.record(
        {"usage": {"input_tokens": index}}, request, purpose="routing", model="jev-latest"
    )
"""


def _values(path: Path) -> list[int]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    return [row["input_tokens"] for row in rows]


def test_concurrent_processes_keep_every_usage_record(tmp_path) -> None:
    path = tmp_path / "usage.jsonl"
    # 8 writers x 16 records: measured against the unserialized appender this
    # loses rows in essentially every round, whereas 32 records let a regression
    # pass by luck in roughly a quarter of the rounds.
    writers, per_writer = 8, 16
    children = [
        subprocess.Popen(
            [sys.executable, "-c", CHILD, str(path), str(index * per_writer), str(per_writer)]
        )
        for index in range(writers)
    ]
    assert [child.wait(timeout=120) for child in children] == [0] * writers

    assert sorted(_values(path)) == list(range(writers * per_writer))


def test_concurrent_threads_keep_every_usage_record(tmp_path) -> None:
    path = tmp_path / "usage.jsonl"
    recorder = DecisionUsageRecorder(path)
    request = JevRequestBudget().fit({"work": "job"}, {"check": "Check"})

    def write(index: int) -> None:
        recorder.record(
            {"usage": {"input_tokens": index}}, request, purpose="routing", model="jev-latest"
        )

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(write, range(32)))

    assert sorted(_values(path)) == list(range(32))
