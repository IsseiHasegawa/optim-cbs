"""Repository-wide test fixture (spec 14-14).

scripts/train.py sets PROCESS_START when it is imported and counts its GPU-hour cap from that time
((time.time() - PROCESS_START) / 3600, train.py line 1243). That is right for a job, where one process runs one
training run. Nine test files load train.py once, when pytest collects them, and run it in the same process with
--cap-gpu-hours 1. Once a pytest session is more than an hour old, those runs stop after their first step with
status "stopped_cap" (the GitHub Actions run of 7731b45 on 2026-12-12, which took 77 minutes).

The fixture below sets PROCESS_START to the start of each test, so that each run in the test process counts from
its own start, as a job does. IMPORT_START is left alone, so import_s keeps its meaning. This file sits at the
root because tests/ is kept byte for byte by tests/test_muonh_s3.py; train.py and the test files are not changed.
"""
import time
import types
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent


def _is_train_copy(m):
    """A copy of train.py: a module whose PROCESS_START is a time and that also has IMPORT_START (todo2_common.py's
    PROCESS_START is a regular expression and is left alone)."""
    return isinstance(m, types.ModuleType) and isinstance(getattr(m, "PROCESS_START", None), float) \
        and hasattr(m, "IMPORT_START")


def _train_copies(module):
    """The copies of train.py that a test module holds, as its own attributes or as attributes of a helper module
    of this repository that it holds."""
    found = {}
    for value in list(vars(module).values()):
        if _is_train_copy(value):
            found[id(value)] = value
        elif isinstance(value, types.ModuleType) and str(getattr(value, "__file__", "") or "").startswith(str(REPO)):
            for inner in list(vars(value).values()):
                if _is_train_copy(inner):
                    found[id(inner)] = inner
    return list(found.values())


@pytest.fixture(autouse=True)
def train_clock_per_test(request, monkeypatch):
    module = getattr(request, "module", None)
    if module is not None:
        now = time.time()
        for train in _train_copies(module):
            monkeypatch.setattr(train, "PROCESS_START", now)
