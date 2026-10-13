"""Shared fixtures."""
import pytest

CLEAN_COMMIT = "0123456789abcdef0123456789abcdef01234567"


@pytest.fixture
def preflight_passes(request, monkeypatch):
    """For earlier tests of non-test roles on the Mac (spec 0-7 sec. 6a-2): the test module's copy of train.py (its
    module attribute T) reads a clean fixed commit and does not require CUDA. Attached explicitly to those tests only;
    nothing in train.py changes for tests."""
    T = request.module.T
    monkeypatch.setattr(T, "read_code_version", lambda role: CLEAN_COMMIT)
    monkeypatch.setattr(T, "require_cuda", lambda role: None)
