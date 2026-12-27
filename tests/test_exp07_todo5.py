"""exp07 todo5 (commit 33, the request of 2026-12-26): the pre-registration todo/todo5.md (Figure B's estimates and the
analysis tools of Figures A and B, approved 2026-12-26 06:34 EST), copied as the bytes the user approved, and the
README's todo5 line. Text only: no GPU, no network, nothing run.

The request's README line is kept here once, as written: undo_todo5_readme gives back commit 32's README byte for byte.
The README tests of parts 6, 7, 9, 10, 11b, 13b and 14b (tests/test_exp07_part14b_docs.py), of
tests/test_exp07_stage2_results.py, tests/test_exp07_stage3_results.py and tests/test_exp07_todo4.py import it and
apply it before their other undos. This file imports no test file (they import it) but
tests/test_exp07_todo4_results.py's undo_todo4_results_readme, tests/test_exp07_part16.py's undo_part16_readme and
tests/test_exp07_part15b_docs.py's undo_part15_readme, which test 2 applies first, in that
order.
"""
import hashlib
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
# The answers of 2026-12-22: full float32 and the process state put back, as in the other exp07 tests
from exp07_full_float32 import (exp07_full_float32_module, exp07_full_float32_test,  # noqa: E402,F401
                               exp07_process_state_module, exp07_process_state_test)
# part 15 (the README's part 15 tools) undone first in the README's test
from test_exp07_part15b_docs import undo_part15_readme  # noqa: E402
# part 16 (the README's close-setup line) undone first in the README's test
from test_exp07_part16 import undo_part16_readme  # noqa: E402
# commit 37 (the README's todo4 line) undone first in the README's test
from test_exp07_todo4_results import undo_todo4_results_readme  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
EXP = REPO / "experiments" / "exp07_colab_abcd"
TODO5 = EXP / "todo" / "todo5.md"
README = EXP / "README.md"
TODO5_SHA256 = "c54e00b080a976cc054413fe9be71aa3285f6549e141a4116128644d12d50e0f"  # the bytes the user approved
TODO5_BYTES, TODO5_LINES = 84_247, 466
README_SHA256 = "6abd29fd0f7e697f977605ded06216b2c7effa040c52322fd02fed88aeb3de11"  # commit 33
README_LINES = 77
README_BEFORE_SHA256 = "e4e85a59f57b2d2901992aa150c96e202a85422b071782f86e303e214c1f8af5"  # commits 31 and 32
README_BEFORE_LINES = 76

# ----------------------------------------------------------------------------- the request's text (sec. 1.2)

# right after the line that starts "- todo4: "
TODO5_LINE = ("- todo5: Figure B's estimates and the analysis tools of Figures A and B (estimates at every analysis "
              "checkpoint of the three lines' 262,144 seed 2 and seed 1 runs and of line 3's 65,536 seed 2 run, the "
              "appendix runs, Figure A's and Figure B's analysis, the files that Figures C and D read, and the "
              "sub-figure's measurement plan): [todo/todo5.md](todo/todo5.md) (approved 2026-12-26). Not started.\n")


def undo_todo5_readme(text):
    """Commit 32's README from today's: the todo5 line taken out, found exactly once."""
    assert text.count(TODO5_LINE) == 1
    return text.replace(TODO5_LINE, "")


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ----------------------------------------------------------------------------- test 1: todo5.md

def test_01_todo5_md_is_the_approved_bytes():
    data = TODO5.read_bytes()
    assert hashlib.sha256(data).hexdigest() == TODO5_SHA256
    assert len(data) == TODO5_BYTES and data.count(b"\n") == TODO5_LINES


# ----------------------------------------------------------------------------- test 2: the README

def test_02_readme_has_the_todo5_line_and_undoes_to_commit_32():
    # the checks below are commit 33's
    text = undo_part15_readme(undo_part16_readme(undo_todo4_results_readme(README.read_bytes().decode("utf-8"))))
    data = text.encode("utf-8")
    assert hashlib.sha256(data).hexdigest() == README_SHA256 and len(text.splitlines()) == README_LINES
    assert text.count(TODO5_LINE) == 1
    lines = text.splitlines(keepends=True)
    at = lines.index(TODO5_LINE)
    assert lines[at - 1].startswith("- todo4: ") and lines[at + 1] == "\n"
    # undone: every byte is commit 32's README
    before = undo_todo5_readme(text)
    assert sha(before) == README_BEFORE_SHA256 and len(before.splitlines()) == README_BEFORE_LINES
    with pytest.raises(AssertionError):
        undo_todo5_readme(before)
    with pytest.raises(AssertionError):
        undo_todo5_readme(text + TODO5_LINE)
