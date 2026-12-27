"""exp07 todo4 (commit 29, the request of 2026-12-25): production's pre-registration todo/todo4.md (v4, approved
2026-12-25 12:03 EST), copied as the bytes the user approved, and the README's two added lines (the precedence note
and the todo4 line). Text only: no GPU, no network, nothing run.

The request's two README lines are kept here once, as written: undo_todo4_readme gives back commit 28's README byte
for byte. The README tests of parts 6, 7, 9, 10, 11b and 13b and the README tests of
tests/test_exp07_stage2_results.py and tests/test_exp07_stage3_results.py import it and apply it before their other
undos. This file imports no test file (they import it) but tests/test_exp07_todo4_results.py's
undo_todo4_results_todo4, which test 1 applies first, and its undo_todo4_results_readme,
tests/test_exp07_part16.py's undo_part16_readme,
tests/test_exp07_part15b_docs.py's undo_part15_readme,
tests/test_exp07_todo5.py's undo_todo5_readme and tests/test_exp07_part14b_docs.py's undo_part14b_readme, which test 2
applies first, in that order.
"""
import hashlib
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
# The answers of 2026-12-22: full float32 and the process state put back, as in the other exp07 tests
from exp07_full_float32 import (exp07_full_float32_module, exp07_full_float32_test,  # noqa: E402,F401
                               exp07_process_state_module, exp07_process_state_test)
# part 14b (README line 8 and the tools of parts 14a and 14b) undone first in the README's test
from test_exp07_part14b_docs import undo_part14b_readme  # noqa: E402
# todo5 (the README's todo5 line) undone first in the README's test
from test_exp07_todo5 import undo_todo5_readme  # noqa: E402
# part 15 (the README's part 15 tools) undone first in the README's test
from test_exp07_part15b_docs import undo_part15_readme  # noqa: E402
# part 16 (the README's close-setup line) undone first in the README's test
from test_exp07_part16 import undo_part16_readme  # noqa: E402
# commit 37 (todo4.md's results, the README's todo4 line) undone first in tests 1 and 2
from test_exp07_todo4_results import undo_todo4_results_readme, undo_todo4_results_todo4  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
EXP = REPO / "experiments" / "exp07_colab_abcd"
TODO4 = EXP / "todo" / "todo4.md"
README = EXP / "README.md"
TODO4_SHA256 = "7325775f5296418e07410eef626e882a8e73f37654616d3f8ea2ca6f115f9db7"  # the bytes the user approved
TODO4_BYTES, TODO4_LINES = 72_939, 341
README_SHA256 = "a5605739dd8a31611a2705e27f5828a0ecb50b05273acee51a19f4140574ebe9"  # commit 29
README_LINES = 61
README_BEFORE_SHA256 = "797a78c596948568f2747409f92d0b9630300fb6810e5cb7b544947c17cc7eee"  # commit 28
README_BEFORE_LINES = 59

# ----------------------------------------------------------------------------- the request's texts (sec. 1.2)

# right after the sixth line (the one that starts "- Designs: ")
PRECEDENCE_LINE = ("- Precedence: where they differ, `todo/todo4.md` and rows 8 onward of the change log (the Project "
                   "document `claude/exp07_change_log.md`, section 3) take precedence over the two design files "
                   "above, which are not edited (todo4.md's decision 9).\n")
# right after the line that starts "- todo3: "
TODO4_LINE = ("- todo4: production (all groups of Figure A, the analysis checkpoints that Figure B uses, the auxiliary "
              "AdamW check and rule 13's added batches): [todo/todo4.md](todo/todo4.md) (approved 2026-12-25, v4). "
              "Not started.\n")


def undo_todo4_readme(text):
    """Commit 28's README from today's: the precedence note and the todo4 line taken out, each found exactly once."""
    for line in (PRECEDENCE_LINE, TODO4_LINE):
        assert text.count(line) == 1, line[:40]
        text = text.replace(line, "")
    return text


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ----------------------------------------------------------------------------- test 1: todo4.md

def test_01_todo4_md_is_the_approved_bytes():
    # the checks below are commit 29's (commit 37's results section is checked in tests/test_exp07_todo4_results.py)
    data = undo_todo4_results_todo4(TODO4.read_bytes().decode("utf-8")).encode("utf-8")
    assert hashlib.sha256(data).hexdigest() == TODO4_SHA256
    assert len(data) == TODO4_BYTES and data.count(b"\n") == TODO4_LINES


# ----------------------------------------------------------------------------- test 2: the README

def test_02_readme_has_the_two_todo4_lines_and_undoes_to_commit_28():
    # the checks below are commit 29's
    text = undo_part14b_readme(undo_todo5_readme(undo_part15_readme(undo_part16_readme(undo_todo4_results_readme(
        README.read_bytes().decode("utf-8"))))))
    data = text.encode("utf-8")
    assert hashlib.sha256(data).hexdigest() == README_SHA256 and len(text.splitlines()) == README_LINES
    for line in (PRECEDENCE_LINE, TODO4_LINE):
        assert text.count(line) == 1, line[:40]
    # undone: every byte is commit 28's README
    before = undo_todo4_readme(text)
    assert sha(before) == README_BEFORE_SHA256 and len(before.splitlines()) == README_BEFORE_LINES
    with pytest.raises(AssertionError):
        undo_todo4_readme(before)
