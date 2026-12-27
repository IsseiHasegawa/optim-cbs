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

文書のテストは部分17で test_exp07_docs.py に移した
"""
