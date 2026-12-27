"""exp07 stage 3's results (commit 28, the request of 2026-12-25, sec. 1.4): todo3.md's last section (stage 3 passed
on 2026-12-25 02:15 EST), the README's status and todo3 lines, and the notebook's S-5 and S-6 texts on the first wait
of statecheck-wait. Text only: no GPU, no network, nothing run.

The request's texts are kept here once, as written: undo_stage3_todo3 gives back the todo3.md the user approved,
undo_stage3_readme the README of commits 26 and 27, and undo_stage3_notebook commit 27's notebook, byte for byte. The
README tests of parts 6, 7, 9, 10, 11b and 13b and test 3 of tests/test_exp07_stage2_results.py import
undo_stage3_readme and apply it before their other undos. This file imports no test file but
tests/test_exp07_todo4_results.py's undo_todo4_results_readme, tests/test_exp07_part16.py's undo_part16_readme,
tests/test_exp07_part15b_docs.py's undo_part15_readme, tests/test_exp07_todo5.py's undo_todo5_readme, tests/test_exp07_part14b_docs.py's undo_part14b_readme and
tests/test_exp07_todo4.py's undo_todo4_readme, which test 3 applies first, in that order (the others import this file).

文書のテストは部分17で test_exp07_docs.py に移した
"""
