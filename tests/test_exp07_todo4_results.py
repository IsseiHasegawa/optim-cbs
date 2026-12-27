"""exp07 todo4's results (commit 37, the request of 2026-12-27): todo4.md's last section (production passed criteria 1
to 5 on 2026-12-27 09:24 EST; summary todo4_20261227T142443Z) and the README's todo4 line. Text only: no GPU, no
network, nothing run.

The request's texts are kept here once, as written: undo_todo4_results_todo4 gives back the todo4.md the user
approved and undo_todo4_results_readme commit 36's README, byte for byte. Test 1 of tests/test_exp07_todo4.py applies
undo_todo4_results_todo4 before its checks, and the README tests of parts 6, 7, 9, 10, 11b, 13b, 14b, 15b and 16, of
tests/test_exp07_stage2_results.py, tests/test_exp07_stage3_results.py, tests/test_exp07_todo4.py and
tests/test_exp07_todo5.py apply undo_todo4_results_readme first, before their other undos. This file imports no other
test file, so those imports cannot loop.

文書のテストは部分17で test_exp07_docs.py に移した
"""
