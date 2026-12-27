"""exp07 part 14b (commit 31, the request of 2026-12-25, sec. 9.1 items 16 and 17): production's Colab notebook
(notebooks/todo4_colab.ipynb) and the README (line 8 replaced, the tools of parts 14a and 14b at its end). Text only: no
GPU, no network, nothing run; todo4_run.py is loaded (standard library only) to parse the notebook's commands.

The README's part-14b texts are kept here once: undo_part14b_readme gives back commit 30's README byte for byte. The
README tests of parts 6, 7, 9, 10, 11b and 13b, of tests/test_exp07_stage2_results.py,
tests/test_exp07_stage3_results.py and tests/test_exp07_todo4.py import it and apply it before their other undos. This
file imports no test file but tests/test_exp07_todo4_results.py's undo_todo4_results_readme,
tests/test_exp07_part16.py's undo_part16_readme,
tests/test_exp07_part15b_docs.py's undo_part15_readme and tests/test_exp07_todo5.py's
undo_todo5_readme, which test 17 applies first, in that order, and tests/test_exp07_part16.py's
undo_part16_notebook, which test 16 applies first.

文書のテストは部分17で test_exp07_docs.py に移した
"""
