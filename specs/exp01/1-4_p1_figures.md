# spec 1-4: P1 figures (made by code from the P1 outputs)

- Status: 【決定】 2026-10-13 (written by Claude in the chat after the P1 verdict `P1: PASS`; approved by the user
  the same day, with the two points first proposed here: text in the figures in English, and Figure 1d added).
- Why: the user wants to see the P1 results visually, with every figure made by code from the recorded outputs
  (decided 2026-10-13, option a: script in the repository, run on the Mac, code and figures committed). The figures
  illustrate the P1 record; they add no criterion and change no verdict. Figure 4 is an observation, not a criterion.
- Branch: `feat/1-4-p1-figures` (from main `d51f08b`). Implementer: Claude Code. Reviewer: Claude (chat), including a
  look at every rendered figure.

## 1. Facts this spec relies on

| # | Fact | Where |
|---|---|---|
| F1 | P1 inputs on the Mac in `logs/exp01_P1/` (gitignored): `ledger/<run_id>.json` (30), `ckpt/<run_id>/eval_curve.jsonl` (10), `ckpt/<run_id>/final.pt` (8, r1 and r2), `sacct.txt`, `final_pt_stat.txt`, `slurm/`, `j1/` | copied 2026-10-13, sizes of `final.pt` equal Bridges-2's |
| F2 | P1 verdict `experiments/exp01_pilot/results/p1_verdict.json` (not committed yet): 1-C ③ values and 1-D numbers | `p1_check.py` run 2026-10-13 |
| F3 | Run ids `exp01-pilot-P1-r1_<method>_B16_ot1_s101_j49111398_<tag>`; J1 49111397, J2 49111398; commit `9f882e7` (full `9f882e792791ecc7e6b3fa05ab8ddea184de71ae`) | README, spec 1-2 |
| F4 | Training loss per step only in W&B at the logged steps 1, 10, ..., 100 (`train/loss`) | spec 1-3 F5; README 1-C ③ clarification |
| F5 | `check_correctness.per_tensor_diff(a, b)` defines the per-tensor relative difference d = max|a-b| / max|a| (max|a-b| if max|a| < 1e-12) | `check_correctness.py` 94-110 |
| F6 | matplotlib 3.11.2 is installed in the Mac `.venv` | `.venv/lib/*/site-packages` |

## 2. What must NOT change
- No existing file changes: `train.py`, `check_correctness.py`, `p1_check.py`, tests, README, notebook, sbatch.
- No number is typed into the script: every plotted value is read from the inputs of F1/F4.

## 3. The script: `experiments/exp01_pilot/p1_figures.py`
Arguments: `--in-dir` (default `logs/exp01_P1`), `--j2-job 49111398`, `--commit` (full hash, required), `--out-dir`
(default `experiments/exp01_pilot/figures`), `--no-wandb` (Figure 1 is then not made and the script says so).
W&B through one adapter function (as `p1_check.read_wandb`; import it rather than copy it).

### 3.1 Common rules (user's rules, 2026-10-13, and the dataviz checks)
1. Every figure and every panel has a title; every axis has a label that says the quantity and its unit
   (e.g. "training loss (cross-entropy, nats/token)", "step (optimizer update)", "step time, median (ms)").
2. r1 and r2 are told apart by colour **and** line style **and** marker: r1 blue `#2a78d6`, solid line, circle;
   r2 orange `#eb6834`, dashed line, square. Methods in a shared panel: blue `#2a78d6`, orange `#eb6834`,
   aqua `#1baf7a`, yellow `#eda100` in the fixed order adamw, soap, muon, klsoap, each with its own marker
   (circle, square, triangle, diamond) and a legend; this palette passed the dataviz validator (light surface;
   contrast WARN for aqua and yellow, so the legend and the CSV of rule 5 are required).
3. One y-axis per panel (no dual axes); matplotlib `linewidth=2`, `markersize=7`; light grid; a legend in every
   panel with two or more series.
4. A source line at the bottom of every figure: "exp01 P1, J2 job 49111398, commit 9f882e7, <data source>".
5. Each figure is saved as PNG (200 dpi) and its plotted data as CSV with the same base name (table view).
6. Text in English (the repository language; avoids Japanese-font problems in matplotlib).
7. After saving, the script reports for each figure any overlapping text boxes (titles, axis labels, tick labels,
   legend, source line) found from the rendered layout (`get_window_extent`), and exits 1 if there is any.

### 3.2 Figures
| # | File | Panels | x | y | Data |
|---|---|---|---|---|---|
| 1 | `p1_fig1_train_loss.png` | 2 x 2, one per method; r1 and r2 | step (1, 10, ..., 100) | training loss | W&B `train/loss` (F4) |
| 1d | `p1_fig1d_train_loss_diff.png` | 1, all four methods | step (1, 10, ..., 100) | abs(r1 - r2) of training loss | same as 1 |
| 2 | `p1_fig2_val_loss.png` | 2 x 2, one per method; r1 and r2 | step (21, 41, 62, 82, 100) | validation loss (98 dev sequences, bf16; `point` and `final_subset` lines) | `eval_curve.jsonl` |
| 3 | `p1_fig3_step_time.png` | 1; groups adamw and klsoap; bars r1, r2, nodiag | method | step time, median (ms) | ledger `throughput.step_time_median_s` |
| 4 | `p1_fig4_weight_diff.png` | 2 x 2, one per method | tensor, in state-dict order, ticks at group boundaries (embedding, block 0 ... block 7, final norm) | per-tensor relative difference r1 vs r2 (log scale) | `final.pt` `model` |

- Figure 1d and Figure 4 use one shared y-scale for all methods where they share a panel; Figure 1, 2 and 4 panels
  have independent y-scales, stated in the caption line.
- Figure 3: value labels on the bars (ms, 3 significant digits); for each method short horizontal reference marks
  at nodiag x 1.03 and nodiag x 1.10, labelled "3%" and "10%" (the README 1-D thresholds); the overhead
  (mean(r1, r2) / nodiag - 1) written above each group.
- Figure 4: d for each tensor computed by calling `check_correctness.per_tensor_diff([(n, a)], [(n, b)])` for that
  one tensor (no second definition); the subtitle says "observation, not a P1 criterion".

### 3.3 Consistency with the verdict
The script prints, and writes to `figures/p1_figures_check.json`, these values recomputed from its own plotted data,
next to the same values in `results/p1_verdict.json`: per method the max of Figure 1d, the max abs(r1 - r2) of the
`point` lines of Figure 2, the max of Figure 4 and its tensor; per method of Figure 3 the overhead. Any difference
larger than 1e-12 (relative) is an error (exit 1).

## 4. Tests: `tests/test_p1_figures.py` (CPU, synthetic inputs, fake W&B, no network)
| # | What |
|---|---|
| T1 | Synthetic inputs -> all six PNG and CSV files are written; the CSV values equal the synthetic inputs |
| T2 | Every axis of every figure has a non-empty title, x label and y label; every figure has the source line |
| T3 | The overlap check reports an overlap for a deliberately overlapping layout, and none for the real layout of T1 |
| T4 | Figure 4 values equal `per_tensor_diff` on the same synthetic tensors |
| T5 | The consistency check of 3.3 passes on consistent synthetic data and fails (exit 1) when one verdict value is changed |
| T6 | `--no-wandb`: Figures 1 and 1d are not made and the script says so; the others are made |

## 5. Acceptance
1. `pytest -q` from the root: all pass; the only skip is the known V3 compiled test.
2. `git diff --stat main` touches only `experiments/exp01_pilot/p1_figures.py`, `tests/test_p1_figures.py` and this
   spec.
3. Claude Code runs the script on the real `logs/exp01_P1` (W&B on), opens every PNG and looks for clipped or
   overlapping text, and reports: the stdout, `p1_figures_check.json`, and the list of files. It does not commit.
4. Claude (chat) looks at every PNG before the figures are committed (the user's rule: no misaligned or overlapping
   text). The figures and `p1_verdict.json` are committed with the P1 results record, not by Claude Code.

## 6. Out of scope
- Any new criterion or verdict; interpretation goes to the notebook "observations" by hand.
- Figures of grad norms, decay totals or moment norms (not part of the P1 record).
