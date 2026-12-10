# exp04 small-scale check on Colab (exploratory; not used in the paper)

Status: TODO1 pre-registered (2026-12-09); nothing has been run yet.

## Why this exists
- The mentor said: when compute is the bottleneck, run quick checks in parallel on a small model
  ("Google Colab level", small models or datasets).
- Question to check at small scale: how far do the CBS estimates agree with the measured CBS
  (the knee of steps-to-target vs. batch size), for MuonW, MuonH and Muon.
- Results here are a preliminary check only. They are not used in the paper and do not replace
  the production runs in exp03.

## Planned design (draft; to be fixed in a pre-registration under `todo/` before any run)
- Code: the Track 3 code used in exp03, scaled down (layers, width, training tokens). Data: FineWeb, as in exp03.
- Measured CBS: same rule as exp03 (steps-to-target K* per batch; knee where the step ratio per batch
  doubling first exceeds 0.6).
- Estimates: same as exp03 (S1 GNS as the main estimate, B_simple as the control; the state-aware
  estimate for MuonH and MuonW).
- Varied: batch only (1/4x to 4x, factor 2). Optimizers added one at a time: MuonW, then MuonH, then Muon.
- Necessarily different from production: the model scale and training tokens, the target loss
  (set from the small model's 1x run), and the LR (3 points at 1x, moved to other batches by the
  same sqrt(kappa) rule as exp03).

## Open decisions
- Hardware: Colab Pro with an L4 planned (bf16 support); step 0 checks that the scaled-down code runs
  and measures the time per step. Whether Kaggle (T4) is usable is unconfirmed.
- How K* is measured: (a) as in exp03, from final losses of runs of different lengths, or
  (b) stop when val loss first reaches the target.
- Model size, target loss, LR points, W&B group name, branch name.

## Rules for this folder
- Do not edit existing files under `scripts/`; call or import them. New code stays in this folder.
- Runs happen on Colab, not on Bridges-2 (CLAUDE.md sec. 2, step 5): record the GPU type, PyTorch
  version and commit of every run.
- Large files (checkpoints, data) never enter git; keep them on Google Drive and log runs to W&B.
- Pre-register (CLAUDE.md sec. 4.1) in `todo/todoN.md` and commit before each run.

## TODO list
- TODO1: reproduce Track 3 record #36 unchanged on Colab (A100 40GB), the base run for the later
  small-model steps. Pre-registration: `todo/todo1.md` (approved 2026-12-09).

## Layout
- `todo/` pre-registrations and results per step (todo1.md, ...)
- `configs/` small-model settings
- `notebooks/` Colab notebooks
- `results/`, `figures/` small outputs only
