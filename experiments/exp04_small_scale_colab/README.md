# exp04 small-scale check on Colab (exploratory; not used in the paper)

Status: TODO1 on hold (2026-12-12); TODO2 passed (2026-12-12, timing); TODO3 passed (2026-12-13, base run, target val loss 3.89389);
TODO4 completed (2026-12-14, batch sweep); TODO5 pre-registered (2026-12-18), nothing run yet.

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

## Decided
- Hardware: every exp04 run uses Colab Pro with an A100-SXM4-40GB and the pipeline of TODO1
  (decided 2026-12-09). TODO1 is the base run only for runs on this GPU.
- Hardware from TODO3 on (decided 2026-12-13, todo3.md revision 2): one of the four A100s (A100-SXM4-40GB,
  A100-SXM4-80GB, A100-PCIE-40GB, A100 80GB PCIe; Colab decides which when A100 is chosen); every run records which
  one. TODO1 and TODO2 keep their A100-SXM4-40GB-only checks.
- Mentor instruction of 2026-12-11 (supersedes the draft design above where they differ; decided 2026-12-12):
  - Model: the #37 MuonH code with 8 layers and width 384 (everything else as #37). Runs of 3-4e8 tokens,
    about 15-30 min each on an A100; first a short run to measure tokens/sec and time with validation.
  - Optimizer: MuonH with momentum beta 0.95 only. MuonW and Muon are not run here for now.
  - TODO1 (full-size #36 on Colab) is on hold: Track 3 MuonW is already reproduced on another cluster;
    at most one full-size run, decided after the small-scale steps.
  - Steps: TODO2 timing -> LR at 3 points at batch 524,288 (best one = base run, plus one more seed)
    -> fixed target val loss -> batch 65,536 / 131,072 / 262,144 / 524,288 -> measured knee
    -> compare the estimates with and without the momentum correction, over the same interval of the base run.
  - Final output: one figure (steps and tokens to target by batch, with the measured knee and both estimates;
    the estimates during the base run) and the gap log2(estimate / measured knee), 0 inside the knee interval.

## Open decisions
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
- TODO1: reproduce Track 3 record #36 unchanged on Colab (A100 40GB). Pre-registration: `todo/todo1.md`
  (approved 2026-12-09, revision 7 on 2026-12-10; on hold since 2026-12-12, nothing run).
- TODO2: measure the training speed of the small model (8 layers, width 384, MuonH) at batch 524,288 and 65,536.
  Pre-registration: `todo/todo2.md` (approved 2026-12-12, revision 1 on 2026-12-12). Result: passed 2026-12-12
  (530k tokens/s at batch 524,288, 390k at 65,536; a run of 4e8 tokens takes about 15-24 min).
- TODO3: the base run of the small model at batch 524,288 (#37's LR, 763 steps), the fixed target val loss
  (its final val loss + 0.01) and the estimates recorded during it. Pre-registration: `todo/todo3.md` (approved 2026-12-12, revision 1 on 2026-12-12, revision 2 on 2026-12-13). Result: passed 2026-12-13 on an A100-SXM4-80GB;
  target val loss 3.89389 (val loss 3.88389 at step 763 + 0.01), estimates valid at 8/8 points.
- TODO4: batches 65,536 / 131,072 / 262,144 / 524,288, K* to the target val loss 3.89389 by stream-style sequential K
  and the L = a + b ln K fit, the measured knee (first doubling with step ratio > 0.6), and the comparison with the
  estimates with and without the momentum correction. Pre-registration: `todo/todo4.md` (approved 2026-12-13).
- TODO5: MuonH with momentum (beta 0.95) and without it (beta 0): K* to the target val loss 3.89389 by batch for each
  beta and the ratio of their CBS (the mentor's Figure A at small scale). Stage 1 searches each beta's MuonH LR at
  batch 524,288. Pre-registration: `todo/todo5.md` (approved 2026-12-18).

## Layout
- `todo/` pre-registrations and results per step (todo1.md, ...)
- `configs/` small-model settings
- `notebooks/` Colab notebooks
- `results/`, `figures/` small outputs only
