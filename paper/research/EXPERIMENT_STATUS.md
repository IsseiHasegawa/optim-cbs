# Experiment status

All scientific-result cells below are intentionally blank: no GPU experiment has been submitted or run in this research loop.

| ID | Priority | Implementation | User-facing launch | W&B group | State | Result / interpretation |
|---|---|---|---|---|---|---|
| E0-pilot | P0 | `configs/suites/pilot.yaml`, train path, submission generator | `cd code/cbs_emerging_opt && bash exp-submit.sh pilot --cluster rorqual --dry-run` | `pilot` | Ready; dry-run verified | Not run. Used only for LR/throughput selection. |
| E1-checkpoint-probe | P0 | `cbs_opt/probe.py`; clone/rebuild-native/rebuild-basis-fixed | See checkpoint-specific suite to be added after E0 | `probe` | CPU smoke passed | Not run on a real checkpoint. |
| E2-seed-replication | P1 | Requires probe suite grid | Pending suite | `probe-replication` | Planned | — |
| E3-basis-intervention | P1 | Probe conditions implemented | Pending suite | `probe-basis` | Planned | — |
| E4-beta2-memory | P1 | Basic `betas_override` exists; cached-history post-processing is not implemented | Pending suite | `memory-ablation` | Partially implemented | — |
| E5-branch-training | P2 | `--train.init_from` branch path smoke-tested | Pending suite | `branch` | Partially implemented | — |
| E6-normalization | P2 | Probe covariance statistics exist; paired normalize-only update is not implemented | Pending suite | `normalization` | Partially implemented | — |

## Local verification completed

- `python3 -m pytest -q tests`: 9 passed on 2026-09-24.
- CPU checkpoint probe with B={4,16}, K=6, 3 histories × 2 currents completed for all three conditions.  This is an implementation smoke test on synthetic toy tokens, not empirical evidence.
- `bash exp-submit.sh pilot --cluster rorqual --dry-run` expanded 12 runs and printed, but did not execute, the Slurm command.

## Required artifacts before interpreting an experiment

Each completed row needs its immutable config/manifest, `summary.json` or `probe_results.json`, W&B run URL or synced run ID, seed and checkpoint identifiers, and a note distinguishing observed values from fitted/extrapolated values.  Update this table immediately after collection; do not backfill paper numbers from console output.
