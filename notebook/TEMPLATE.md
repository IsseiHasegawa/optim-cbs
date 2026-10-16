# Notebook template

Copy this file to `notebook/YYYY-MM-DD.md` and delete the parts that do not apply.
Purpose: a dated record of what was done, why, and what it showed. Numbers live in W&B
and in the ledger (`$PROJECT/ledger/runs/<run_id>.json`); this file holds the judgement and the reasons.

Rules:
1. Write the `setup` section, including the pass criteria, BEFORE submitting the job, and commit it
   (protocol sec. 6, 7.2, 12.2: criteria must be fixed before the result is seen).
2. Every number carries its unit and its source (job id, commit, sacct or W&B).
3. Failed and invalidated runs stay in the record (protocol sec. 13): they are the reason for a rerun.
4. Keep `observations` (things noticed) separate from `what the results show and do not show`
   (the boundary of the claim).
5. Label anything unverified 【未確認】, anything measured with older code or settings 【参考値】.

---

# YYYY-MM-DD

Summary: 2-3 lines. What was done, what passed or failed, what changes next.

## Why
- What this work is for, and which protocol section it implements (e.g. protocol sec. 6.1).
- What was decided before starting, and where that decision is recorded.

## Files
Everything this day's work touched or produced. Paths are relative to the repository root
unless they start with `$PROJECT` (Ocean).

| Role | Path |
|---|---|
| Protocol section | `paper/GPU_EXPERIMENT_PROTOCOL_JA.md` sec. X.Y |
| Spec | `specs/expNN/N-M.md` |
| Entry point | `scripts/....py` |
| Library code | `scripts/....py` (and `soapcbs/` once it exists) |
| Job script | `experiments/expNN_name/....sbatch` |
| Tests | `tests/test_....py` |
| Experiment page | `experiments/expNN_name/README.md` |
| Results committed | `experiments/expNN_name/results/....json` |
| Figure script / output | `experiments/expNN_name/....py`, `figures/....png` |
| Data | `$PROJECT/data/fineweb_edu_gpt2_7B` (manifest sha256: ...) |
| Checkpoints | `$PROJECT/checkpoints/<run_id>/` |
| Ledger | `$PROJECT/ledger/runs/<run_id>.json` (N records added) |
| Slurm logs | `$PROJECT/.../logs/<job-name>-<job-id>.out` |
| W&B | group `expNN-...-r1`, runs `<id>, <id>` |
| Commit | `<short hash>` (and `-dirty` if the tree was not clean) |

## <experiment or task name>: setup
- Settings: optimizer, global batch, micro-batch, steps, seed and seed role, precision, compile,
  schedule, data, memory treatment.
- Pass criteria, fixed in advance:
  1. ...
  2. ...
- Cost: estimated SU, hard cap passed to the job (`--cap-gpu-hours`), time limit (`--time`).
- Prerequisites checked before submitting:
  - [ ] changes committed and pulled on Bridges-2 (no pull while a job runs)
  - [ ] no null in the required ledger fields
  - [ ] spent + running caps + planned caps + reserve <= remaining SU

## <experiment or task name>: results (commit XXXXXXX)
- Job ids, elapsed, SU charged (from sacct; the `projects` display lags).
- The numbers used for the judgement, with units.
- Verdict against each criterion above: PASS / FAIL, and which criterion failed.

## <experiment or task name>: observations (not criteria)
- Things noticed that were not part of the criteria. Mark 【未確認】 where not verified.

## <experiment or task name>: what the results show and do not show
- Show: ...
- Do not show: ...

## Cause analysis (only when something failed)
- Symptom.
- Possible causes considered, and how each was checked.
- Evidence that settled it, and what remains 【未確認】.

## Code changes
- `<short hash>` what changed and why (one line each).

## Cost
- SU used today (sacct), remaining balance, and which budget line it came from.

## Open
- Unresolved items, each with what would settle it.

- Next: the single next action.
