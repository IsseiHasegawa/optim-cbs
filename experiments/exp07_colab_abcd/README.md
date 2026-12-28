# exp07: the mentor's four-panel figure (A-D) on Colab Pro+ (an independent experiment)

Status: the designs of Figures A and B (v3) are done; pilot stage 1 (todo1) was run on Colab Pro+ (an A100 and an L4) and passed on 2026-12-24; pilot stage 2 (todo2) was run on Colab Pro+ (an A100) and passed on 2026-12-24; pilot stage 3 (todo3) was run on Colab Pro+ (an A100) and passed on 2026-12-25; production (todo4) was run on Colab Pro+ (A100 only) and passed on 2026-12-27; Figure B's estimates and the analysis of Figures A and B (todo5) were run on Colab Pro+ (an A100 for the estimates, CPU runtimes for the analysis) and passed on 2026-12-27.

- Aim (the user's words, translated): reproduce the formulas used in the draft "Critical Batch Sizes of Stateful Non-Euclidean Optimizers" as faithfully as possible and show the results in the four-panel figure; the settings may keep the draft from being reproduced completely.
- Designs: `design/newexp_figA_design_v3_2026-12-22.md` (Figure A), `design/newexp_figB_design_v3_2026-12-22.md` (Figure B). Figures C and D: their designs v3.1 (approved 2026-12-26) are the Project documents `claude/exp07_figC_design_v3_1_2026-12-26.md` and `claude/exp07_figD_design_v3_1_2026-12-26.md`, not files of this repository; where Figure C's pre-registration `todo/todo6.md` and Figure D's pre-registration `todo/todo7.md` differ from their designs, todo6.md and todo7.md take precedence.
- Precedence: where they differ, `todo/todo4.md` and rows 8 onward of the change log (the Project document `claude/exp07_change_log.md`, section 3) take precedence over the design files of Figures A and B (`design/`), which are not edited (todo4.md's decision 9).
- Lines (all MuonH on the #37 code with 8 layers and width 384): line 1 = no momentum, exact polar factor (legend "MuonH, exact polar"; computed by ns_converged, the method stage 2 adopted: todo2.md, change log row 4); line 2 = no momentum, NS5; line 3 = Nesterov beta 0.95, NS5.
- exp04 and exp05 are used as reference only; exp06 is a separate experiment.
- Mac working tree: `~/Documents/soap-cbs-exp07` (branch `feat/exp07-colab-abcd`).

## TODO
- todo1: pilot stage 1 (timing, sizes, GPU types and implementation tests): [todo/todo1.md](todo/todo1.md) (approved 2026-12-22, revision 5). Passed on 2026-12-24 (the results are in its last section).
- todo2: pilot stage 2 (the three lines' LR centers, the auxiliary AdamW's multiplier, the EWA radius, the top tau, line 1's polar method and the deterministic mode): [todo/todo2.md](todo/todo2.md) (approved 2026-12-24). Passed on 2026-12-24 (the results are in its last section).
- todo3: pilot stage 3 (the target loss and the common token count, from one run of each line at 524,288 for 763 steps): [todo/todo3.md](todo/todo3.md) (approved 2026-12-24). Passed on 2026-12-25 (the results are in its last section).
- todo4: production (all groups of Figure A, the analysis checkpoints that Figure B uses, the auxiliary AdamW check and rule 13's added batches): [todo/todo4.md](todo/todo4.md) (approved 2026-12-25, v4). Passed on 2026-12-27 (the results are in its last section).
- todo5: Figure B's estimates and the analysis tools of Figures A and B (estimates at every analysis checkpoint of the three lines' 262,144 seed 2 and seed 1 runs and of line 3's 65,536 seed 2 run, the appendix runs, Figure A's and Figure B's analysis, the files that Figures C and D read, and the sub-figure's measurement plan): [todo/todo5.md](todo/todo5.md) (approved 2026-12-26). Passed on 2026-12-27 (the results are in its last section).
- todo6: Figure C's pre-registration (line 3's adaptive and token-proportional ramp runs against Figure A's fixed-batch frontier: the branch table, the interval gate, the dry run, the GPU tests on one GPU type (A100 or H100), the resume rule, the analysis and a cap of 8.5 hours of GPU work): [todo/todo6.md](todo/todo6.md) (approved 2026-12-27). Not started.
- todo7: Figure D's pre-registration (the exact local critical batch size at two checkpoints of line 3's 262,144 seed 2 run, with the weights frozen and the momentum state rebuilt from independent batches for each beta and a 31-batch control: one GPU type (A100 or H100), the step-size and batch grids, the priority order, the resume rule, the tool checks, the analysis and a cap of 34 hours of GPU work): [todo/todo7.md](todo/todo7.md) (approved 2026-12-27). Not started.

## Data
- `data/reserved_files.json`: the 17 training files and the 3 reserved files (names and SHA-256) that stage 1's `setup` fixed (todo1.md 決めること 5), the same bytes as `MyDrive/optim-cbs/exp07/data/reserved_files.json` (SHA-256 `637e34c65b4e0674c76d04183d1d56b36a4ffb64392cbbaf47f3b8c61e08defd`).

## Tools (part 3)
- `exp07_common.py`: what the tools share (strict JSON records, hashes, processes, the GPU kind, the runtime and boot ids, how a ledger left running is classified).
- `exp07_group.py`: the planner of a group (line x batch) of Figure A: LR points, the 1.5x rule, seed 2, the edges, restart after a disconnect.
- `todo1_items.py`: todo1's items as run lists (run ids, the keys of every run, checkpoints, the dump, the extra val rows), the cost rows and the drop order.
- `todo1_common.py`: todo1's paths on Colab and Drive, sessions and units, ledgers and attempts, the records of setup, ns5gpu and drivecheck.
- `todo1_run.py`: the Colab tool of todo1 (probe, setup, session, start, watch, stop, classify, ns5gpu, drive, drivecheck) and its detached supervisor.
- `todo1_gputests.py`: test 1 (NS5 and the SVD polar on the GPU) and test 4 (data), run by `todo1_run.py`.
- `todo1_resume_entry.py`: the entry of test 3's process that stops `r` with SIGKILL after its resume state is on Drive.
- `exp07_todo1_check.py`: todo1's summary (measures, tests, decisions, pass criteria) from the records on Drive.
- `todo1_upload_wandb.py`: uploads todo1's runs and records to W&B (group `exp07-todo1`).
- `notebooks/todo1_colab.ipynb`: the Colab notebook of todo1's A100 and L4 sessions.

## Tools (part 4)
- `figb_estimate.py`: Figure B's estimator from an analysis checkpoint and the fixed probe (numerator, denominators U and L, the realized NS5 constants on 8 blocks, extra records, composites); `estimate` writes the materials and composites, `time` keeps only the stages' seconds, the GPU memory and the settings.
- `figb_probe.py`: the probe's 8,192 sequences of the first reserved file by their SHA-256 keys (`probe_seqs.json`), standard library only.
- `todo1_run.py momtest`: test 2 on gpucheck seed 1's checkpoint of step 108 and its dump of step 109, with the estimator's gradient path.
- `todo1_run.py esttime --probe 8|32`: 測ること7, the estimator's time mode on gpucheck seed 1's last checkpoint; no value of the estimate is shown or kept.

## Tools (part 10)
- `train_exp07.py`: the optional run key `polar_impl` (line 1 only) picks one of todo2.md's six candidates for the exact polar factor U V^T; a run without the key is computed as before.
- `todo2_polar.py`: todo2.md's line-1 polar candidates: `measure` (the accuracy on 99 matrices, the time of the 48 matrices and the rule's choice), `detcall` (one call of each in the deterministic mode) and `postcheck` (a line-1 run's last-step dump).

## Tools (part 11)
- `todo2_items.py`: todo2's runs (keys, run ids, the LR grids, the process flags), items, prerequisites, GPU rules and cost rows.
- `todo2_rules.py`: todo2's rules A to H as pure functions (scores, the edge and divergence runs, the parabola's center, the radius, the auxiliary multiplier, the top tau, the mode).
- `todo2_run.py`: the Colab tool of todo2 (probe, session, setup, polar, start, watch, stop, classify, postcheck, drivecheck, decisions, finish-check, close-todo1-drivecheck) and its detached supervisor.
- `exp07_todo2_check.py`: todo2's summary (runs, rules, decisions, tests, pass criteria, units) from the records on Drive.
- `todo2_upload_wandb.py`: uploads todo2's runs and records to W&B (group `exp07-todo2`).
- `notebooks/todo2_colab.ipynb`: the Colab notebook of todo2's sessions.

## Tools (part 12)
- `train_exp07.py`: the resume slots (`resume/state_a.pt` and `resume/state_b.pt`, written in place on the mirror) by `--state-every-minutes` and `--state-at-steps`, the resume from them by `--resume-from-slots`, and the slots blanked after a complete run; a process without these flags runs as before.
- `todo3_items.py`: todo3's runs (keys, run ids, the whole-val rows, the process flags), the values read from stage 2's summary, items, prerequisites and cost rows.
- `todo3_rules.py`: todo3's rules T, E, C and F and the reported values as pure functions.

## Tools (part 13)
- `todo3_run.py`: the Colab tool of todo3 (probe, session, setup, start, watch, stop, classify, statecheck-wait, statecheck-judge, trash, decisions, drivecheck, finish-check) and its detached supervisor.
- `todo3_statecheck_entry.py`: the entry of statecheck r's first process, which stops it with SIGKILL after step 50 once step 45's slot is on Drive.
- `exp07_todo3_check.py`: todo3's summary (runs, stage 2's values used, rules T, E, C and F, the reported values, statecheck, pass criteria, units) from the records on Drive.
- `todo3_upload_wandb.py`: uploads todo3's runs and records to W&B (group `exp07-todo3`) and writes the W&B fields to the local ledger too.
- `notebooks/todo3_colab.ipynb`: the Colab notebook of todo3's A100 session and of the CPU runtime after it.

## Tools (part 14a)
- `exp07_group_rules.py`: a group's LR-point rules as pure functions (moved from `exp07_group.py`), with the stopping check (the point the adaptive rule selects within 1.03 times the least S of every point the group ran) and the first check (points 4 and 5 against stage 3's S, 0.85 to 1.15).
- `todo4_items.py`: production's groups (their `group.json`), group and run ids, the five input files with their SHA-256, the values taken from stages 2 and 3, a group process's inputs and the cost table's form.
- `todo4_rules.py`: production's judgements (the stopping check, rule 13, the 5% rule of the auxiliary runs), the cost rule and the Drive and disk limits as pure functions.
- `train_exp07.py` (part 14a): a non-finite input to line 1's polar factor ends the run as nonfinite, and the optional run key `common_step` writes the val row and checkpoint of rule X's common length and lets seed 2 run on past it until a stop version is below the target (end.json's `common`).
- `exp07_group.py` (part 14a): `polar_impl` in the run template, the stopping check, the resume from the two slots, rule X, the Drive estimate before each run, the S of a run that went non-finite after the target, run ids with every field, the first check, the auxiliary runs on seed 2 and the result in `state.json`.

## Tools (part 14b)
- `todo4_run.py`: the Colab tool of production (probe, session, setup, next, decide, ack, start, watch, stop, classify, drivecheck, finish-check): start's ordered checks (cost, trash, Drive's storageQuota, the local checkpoints and free disk, the input files) and the detached supervisor of one group process, which opens and closes the run ledgers from the group's records.
- `todo4_run.py` (part 16): `close-setup` closes a setup record left `running` by an interrupted setup as `interrupted`, from another VM than the one that wrote it.
- `todo4_rules.py` (part 14b): the decisions (when each is due and its value), `next_step` (what production does next) and `group_units` (each group's units from the sessions).
- `exp07_todo4_check.py`: production's summary (groups, decisions, runs, units, Drive and trash readings, local deletions, W&B, drivecheck, pass criteria 1 to 5) from the records on Drive.
- `todo4_upload_wandb.py`: uploads production's runs and records to W&B (group `exp07-todo4`) and writes the W&B fields to the local ledger too.
- `notebooks/todo4_colab.ipynb`: the Colab notebook of production's A100 sessions and of the CPU runtime after them.
- Part 14b's fixes: `todo4_items.read_cost_table` takes any finite number of runs of at least 0 in a group row, and `exp07_group.py` writes one `process_end` row (with `ended_by`) as the last row of every exit after `process_start`.

## Tools (part 15)
- `todo5_items.py` (part 15a): todo5's runs (the required and appendix runs in their order), each run's checkpoints and the estimate plan.
- `todo5_estimate.py` (part 15a): F16, figb_estimate's estimate at many checkpoints in one process with one model, and the first check's comparison.
- `todo5_figa.py` (part 15a): Figure A's analysis, figure, captions and the files Figures C and D read.
- `todo5_figb.py` (part 15a): Figure B's analysis (windows, P1 and P2), figures, captions and the files Figures C and D read.
- `todo5_run.py`: todo5's Colab tool (sessions, setup, next, Figure A's analysis, the first GPU check, estimate processes under a supervisor with one retry, the cost checks against 340 and 50, Figure B's analysis, watch, stop, classify, drivecheck, finish-check and consult flags).
- `todo5_upload_wandb.py`: uploads todo5's records to W&B (group `exp07-todo5`) without any estimate value and writes the W&B fields back into the records.
- `exp07_todo5_check.py`: todo5's summary (pass criteria 1 to 9) from the records on Drive, with no value in its Markdown.
- `notebooks/todo5_colab.ipynb`: the Colab notebook of todo5's CPU runtimes (Figure A's and Figure B's analyses, drivecheck, W&B and the summary) and A100 sessions (the first check and the estimates).

## Tools (parts 18 and 19)
- `todo6_inputs.py` (part 18): reads the todo5 outputs that Figure C uses, through todo5's passed summary, checked against their manifests.
- `todo6_rules.py` (part 18): Figure C's rules before the runs (the branch table, the scales, the LR fit, the decision functions, the dry run, the frontier sets, the model and the interval gate); its command gate writes gate.json.
- `todo6_analysis.py` (part 18): Figure C's analysis after the runs (M1, M2, M4, M3, the descriptions, the figures and the captions' draft); its command is analyze.
- `todo6_train.py` (part 19a): one Figure C run with a variable batch, its decision points and the resume rule (run and select).
- `todo6_estimate.py` (part 19a): the decision-point estimator process (serve), figb_estimate's functions in todo5_estimate's order.
- `todo6_plan.py` (part 19a): the runs' specs, their order and trials, the runs' summary for the analysis and the GPU work time.
- `todo6_gputest.py` (part 19a): the GPU tests t1 to t4 before Figure C's first run.
- `todo6_run.py`: todo6's Colab tool (sessions, setup, the GPU kind, the gate, the GPU tests, runs under a supervisor with the cap of 8.5 hours of GPU work, watch, stop, classify, release, the analysis, drivecheck, finish-check and consult flags).
- `todo6_upload_wandb.py`: uploads todo6's records and runs to W&B (group `exp07-todo6`) and writes the W&B fields back into the records.
- `exp07_todo6_check.py`: todo6's summary (pass criteria 1 to 7) from the records on Drive, with no value in its Markdown.
- `notebooks/todo6_colab.ipynb`: the Colab notebook of todo6's CPU runtimes (the gate, the analysis, drivecheck, W&B and the summary) and GPU sessions (the GPU tests and the runs).
