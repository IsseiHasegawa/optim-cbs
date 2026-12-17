# Figure C captions (figc_bundle.json, bundle todo14_open/figc_bundle.json)

## todo14_figC

Lines: mean over the seeds run for each condition (n in Table X); shaded bands: lowest to highest seed. The step (and token) axis of each run is rescaled so that every run ends at the mean $S_A$ of its level; $S_A$ per seed is in Table X. Seeds change only the initial weights (the data order is fixed), so the bands may understate run-to-run variation. Every run is planned to end, with its learning rate reaching zero, at the total steps $S_A$ of the adaptive run with the same seed. The adaptive run and the simple ramp decay their learning rate with the fraction of tokens read and the constant-batch runs with the fraction of steps, so only final losses are compared. Solid line: target 3.28; dotted line: mean final loss of the adaptive run, $L_A$. Losses above the highest mean loss at 10% of $S_A$ are cut. Markers in (b) and (d): mean end point of each run. Final losses, seed spreads and the comparison verdicts are in Table X. The replay control (the adaptive run's batches with $\bar b$'s learning rate and betas) is in Table X and Fig. S?; the comparisons of the shifted data order are in Fig. S?.

- Runs per condition (levels 0.929/0.975): Adaptive (A) 6/6; Constant 1/4× 3/3; Constant 1× 3/3; Constant big 3/3; Constant b̄ 6/6; Simple ramp 3/3.
- Left out of the lines (diverged or missing): none.
- Top of the vertical axis: the highest mean loss at 10% of $S_A$ over the six conditions and both levels (4.52764); bottom: the lowest eval loss drawn minus 0.02 (3.11997).

## todo14_figS_replay

Same layout and rules as Figure C (lines, bands, rescaling, horizontal lines and axes), with the adaptive run (A), the replay control (the adaptive run's batches with $\bar b$'s learning rate and betas) and Constant $\bar b$ only; the axis rules are applied to these three conditions' data.

- Runs per condition (levels 0.929/0.975): Adaptive (A) 6/6; Replay (adaptive batches, b̄'s LR) 6/6; Constant b̄ 6/6.
- Left out of the lines (diverged or missing): none.
- Top of the vertical axis: 4.51847; bottom: 3.25542.

## todo14_figS_dataorder

Per pair of seeds, the difference of final losses $d = L_Y - L_X$ of A vs $\bar b$, replay vs $\bar b$ and A vs replay (positive: X's loss is lower). Filled circles: main data order; open squares: shifted data order (seeds 809, 907, 1009). Thick lines: means; dotted short lines: $\pm 3.08\sqrt{(\sigma_X^2 + \sigma_Y^2)/n}$, drawn where at least two pairs were counted. Diverged and missing pairs are not drawn; their numbers are written below each position. The verdicts are in Table X.
