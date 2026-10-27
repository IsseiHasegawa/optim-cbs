# Review notes and rebuttal-preparation ledger

## Likely major concerns

| Concern | Evidence required | Planned response |
|---|---|---|
| The theorem assumes fixed sign and fixed basis, while networks do not. | Probe regime split and fixed-basis versus native-rebuild intervention. | State scope quantitatively; avoid extrapolating outside signal-dominated coordinates. |
| Synthetic 2×2 results do not establish optimizer relevance. | Real 33M LM checkpoint probes across seeds/checkpoints. | Make them the primary validation or narrow the paper. |
| A population denominator or GNS may explain the effect. | Same-checkpoint comparison against population, frozen, and raw-GNS curves. | Report wins/losses without post-hoc model choice. |
| Local one-step progress may not predict training. | Equal-token, common-checkpoint branch runs with independent LR tuning. | Treat a null relation as a scope boundary. |
| Learned-basis claims are confounded by optimizer state. | Native rebuild, fixed-basis rebuild, and clone controls. | Attribute only differences isolated by these controls. |
| Normalization proposition is only a surrogate. | Paired normalize-only measured progress. | Keep covariance diagnostic separate until paired test exists. |

## Claims that are supported now

- The fixed-basis finite-history formulas match the repository’s existing synthetic checks.
- The new experiment infrastructure can train a toy model, checkpoint/resume/branch, execute a CPU probe, and generate a non-submitting Slurm dry-run.

## Claims not yet supported

- Any effect in learned neural-network bases, real language-model training, or general SOAP/KL-SOAP practice.
- Any training critical-batch-size improvement or venue-level empirical conclusion.
- Any result from the planned pilot/probe suites.
