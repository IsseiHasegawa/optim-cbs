# Venue assessment: ICLR 2027 and TMLR

This is a planning assessment, not a claim about either venue’s current policies or acceptance thresholds.

## Current fit

The current manuscript has a clean finite-history result and careful synthetic validation, but it lacks learned-basis, neural-network, and training-level evidence.  In its present form it is not yet competitive as an optimizer-systems/empirical submission: reviewers can reasonably judge the scope as a synthetic mechanism study whose practical relevance is unestablished.

## ICLR 2027 path

Aim for ICLR only if P0–P4 establish a concise, reproducible story: the theorem has a clearly measured applicability regime in real checkpoints; it beats meaningful competing local predictions there; the basis intervention says what is and is not explained; and a controlled branch result connects local response to training.  The paper should lead with this limitation-aware empirical statement, not a universal CBS claim.  If signal-dominated mass is small or local/training correspondence fails, narrow the title and claims rather than adding breadth.

## TMLR path

TMLR is the more natural route for a durable theoretical-mechanistic contribution if the real-model result is mixed but the assumptions, counterexamples, code, and ablations are unusually transparent.  A TMLR version must make the theorem’s fixed-basis/fixed-sign scope unmistakable, preserve negative results, and provide a reproducible artifact boundary for the unlicensed KL-SOAP comparison.

## Non-negotiable revision gates

1. Replace all broad optimizer/large-batch language with the exact local estimand and conditions.
2. Include real-checkpoint evidence or explicitly frame the contribution as synthetic theory validation only.
3. Compare joint-history, population, frozen, and raw-GNS baselines on the same plots.
4. State learned-basis and noise-dominated limitations in the abstract/introduction if they remain.
5. Do not include unexecuted plans, estimated run times, or toy-smoke values as results.
