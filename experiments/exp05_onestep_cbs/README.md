# exp05 One-step critical batch size: measured against estimated

Status: TODO1 measured (2026-12-16). x is not constant for any of the three formulas, neither over the 18 points nor within a seed. Pass criterion 8 is not met, so the practice counts as not passed. TODO2, a way of measuring that can also be used on the Track 3 model, tried on the same MLP, was measured on 2026-12-17 and passed: all four criteria are met. Next is the pre-registration of one training point of the Track 3 model.

## Why this exists
- Question: the v2 draft estimates the critical batch size (CBS) of MuonH from the gradient noise. How far is the
  estimate from the measured CBS, and does the ratio x = measured / estimate stay the same during training?
- "One-step CBS" here: the batch size at which one step, at frozen weights, reaches 90% of the best noise-free
  progress. It is not the CBS of a whole training run (steps to a target loss, as in exp03 and exp04).

## Plan
1. TODO1: a small MLP on the Mac's CPU. Practice of the measuring method, and a first look at x. Done, not passed.
2. TODO2: a way of measuring that needs neither the true gradient nor the loss on all data, on TODO1's checkpoints,
   compared with TODO1's values. The practice on the MLP has to pass before the Track 3 model (decided 2026-12-16).
   Done, passed.
3. Next, since TODO2 passed (its own pre-registration): one training point of the Track 3 model (MuonH, beta 0.95)
   whose estimates were already measured in exp03 TODO12, to learn the time and the precision.
4. Then, only if the user decides so after seeing the cost: more points.

## TODO1 in short (the pre-registration is [todo/todo1.md](todo/todo1.md), which holds every rule)
- Purpose: show that the method and the code work; make the final figure once from end to end.
- Hypothesis (empirical, not derived): x of the MuonH formula is constant over the training steps, x of the usual
  (Euclidean) formula is not.
- Varied: momentum beta at training step 5 (check); the training step at beta 0.95 (main). One at a time.
- Held fixed: the model, the data, the training up to each checkpoint, the history of 200 independent batches, 3 seeds.
- Metrics: the one-step CBS with its 95% interval, three estimates, x, and max / min of x over the 18 points.
- Pass criteria: eight, about the method only (todo1.md). Whether x is constant is not one of them.
- Cost cap: none (Mac CPU, no SU and no Colab units; about 75 minutes expected).

## TODO2 in short (the pre-registration is [todo/todo2.md](todo/todo2.md), which holds every rule)
- Purpose: show that the new way of measuring reaches a precision set in advance and gives the right values.
- Hypothesis (empirical, from a rehearsal on another problem): it does so at all 15 conditions.
- Varied: the way of measuring, five changes as one package, so no effect is attributed to a single change.
- Held fixed: TODO1's checkpoints (training steps 5, 15, 40, 100 and 300, 3 seeds), MuonH, beta 0.95, and the
  definition of the one-step CBS.
- Metrics: the one-step CBS with its 95% interval, the number of sets that it takes, and its ratio to TODO1's value.
- Pass criteria: eight tests before measuring and four criteria after it. Whether x is constant is not one of them.
- Cost cap: none (Mac CPU, no SU and no Colab units; about 15 to 20 minutes expected).
- Result (2026-12-17): passed. The new value over TODO1's is 0.985 on average (95% interval 0.959 to 1.012) and 0.849 to
  1.029 at the single conditions; at most 24 sets were needed, and measuring took about 5 minutes. Whether it works as
  well on the Track 3 model is not known.

## TODO list
- [x] TODO1: the small MLP. Pre-registration and result: [todo/todo1.md](todo/todo1.md) (measured 2026-12-16; not passed: criterion 8)
- [x] TODO2: the new way of measuring on the same MLP. Pre-registration and result: [todo/todo2.md](todo/todo2.md) (measured 2026-12-17; passed)

## Layout
- `todo/` pre-registrations and results per step
- `reference/` the reference code and values of each TODO, kept unchanged
- `results/`, `figures/` small outputs only; raw values are in `logs/exp05_todo1/` and `logs/exp05_todo2/` (outside git)
  and on W&B
- `exp05_todo1_why_scatter.py` why TODO1 missed its precision (an analysis made after TODO1's verdict)
