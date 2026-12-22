# exp07: the mentor's four-panel figure (A-D) on Colab Pro+ (an independent experiment)

Status: the designs of Figures A and B (v3) are done; implementation in progress; nothing has been run.

- Aim (the user's words, translated): reproduce the formulas used in the draft "Critical Batch Sizes of Stateful Non-Euclidean Optimizers" as faithfully as possible and show the results in the four-panel figure; the settings may keep the draft from being reproduced completely.
- Designs: `design/newexp_figA_design_v3_2026-12-22.md` (Figure A), `design/newexp_figB_design_v3_2026-12-22.md` (Figure B). Figures C and D are not designed yet.
- Lines (all MuonH on the #37 code with 8 layers and width 384): line 1 = no momentum, exact polar factor (SVD); line 2 = no momentum, NS5; line 3 = Nesterov beta 0.95, NS5.
- exp04 and exp05 are used as reference only; exp06 is a separate experiment.
- Mac working tree: `~/Documents/soap-cbs-exp07` (branch `feat/exp07-colab-abcd`).

## TODO
- todo1: pilot stage 1 (timing, sizes, GPU types and implementation tests): [todo/todo1.md](todo/todo1.md) (approved 2026-12-22, revision 1).
