"""exp03 stream K: KL-SOAP-H's settings per setting and batch (spec 12-1 sec. 3). Data only, standard library only: the
training copy (scripts/track3_sweep19_tuned.py) reads this one table, and hparams.json records this file's SHA-256.

TABLE[setting][batch tokens]. Every value is written with the digits of spec 12-1 sec. 3, not computed here.
  dang   Dang et al., arXiv 2610.08975v2: the centre rows of Tables 19-22 (5 digits: matrix_beta2, shampoo_beta,
         adam_beta1, adam_beta2, adam_lr_embed, aux_cooldown_frac; stream K decision 1), Table 14 (the head and scalar
         lr, 3 digits), ref_val_loss from Table 13 (4 digits) and ref_val_loss_alt from the centre rows of Tables
         19-22. matrix_beta1 is 1 - 0.05 sqrt(2) exactly (stream K decision 3; the paper shows 0.92929). The 1/4x head
         and scalar lr are restored with the embedding's factor 0.5 (0.003125 and 0.01; Table 14 shows 0.00313 and
         0.01). The 2x matrix_lr is 0.018 x sqrt(2) in 7 digits (decided 2026-10-30 04:27 EDT: the sqrt(kappa) value of
         stream M's table, not the 0.025456 shown), the 4x one 0.018 x 2. matrix_eps and adam_eps are Dang et al.'s
         code (be3822d, llm/src/bsz_lm/optimizers.py lines 216 and 369) and #19's; no weight decay (the paper, p. 67);
         matrix_cooldown_frac is protocol.yaml's H/klsoap; ref_steps is Dang et al.'s ceil(1,703,936,000 / B).
  rec19  The code of record #19 (third_party/modded_nanogpt/track3_19_klsoap_h.py lines 392-412; 0.003125 is its
         1/320); ref_val_loss is the mean of its 6 public logs at step 3,125, unrounded
         (experiments/archive_2026-10/todo5.md line 25).
INTERP[setting][batch tokens] holds the rows made by us, apart from TABLE: dang_interp at 262144 (1/2x) is stream K
decision 2's interpolation between Dang et al.'s 1/4x and 1x rows (the log midpoint; of 1 - beta for the betas; the
arithmetic midpoint for aux_cooldown_frac), in 6 digits (decided 2026-10-30 04:27 EDT), not a value of Dang et al.;
its ref_val_loss is None, so no reproduction is checked against it.
precondition_frequency is not in the table: #19's default 1 (Dang et al. also refresh every step).
hparams() reads TABLE, then INTERP; new code reads the rows through hparams(), never TABLE directly.
"""
from typing import NamedTuple


class Hparams(NamedTuple):
    matrix_lr: float  # KLSOAPH (the 72 matrices of the blocks, four optimizers)
    matrix_beta1: float
    matrix_beta2: float
    shampoo_beta: float
    matrix_eps: float
    adam_lr_embed: float  # the auxiliary AdamW: embedding, head (proj) and scalars, three groups
    adam_lr_head: float
    adam_lr_scalar: float
    adam_beta1: float
    adam_beta2: float
    adam_eps: float
    adam_wd: float
    aux_cooldown_frac: float  # the last fraction of K over which the AdamW groups' lr goes linearly to 0
    matrix_cooldown_frac: float  # the same for the KLSOAPH groups
    ref_steps: int  # the length of the original run the reproduction is compared with
    ref_val_loss: float | None  # the reference of the reproduction check; None: no reproduction is checked
    ref_val_loss_alt: float | None  # recorded beside it only; None if there is none


TABLE = {
    "dang": {
        # 1/4x. Restored: the head and scalar lr with the embedding's factor 0.5
        131072: Hparams(matrix_lr=0.009, matrix_beta1=0.9292893218813453, matrix_beta2=0.974, shampoo_beta=0.94801,
                        matrix_eps=1e-8, adam_lr_embed=0.3, adam_lr_head=0.003125, adam_lr_scalar=0.01,
                        adam_beta1=0.43431, adam_beta2=0.99363, adam_eps=1e-10, adam_wd=0.0, aux_cooldown_frac=0.4,
                        matrix_cooldown_frac=1.0, ref_steps=13000, ref_val_loss=3.2585, ref_val_loss_alt=3.25728),
        # 1x
        524288: Hparams(matrix_lr=0.018, matrix_beta1=0.9292893218813453, matrix_beta2=0.85858, shampoo_beta=0.9,
                        matrix_eps=1e-8, adam_lr_embed=0.6, adam_lr_head=0.00625, adam_lr_scalar=0.02,
                        adam_beta1=0.8, adam_beta2=0.975, adam_eps=1e-10, adam_wd=0.0, aux_cooldown_frac=0.8,
                        matrix_cooldown_frac=1.0, ref_steps=3250, ref_val_loss=3.2707, ref_val_loss_alt=3.26964),
        # 2x. matrix_lr: 0.018 x sqrt(2) in 7 digits
        1048576: Hparams(matrix_lr=0.0254558, matrix_beta1=0.9292893218813453, matrix_beta2=0.86565,
                         shampoo_beta=0.86565, matrix_eps=1e-8, adam_lr_embed=0.6, adam_lr_head=0.00625,
                         adam_lr_scalar=0.02, adam_beta1=0.8, adam_beta2=0.95125, adam_eps=1e-10, adam_wd=0.0,
                         aux_cooldown_frac=0.6, matrix_cooldown_frac=1.0, ref_steps=1625, ref_val_loss=3.2962,
                         ref_val_loss_alt=3.29536),
        # 4x. matrix_lr: 0.018 x 2
        2097152: Hparams(matrix_lr=0.036, matrix_beta1=0.9292893218813453, matrix_beta2=0.6561, shampoo_beta=0.87841,
                         matrix_eps=1e-8, adam_lr_embed=0.6, adam_lr_head=0.00625, adam_lr_scalar=0.02,
                         adam_beta1=0.8, adam_beta2=0.90725, adam_eps=1e-10, adam_wd=0.0, aux_cooldown_frac=0.6,
                         matrix_cooldown_frac=1.0, ref_steps=813, ref_val_loss=3.3505, ref_val_loss_alt=3.35062),
    },
    "rec19": {
        # #19 lines 392-412 (KLSOAPH's beta1, beta2, shampoo_beta and eps are its defaults); ref_val_loss is the mean
        # of the 6 public logs
        524288: Hparams(matrix_lr=0.018, matrix_beta1=0.95, matrix_beta2=0.9, shampoo_beta=0.9, matrix_eps=1e-8,
                        adam_lr_embed=0.3, adam_lr_head=0.003125, adam_lr_scalar=0.01, adam_beta1=0.8, adam_beta2=0.95,
                        adam_eps=1e-10, adam_wd=0.0, aux_cooldown_frac=0.4, matrix_cooldown_frac=1.0, ref_steps=3125,
                        ref_val_loss=3.2780033, ref_val_loss_alt=None),
    },
}
INTERP = {
    "dang_interp": {
        # 1/2x, stream K decision 2: between the dang rows of 1/4x and 1x. Written with the digits shown, not computed
        # here; the closed form is above each value.
        262144: Hparams(
            # 0.018 x sqrt(1/2)
            matrix_lr=0.0127279,
            # the same in both rows
            matrix_beta1=0.9292893218813453,
            # 1 - sqrt(0.026 x 0.14142)
            matrix_beta2=0.939362,
            # 1 - sqrt(0.05199 x 0.1)
            shampoo_beta=0.927896,
            matrix_eps=1e-8,
            # sqrt(0.3 x 0.6), sqrt(0.003125 x 0.00625), sqrt(0.01 x 0.02)
            adam_lr_embed=0.424264,
            adam_lr_head=0.00441942,
            adam_lr_scalar=0.0141421,
            # 1 - sqrt(0.56569 x 0.2)
            adam_beta1=0.663640,
            # 1 - sqrt(0.00637 x 0.025)
            adam_beta2=0.987381,
            adam_eps=1e-10, adam_wd=0.0,
            # (0.4 + 0.8) / 2
            aux_cooldown_frac=0.6,
            matrix_cooldown_frac=1.0,
            # ceil(1,703,936,000 / B); no reproduction reference
            ref_steps=6500, ref_val_loss=None, ref_val_loss_alt=None),
    },
}
N_SAVES = 8


def hparams(setting, batch_tokens):
    """The row of this setting and batch, from TABLE, else INTERP; SystemExit if neither has it, so that the training
    stops before it builds anything."""
    if setting in TABLE:
        rows = TABLE[setting]
    elif setting in INTERP:
        rows = INTERP[setting]
    else:
        raise SystemExit(f"track3_klsoap_hparams: setting {setting!r} is not in the table "
                         f"({', '.join([*TABLE, *INTERP])})")
    if batch_tokens not in rows:
        raise SystemExit(f"track3_klsoap_hparams: batch tokens {batch_tokens!r} are not in the table for {setting} "
                         f"({', '.join(map(str, rows))})")
    return rows[batch_tokens]


def save_steps(K):
    """ceil(K x j / 8) for j = 1 .. 8, in integers."""
    if not isinstance(K, int) or isinstance(K, bool) or K <= 0:
        raise ValueError(f"K must be a positive integer, not {K!r}")
    return [-(-K * j // N_SAVES) for j in range(1, N_SAVES + 1)]
