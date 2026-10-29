"""exp03 stream M: MuonH's settings per setting and batch (spec 11-1 sec. 4). Data only, standard library only: the
training copy (scripts/track3_sweep37_tuned.py) reads this one table, and hparams.json records this file's SHA-256.

TABLE[setting][batch tokens]. Every value is written with the digits of spec 11-1 sec. 4, not computed here.
  dang   Dang et al., arXiv 2610.08975v2: Table 13 and 14 and the first row of each table of F.7.1 (ref_val_loss from
         Table 13, ref_val_loss_alt from the first row of F.7.1). The values restored from the paper's rule are
         listed above each row (claude/muonh_step1_settings_2026-10-27.md sec. 2). ref_steps agrees with
         ceil(1,703,936,000 / B) of Dang et al.'s code (be3822d, llm/src/bsz_lm/recipes.py line 100).
  rec37  The code of record #37 (third_party/modded_nanogpt/track3_37_muonh.py lines 321-335); ref_val_loss is the
         mean of its 10 public logs at step 3,250 (spec 11-1 sec. 1.1).
INTERP[setting][batch tokens] holds the rows made by us, apart from TABLE (spec 11-3a sec. 2): dang_interp at 262144
(1/2x) is decision 15's interpolation between Dang et al.'s 1/4x and 1x rows, not a value of Dang et al. (the paper
gives no MuonH value there); its ref_val_loss is None, so no reproduction is checked against it. hparams() reads TABLE,
then INTERP; new code reads the rows through hparams(), never TABLE directly.
"""
from typing import NamedTuple


class Hparams(NamedTuple):
    muon_lr: float  # MuonH (the matrices of the blocks)
    muon_mu: float
    adam_lr_embed: float  # the auxiliary AdamW: embedding, head (proj) and scalars, three groups
    adam_lr_head: float
    adam_lr_scalar: float
    adam_beta1: float
    adam_beta2: float
    adam_eps: float
    adam_wd: float
    aux_cooldown_frac: float  # the last fraction of K over which the AdamW groups' lr goes linearly to 0
    matrix_cooldown_frac: float  # the same for the MuonH group
    ref_steps: int  # the length of the original run the reproduction is compared with
    ref_val_loss: float | None  # the reference of the reproduction check; None: no reproduction is checked
    ref_val_loss_alt: float | None  # recorded beside it only; None if there is none


TABLE = {
    "dang": {
        # 1/4x. Restored: the head and scalar lr of 1/4x with the embedding's factor 0.5 (0.003125, shown 0.00313, and
        # 0.01, shown 0.01), and adam_beta2 (0.95 moved by q^kappa, 1 - q times 1/2 or 1/(2 sqrt 2); agrees with every
        # digit shown)
        131072: Hparams(muon_lr=0.009, muon_mu=0.95, adam_lr_embed=0.3, adam_lr_head=0.003125, adam_lr_scalar=0.01,
                        adam_beta1=0.8, adam_beta2=0.993629, adam_eps=1e-10, adam_wd=0.0, aux_cooldown_frac=0.4,
                        matrix_cooldown_frac=1.0, ref_steps=13000, ref_val_loss=3.2629, ref_val_loss_alt=3.26346),
        # 1x. Restored: adam_beta1 as 1 - 0.2 / sqrt(2), and adam_beta2 (the rule above)
        524288: Hparams(muon_lr=0.018, muon_mu=0.95, adam_lr_embed=0.6, adam_lr_head=0.00625, adam_lr_scalar=0.02,
                        adam_beta1=0.858579, adam_beta2=0.975, adam_eps=1e-10, adam_wd=0.0, aux_cooldown_frac=0.4,
                        matrix_cooldown_frac=1.0, ref_steps=3250, ref_val_loss=3.2772, ref_val_loss_alt=3.27768),
        # 2x. Restored: muon_lr as 0.018 x sqrt(kappa), and adam_beta2 (the rule above)
        1048576: Hparams(muon_lr=0.0254558, muon_mu=0.95, adam_lr_embed=0.6, adam_lr_head=0.00625, adam_lr_scalar=0.02,
                         adam_beta1=0.9, adam_beta2=0.95125, adam_eps=1e-10, adam_wd=0.0, aux_cooldown_frac=0.4,
                         matrix_cooldown_frac=1.0, ref_steps=1625, ref_val_loss=3.3074, ref_val_loss_alt=3.30679),
        # 4x. Restored: muon_lr as 0.018 x sqrt(kappa), and adam_beta2 (the rule above)
        2097152: Hparams(muon_lr=0.036, muon_mu=0.95, adam_lr_embed=0.6, adam_lr_head=0.00625, adam_lr_scalar=0.02,
                         adam_beta1=0.9, adam_beta2=0.934418, adam_eps=1e-10, adam_wd=0.0, aux_cooldown_frac=0.4,
                         matrix_cooldown_frac=1.0, ref_steps=813, ref_val_loss=3.3715, ref_val_loss_alt=3.37098),
    },
    "rec37": {
        # #37 lines 321-335 (MuonH's mu is its default 0.95); ref_val_loss is the mean of the 10 public logs
        524288: Hparams(muon_lr=0.018, muon_mu=0.95, adam_lr_embed=0.910, adam_lr_head=0.0064, adam_lr_scalar=0.0195,
                        adam_beta1=0.8, adam_beta2=0.95, adam_eps=1e-10, adam_wd=0.001, aux_cooldown_frac=0.85,
                        matrix_cooldown_frac=1.0, ref_steps=3250, ref_val_loss=3.278635, ref_val_loss_alt=None),
    },
}
INTERP = {
    "dang_interp": {
        # 1/2x, decision 15: the log midpoint of the dang rows of 1/4x and 1x (of 1 - beta for the betas). Written
        # with the digits shown, not computed here; the closed form is above each value.
        262144: Hparams(
            # 0.018 x sqrt(1/2)
            muon_lr=0.0127279,
            muon_mu=0.95,
            # the 1x (512K) values x sqrt(1/2)
            adam_lr_embed=0.424264,
            adam_lr_head=0.00441942,
            adam_lr_scalar=0.0141421,
            # 1 - 0.2 x 2^(-1/4)
            adam_beta1=0.831821,
            # 1 - sqrt(0.025 x (1 - 0.95^(1/4)) / 2)
            adam_beta2=0.98738,
            adam_eps=1e-10, adam_wd=0.0, aux_cooldown_frac=0.4, matrix_cooldown_frac=1.0,
            # ceil(1,703,936,000 / B); no reproduction reference
            ref_steps=6500, ref_val_loss=None, ref_val_loss_alt=None),
    },
}
N_SAVES = 8


def hparams(setting, batch_tokens):
    """The row of this setting and batch, from TABLE or else INTERP; SystemExit if neither has it, so that the
    training stops before it builds anything."""
    if setting in TABLE:
        rows = TABLE[setting]
    elif setting in INTERP:
        rows = INTERP[setting]
    else:
        raise SystemExit(f"track3_muonh_hparams: setting {setting!r} is not in the table "
                         f"({', '.join([*TABLE, *INTERP])})")
    if batch_tokens not in rows:
        raise SystemExit(f"track3_muonh_hparams: batch tokens {batch_tokens!r} are not in the table for {setting} "
                         f"({', '.join(map(str, rows))})")
    return rows[batch_tokens]


def save_steps(K):
    """ceil(K x j / 8) for j = 1 .. 8, in integers."""
    if not isinstance(K, int) or isinstance(K, bool) or K <= 0:
        raise ValueError(f"K must be a positive integer, not {K!r}")
    return [-(-K * j // N_SAVES) for j in range(1, N_SAVES + 1)]
