"""exp03 TODO8: MuonW's settings per batch, the values Dang et al. tuned per batch on Track 3 (spec 10-5 sec. 3,
todo/todo8.md). Data only, standard library only: the training copy (scripts/track3_sweep36_tuned.py), the check, the
ledger, the plan and the fit all read this one table, and the ledger records this file's SHA-256.

Every value is written with the digits of todo8.md's table, not computed here. Source: Dang et al., arXiv 2610.08975v2
(Table 4, 11 and 12; p. 41 and 43), checked against the PDF (todo8.md). The comment above each row says, from todo8.md,
which values are printed in the paper, which were restored from the paper's rule and which are only shown to 3 digits.
"""
from typing import NamedTuple


class Hparams(NamedTuple):
    muon_lr: float  # Muon (the matrices of the blocks)
    muon_wd: float
    muon_mu: float
    adam_lr_embed: float  # the auxiliary AdamW: embedding, head (proj) and scalars, three groups
    adam_lr_head: float
    adam_lr_scalar: float
    adam_beta1: float
    adam_beta2: float
    adam_eps: float
    adam_wd: float
    cooldown_frac: float  # the last fraction of K over which the lr goes linearly to 0, both optimizers
    dang_steps: int  # Dang et al.'s run length: the first K of each batch (spec 10-5 sec. 8)
    dang_val_loss: float  # Dang et al.'s final val loss: the reference of the reproduction check


TABLE = {
    # 1/4x: Table 4 (p. 41) = Table 11 and 12 at 128K; printed values
    131072: Hparams(muon_lr=0.0176777, muon_wd=0.025, muon_mu=0.95, adam_lr_embed=0.494974, adam_lr_head=0.00282842,
                    adam_lr_scalar=0.0106066, adam_beta1=0.8, adam_beta2=0.993629, adam_eps=1e-10, adam_wd=0.001,
                    cooldown_frac=0.8, dang_steps=13000, dang_val_loss=3.2656),
    # 1/2x: p. 43, the coordinate descent at 256K, which did not move; printed values
    262144: Hparams(muon_lr=0.0210224, muon_wd=0.05, muon_mu=0.95, adam_lr_embed=0.588627, adam_lr_head=0.00336358,
                    adam_lr_scalar=0.0126134, adam_beta1=0.8, adam_beta2=0.984992, adam_eps=1e-10, adam_wd=0.001,
                    cooldown_frac=0.8, dang_steps=6500, dang_val_loss=3.2678),
    # 1x: Table 11 and 12; printed values except adam_beta2, restored as 1 - 0.05 / sqrt(2) (agrees with the 0.965
    # shown)
    524288: Hparams(muon_lr=0.025, muon_wd=0.05, muon_mu=0.95, adam_lr_embed=0.7, adam_lr_head=0.004,
                    adam_lr_scalar=0.015, adam_beta1=0.8, adam_beta2=0.964645, adam_eps=1e-10, adam_wd=0.001,
                    cooldown_frac=0.7, dang_steps=3250, dang_val_loss=3.2774),
    # 2x: Table 11 and 12; printed values except the three adam_lr, restored as 512K's x sqrt(2), and adam_beta2,
    # restored as 0.964645^2 (both agree with the values shown)
    1048576: Hparams(muon_lr=0.025, muon_wd=0.1, muon_mu=0.95, adam_lr_embed=0.989949, adam_lr_head=0.00565685,
                     adam_lr_scalar=0.0212132, adam_beta1=0.8, adam_beta2=0.930539, adam_eps=1e-10, adam_wd=0.001,
                     cooldown_frac=0.8, dang_steps=1625, dang_val_loss=3.3108),
    # 4x: Table 11 and 12; printed values except adam_beta1, restored as 1 - 0.2 / sqrt(2), and adam_beta2, the
    # 3-digit value shown (it could not be restored)
    2097152: Hparams(muon_lr=0.025, muon_wd=0.1, muon_mu=0.95, adam_lr_embed=0.7, adam_lr_head=0.004,
                     adam_lr_scalar=0.015, adam_beta1=0.858579, adam_beta2=0.907, adam_eps=1e-10, adam_wd=0.001,
                     cooldown_frac=0.4, dang_steps=813, dang_val_loss=3.3659),
}
N_SAVES = 8  # todo8.md (decision G1): the first run of each batch saves at the 8 equal parts of its length


def hparams(batch_tokens):
    """The row of this batch; SystemExit if the batch is not in the table, so that the training stops before it
    builds anything."""
    if batch_tokens not in TABLE:
        raise SystemExit(f"track3_tuned_hparams: batch tokens {batch_tokens!r} are not in the table "
                         f"({', '.join(map(str, TABLE))})")
    return TABLE[batch_tokens]


def save_steps(K):
    """ceil(K x j / 8) for j = 1 .. 8, in integers."""
    if not isinstance(K, int) or isinstance(K, bool) or K <= 0:
        raise ValueError(f"K must be a positive integer, not {K!r}")
    return [-(-K * j // N_SAVES) for j in range(1, N_SAVES + 1)]
