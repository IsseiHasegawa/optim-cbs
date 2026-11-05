"""exp03 TODO12 (spec 14-1 sec. 3, todo/todo12.md): the settings of the MuonW / MuonH / Muon comparison. Data and
resolve() only, standard library only: the two training copies (scripts/track3_cmp_w.py, scripts/track3_cmp_h.py),
the checks and the ledger read this one table, and the ledger records this file's SHA-256.

Every value is written with the digits of spec 14-1 sec. 3.1 to 3.3, not computed here; the comment above each row
gives its source. A row added later changes only this file's SHA-256, and only test A2 is run again (spec 14-1 sec. 0).
This table is the plan's own (decision S3): scripts/track3_muonh_hparams.py is not read.

    pair w: muonw (MuonW, #36's copy) and muon1 (the same with the matrices' weight decay 0)
    pair h: muonh (MuonH, #37's copy) and muon2 (the same without the hyperball step, with its own matrix lr)
"""
from typing import NamedTuple

PAIRS = {"w": ("muonw", "muon1"), "h": ("muonh", "muon2")}
SETTINGS = ("rec", "dang")
RESTORABLE = ("muon1", "muon2")  # test B4: the removed part put back


class HparamsW(NamedTuple):
    batch_tokens: int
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
    cooldown_frac: float  # one cooldown for every group (set_hparams of #36)
    ref_steps: int  # the reference run's K
    ref_val_loss: float  # the reference run's final val loss


class RowH(NamedTuple):
    batch_tokens: int
    muon_lr: float  # MuonH (the matrices of the blocks); MuonH has no weight decay
    muon_mu: float
    adam_lr_embed: float
    adam_lr_head: float
    adam_lr_scalar: float
    adam_beta1: float
    adam_beta2: float
    adam_eps: float
    adam_wd: float
    aux_cooldown_frac: float  # cooldown of the three AdamW groups
    matrix_cooldown_frac: float  # cooldown of the matrices
    ref_steps: int
    ref_val_loss: float


class HparamsH(NamedTuple):
    batch_tokens: int
    muon_lr: float
    muon_mu: float
    adam_lr_embed: float
    adam_lr_head: float
    adam_lr_scalar: float
    adam_beta1: float
    adam_beta2: float
    adam_eps: float
    adam_wd: float
    aux_cooldown_frac: float
    matrix_cooldown_frac: float
    ref_steps: int
    ref_val_loss: float
    hyperball: bool  # True: scale_invariant_update_ (MuonH); False: W - lr U (muon2)


# spec 14-1 sec. 3.1
TABLE_W = {
    # #36's record code (third_party/modded_nanogpt/track3_36_muon.py) lines 287-292 and 301; mu is Muon's default
    # (line 191). ref: the Track 3 README (4ea6b93) line 93, 3,250 steps, 3.2787 (n = 10)
    ("rec", 524288): HparamsW(batch_tokens=524288, muon_lr=0.025, muon_wd=0.05, muon_mu=0.95, adam_lr_embed=0.7,
                              adam_lr_head=0.004, adam_lr_scalar=0.015, adam_beta1=0.8, adam_beta2=0.95,
                              adam_eps=1e-10, adam_wd=0.001, cooldown_frac=0.7, ref_steps=3250, ref_val_loss=3.2787),
    # the rows of scripts/track3_tuned_hparams.py (TODO8), the same values
    ("dang", 131072): HparamsW(batch_tokens=131072, muon_lr=0.0176777, muon_wd=0.025, muon_mu=0.95,
                               adam_lr_embed=0.494974, adam_lr_head=0.00282842, adam_lr_scalar=0.0106066,
                               adam_beta1=0.8, adam_beta2=0.993629, adam_eps=1e-10, adam_wd=0.001, cooldown_frac=0.8,
                               ref_steps=13000, ref_val_loss=3.2656),
    # the same (Dang et al.'s setting at 256K)
    ("dang", 262144): HparamsW(batch_tokens=262144, muon_lr=0.0210224, muon_wd=0.05, muon_mu=0.95,
                               adam_lr_embed=0.588627, adam_lr_head=0.00336358, adam_lr_scalar=0.0126134,
                               adam_beta1=0.8, adam_beta2=0.984992, adam_eps=1e-10, adam_wd=0.001, cooldown_frac=0.8,
                               ref_steps=6500, ref_val_loss=3.2678),
    # the same
    ("dang", 524288): HparamsW(batch_tokens=524288, muon_lr=0.025, muon_wd=0.05, muon_mu=0.95, adam_lr_embed=0.7,
                               adam_lr_head=0.004, adam_lr_scalar=0.015, adam_beta1=0.8, adam_beta2=0.964645,
                               adam_eps=1e-10, adam_wd=0.001, cooldown_frac=0.7, ref_steps=3250, ref_val_loss=3.2774),
    # the same
    ("dang", 1048576): HparamsW(batch_tokens=1048576, muon_lr=0.025, muon_wd=0.1, muon_mu=0.95,
                                adam_lr_embed=0.989949, adam_lr_head=0.00565685, adam_lr_scalar=0.0212132,
                                adam_beta1=0.8, adam_beta2=0.930539, adam_eps=1e-10, adam_wd=0.001, cooldown_frac=0.8,
                                ref_steps=1625, ref_val_loss=3.3108),
    # the same
    ("dang", 2097152): HparamsW(batch_tokens=2097152, muon_lr=0.025, muon_wd=0.1, muon_mu=0.95, adam_lr_embed=0.7,
                                adam_lr_head=0.004, adam_lr_scalar=0.015, adam_beta1=0.858579, adam_beta2=0.907,
                                adam_eps=1e-10, adam_wd=0.001, cooldown_frac=0.4, ref_steps=813,
                                ref_val_loss=3.3659),
}

# spec 14-1 sec. 3.2. Dang et al.'s public code (be3822d): llm/configs/protocol.yaml line 39, H/muon has the matrices'
# cooldown full (1.0); llm/src/bsz_lm/recipes.py lines 106-108, the hyperball setting keeps the matrices' and the
# auxiliary weight decay at 0; the auxiliary Adam's eps is 1e-10 (optimizers.py line 369). The 1/2x (262144) dang row
# is the plan's own, not Dang et al.'s (todo12.md stage 3-1, U3; spec 14-4 sec. 3).
TABLE_H = {
    # #37's record code (third_party/modded_nanogpt/track3_37_muonh.py) lines 321-335; mu is MuonH's default
    # (line 212). ref: the Track 3 README (4ea6b93) line 94, 3,250 steps, 3.2786 (n = 10)
    ("rec", 524288): RowH(batch_tokens=524288, muon_lr=0.018, muon_mu=0.95, adam_lr_embed=0.91, adam_lr_head=0.0064,
                          adam_lr_scalar=0.0195, adam_beta1=0.8, adam_beta2=0.95, adam_eps=1e-10, adam_wd=0.001,
                          aux_cooldown_frac=0.85, matrix_cooldown_frac=1.0, ref_steps=3250, ref_val_loss=3.2786),
    # Dang et al. Table 13 and 14, Table 15 row 1 (beta2 to 5 digits). adam_lr_head and adam_lr_scalar are the 512K
    # values x 0.5 (computed: F.7, "the three auxiliary lrs move by the same factor"; agrees with the 0.00313 shown)
    ("dang", 131072): RowH(batch_tokens=131072, muon_lr=0.009, muon_mu=0.95, adam_lr_embed=0.3,
                           adam_lr_head=0.003125, adam_lr_scalar=0.01, adam_beta1=0.8, adam_beta2=0.99363,
                           adam_eps=1e-10, adam_wd=0, aux_cooldown_frac=0.4, matrix_cooldown_frac=1.0,
                           ref_steps=13000, ref_val_loss=3.2629),
    # todo12.md stage 3-1, U3. From the two dang rows beside it (131072, 524288): the lrs (the matrices' and the three
    # auxiliary ones) are the geometric means of their values, beta1 and beta2 the geometric means of 1 - beta, and
    # the weight decay, the cooldowns and eps are the same in both. Made as pair w's 262144 row (Dang et al.'s 256K
    # setting) is. Not a value of Dang et al.'s table, so ref_val_loss is None; ref_steps is pair w's 262144 one, 6500
    ("dang", 262144): RowH(batch_tokens=262144, muon_lr=0.0127279, muon_mu=0.95, adam_lr_embed=0.424264,
                           adam_lr_head=0.00441942, adam_lr_scalar=0.0141421, adam_beta1=0.83182, adam_beta2=0.98738,
                           adam_eps=1e-10, adam_wd=0, aux_cooldown_frac=0.4, matrix_cooldown_frac=1.0,
                           ref_steps=6500, ref_val_loss=None),
    # Table 13 and 14, Table 16 row 1 (beta1 to 5 digits)
    ("dang", 524288): RowH(batch_tokens=524288, muon_lr=0.018, muon_mu=0.95, adam_lr_embed=0.6, adam_lr_head=0.00625,
                           adam_lr_scalar=0.02, adam_beta1=0.85858, adam_beta2=0.975, adam_eps=1e-10, adam_wd=0,
                           aux_cooldown_frac=0.4, matrix_cooldown_frac=1.0, ref_steps=3250, ref_val_loss=3.2772),
    # Table 13 and 14, Table 17 row 1 (the matrix lr and beta2 to 5 digits)
    ("dang", 1048576): RowH(batch_tokens=1048576, muon_lr=0.025456, muon_mu=0.95, adam_lr_embed=0.6,
                            adam_lr_head=0.00625, adam_lr_scalar=0.02, adam_beta1=0.9, adam_beta2=0.95125,
                            adam_eps=1e-10, adam_wd=0, aux_cooldown_frac=0.4, matrix_cooldown_frac=1.0,
                            ref_steps=1625, ref_val_loss=3.3074),
    # Table 13 and 14, Table 18 row 1 (beta2 to 5 digits)
    ("dang", 2097152): RowH(batch_tokens=2097152, muon_lr=0.036, muon_mu=0.95, adam_lr_embed=0.6,
                            adam_lr_head=0.00625, adam_lr_scalar=0.02, adam_beta1=0.9, adam_beta2=0.93442,
                            adam_eps=1e-10, adam_wd=0, aux_cooldown_frac=0.4, matrix_cooldown_frac=1.0,
                            ref_steps=813, ref_val_loss=3.3715),
}

# spec 14-1 sec. 3.3 (decision S6, proposal P6): muon2's matrix lr, the centre of the plan's three 1x points. The other
# dang batches (todo12.md stage 3-1, U2; spec 14-4 sec. 3): 0.025 x the ratio of Dang et al.'s MuonH matrix lr to its
# 1x one, 1/2 at 1/4x, sqrt(2) at 2x (the table's 0.025456 is 0.018 x sqrt(2) rounded), 2 at 4x, and 1/sqrt(2) at 1/2x
# (U3's geometric mean); sqrt(2) is not rounded before the product, which is written to 7 decimals
MUON2_BASE_LR = {("rec", 524288): 0.025, ("dang", 131072): 0.0125, ("dang", 262144): 0.0176777,
                 ("dang", 524288): 0.025, ("dang", 1048576): 0.0353553, ("dang", 2097152): 0.05}


def _fail(text):
    raise SystemExit(f"track3_cmp_hparams: {text}")


def resolve(pair, cfg, batch_tokens):
    """(the settings to train with, a dict of the row used and of what was overridden) for pair w or h (spec 14-1
    sec. 3.4). cfg needs .method, .setting, .mu (None or a number), .lr_mult and .restore (scripts/track3_cmp_common.py
    CmpConfig). SystemExit, before anything is built, if the combination is not in the table."""
    if pair not in PAIRS:
        _fail(f"pair {pair!r} is not one of {', '.join(PAIRS)}")
    method, setting = cfg.method, cfg.setting
    if method not in PAIRS[pair]:
        _fail(f"method {method!r} is not one of pair {pair} ({', '.join(PAIRS[pair])})")
    if setting not in SETTINGS:
        _fail(f"setting {setting!r} is not one of {', '.join(SETTINGS)}")
    if cfg.restore and method not in RESTORABLE:
        _fail(f"restore is only for {', '.join(RESTORABLE)}, not {method}")
    table = TABLE_W if pair == "w" else TABLE_H
    key = (setting, batch_tokens)
    if key not in table:
        _fail(f"({setting}, {batch_tokens!r}) is not in the table of pair {pair} "
              f"({', '.join(f'{s} {b}' for s, b in table)})")
    row = table[key]
    if pair == "w":
        hp = row
        if method == "muon1" and not cfg.restore:
            hp = hp._replace(muon_wd=0.0)
    else:
        hp = HparamsH(**row._asdict(), hyperball=True)
        if method == "muon2" and not cfg.restore:
            if key not in MUON2_BASE_LR:
                _fail(f"muon2 has no base lr for ({setting}, {batch_tokens}) "
                      f"(only {', '.join(f'{s} {b}' for s, b in MUON2_BASE_LR)})")
            hp = hp._replace(hyperball=False, muon_lr=MUON2_BASE_LR[key])
    if cfg.mu is not None:
        if not 0 <= cfg.mu < 1:
            _fail(f"mu {cfg.mu!r} is not in [0, 1)")
        hp = hp._replace(muon_mu=cfg.mu)
    if not cfg.lr_mult > 0:
        _fail(f"lr_mult {cfg.lr_mult!r} is not positive")
    hp = hp._replace(muon_lr=hp.muon_lr * cfg.lr_mult)  # the matrices only; the auxiliary lrs are not multiplied
    base = row._asdict()
    used = hp._asdict()
    changed = {k: dict(row=base[k], used=used[k]) for k in base if base[k] != used[k]}
    source = dict(pair=pair, method=method, setting=setting, batch_tokens=batch_tokens, row=base,
                  restore=bool(cfg.restore), mu=cfg.mu, lr_mult=cfg.lr_mult,
                  muon2_base_lr=MUON2_BASE_LR.get(key) if method == "muon2" else None,
                  hyperball=used.get("hyperball"), changed=changed)
    return hp, source
