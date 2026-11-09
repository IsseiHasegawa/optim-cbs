"""Check of one TODO12 training run's records (spec 14-3 sec. 5; exp03 TODO12 stage 2 on). Standard library only.

    python scripts/track3_cmp_run_check.py <SWEEP_OUT dir>

The items of scripts/track3_sweep_check.py (not changed; eval_steps, check_saves and read_rows are imported from it),
with the settings of the TODO12 copies (scripts/track3_cmp_w.py, scripts/track3_cmp_h.py) instead of #36's:
  - settings: hparams.json's cmp.resolved equals scripts/track3_cmp_hparams.resolve() run again on the run's cmp.config
    and batch, its row equals the same, and every group has the initial_lr, weight_decay, betas and eps (the auxiliary
    AdamW), mu and weight_decay (the matrices; none for MuonH) and hyperball (pair h) of that return value;
  - lr: exactly one lr line for each step 0 .. K-1, and every group's lr at every step == the copy's set_hparams
    computed again here with the same expressions in the same order: progress = step / K; eta = 1.0 if
    progress < 1 - cooldown_frac, else (1 - progress) / cooldown_frac; lr = initial_lr * eta. Pair w has one
    cooldown_frac for every group (track3_cmp_w.py lines 321-330); pair h has the auxiliary groups' aux_cooldown_frac
    and the matrices' matrix_cooldown_frac (track3_cmp_h.py lines 357-374);
  - the eval steps: eval_steps(B, K, I) with the eval interval of summary.json's config (step 0 included), each line's
    tokens = step x B;
  - every val loss is finite; the consumed tokens are K x B (the summary's shard plan, and the eval at step K);
  - the saves, if the run had SWEEP_SAVE_STEPS: a save line for each step, the file there, its SHA-256 computed here
    equal to the line's;
  - the record of the 72 matrices, if it was on: matrix_geometry.f64 has K rows, whose step column is exactly
    0, 1, ..., K-1, and matrix_geometry.json says K rows.
Prints the result as JSON; exit 0 only if every check holds, 1 (with the reasons) if not.
"""
import argparse
import json
import math
import sys
from array import array
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import track3_cmp_hparams as H  # noqa: E402  (standard library only)
from track3_sweep_check import check_saves, eval_steps, read_rows  # noqa: E402

# The group names of the copies' hparams.json (track3_sweep_common.group_names: <class>_g<group>)
GROUPS = {"w": ("adamw_g0", "adamw_g1", "adamw_g2", "muon_g0"), "h": ("adamw_g0", "adamw_g1", "adamw_g2", "muonh_g0")}
AUX_LR = ("adam_lr_embed", "adam_lr_head", "adam_lr_scalar")  # the three AdamW groups, in the order they are made
MATRIX_FILE, MATRIX_META = "matrix_geometry.f64", "matrix_geometry.json"


def set_hparams_lr(initial_lr, step, train_steps, cooldown_frac):
    """The copies' set_hparams for one group, the same expressions in the same order."""
    progress = step / train_steps
    assert 0 <= progress < 1
    if progress < 1 - cooldown_frac:
        eta = 1.0
    else:
        eta = (1 - progress) / cooldown_frac
    return initial_lr * eta


def expected(pair, hp):
    """[[(initial_lr, cooldown_frac) per group] per optimizer] and {group name: {key: value}} of a resolve() value."""
    aux = [getattr(hp, k) for k in AUX_LR]
    if pair == "w":
        lrs = [[(lr, hp.cooldown_frac) for lr in aux], [(hp.muon_lr, hp.cooldown_frac)]]
        matrix = dict(initial_lr=hp.muon_lr, weight_decay=hp.muon_wd, mu=hp.muon_mu)
    else:
        lrs = [[(lr, hp.aux_cooldown_frac) for lr in aux], [(hp.muon_lr, hp.matrix_cooldown_frac)]]
        matrix = dict(initial_lr=hp.muon_lr, weight_decay=None, mu=hp.muon_mu, hyperball=hp.hyperball)
    groups = {name: dict(initial_lr=lr, weight_decay=hp.adam_wd, betas=[hp.adam_beta1, hp.adam_beta2],
                         eps=hp.adam_eps) for name, lr in zip(GROUPS[pair][:3], aux)}
    groups[GROUPS[pair][3]] = matrix
    return lrs, groups


def check_settings(used, B):
    """(pair, resolve() value or None, reasons) of hparams.json against the table."""
    if not isinstance(used, dict) or not isinstance(used.get("cmp"), dict):
        return None, None, ["hparams.json has no cmp object"]
    c = used["cmp"]
    config = c.get("config") or {}
    pair = config.get("pair")
    if pair not in GROUPS:
        return None, None, [f"hparams.json cmp.config.pair is {pair!r}, not w or h"]
    cfg = SimpleNamespace(method=config.get("method"), setting=config.get("setting"), mu=config.get("mu"),
                          lr_mult=config.get("lr_mult"), restore=config.get("restore"))
    try:
        hp, _ = H.resolve(pair, cfg, B)
    except SystemExit as e:
        return pair, None, [f"resolve() refuses the run's settings: {e}"]
    reasons = []
    want = hp._asdict()
    if c.get("resolved") != want:
        reasons.append(f"hparams.json cmp.resolved {c.get('resolved')!r} is not resolve()'s {want!r}")
    if used.get("row") != want:
        reasons.append(f"hparams.json row {used.get('row')!r} is not resolve()'s {want!r}")
    if used.get("batch_tokens") != B:
        reasons.append(f"hparams.json batch_tokens {used.get('batch_tokens')!r}, the run's {B}")
    groups = used.get("groups")
    _, want_groups = expected(pair, hp)
    if not isinstance(groups, dict) or sorted(groups) != sorted(want_groups):
        reasons.append(f"hparams.json groups {sorted(groups) if isinstance(groups, dict) else groups!r}, "
                       f"{sorted(want_groups)} expected")
        return pair, hp, reasons
    for name, values in want_groups.items():
        for key, value in values.items():
            got = groups[name].get(key) if isinstance(groups[name], dict) else None
            if got != value or type(got) is not type(value):
                reasons.append(f"hparams.json {name} {key} {got!r}, resolve()'s {value!r}")
    return pair, hp, reasons


def check_lr(rows, pair, hp, K):
    """(result, reasons) of the lr lines against the copy's schedule."""
    lrs, _ = expected(pair, hp)
    lr_rows = [(n, r) for n, r in rows if r.get("kind") == "lr"]
    steps = [r.get("step") for _, r in lr_rows]
    reasons = []
    if steps != list(range(K)):
        reasons.append(f"the lr lines are not exactly one per step 0..{K - 1}: {len(lr_rows)} lines, steps "
                       f"{steps[:3]}..{steps[-3:]}")
    mismatches, first = 0, None
    shape = [len(g) for g in lrs]
    for n, r in lr_rows:
        step, got = r.get("step"), r.get("lr")
        if (not isinstance(step, int) or isinstance(step, bool) or not 0 <= step < K or not isinstance(got, list)
                or [len(g) if isinstance(g, list) else None for g in got] != shape):
            mismatches += 1
            first = first or dict(line=n, step=step, reason=f"lr has the shape {got!r}, {shape} expected")
            continue
        for oi, groups in enumerate(got):
            for gi, value in enumerate(groups):
                initial, cooldown = lrs[oi][gi]
                want = set_hparams_lr(initial, step, K, cooldown)
                if not (type(value) is float and value == want):
                    mismatches += 1
                    first = first or dict(line=n, step=step, optimizer=oi, group=gi, recorded=repr(value),
                                          expected=repr(want))
    if mismatches:
        reasons.append(f"{mismatches} lr values differ from the copy's schedule; the first at step {first['step']}")
    return dict(n_lr_lines=len(lr_rows), lr_mismatches=mismatches, first_lr_mismatch=first,
                cooldown=dict(w=dict(all=hp.cooldown_frac)) if pair == "w" else
                dict(h=dict(aux=hp.aux_cooldown_frac, matrix=hp.matrix_cooldown_frac))), reasons


def matrix_steps(out_dir):
    """(rows, the step column, problem or None) of matrix_geometry.f64, with matrix_geometry.json's rows."""
    meta_path, data_path = Path(out_dir) / MATRIX_META, Path(out_dir) / MATRIX_FILE
    try:
        meta = json.loads(meta_path.read_text())
        data = data_path.read_bytes()
    except (OSError, ValueError) as e:
        return None, None, None, f"the matrix record cannot be read: {type(e).__name__}: {e}"
    per = meta.get("values_per_row")
    if not isinstance(per, int) or per < 1 or len(data) % (8 * per):
        return None, None, meta.get("rows"), f"{data_path} has {len(data)} bytes, not rows of {per} float64"
    values = array("d")
    values.frombytes(data)
    if sys.byteorder != "little":
        values.byteswap()  # the file is little-endian float64
    rows = len(values) // per
    return rows, [values[i * per] for i in range(rows)], meta.get("rows"), None


def check(out_dir):
    out_dir = Path(out_dir)
    result = dict(sweep_out=str(out_dir))
    try:
        summary = json.loads((out_dir / "summary.json").read_text())
        rows = read_rows(out_dir / "metrics.jsonl")
        used = json.loads((out_dir / "hparams.json").read_text())
    except (OSError, ValueError) as e:
        return dict(result, verdict="fail", reasons=[f"the records cannot be read: {type(e).__name__}: {e}"])
    cfg = summary.get("config", {})
    B, K, I = cfg.get("batch_tokens"), cfg.get("train_steps"), cfg.get("eval_tokens")
    if not all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in (B, K, I)):
        return dict(result, verdict="fail", reasons=[f"summary.json config has no valid batch_tokens, train_steps "
                                                     f"and eval_tokens: {cfg}"])
    result.update(batch_tokens=B, train_steps=K, eval_tokens=I, summary_finished=summary.get("finished"))
    reasons = []

    pair, hp, bad = check_settings(used, B)
    result.update(pair=pair, resolved=None if hp is None else hp._asdict(), settings_mismatches=bad)
    reasons += bad
    if hp is not None:
        lr_result, bad = check_lr(rows, pair, hp, K)
        result.update(lr_result)
        reasons += bad
    else:
        reasons.append("the lr is not checked: no resolve() value")

    evals = [r for _, r in rows if r.get("kind") == "eval"]
    got = [r.get("step") for r in evals]
    want = eval_steps(B, K, I)
    result.update(n_eval_lines=len(evals), eval_steps=got)
    if got != want:
        missing, extra = sorted(set(want) - set(got)), sorted(set(got) - set(want))
        reasons.append(f"the eval steps are not eval_steps(B, K, I): missing {missing}, unexpected {extra}"
                       + (", or out of order or repeated" if not (missing or extra) else ""))
    bad_tokens = [r.get("step") for r in evals
                  if not isinstance(r.get("step"), int) or r.get("tokens") != r["step"] * B]
    if bad_tokens:
        reasons.append(f"eval lines whose tokens are not step x B: steps {bad_tokens}")
    nonfinite = [r.get("step") for r in evals
                 if not isinstance(r.get("val_loss"), (int, float)) or not math.isfinite(r["val_loss"])]
    result["val_loss_all_finite"] = not nonfinite
    if nonfinite:
        reasons.append(f"val losses not finite at steps {nonfinite}")
    consumed = summary.get("shard_plan", {}).get("consumed_tokens")
    result["consumed_tokens"] = consumed
    if consumed != K * B:
        reasons.append(f"consumed tokens {consumed}, K x B = {K * B} expected")
    if not evals or evals[-1].get("step") != K or evals[-1].get("tokens") != K * B:
        reasons.append(f"the last eval is not at step K = {K} with K x B tokens")

    save_steps = cfg.get("save_steps") or []
    result["save_steps"] = save_steps
    if save_steps:
        result["saves"], bad = check_saves(rows, save_steps)
        reasons += bad
    elif any(r.get("kind") == "save" for _, r in rows):
        reasons.append("save lines in a run without SWEEP_SAVE_STEPS")

    record = ((used.get("cmp") or {}).get("config") or {}).get("record_matrix")
    result["record_matrix"] = record
    if record is True:
        n, steps, meta_rows, problem = matrix_steps(out_dir)
        result.update(matrix_rows=n, matrix_meta_rows=meta_rows)
        if problem:
            reasons.append(problem)
        else:
            if n != K:
                reasons.append(f"the matrix record has {n} rows, K = {K} expected")
            if meta_rows != n:
                reasons.append(f"{MATRIX_META} says {meta_rows} rows, {MATRIX_FILE} has {n}")
            if steps != [float(s) for s in range(K)]:
                wrong = next((i for i, s in enumerate(steps) if s != i), len(steps))
                reasons.append(f"the matrix record's step column is not exactly 0..{K - 1} (first difference at row "
                               f"{wrong})")
    elif record is not False:
        reasons.append(f"hparams.json cmp.config.record_matrix is {record!r}, not true or false")
    return dict(result, verdict="fail" if reasons else "pass", reasons=reasons)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("sweep_out")
    args = ap.parse_args(argv)
    result = check(args.sweep_out)
    print(json.dumps(result, indent=1, allow_nan=False, default=repr))
    if result["reasons"]:
        print(f"track3_cmp_run_check: fail: {'; '.join(result['reasons'])}", file=sys.stderr)
    return 0 if result["verdict"] == "pass" else 1


if __name__ == "__main__":
    sys.exit(main())
