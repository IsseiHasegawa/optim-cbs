"""Check of one stream M training run's records (spec 11-2 sec. 7.1, todo/todo9.md stage 0). Standard library only.

    python scripts/track3_muonh_check.py <SWEEP_OUT> --setting <dang|rec37> --ledger <ledger>

The checks of scripts/track3_sweep_check.py (its helpers are imported, the file is not changed): the eval steps, tokens
= step x B, finite val losses, the consumed tokens K x B, and the save lines, files and SHA-256; and:
  - lr: exactly one line per step 0..K-1, and each group's lr == its initial_lr x #37's multiplier with that group's
    own cooldown_frac (track3_sweep_check.ref_lr, #37's order of operations): adamw_g0..adamw_g2 from adam_lr_embed,
    adam_lr_head and adam_lr_scalar with aux_cooldown_frac, muonh_g0 from muon_lr with matrix_cooldown_frac;
  - summary.json's group names are adamw_g0..adamw_g2 and muonh_g0;
  - hparams.json: the setting and the row of track3_muonh_hparams.hparams(setting, B), each group's initial_lr,
    weight_decay, betas, eps (AdamW) or mu (MuonH) and cooldown_frac, and its table_sha256 and cbs_sha256 equal to the
    ledger's code_sha256 of the table and of the hooks;
  - grad lines: one per record step, with every field; their values are never read out.
Prints the result as JSON (no value of a grad line); exit 0 if every check holds, 1 if not.
"""
import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import track3_muonh_hparams as HP  # noqa: E402
import track3_sweep_check as SC  # noqa: E402

TABLE_FILE, CBS_FILE = "scripts/track3_muonh_hparams.py", "scripts/track3_sweep37_cbs.py"
GROUP_NAMES = [["adamw_g0", "adamw_g1", "adamw_g2"], ["muonh_g0"]]
LR_FIELDS = {"adamw_g0": "adam_lr_embed", "adamw_g1": "adam_lr_head", "adamw_g2": "adam_lr_scalar",
             "muonh_g0": "muon_lr"}
GRAD_FIELDS = ("kind", "step", "tokens", "batch_tokens", "first_mb_tokens", "first_mb_sqsum", "batch_sqsum",
               "update_norm", "train_loss_first_mb", "train_loss_batch")


def record_steps(B, K, interval):
    """{0} + {ceil(m interval / B) < K} (track3_sweep_common.record_steps), integers only."""
    out, m = {0}, 1
    while SC.ceil_div(m * interval, B) < K:
        out.add(SC.ceil_div(m * interval, B))
        m += 1
    return sorted(out)


def expected_groups(row):
    """{group name: {key: value}} that hparams.json must hold for the row."""
    out = {}
    for name, lr in LR_FIELDS.items():
        if name.startswith("muonh"):
            out[name] = dict(initial_lr=row.muon_lr, mu=row.muon_mu, cooldown_frac=row.matrix_cooldown_frac)
        else:
            out[name] = dict(initial_lr=getattr(row, lr), weight_decay=row.adam_wd,
                             betas=[row.adam_beta1, row.adam_beta2], eps=row.adam_eps,
                             cooldown_frac=row.aux_cooldown_frac)
    return out


def hparams_mismatches(used, setting, B, rec):
    try:
        row = HP.hparams(setting, B)
    except SystemExit as e:
        return [str(e)]
    if not isinstance(used, dict):
        return ["hparams.json is not a JSON object"]
    out = []
    if used.get("setting") != setting:
        out.append(f"hparams.json setting {used.get('setting')!r}, {setting!r} expected")
    if used.get("batch_tokens") != B:
        out.append(f"hparams.json batch_tokens {used.get('batch_tokens')!r}, the run's {B}")
    if used.get("row") != row._asdict():
        out.append(f"hparams.json row {used.get('row')!r} is not the table's {row._asdict()!r}")
    groups = used.get("groups")
    want = expected_groups(row)
    if not isinstance(groups, dict) or sorted(groups) != sorted(want):
        return out + [f"hparams.json groups {sorted(groups) if isinstance(groups, dict) else groups!r}, "
                      f"{sorted(want)} expected"]
    for name, values in want.items():
        for key, value in values.items():
            got = groups[name].get(key) if isinstance(groups[name], dict) else None
            if got != value:
                out.append(f"hparams.json {name} {key} {got!r}, the table's {value!r}")
    code = (rec or {}).get("code_sha256") or {}
    for key, rel in (("table_sha256", TABLE_FILE), ("cbs_sha256", CBS_FILE)):
        if used.get(key) != code.get(rel) or not code.get(rel):
            out.append(f"hparams.json {key} {used.get(key)!r}, the ledger's {rel} {code.get(rel)!r}")
    return out


def check(out_dir, setting, ledger):
    out_dir = Path(out_dir)
    result = dict(sweep_out=str(out_dir), setting=setting, ledger=str(ledger))
    try:
        rec = json.loads(Path(ledger).read_text())
        summary = json.loads((out_dir / "summary.json").read_text())
        rows = SC.read_rows(out_dir / "metrics.jsonl")
        used = json.loads((out_dir / "hparams.json").read_text())
    except (OSError, ValueError) as e:
        return dict(result, verdict="fail", reasons=[f"the records cannot be read: {type(e).__name__}"])
    reasons = []
    if rec.get("setting") != setting:
        reasons.append(f"the ledger's setting is {rec.get('setting')!r}, not {setting!r}")
    cfg = summary.get("config", {})
    B, K, I = cfg.get("batch_tokens"), cfg.get("train_steps"), cfg.get("eval_tokens")
    R = cfg.get("record_tokens")
    if not all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in (B, K, I, R)):
        return dict(result, verdict="fail", reasons=[f"summary.json config has no valid batch_tokens, train_steps, "
                                                     f"eval_tokens and record_tokens: {cfg}"])
    result.update(batch_tokens=B, train_steps=K, eval_tokens=I, record_tokens=R,
                  summary_finished=summary.get("finished"))
    bad = hparams_mismatches(used, setting, B, rec)
    result["hparams_mismatches"] = bad
    reasons += bad
    names = summary.get("group_names")
    result["group_names"] = names
    if names != GROUP_NAMES:
        reasons.append(f"group names {names!r}, {GROUP_NAMES} expected")
    try:
        row = HP.hparams(setting, B)
    except SystemExit:
        return dict(result, verdict="fail", reasons=reasons)
    initial = [[row.adam_lr_embed, row.adam_lr_head, row.adam_lr_scalar], [row.muon_lr]]
    cooldown = [[row.aux_cooldown_frac] * 3, [row.matrix_cooldown_frac]]

    lr_rows = [(n, r) for n, r in rows if r.get("kind") == "lr"]
    lr_steps = [r.get("step") for _, r in lr_rows]
    result["n_lr_lines"] = len(lr_rows)
    if lr_steps != list(range(K)):
        reasons.append(f"the lr lines are not exactly one per step 0..{K - 1}: {len(lr_rows)} lines, steps "
                       f"{lr_steps[:3]}..{lr_steps[-3:]}")
    mismatches, first = 0, None
    for n, r in lr_rows:
        step, lrs = r.get("step"), r.get("lr")
        if (not isinstance(step, int) or not 0 <= step < K or not isinstance(lrs, list)
                or [len(g) for g in lrs if isinstance(g, list)] != [len(g) for g in initial]):
            mismatches += 1
            first = first or dict(line=n, step=step, reason=f"lr has the shape {lrs!r}, {initial} expected")
            continue
        for oi, groups in enumerate(lrs):
            for gi, value in enumerate(groups):
                want = SC.ref_lr(initial[oi][gi], step, K, cooldown[oi][gi])
                if not (type(value) is float and value == want):
                    mismatches += 1
                    first = first or dict(line=n, step=step, group=GROUP_NAMES[oi][gi], recorded=repr(value),
                                          expected=repr(want))
    result.update(lr_mismatches=mismatches, first_lr_mismatch=first)
    if mismatches:
        reasons.append(f"{mismatches} lr values differ from #37's schedule with each group's cooldown_frac; the first "
                       f"at step {first['step']}")

    evals = [r for _, r in rows if r.get("kind") == "eval"]
    got, want = [r.get("step") for r in evals], SC.eval_steps(B, K, I)
    result.update(n_eval_lines=len(evals), eval_steps=got)
    if got != want:
        reasons.append(f"the eval steps are not those of the rule: missing {sorted(set(want) - set(got))}, "
                       f"unexpected {sorted(set(got) - set(want))}")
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

    grads = [r for _, r in rows if r.get("kind") == "grad"]
    want_steps = record_steps(B, K, R) if cfg.get("record") else []
    missing_fields = sorted({f for r in grads for f in GRAD_FIELDS if f not in r})
    result.update(n_grad_lines=len(grads), grad_steps_match=[r.get("step") for r in grads] == want_steps,
                  grad_missing_fields=missing_fields)
    if not result["grad_steps_match"]:
        reasons.append(f"{len(grads)} grad lines, one per record step ({len(want_steps)}) expected")
    if missing_fields:
        reasons.append(f"grad lines without the fields {missing_fields}")

    save_steps = cfg.get("save_steps") or []
    result["save_steps"] = save_steps
    if save_steps:
        result["saves"], save_reasons = SC.check_saves(rows, save_steps)
        reasons += save_reasons
    elif any(r.get("kind") == "save" for _, r in rows):
        reasons.append("save lines in a run without SWEEP_SAVE_STEPS")
    return dict(result, verdict="fail" if reasons else "pass", reasons=reasons)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("sweep_out")
    ap.add_argument("--setting", required=True, choices=sorted(HP.TABLE))
    ap.add_argument("--ledger", required=True)
    args = ap.parse_args(argv)
    result = check(args.sweep_out, args.setting, args.ledger)
    print(json.dumps(result, indent=1, allow_nan=False, default=repr))
    if result["reasons"]:
        print(f"track3_muonh_check: fail: {'; '.join(result['reasons'])}", file=sys.stderr)
    return 0 if result["verdict"] == "pass" else 1


if __name__ == "__main__":
    sys.exit(main())
