"""Check of one stream K run's records (spec 12-2 sec. 7, todo/todo10.md stage 0). Standard library only.

    python scripts/track3_klsoap_check.py <SWEEP_OUT> --setting <setting> --ledger <ledger> \
        [--det <probe_meta.json>] [--timing <console.txt>]

The checks of scripts/track3_muonh_check.py (the helpers of scripts/track3_sweep_check.py are imported, the file is
not changed): the eval steps, tokens = step x B, finite val losses, the consumed tokens K x B, the save lines, files
and SHA-256; and:
  - lr: exactly one line per step 0..K-1, and each group's lr == its initial_lr x #19's set_hparams multiplier with
    that group's own cooldown_frac (track3_sweep_check.ref_lr is #19's order of operations): adamw0_g0..adamw0_g2
    from adam_lr_embed, adam_lr_head and adam_lr_scalar with aux_cooldown_frac, klsoaph1_g0..klsoaph4_g0 from
    matrix_lr with matrix_cooldown_frac (track3_sweep_common.group_names numbers the optimizers, since four share a
    class);
  - the settings (stream K revision R5 (d)): hparams.json's setting and row are track3_klsoap_hparams.hparams(setting,
    B)'s, each group's lr, initial_lr, weight_decay, betas, eps, beta1, beta2, shampoo_beta, precondition_frequency and
    cooldown_frac are the table's, the Track 3 log's settings line (tuned_hparams, spec 12-1 D6) holds the same
    values, and hparams.json's table, hooks and composite SHA-256 equal the ledger's;
  - saves by KLSOAPH_SAVE: min, the save_min rows of cbs_events.jsonl with their files and SHA-256 (run 1: the 8 steps);
    full, the save lines of metrics.jsonl; both, both (det-copy: 1, 2 and 125);
  - grad lines: one per record step, with every field; their values are never read out.
--det <probe_meta.json> (det-copy under track3_probe.py, S6): in place of the checks up to K, the evals at the eval
and save steps up to probe_meta.json's stopped_at (0, 1, 2, 125 and 250), one lr line for each step 0..stopped_at,
the grad lines of the record steps below it, the saves, and the consumed tokens = the ledger's probe_stopped_at x B.
--timing <console.txt> (run 4, S12): from the copy's per-step console lines (step:<n>/<K> train_time:<t>s, the copy's
print0(..., console=True, log=False), #19 lines 483-484), the seconds of each training step s, T(s + 1) - T(s),
without the first 10 steps, the steps of KLSOAPH_CBS_STEPS and the step after each, and the steps that start with an
eval or a save; their median and 90% quantile; the probe's seconds (median without first_call, and the first), the
microbatch record's median (cbs_summary.json) and the largest max_memory_allocated of cbs_events.jsonl.
Prints the result as JSON (no estimate, no value of a grad line); exit 0 if every check holds, 1 if not. An unexpected
exception is shown by its type only, never its message (it may hold a value), with exit 1.
"""
import argparse
import json
import math
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import track3_klsoap_hparams as HP  # noqa: E402
import track3_sweep_check as SC  # noqa: E402

TABLE_FILE, CBS_FILE, COMPOSITE_FILE = ("scripts/track3_klsoap_hparams.py", "scripts/track3_sweep19_cbs.py",
                                        "scripts/track3_klsoap_composite.py")
GROUP_NAMES = [["adamw0_g0", "adamw0_g1", "adamw0_g2"]] + [[f"klsoaph{k}_g0"] for k in range(1, 5)]
AUX = {"adamw0_g0": "adam_lr_embed", "adamw0_g1": "adam_lr_head", "adamw0_g2": "adam_lr_scalar"}
GROUP_KEYS = ("lr", "initial_lr", "weight_decay", "betas", "eps", "beta1", "beta2", "shampoo_beta",
              "precondition_frequency", "cooldown_frac")
GRAD_FIELDS = ("kind", "step", "tokens", "batch_tokens", "first_mb_tokens", "first_mb_sqsum", "batch_sqsum",
               "update_norm", "train_loss_first_mb", "train_loss_batch")
SETTINGS_LINE = "tuned_hparams: "  # the copy's line 382 (spec 12-1 D6)
STEP_LINE = re.compile(r"^step:(\d+)/(\d+) train_time:([0-9]+(?:\.[0-9]+)?)s step_avg:\S+ms$")
TIMING_SKIP_FIRST = 10


def record_steps(B, K, interval):
    """{0} + {ceil(m interval / B) < K} (track3_sweep_common.record_steps), integers only."""
    out, m = {0}, 1
    while SC.ceil_div(m * interval, B) < K:
        out.add(SC.ceil_div(m * interval, B))
        m += 1
    return sorted(out)


def expected_groups(row):
    """{group name: {key: value}} that hparams.json must hold for the row (the copy's groups, #19's KLSOAPH defaults
    for precondition_frequency)."""
    out = {}
    for name, lr in AUX.items():
        out[name] = dict(lr=getattr(row, lr), initial_lr=getattr(row, lr), weight_decay=row.adam_wd,
                         betas=[row.adam_beta1, row.adam_beta2], eps=row.adam_eps, beta1=None, beta2=None,
                         shampoo_beta=None, precondition_frequency=None, cooldown_frac=row.aux_cooldown_frac)
    for names in GROUP_NAMES[1:]:
        out[names[0]] = dict(lr=row.matrix_lr, initial_lr=row.matrix_lr, weight_decay=None, betas=None,
                             eps=row.matrix_eps, beta1=row.matrix_beta1, beta2=row.matrix_beta2,
                             shampoo_beta=row.shampoo_beta, precondition_frequency=1,
                             cooldown_frac=row.matrix_cooldown_frac)
    return out


def settings_line(rec):
    """The values of the Track 3 log's tuned_hparams line (the one log of the run), or (None, reason)."""
    logs = sorted((Path(rec["work_dir"]) / "logs").glob("*.txt")) if rec.get("work_dir") else []
    if len(logs) != 1:
        return None, f"{len(logs)} Track 3 logs in the run directory (1 expected)"
    found = [x for x in logs[0].read_text(errors="replace").splitlines() if x.startswith(SETTINGS_LINE)]
    if len(found) != 1:
        return None, f"{len(found)} {SETTINGS_LINE.strip()} lines in the Track 3 log (1 expected)"
    try:
        return json.loads(found[0][len(SETTINGS_LINE):]), None
    except ValueError as e:
        return None, f"the {SETTINGS_LINE.strip()} line cannot be read ({type(e).__name__})"


def hparams_mismatches(used, setting, B, K, rec):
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
        out.append(f"hparams.json groups {sorted(groups) if isinstance(groups, dict) else groups!r}, "
                   f"{sorted(want)} expected")
    else:
        for name, values in want.items():
            got = groups[name] if isinstance(groups[name], dict) else {}
            for key in GROUP_KEYS:
                if got.get(key) != values[key] or key not in got:
                    out.append(f"hparams.json {name} {key} {got.get(key)!r}, the table's {values[key]!r}")
    code = (rec or {}).get("code_sha256") or {}
    for key, rel in (("table_sha256", TABLE_FILE), ("cbs_sha256", CBS_FILE), ("composite_sha256", COMPOSITE_FILE)):
        if used.get(key) != code.get(rel) or not code.get(rel):
            out.append(f"hparams.json {key} {used.get(key)!r}, the ledger's {rel} {code.get(rel)!r}")
    line, problem = settings_line(rec or {})
    if problem:
        out.append(problem)
    else:
        want_line = dict(setting=setting, batch_tokens=B, train_steps=K, **row._asdict())
        if line != want_line:
            bad = sorted(k for k in set(line) | set(want_line) if line.get(k) != want_line.get(k))
            out.append(f"the Track 3 log's {SETTINGS_LINE.strip()} line differs from the table in {bad}")
    return out


def check_min_saves(events, save_steps):
    """(per-step results, reasons) of the save_min rows of cbs_events.jsonl, as track3_sweep_check.check_saves."""
    rows = [(n, dict(e, kind="save")) for n, e in enumerate(events, 1) if e.get("kind") == "save_min"]
    out, reasons = SC.check_saves(rows, save_steps)
    return out, [f"save_min: {r}" for r in reasons]


def lr_check(rows, initial, cooldown, K, steps):
    """(number of mismatches, the first) of the lr lines against #19's schedule, steps the steps expected."""
    lr_rows = [(n, r) for n, r in rows if r.get("kind") == "lr"]
    reasons = []
    got = [r.get("step") for _, r in lr_rows]
    if got != list(steps):
        reasons.append(f"the lr lines are not exactly one per step {steps[0]}..{steps[-1]}: {len(lr_rows)} lines")
    mismatches, first = 0, None
    for n, r in lr_rows:
        step, lrs = r.get("step"), r.get("lr")
        if (not isinstance(step, int) or not 0 <= step < K or not isinstance(lrs, list)
                or [len(g) for g in lrs if isinstance(g, list)] != [len(g) for g in initial]):
            mismatches += 1
            first = first or dict(line=n, step=step, reason="the lr has another shape")
            continue
        for oi, groups in enumerate(lrs):
            for gi, value in enumerate(groups):
                want = SC.ref_lr(initial[oi][gi], step, K, cooldown[oi][gi])
                if not (type(value) is float and value == want):
                    mismatches += 1
                    first = first or dict(line=n, step=step, group=GROUP_NAMES[oi][gi], recorded=repr(value),
                                          expected=repr(want))
    if mismatches:
        reasons.append(f"{mismatches} lr values differ from #19's schedule with each group's cooldown_frac; the "
                       f"first at step {first['step']}")
    return dict(n_lr_lines=len(lr_rows), lr_mismatches=mismatches, first_lr_mismatch=first), reasons


def step_seconds(lines, K, skip):
    """{s: T(s + 1) - T(s)} of the per-step console lines (step:<n>/<K> train_time:<T>s), s not in skip."""
    T = {}
    for line in lines:
        m = STEP_LINE.match(line.strip())
        if m and int(m[2]) == K:
            T[int(m[1])] = float(m[3])
    return {s: T[s + 1] - T[s] for s in sorted(T) if s + 1 in T and s not in skip}, len(T)


def timing(console, events, summary, B, K, cbs_steps, val_steps):
    """Sec. 7 --timing: the seconds of a step and of the records, and the largest GPU memory."""
    try:
        lines = Path(console).read_text(errors="replace").splitlines()
    except OSError as e:
        return None, [f"the console {console} cannot be read ({type(e).__name__})"]
    skip = set(range(TIMING_SKIP_FIRST)) | set(cbs_steps) | {s + 1 for s in cbs_steps} | set(val_steps)
    sec, n_lines = step_seconds(lines, K, skip)
    times = [sec[s] for s in sorted(sec)]
    reasons = []
    if n_lines != K:
        reasons.append(f"{n_lines} per-step console lines, {K} expected")
    if len(times) < 2:
        reasons.append(f"{len(times)} step times left after the steps left out")
    gpu = [m["max_allocated"] for e in events for m in (e.get("gpu_memory_before"), e.get("gpu_memory_after"))
           if isinstance(m, dict) and isinstance(m.get("max_allocated"), int)]
    out = dict(console=str(console), n_step_lines=n_lines, steps_left_out=sorted(s for s in skip if s < K),
               n_step_times=len(times), step_seconds_median=statistics.median(times) if times else None,
               step_seconds_p90=statistics.quantiles(times, n=10, method="inclusive")[-1] if len(times) >= 2 else None,
               probe_seconds_median=(summary or {}).get("probe_seconds_median"),
               probe_seconds_first=(summary or {}).get("probe_seconds_first"),
               train_seconds_median=(summary or {}).get("train_seconds_median"),
               gpu_memory_max_allocated=max(gpu) if gpu else None, batch_tokens=B, train_steps=K)
    return out, reasons


def check(out_dir, setting, ledger, det=None, timing_console=None):
    out_dir = Path(out_dir)
    result = dict(sweep_out=str(out_dir), setting=setting, ledger=str(ledger), det=det, timing=timing_console)
    try:
        rec = json.loads(Path(ledger).read_text())
        summary = json.loads((out_dir / "summary.json").read_text())
        rows = SC.read_rows(out_dir / "metrics.jsonl")
        used = json.loads((out_dir / "hparams.json").read_text())
        events = [json.loads(x) for x in (out_dir / "cbs_events.jsonl").read_text().splitlines() if x.strip()]
        meta = json.loads(Path(det).read_text()) if det else None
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
    bad = hparams_mismatches(used, setting, B, K, rec)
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
    initial = [[row.adam_lr_embed, row.adam_lr_head, row.adam_lr_scalar]] + [[row.matrix_lr]] * 4
    cooldown = [[row.aux_cooldown_frac] * 3] + [[row.matrix_cooldown_frac]] * 4
    save_steps = cfg.get("save_steps") or []
    if det:
        stop = meta.get("stopped_at") if isinstance(meta, dict) else None
        if not isinstance(stop, int) or not 0 < stop < K:
            return dict(result, verdict="fail", reasons=reasons + [f"probe_meta.json stopped_at {stop!r}"])
        result["stopped_at"] = stop
        lr_steps = list(range(stop + 1))  # set_hparams and rec.lr run before the opt.step() that stops at s = stop
        want_evals = sorted(s for s in set(SC.eval_steps(B, K, I)) | set(save_steps) if s <= stop)
        want_grads = [s for s in record_steps(B, K, R) if s < stop] if cfg.get("record") else []
        consumed, want_consumed = (rec.get("probe_stopped_at") or 0) * B, stop * B
        last = stop
    else:
        lr_steps = list(range(K))
        want_evals = sorted(set(SC.eval_steps(B, K, I)) | set(save_steps))
        want_grads = record_steps(B, K, R) if cfg.get("record") else []
        consumed, want_consumed = summary.get("shard_plan", {}).get("consumed_tokens"), K * B
        last = K
    info, more = lr_check(rows, initial, cooldown, K, lr_steps)
    result.update(info)
    reasons += more

    evals = [r for _, r in rows if r.get("kind") == "eval"]
    got = [r.get("step") for r in evals]
    result.update(n_eval_lines=len(evals), eval_steps=got)
    if got != want_evals:
        reasons.append(f"the eval steps are not those of the rule: missing {sorted(set(want_evals) - set(got))}, "
                       f"unexpected {sorted(set(got) - set(want_evals))}")
    bad_tokens = [r.get("step") for r in evals
                  if not isinstance(r.get("step"), int) or r.get("tokens") != r["step"] * B]
    if bad_tokens:
        reasons.append(f"eval lines whose tokens are not step x B: steps {bad_tokens}")
    nonfinite = [r.get("step") for r in evals
                 if not isinstance(r.get("val_loss"), (int, float)) or not math.isfinite(r["val_loss"])]
    result["val_loss_all_finite"] = not nonfinite
    if nonfinite:
        reasons.append(f"val losses not finite at steps {nonfinite}")
    result["consumed_tokens"] = consumed
    if consumed != want_consumed:
        reasons.append(f"consumed tokens {consumed}, {want_consumed} expected")
    if not evals or evals[-1].get("step") != last or evals[-1].get("tokens") != last * B:
        reasons.append(f"the last eval is not at step {last} with {last} x B tokens")

    grads = [r for _, r in rows if r.get("kind") == "grad"]
    missing_fields = sorted({f for r in grads for f in GRAD_FIELDS if f not in r})
    result.update(n_grad_lines=len(grads), grad_steps_match=[r.get("step") for r in grads] == want_grads,
                  grad_missing_fields=missing_fields)
    if not result["grad_steps_match"]:
        reasons.append(f"{len(grads)} grad lines, one per record step ({len(want_grads)}) expected")
    if missing_fields:
        reasons.append(f"grad lines without the fields {missing_fields}")

    mode = (used.get("klsoaph_config") or {}).get("save") if isinstance(used, dict) else None
    result.update(save_steps=save_steps, save_mode=mode if save_steps else None)
    full = [r for _, r in rows if r.get("kind") == "save"]
    mins = [e for e in events if e.get("kind") == "save_min"]
    if save_steps:
        if mode in ("full", "both"):
            result["saves"], more = SC.check_saves(rows, save_steps)
            reasons += more
        elif full:
            reasons.append(f"save lines in metrics.jsonl with KLSOAPH_SAVE={mode}")
        if mode in ("min", "both"):
            result["saves_min"], more = check_min_saves(events, save_steps)
            reasons += more
        elif mins:
            reasons.append(f"save_min rows in cbs_events.jsonl with KLSOAPH_SAVE={mode}")
        if mode not in ("min", "full", "both"):
            reasons.append(f"hparams.json klsoaph_config save {mode!r}")
    elif full or mins:
        reasons.append("save lines or save_min rows in a run without SWEEP_SAVE_STEPS")
    if timing_console:
        try:
            csummary = json.loads((out_dir / "cbs_summary.json").read_text())
        except (OSError, ValueError):
            csummary = None
        cbs_steps = (used.get("klsoaph_config") or {}).get("cbs_steps") or []
        result["timing"], more = timing(timing_console, events, csummary, B, K, cbs_steps,
                                        sorted(set(SC.eval_steps(B, K, I)) | set(save_steps)))
        reasons += more
    return dict(result, verdict="fail" if reasons else "pass", reasons=reasons)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("sweep_out")
    ap.add_argument("--setting", required=True, choices=sorted([*HP.TABLE, *HP.INTERP]))
    ap.add_argument("--ledger", required=True)
    ap.add_argument("--det")
    ap.add_argument("--timing")
    args = ap.parse_args(argv)
    if args.det and args.timing:
        print("ERROR: --det and --timing are runs of their own; give one", file=sys.stderr)
        return 1
    try:
        result = check(args.sweep_out, args.setting, args.ledger, det=args.det, timing_console=args.timing)
        text = json.dumps(result, indent=1, allow_nan=False, default=repr)
    except Exception as e:  # noqa: BLE001 - only the type, never the message (it may hold a value; revision 2, minor 7)
        print(json.dumps(dict(verdict="fail", reasons=[f"unexpected error: {type(e).__name__}"]), indent=1))
        print(f"track3_klsoap_check: unexpected error: {type(e).__name__}", file=sys.stderr)
        return 1
    print(text)
    if result["reasons"]:
        print(f"track3_klsoap_check: fail: {'; '.join(result['reasons'])}", file=sys.stderr)
    return 0 if result["verdict"] == "pass" else 1


if __name__ == "__main__":
    sys.exit(main())
