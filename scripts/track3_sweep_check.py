"""Check of one batch-sweep run's records (spec 10-2 sec. 9.4; exp03 step 4, every run from TODO2 on). Standard
library only.

    python scripts/track3_sweep_check.py <SWEEP_OUT dir> [--ref-lr 36]

Reads <dir>/metrics.jsonl and <dir>/summary.json (scripts/track3_sweep_common.py Recorder) and checks:
  - lr: the lr of every group, as recorded from the optimizers at every step, == #36's schedule computed in #36's
    order (set_hparams, lines 301-310: progress = step / K; eta = 1.0 if progress < 1 - 0.7, else
    (1 - progress) / 0.7; lr = initial_lr * eta) with #36's initial lrs (.7, .004, .015; .025); exactly one lr line
    for each step 0 .. K-1, so exactly K;
  - the eval steps are those of spec 10-2 sec. 4.2 (recomputed here with integers), each with tokens = step x B;
  - every val loss is finite;
  - the consumed tokens are K x B (the shard plan of the summary, and the last eval at step K);
  - if SWEEP_SAVE_STEPS was given (spec 10-2 revision 1, R5): every one of those steps has a save line whose file
    exists and whose SHA-256, computed here, is the line's.
Prints the result as JSON; exit 0 if every check holds, 1 (with the reasons) if not.
"""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

# #36 lines 287-292 (initial_lr = lr, lines 296-298), per optimizer and group
REF_LR = {"36": [[0.7, 0.004, 0.015], [0.025]]}
COOLDOWN_FRAC = 0.7  # #36 line 301


def ref_lr(initial_lr, step, train_steps, cooldown_frac=COOLDOWN_FRAC):
    """#36 set_hparams for one group, in its order of operations."""
    progress = step / train_steps
    assert 0 <= progress < 1
    if progress < 1 - cooldown_frac:
        eta = 1.0
    else:
        eta = (1 - progress) / cooldown_frac
    return initial_lr * eta


def ceil_div(a, b):
    return -(-a // b)


def eval_steps(B, K, I):
    """{0} + {ceil_div(m x I, B) < K} + {K} (spec 10-2 sec. 4.2), integers only."""
    out, m = {0, K}, 1
    while ceil_div(m * I, B) < K:
        out.add(ceil_div(m * I, B))
        m += 1
    return sorted(out)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def check_saves(rows, save_steps):
    """(per-step results, reasons) of the save lines of the steps in save_steps."""
    lines = {}
    for _, r in rows:
        if r.get("kind") == "save":
            lines.setdefault(r.get("step"), []).append(r)
    out, reasons = [], []
    for s in save_steps:
        found = lines.get(s, [])
        if len(found) != 1:
            out.append(dict(step=s, ok=False, reason=f"{len(found)} save lines"))
            continue
        r = found[0]
        path = Path(str(r.get("path")))
        if not path.is_file():
            out.append(dict(step=s, path=str(path), ok=False, reason="the file is missing"))
            continue
        digest = sha256_file(path)
        ok = digest == r.get("sha256") and path.stat().st_size == r.get("bytes")
        out.append(dict(step=s, path=str(path), bytes=r.get("bytes"), sha256=digest, ok=ok,
                        reason=None if ok else f"file sha256 {digest}, {path.stat().st_size} bytes; the line says "
                                               f"{r.get('sha256')}, {r.get('bytes')} bytes"))
    bad = [x["step"] for x in out if not x["ok"]]
    if bad:
        reasons.append(f"the saves of steps {bad} are missing or differ from their lines")
    extra = sorted(s for s in lines if s not in save_steps)
    if extra:
        reasons.append(f"save lines of steps not in SWEEP_SAVE_STEPS: {extra}")
    return out, reasons


def read_rows(path):
    rows = []
    for n, line in enumerate(Path(path).read_text().splitlines(), 1):
        if line.strip():
            rows.append((n, json.loads(line)))  # json reads NaN and Infinity, so they are checked, not lost
    return rows


def check(out_dir, ref="36"):
    out_dir = Path(out_dir)
    reasons = []
    result = dict(sweep_out=str(out_dir), ref_lr=ref)
    try:
        summary = json.loads((out_dir / "summary.json").read_text())
        rows = read_rows(out_dir / "metrics.jsonl")
    except (OSError, ValueError) as e:
        return dict(result, verdict="fail", reasons=[f"the records cannot be read: {type(e).__name__}: {e}"])
    cfg = summary.get("config", {})
    B, K, I = cfg.get("batch_tokens"), cfg.get("train_steps"), cfg.get("eval_tokens")
    if not all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in (B, K, I)):
        return dict(result, verdict="fail", reasons=[f"summary.json config has no valid batch_tokens, train_steps "
                                                     f"and eval_tokens: {cfg}"])
    result.update(batch_tokens=B, train_steps=K, eval_tokens=I, summary_finished=summary.get("finished"))
    initial = REF_LR[ref]

    lr_rows = [(n, r) for n, r in rows if r.get("kind") == "lr"]
    lr_steps = [r.get("step") for _, r in lr_rows]
    result["n_lr_lines"] = len(lr_rows)
    if lr_steps != list(range(K)):
        reasons.append(f"the lr lines are not exactly one per step 0..{K - 1}: {len(lr_rows)} lines, steps "
                       f"{lr_steps[:3]}..{lr_steps[-3:]}")
    mismatches = 0
    first = None
    for n, r in lr_rows:
        step, lrs = r.get("step"), r.get("lr")
        if (not isinstance(step, int) or not 0 <= step < K or not isinstance(lrs, list)
                or [len(g) for g in lrs if isinstance(g, list)] != [len(g) for g in initial]):
            mismatches += 1
            first = first or dict(line=n, step=step, reason=f"lr has the shape {lrs!r}, {initial} expected")
            continue
        for oi, groups in enumerate(lrs):
            for gi, value in enumerate(groups):
                want = ref_lr(initial[oi][gi], step, K)
                if not (type(value) is float and value == want):
                    mismatches += 1
                    first = first or dict(line=n, step=step, optimizer=oi, group=gi, recorded=repr(value),
                                          expected=repr(want))
    result.update(lr_mismatches=mismatches, first_lr_mismatch=first)
    if mismatches:
        reasons.append(f"{mismatches} lr values differ from the #36 schedule; the first at step {first['step']}")

    evals = [r for _, r in rows if r.get("kind") == "eval"]
    got = [r.get("step") for r in evals]
    want = eval_steps(B, K, I)
    result.update(n_eval_lines=len(evals), eval_steps=got)
    if got != want:
        missing, extra = sorted(set(want) - set(got)), sorted(set(got) - set(want))
        reasons.append(f"the eval steps are not those of the rule: missing {missing}, unexpected {extra}"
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
        result["saves"], save_reasons = check_saves(rows, save_steps)
        reasons += save_reasons
    elif any(r.get("kind") == "save" for _, r in rows):
        reasons.append("save lines in a run without SWEEP_SAVE_STEPS")
    return dict(result, verdict="fail" if reasons else "pass", reasons=reasons)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("sweep_out")
    ap.add_argument("--ref-lr", default="36", choices=sorted(REF_LR))
    args = ap.parse_args(argv)
    result = check(args.sweep_out, args.ref_lr)
    print(json.dumps(result, indent=1, allow_nan=False, default=repr))
    if result["reasons"]:
        print(f"track3_sweep_check: fail: {'; '.join(result['reasons'])}", file=sys.stderr)
    return 0 if result["verdict"] == "pass" else 1


if __name__ == "__main__":
    sys.exit(main())
