"""exp03 stream M (spec 11-2 sec. 5.1, todo/todo9.md stage 0, decision 12): the check of a run's in-training estimate
records that never shows their values. Standard library only.

    python scripts/track3_muonh_blind_check.py <SWEEP_OUT> --out <json> [--expect-steps <s,...>] [--todo7 <csv>]

Reads cbs_events.jsonl, cbs_probe.jsonl, cbs_train.jsonl and cbs_ns.jsonl (those that are there), cbs_summary.json and
metrics.jsonl of <SWEEP_OUT>. Writes --out and <SWEEP_OUT>/metrics_open.jsonl, metrics.jsonl without the grad rows'
first_mb_sqsum and batch_sqsum (every other row and field as it is); both are created, never replaced.
Only these leave the program, on the console and in --out:
  per point: kind, step, tokens, m, the block's index, status, whether reason is null and its kind (the text before its
  first ':'), each alg1 key's status and the kinds of its reasons, whether every estimate field is finite (and how many
  are not), whether the denominators D of muonh up, lo and d0t0 and of s1 d0 are positive, whether the NS fields of the
  72 matrices are finite, the seconds (the probe's parts; collect, estimate, decomposition, ns and total of the
  training's record; the synchronization), first_call, the largest relative change of the 72 |W_l|_F from the start,
  the LR multiplier (and whether it is at least 0.1), and the coarse range: whether s1 d0's B in tokens lies within
  1/100 to 100 times TODO7's 1x b_s1_tokens (j = 1..7), interpolated log-linearly in the consumed tokens (step x
  batch_tokens; the end values outside them);
  per run: the points per kind and status and per kind of alg1 reason, the planned points (cbs_summary.json), for each
  --expect-steps s whether its probe and training-record rows are ok, and the rows of metrics.jsonl per kind.
Never: any other value, the text of reason, note, reasons or corr_note, an estimate, an NS value, a squared gradient
norm.
Exit 0: no invalid point (no_estimate at an LR multiplier below 0.1 or with a denominator <= 0 is only counted), no
hook error, no planned point without its row, no row with a write error, every --expect-steps s ok and every coarse
range yes; 1: otherwise, with the kinds of the reasons; 2: an input cannot be read or has another form (the output says
which file), or an unexpected exception (its type only). gate_ok in --out is exit 0 without the coarse range (spec 11-2
revision 1 item 3): the recheck's precheck and run 3's verdict read it; the coarse range is recorded only.
"""
import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
TODO7 = REPO / "experiments" / "exp03_track3_baseline" / "results" / "todo7_points.csv"
TODO7_B, TODO7_J = 524288, range(1, 8)  # j = 8 is the LR-0 point (spec 11-2 sec. 5.1)
RECORDS = ("cbs_probe", "cbs_train", "cbs_ns")
EVENTS, SUMMARY, METRICS, OPEN = "cbs_events.jsonl", "cbs_summary.json", "metrics.jsonl", "metrics_open.jsonl"
GRAD_CLOSED = ("first_mb_sqsum", "batch_sqsum")
LR_FLOOR = 0.1  # Algorithm 1 (track3_cbs_estimators.Alg1Tracker lr_floor)
RANGE = 100
N_MATRICES = 72
DENOMS = (("muonh_up", "muonh", "up"), ("muonh_lo", "muonh", "lo"), ("muonh_d0t0", "muonh", "d0t0"),
          ("s1_d0", "s1", "d0"))
SECONDS = dict(cbs_probe=("data", "forward_backward", "copy_accumulate", "decomposition", "estimate", "total"),
               cbs_train=("collect", "estimate", "decomposition", "ns", "total"), cbs_ns=("ns", "total"))
NO_SIGNAL = "m <= 0 or not finite"  # the kind of Alg1Tracker's reason when a denominator is <= 0
EVENT_OF = dict(cbs_probe="probe_step", cbs_train="train_step", cbs_ns="train_step")


class FormError(Exception):
    """An input cannot be read or has another form (exit 2)."""


def kind_of(text):
    """The text before the first ':' (the whole text if there is none); None for None. A value that is not a string is
    never shown, only its type."""
    if text is None:
        return None
    if not isinstance(text, str):
        return f"<{type(text).__name__}>"
    return text.split(":", 1)[0]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_rows(path):
    """(rows, raw lines) of a JSON-lines file; FormError if a line is not a JSON object (its text is never shown)."""
    try:
        lines = Path(path).read_text().splitlines()
    except (OSError, UnicodeDecodeError) as e:
        raise FormError(f"{Path(path).name} cannot be read ({type(e).__name__})") from None
    rows, raw = [], []
    for n, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError as e:
            raise FormError(f"{Path(path).name} line {n} is not JSON ({e.msg})") from None
        if not isinstance(row, dict):
            raise FormError(f"{Path(path).name} line {n} is not a JSON object")
        rows.append(row)
        raw.append(line)
    return rows, raw


def is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def leaves(obj):
    if isinstance(obj, dict):
        for v in obj.values():
            yield from leaves(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from leaves(v)
    else:
        yield obj


def nonfinite(obj):
    return sum(1 for v in leaves(obj) if is_number(v) and not math.isfinite(v))


def todo7_reference(path):
    """[(consumed tokens, ln b_s1_tokens)] of TODO7's 1x points j = 1..7, ascending."""
    try:
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
        out = sorted((int(r["step"]) * int(r["batch_tokens"]), math.log(float(r["b_s1_tokens"])))
                     for r in rows if int(r["batch_tokens"]) == TODO7_B and int(r["j"]) in TODO7_J)
    except (OSError, KeyError, ValueError) as e:
        raise FormError(f"the TODO7 table {path} cannot be read ({type(e).__name__})") from None
    if len(out) != len(TODO7_J):
        raise FormError(f"the TODO7 table {path} has {len(out)} 1x points j = 1..7, {len(TODO7_J)} expected")
    return out


def interpolate(ref, tokens):
    """exp of ln b_s1_tokens linear in the consumed tokens; the end values outside the points."""
    if tokens <= ref[0][0]:
        return math.exp(ref[0][1])
    if tokens >= ref[-1][0]:
        return math.exp(ref[-1][1])
    for (x0, y0), (x1, y1) in zip(ref, ref[1:]):
        if x0 <= tokens <= x1:
            return math.exp(y0 + (y1 - y0) * (tokens - x0) / (x1 - x0))
    raise AssertionError("unreachable")


def in_range(value, ref_value):
    """Whether value is within 1/RANGE to RANGE times ref_value; None if there is no value (a denominator <= 0)."""
    if value is None:
        return None
    return is_number(value) and ref_value / RANGE <= value <= ref_value * RANGE


def no_estimate_cause(row):
    """Why a no_estimate point has none: lr (below the floor), denominator (every key's reasons are only the
    denominator's) or other."""
    if row.get("status") != "no_estimate":
        return None
    lr = row.get("lr_mult")
    if is_number(lr) and lr < LR_FLOOR:
        return "lr"
    alg1 = row.get("alg1") or {}
    if alg1 and all([kind_of(x) for x in (a.get("reasons") or [])] == [NO_SIGNAL] for a in alg1.values()):
        return "denominator"
    return "other"


def w_rel(w, w0):
    """max_l |w_l - w0_l| / w0_l, or None if the two lists of |W_l|_F cannot be compared."""
    if not isinstance(w, list) or not isinstance(w0, list) or len(w) != len(w0) or not w0:
        return None
    if not all(is_number(a) and a > 0 for a in w0) or not all(is_number(b) for b in w):
        return None
    return max(abs(b - a) / a for a, b in zip(w0, w))


def point_of(kind, row, event, radius, ref):
    est = row.get("estimates")
    has_est = isinstance(est, dict)
    parts = {k: row.get(k) for k in ("estimates", "matrices", "alg1_terms", "alg1") if row.get(k) is not None}
    sec = row.get("seconds") if isinstance(row.get("seconds"), dict) else {}
    lr = row.get("lr_mult")
    out = dict(
        kind=kind, step=row.get("step"), tokens=row.get("tokens"),
        m=row.get("m") if kind == "cbs_probe" else (event or {}).get("m"),
        block=(row.get("block") or {}).get("index") if kind == "cbs_probe" else None,
        status=row.get("status"), reason_null=row.get("reason") is None, reason_kind=kind_of(row.get("reason")),
        no_estimate_cause=no_estimate_cause(row),
        alg1={k: dict(status=a.get("status"), reason_kinds=[kind_of(x) for x in a.get("reasons") or []])
              for k, a in (row.get("alg1") or {}).items()},
        estimates_finite=None if not parts else nonfinite(parts) == 0, n_nonfinite=nonfinite(parts) if parts else None,
        denominators_positive=None if not has_est else {
            name: is_number(((est.get(group) or {}).get(form) or {}).get("D"))
            and ((est.get(group) or {}).get(form) or {}).get("D") > 0 for name, group, form in DENOMS},
        ns_finite=None, seconds={k: sec.get(k) for k in SECONDS[kind]},
        sync_seconds=(event or {}).get("sync_seconds") if kind != "cbs_probe" else None,
        first_call=row.get("first_call"), w_frob_rel_diff_max=w_rel((event or {}).get("w_frob"), radius),
        lr_mult=lr, lr_at_least_floor=is_number(lr) and lr >= LR_FLOOR, coarse_range=None, write_error=None)
    ns = row.get("ns")
    if ns is not None:
        out["ns_finite"] = isinstance(ns, list) and len(ns) == N_MATRICES and nonfinite(ns) == 0
    if kind != "cbs_ns" and has_est:
        b = ((est.get("s1") or {}).get("d0") or {}).get("b_s1_tokens")
        tokens = row.get("tokens")
        out["coarse_range"] = in_range(b, interpolate(ref, tokens)) if is_number(tokens) else False
    out["write_error"] = "write_error" in row
    return out


def metrics_open(rows, raw):
    """The lines of metrics_open.jsonl: a grad row without its two closed sums, any other row as written."""
    out = []
    for row, line in zip(rows, raw):
        if row.get("kind") == "grad":
            out.append(json.dumps({k: v for k, v in row.items() if k not in GRAD_CLOSED}))
        else:
            out.append(line)
    return out


def check(sweep_out, expect_steps=(), todo7=TODO7):
    """The result dict (written to --out) and the lines of metrics_open.jsonl (None if metrics.jsonl was not read)."""
    sweep_out = Path(sweep_out)
    result = dict(sweep_out=str(sweep_out), expect_steps=list(expect_steps), todo7=str(todo7), inputs={})
    try:
        ref = todo7_reference(todo7)
        for name in (EVENTS, SUMMARY, METRICS):
            if not (sweep_out / name).is_file():
                raise FormError(f"{name} is missing")
        events, _ = read_rows(sweep_out / EVENTS)
        try:
            summary = json.loads((sweep_out / SUMMARY).read_text())
        except (OSError, ValueError) as e:
            raise FormError(f"{SUMMARY} cannot be read ({type(e).__name__})") from None
        metrics, raw = read_rows(sweep_out / METRICS)
        records = {}
        for name in RECORDS:
            path = sweep_out / f"{name}.jsonl"
            records[name] = read_rows(path)[0] if path.is_file() else None
        for name in (EVENTS, SUMMARY, METRICS, *(f"{n}.jsonl" for n in RECORDS)):
            if (sweep_out / name).is_file():
                result["inputs"][name] = sha256_file(sweep_out / name)
        radius = [e for e in events if e.get("kind") == "radius"]
        if len(radius) != 1 or not isinstance(radius[0].get("w_frob"), list):
            raise FormError(f"{EVENTS} has {len(radius)} radius rows (1 expected)")
        w0 = radius[0]["w_frob"]
        planned = summary.get("points")
        if not isinstance(planned, dict):
            raise FormError(f"{SUMMARY} has no points")
        points = []
        for name in RECORDS:
            for row in records[name] or []:
                if row.get("kind") != name or not isinstance(row.get("step"), int):
                    raise FormError(f"{name}.jsonl has a row of kind {row.get('kind')!r} or without a step")
                wanted = EVENT_OF[name]
                ev = [e for e in events if e.get("kind") == wanted and e.get("step") == row["step"]
                      and (name == "cbs_probe" or e.get("record") == name)]
                points.append(point_of(name, row, ev[-1] if ev else None, w0, ref))
    except FormError as e:
        return dict(result, exit=2, gate_ok=False, reasons=[str(e)]), None
    hook_errors = [dict(kind=e.get("kind"), step=e.get("step"), error_kind=kind_of(e.get("error")))
                   for e in events if e.get("status") == "error"]
    plan_kind = dict(probe="cbs_probe", train="cbs_train", ns="cbs_ns")
    have = {(p["kind"], p["step"]) for p in points}
    missing = [dict(kind=plan_kind.get(k, k), step=s) for k, pts in planned.items() for s, _ in pts
               if (plan_kind.get(k, k), s) not in have]
    counts, reason_points = {}, {}
    for p in points:
        c = counts.setdefault(p["kind"], {})
        c[p["status"]] = c.get(p["status"], 0) + 1
        r = reason_points.setdefault(p["kind"], {})
        for kind in sorted({x for a in p["alg1"].values() for x in a["reason_kinds"]}):
            r[kind] = r.get(kind, 0) + 1
    no_est = {}
    for p in points:
        if p["no_estimate_cause"]:
            n = no_est.setdefault(p["kind"], {})
            n[p["no_estimate_cause"]] = n.get(p["no_estimate_cause"], 0) + 1
    expect = []
    for s in expect_steps:
        status = {k: next((p["status"] for p in points if p["kind"] == k and p["step"] == s), None)
                  for k in ("cbs_probe", "cbs_train")}
        expect.append(dict(step=s, probe=status["cbs_probe"], train=status["cbs_train"],
                           ok=status == dict(cbs_probe="ok", cbs_train="ok")))
    metric_counts = {}
    for row in metrics:
        metric_counts[row.get("kind")] = metric_counts.get(row.get("kind"), 0) + 1
    invalid = [p for p in points if p["status"] == "invalid"]
    out_range = [p for p in points if p["coarse_range"] is False]
    reasons, gate = [], []  # gate: the reasons other than the coarse range (revision 1 item 3)
    if invalid:
        kinds = sorted({str(p["reason_kind"]) for p in invalid})
        reasons.append(f"{len(invalid)} invalid points (reason kinds: {', '.join(kinds)})")
    if hook_errors:
        kinds = sorted({str(h["error_kind"]) for h in hook_errors})
        reasons.append(f"{len(hook_errors)} hook errors (kinds: {', '.join(kinds)})")
    if missing:
        reasons.append(f"{len(missing)} planned points without a row")
    bad = [e["step"] for e in expect if not e["ok"]]
    if bad:
        reasons.append(f"--expect-steps not ok at steps {bad}")
    writes = [p for p in points if p["write_error"]]
    if writes:
        reasons.append(f"{len(writes)} rows with a write error")
    gate = list(reasons)
    if out_range:
        reasons.append(f"{len(out_range)} points outside the coarse range")
    w_all = [p["w_frob_rel_diff_max"] for p in points if p["w_frob_rel_diff_max"] is not None]
    result.update(
        exit=1 if reasons else 0, reasons=reasons, gate_ok=not gate, points=points, counts=counts,
        alg1_reason_points=reason_points,
        no_estimate_causes=no_est, planned_points=planned, missing_points=missing, hook_errors=hook_errors,
        expect=expect, metrics_rows=metric_counts, w_frob_rel_diff_max=max(w_all) if w_all else None,
        summary_finished=summary.get("finished"))
    return result, metrics_open(metrics, raw)


def point_line(p):
    def yn(v):
        return "-" if v is None else ("yes" if v else "no")
    sec = p["seconds"].get("total")
    den = None if p["denominators_positive"] is None else all(p["denominators_positive"].values())
    return (f"{p['kind']} step {p['step']} m {p['m']} block {p['block']} {p['status']}"
            f" reason {p['reason_kind'] or '-'} finite {yn(p['estimates_finite'])}"
            f" denominators>0 {yn(den)}"
            f" ns finite {yn(p['ns_finite'])} range {yn(p['coarse_range'])} lr>=0.1 {yn(p['lr_at_least_floor'])}"
            f" first_call {p['first_call']} total {'-' if sec is None else f'{sec:.3f}s'}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("sweep_out")
    ap.add_argument("--out", required=True)
    ap.add_argument("--expect-steps", default="")
    ap.add_argument("--todo7", default=str(TODO7))
    args = ap.parse_args(argv)
    out = Path(args.out)
    if out.exists() or (Path(args.sweep_out) / OPEN).exists():
        print(f"ERROR: {out} or {Path(args.sweep_out) / OPEN} exists; nothing is replaced", file=sys.stderr)
        return 2
    try:
        steps = [int(x) for x in args.expect_steps.split(",")] if args.expect_steps else []
    except ValueError:
        print(f"ERROR: --expect-steps must be comma-separated steps, not {args.expect_steps!r}", file=sys.stderr)
        return 2
    try:
        result, open_lines = check(args.sweep_out, steps, args.todo7)
        console = [point_line(p) for p in result.get("points", [])]  # revision 2 item 9: inside the handler too
    except Exception as e:  # noqa: BLE001 - revision 1 item 11: only the type, never the message (it may hold a value)
        result = dict(sweep_out=args.sweep_out, expect_steps=steps, exit=2, gate_ok=False,
                      reasons=[f"unexpected error: {type(e).__name__}"])
        open_lines, console = None, []
    if open_lines is not None:
        with open(Path(args.sweep_out) / OPEN, "x") as f:
            f.write("".join(line + "\n" for line in open_lines))
        result["metrics_open"] = str(Path(args.sweep_out) / OPEN)
    with open(out, "x") as f:
        f.write(json.dumps(result, indent=1) + "\n")
    for line in console:
        print(line)
    print(f"counts {json.dumps(result.get('counts', {}), sort_keys=True)}; no_estimate causes "
          f"{json.dumps(result.get('no_estimate_causes', {}), sort_keys=True)}")
    print(f"blind_check exit {result['exit']} (gate_ok {result['gate_ok']}): {'; '.join(result['reasons']) or 'ok'} "
          f"-> {out}")
    return result["exit"]


if __name__ == "__main__":
    sys.exit(main())
