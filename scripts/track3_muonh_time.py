"""exp03 stream M: the time table of the time job (spec 11-3a sec. 5, todo/todo9.md "段階2の準備：時間の専用job", decision
13 and 7). Only seconds and tokens are read and written, never an estimate (decision 12).

    python scripts/track3_muonh_time.py steps <console> --K 240 --warmup 10 [--probe-steps <s,...>] --out <json>
    python scripts/track3_muonh_time.py probe <SWEEP_OUT> --out <json>
    python scripts/track3_muonh_time.py table --runs <run dir> ... --out <json>

steps (sec. 5.1): reads the copy's console, its lines `step:{n}/{K} train_time:{T_n}s step_avg:{a}ms` (n = 1..K, each
  exactly once), the eval lines `step:{s}/{K} val_loss:... train_time:{T}s step_avg:{a}ms` (only at s = 0 and K) and
  the hooks' lines `muonh_cbs: probe step {s} m {m} block {b} {status} {seconds}s` (exactly the --probe-steps); any
  other line is skipped, but one that starts with `step:` or `muonh_cbs: probe step` and has another form is an error.
  Delta_n = T_n - T_{n-1} (n = 2..K) without n <= warmup and n = s + 1, s + 2 of each probe step s (the update that ran
  the probe and the next). t(B) is their median, with the 90 % and 99 % quantiles (statistics.quantiles, inclusive) and
  the largest; fewer than 200 (protocol 6.2) marks the table not usable. The check t_mean = (T_K^eval - T_warmup -
  sum of every probe's seconds) / (K - warmup) uses the eval line at K (the clock after its barrier); a relative
  difference (t_mean - t) / t above 5 % in size is marked (t is not changed). T_warmup, the clock after the first
  warmup updates (compile included), is given too.
probe (sec. 5.2): reads only step, status, seconds and first_call of the probe_step rows of <SWEEP_OUT>/cbs_events.jsonl
  (cbs_probe.jsonl is never opened) and probe_seconds_median of cbs_summary.json. c(B) is the median of the seconds of
  the rows whose status is neither invalid nor error and whose first_call is false (the compile's first call is left
  out; a row without the field is left out); fewer than 3 such rows: not decided, marked.
table (sec. 5.3): the five runs' steps.json and the three probe runs' probe_seconds.json (each exit 0) in one table,
  with r(B) = B / t(B) in tokens per second, the largest GPU memory (gpu_memory.csv), a summary of the SM clock,
  temperature and power (gpu_clock.csv), the node, and I_10 = choose_interval(...)["interval_10"] of
  scripts/track3_cbs_probe.py over 1/4x, 1x and 4x with the overhead at I_10 and its batch computed here
  (choose_interval's own overhead is the final I's). No I_10 if a c(B) is not decided or a t(B) is not usable. The
  SHA-256 of the table is printed.
Exit 0: written (with the marks); 2: an input is missing or has another form (steps and probe write the reasons to
--out, table writes nothing). --out is created, never replaced.
"""
import argparse
import hashlib
import json
import re
import statistics
import sys
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import track3_ledger as L  # noqa: E402
import track3_muonh_time_ledger as TL  # noqa: E402

MIN_DIFFS = 200  # protocol 6.2: at least 200 updates after the warmup
MIN_PROBES = 3
REL_LIMIT = Decimal("0.05")
QUANTILES = (90, 99)
BUDGET_TOKENS = 5_439_488_000  # decision 8's upper limit; interval_10 does not depend on it
STEPS_FILE, PROBE_FILE, TABLE_FILE = "steps.json", "probe_seconds.json", "time_table.json"
GPU_CLOCK_CSV = "gpu_clock.csv"  # nvidia-smi --query-gpu=timestamp,clocks.sm,temperature.gpu,power.draw
TRAIN_LINE = re.compile(r"^step:(\d+)/(\d+) train_time:(\d+\.\d+)s step_avg:(\S+)ms$")
EVAL_LINE = re.compile(r"^step:(\d+)/(\d+) val_loss:(\S+) train_time:(\d+\.\d+)s step_avg:(\S+)ms$")
PROBE_LINE = re.compile(r"^muonh_cbs: probe step (\d+) m (\d+) block (-?\d+) (\S+) (\d+\.\d+)s$")
NOT_USED = ("invalid", "error")


class FormError(Exception):
    """An input is missing or has another form (exit 2)."""


def number(x):
    return None if x is None else float(x)


def text_of(x, spec, unit=""):
    return "-" if x is None else format(x, spec) + unit


def sha256_text(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    """The JSON object of a file, or None if it is missing or not one."""
    try:
        out = json.loads(Path(path).read_text())
    except (OSError, UnicodeDecodeError, ValueError):
        return None
    return out if isinstance(out, dict) else None


# ----------------------------------------------------------------------------- 5.1 the step times

def read_console(text, K):
    """({n: T_n}, {s: T at the eval of s}, {s: (status, seconds)}, reasons) of the console's lines."""
    train, evals, probes, reasons = {}, {}, {}, []
    for n, line in enumerate(text.splitlines(), 1):
        m = TRAIN_LINE.match(line) or EVAL_LINE.match(line)
        if m:
            step, total = int(m[1]), int(m[2])
            is_eval = m.re is EVAL_LINE
            seen = evals if is_eval else train
            if total != K:
                reasons.append(f"line {n}: a step line of K {total}, not {K}")
            elif step in seen:
                reasons.append(f"line {n}: {'eval' if is_eval else 'step'} {step} a second time")
            else:
                seen[step] = Decimal(m[4] if is_eval else m[3])
            continue
        m = PROBE_LINE.match(line)
        if m:
            step = int(m[1])
            if step in probes:
                reasons.append(f"line {n}: probe step {step} a second time")
            probes[step] = (m[4], Decimal(m[5]))
        elif line.startswith(("step:", "muonh_cbs: probe step")):
            reasons.append(f"line {n}: a step or probe line of another form (cut, or not the copy's)")
    return train, evals, probes, reasons


def quantile(values, q):
    return statistics.quantiles(values, n=100, method="inclusive")[q - 1]


def steps_table(text, K, probe_steps, warmup):
    """The result of sec. 5.1 (exit 0 or 2)."""
    probe_steps = sorted(probe_steps)
    if not 1 <= warmup < K or any(not 1 <= s < K for s in probe_steps) or len(set(probe_steps)) != len(probe_steps):
        raise FormError(f"warmup {warmup} and probe steps {probe_steps} must lie in 1..K-1 = 1..{K - 1}")
    train, evals, probes, reasons = read_console(text, K)
    missing = [n for n in range(1, K + 1) if n not in train]
    if missing:
        reasons.append(f"{len(missing)} step lines missing, n = {missing[:10]}{' ...' if len(missing) > 10 else ''}")
    extra = sorted(n for n in train if not 1 <= n <= K)
    if extra:
        reasons.append(f"step lines outside 1..{K}: {extra[:10]}")
    if sorted(evals) != [0, K]:
        reasons.append(f"eval lines at steps {sorted(evals)}, exactly 0 and {K} expected (spec 11-3a sec. 5.1)")
    if sorted(probes) != probe_steps:
        reasons.append(f"probe lines at steps {sorted(probes)}, {probe_steps} expected")
    if reasons:
        return dict(exit=2, reasons=reasons)
    by_probe = {n for s in probe_steps for n in (s + 1, s + 2)}
    deltas, used = {}, []
    for n in range(2, K + 1):
        d = train[n] - train[n - 1]
        why = "warmup" if n <= warmup else "probe" if n in by_probe else None
        deltas[n] = dict(n=n, delta=float(d), excluded=why)
        if why is None:
            used.append(d)
    t = statistics.median(used) if used else None
    c_sum = sum((sec for _, sec in probes.values()), Decimal(0))
    t_mean = (evals[K] - train[warmup] - c_sum) / (K - warmup)
    rel = (t_mean - t) / t if t else None
    return dict(
        exit=0, reasons=[], K=K, warmup=warmup, probe_steps=probe_steps, t=number(t), n_used=len(used),
        usable=len(used) >= MIN_DIFFS, min_diffs=MIN_DIFFS,
        quantiles={str(q): number(quantile(used, q)) if len(used) >= 2 else None for q in QUANTILES},
        quantile_method="statistics.quantiles(n=100, method='inclusive')", max=number(max(used)) if used else None,
        t_mean=number(t_mean), rel_diff=number(rel), rel_diff_definition="(t_mean - t) / t",
        rel_diff_flag=rel is None or abs(rel) > REL_LIMIT, rel_limit=float(REL_LIMIT),
        T_warmup=number(train[warmup]), T_1=number(train[1]), T_K=number(train[K]), T_K_eval=number(evals[K]),
        probe_seconds_sum=number(c_sum),
        probes=[dict(step=s, status=probes[s][0], seconds=number(probes[s][1])) for s in probe_steps],
        excluded={why: [n for n, d in deltas.items() if d["excluded"] == why] for why in ("warmup", "probe")},
        deltas=[[n, d["delta"]] for n, d in deltas.items()])


# ----------------------------------------------------------------------------- 5.2 the probe's seconds

def is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def probe_seconds(sweep_out):
    """The result of sec. 5.2; FormError (exit 2) if an input is missing or has another form."""
    sweep_out = Path(sweep_out)
    events, summary = sweep_out / "cbs_events.jsonl", sweep_out / "cbs_summary.json"
    for path in (events, summary):
        if not path.is_file():
            raise FormError(f"{path.name} is missing")
    rows = []
    for n, line in enumerate(events.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError as e:
            raise FormError(f"{events.name} line {n} is not JSON ({e.msg})") from None
        if not isinstance(row, dict):
            raise FormError(f"{events.name} line {n} is not a JSON object")
        if row.get("kind") != "probe_step":
            continue
        step, status, sec = row.get("step"), row.get("status"), row.get("seconds")
        if not isinstance(step, int) or isinstance(step, bool) or not isinstance(status, str) or not is_number(sec):
            raise FormError(f"{events.name} line {n}: a probe_step row without an integer step, a status or seconds")
        first = row.get("first_call")  # a row without the field is left out, as one whose first_call is true
        rows.append(dict(step=step, status=status, seconds=sec, first_call=first,
                         used=status not in NOT_USED and first is False))
    steps = [r["step"] for r in rows]
    if len(set(steps)) != len(steps):
        raise FormError(f"{events.name} has probe_step rows of the same step: {steps}")
    try:
        median = json.loads(summary.read_text()).get("probe_seconds_median")
    except (ValueError, AttributeError):
        raise FormError(f"{summary.name} cannot be read") from None
    used = [r["seconds"] for r in rows if r["used"]]
    decided = len(used) >= MIN_PROBES
    return dict(exit=0, reasons=[], c=statistics.median(used) if decided else None, decided=decided,
                n_used=len(used), min_probes=MIN_PROBES, n_rows=len(rows), steps=steps, rows=rows,
                summary_probe_seconds_median=median if is_number(median) else None)


# ----------------------------------------------------------------------------- 5.3 the table

def clock_summary(run):
    """min, median and max of the SM clock (MHz), the temperature (C) and the power (W) of gpu_clock.csv; a value that
    is not a number ([N/A]) is counted, not read."""
    path = Path(run) / GPU_CLOCK_CSV
    try:
        lines = [x for x in path.read_text().splitlines() if x.strip()]
    except (OSError, UnicodeDecodeError) as e:
        return dict(n=None, read_error=f"{path} cannot be read: {type(e).__name__}")
    cols = dict(sm_mhz=[], temperature_c=[], power_w=[])
    bad = 0
    for line in lines:
        fields = [f.strip() for f in line.split(",")]
        if len(fields) != 4:
            bad += 1
            continue
        for key, text in zip(cols, fields[1:]):
            try:
                cols[key].append(float(text))
            except ValueError:
                bad += 1
    out = dict(n=len(lines), unread=bad, read_error=None if lines else f"{path} has no samples")
    for key, v in cols.items():
        out[key] = dict(min=min(v), median=statistics.median(v), max=max(v)) if v else None
    return out


def run_of(run):
    """One row of the table from a run directory; FormError if its inputs are not the job's."""
    run = Path(run)
    m = TL.RUN_ID.match(run.name)
    if m is None:
        raise FormError(f"{run} is not a run directory of the time job (<run_id>)")
    B = int(m["batch"])
    steps = read_json(run / STEPS_FILE)
    if steps is None or steps.get("exit") != 0:
        raise FormError(f"{run / STEPS_FILE} is missing or not exit 0")
    probe = None
    if B in TL.PROBE_BATCHES:
        probe = read_json(run / PROBE_FILE)
        if probe is None or probe.get("exit") != 0:
            raise FormError(f"{run / PROBE_FILE} is missing or not exit 0")
    summary = read_json(run / "sweep" / "summary.json") or {}
    mem_max, mem_samples, mem_note = L.gpu_memory(run)
    t = steps["t"]
    return dict(
        run_id=run.name, job_id=m["job"], batch_tokens=B, setting=TL.SETTING[B], t=t, n_used=steps["n_used"],
        t_usable=steps["usable"], quantiles=steps["quantiles"], max=steps["max"], t_mean=steps["t_mean"],
        rel_diff=steps["rel_diff"], rel_diff_flag=steps["rel_diff_flag"], T_warmup=steps["T_warmup"],
        r_tokens_per_s=B / t if t else None,
        c=probe["c"] if probe else None, c_decided=probe["decided"] if probe else None,
        c_n_used=probe["n_used"] if probe else None,
        summary_probe_seconds_median=probe["summary_probe_seconds_median"] if probe else None,
        gpu_memory_used_max_mib=mem_max, gpu_memory_samples=mem_samples, gpu_memory_note=mem_note,
        gpu_clock=clock_summary(run), hostname=summary.get("hostname"),
        inputs={STEPS_FILE: sha256_text(run / STEPS_FILE), **({PROBE_FILE: sha256_text(run / PROBE_FILE)}
                                                             if probe else {})})


def time_table(run_dirs):
    """The table of sec. 5.3 (FormError unless the five runs of one job are given, each once)."""
    rows = [run_of(d) for d in run_dirs]
    batches = sorted(r["batch_tokens"] for r in rows)
    if batches != sorted(TL.ORDER):
        raise FormError(f"the runs are of B {batches}, the five of {sorted(TL.ORDER)} expected once each")
    jobs = sorted({r["job_id"] for r in rows})
    if len(jobs) != 1:
        raise FormError(f"the runs are of jobs {jobs}, one job expected")
    rows.sort(key=lambda r: r["batch_tokens"])
    by_b = {r["batch_tokens"]: r for r in rows}
    probe_rows = [by_b[B] for B in sorted(TL.PROBE_BATCHES)]
    why = [f"B {r['batch_tokens']}: c not decided" for r in probe_rows if not r["c_decided"]]
    why += [f"B {r['batch_tokens']}: t not usable ({r['n_used']} differences)" for r in probe_rows if not r["t_usable"]]
    out = dict(job_id=jobs[0], runs=rows, order=list(TL.ORDER), budget_tokens=BUDGET_TOKENS,
               interval_10=None, overhead_at_interval_10=None, worst_batch=None,
               interval_10_note="; ".join(why) or None,
               conditions=dict(diffs_at_least_200={str(r["batch_tokens"]): r["t_usable"] for r in rows},
                               c_decided={str(r["batch_tokens"]): r["c_decided"] for r in probe_rows}),
               hostnames=sorted({str(r["hostname"]) for r in rows}))
    # The five runs' completeness is the ledgers' (the job makes the table only then); these are the files' two.
    out["usable"] = all(out["conditions"]["diffs_at_least_200"].values()) and all(
        out["conditions"]["c_decided"].values())
    if not why:
        import track3_cbs_probe as P  # torch: only the interval needs it
        cost = {r["batch_tokens"]: (r["c"], r["r_tokens_per_s"]) for r in probe_rows}
        I10 = P.choose_interval(cost, BUDGET_TOKENS, lambda tokens: 1.0, 0)["interval_10"]
        worst = max(cost, key=lambda B: cost[B][0] * cost[B][1])
        out.update(interval_10=I10, worst_batch=worst, overhead_at_interval_10=cost[worst][0] * cost[worst][1] / I10)
    return out


# ----------------------------------------------------------------------------- command line

def write_new(path, result):
    with open(path, "x") as f:
        f.write(json.dumps(result, indent=1) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    st = sub.add_parser("steps")
    st.add_argument("console")
    st.add_argument("--K", required=True, type=int)
    st.add_argument("--warmup", required=True, type=int)
    st.add_argument("--probe-steps", default="")
    st.add_argument("--out", required=True)
    pr = sub.add_parser("probe")
    pr.add_argument("sweep_out")
    pr.add_argument("--out", required=True)
    ta = sub.add_parser("table")
    ta.add_argument("--runs", nargs="+", required=True)
    ta.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    out = Path(args.out)
    if out.exists():
        print(f"ERROR: {out} exists; it is not replaced", file=sys.stderr)
        return 2
    try:
        if args.cmd == "steps":
            if not re.fullmatch(r"([0-9]+(,[0-9]+)*)?", args.probe_steps):
                raise FormError(f"--probe-steps must be comma-separated steps, not {args.probe_steps!r}")
            try:
                text = Path(args.console).read_text()
            except (OSError, UnicodeDecodeError) as e:
                raise FormError(f"{args.console} cannot be read ({type(e).__name__})") from None
            probe = [int(x) for x in args.probe_steps.split(",")] if args.probe_steps else []
            result = steps_table(text, args.K, probe, args.warmup)
        elif args.cmd == "probe":
            result = probe_seconds(args.sweep_out)
        else:
            result = time_table(args.runs)
    except FormError as e:
        result = dict(exit=2, reasons=[str(e)])
    if args.cmd == "table":
        if result.get("exit") == 2:
            print(f"ERROR: {'; '.join(result['reasons'])}; no table is written", file=sys.stderr)
            return 2
        write_new(out, result)
        print(f"time table {out} sha256 {sha256_text(out)}: I_10 {result['interval_10']}"
              + (f" ({result['interval_10_note']})" if result["interval_10_note"] else ""))
        for r in result["runs"]:
            print(f"  B {r['batch_tokens']}: t {text_of(r['t'], '.4f', 's')} ({r['n_used']} differences) "
                  f"r {text_of(r['r_tokens_per_s'], '.0f', ' tokens/s')} c {text_of(r['c'], '.3f', 's')}")
        return 0
    write_new(out, result)
    if result["exit"] == 2:
        print(f"{args.cmd} exit 2: {'; '.join(result['reasons'])} -> {out}")
    elif args.cmd == "steps":
        print(f"steps exit 0: t {text_of(result['t'], '.4f', 's')} from {result['n_used']} differences"
              f"{'' if result['usable'] else ' (fewer than 200: not usable)'}, "
              f"t_mean {text_of(result['t_mean'], '.4f', 's')}, "
              f"relative difference {text_of(result['rel_diff'], '+.4f')}"
              f"{' (marked: above 5 %)' if result['rel_diff_flag'] else ''} -> {out}")
    else:
        c = "not decided" if result["c"] is None else f"{result['c']:.3f}s"
        print(f"probe exit 0: c {c} from {result['n_used']} of {result['n_rows']} probes -> {out}")
    return result["exit"]


if __name__ == "__main__":
    sys.exit(main())
