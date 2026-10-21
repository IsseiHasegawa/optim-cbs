"""P5 run list and budget rules (spec 5-1 sec. 2 and 4, with the implementation-plan review of sec. 10): the one
source of the P5 run rows, used by p5_submit.sh, p5_train.sbatch and p5_check.py. Standard library only, so that it
runs on a Bridges-2 login node with any Python 3.

  python p5_runs.py rows first        the 8 first runs (B = 256 and 4096)
  python p5_runs.py rows u8x <U>      the 4 U-at-8x runs (U = 512, 1024 or 2048; README 1168)
  python p5_runs.py row <method> <B>  one row: B = 256 or 4096 from first, 512, 1024 or 2048 from u8x
  python p5_runs.py s1                the step-1-only job (kind s1, spec 5-1 Q3 (a))
  python p5_runs.py budget first | u8x <U> | re <method> <B> FLAG | s1 <run_id> FLAG
      with FLAG = --u8x-due <U> or --u8x-not-due: the budget rules of spec 5-1 sec. 4 for a submission, on the sacct
      rows read from stdin (`sacct -X -P -n -o JobID,JobName,State,Elapsed`, or the same with a header line); prints
      each term and one line 'submit <job name> <time> <p5_train.sbatch arguments>' per job; exit 1 if a rule refuses
      or nothing is left to submit.

Rows: tab-separated, columns COLUMNS. S and K follow train.py's horizon_steps (exact fractions, half to even), N =
ceil(S / 20), last_allowed = floor((S - K) / (1 + max sigma_m)) (README 1139-1143); the table of spec 5-1 sec. 1 is
written below and checked. The estimate: training tokens / P2 tokens/s + 200 x 11,791 x 0.309 ms (all bf16, compile
on) + final evaluation 27.1 s + 20 saves x 0.85 s + cold start 644 s; est and cap = 1.5 x est rounded up to 0.01
GPU-h; the step-1 evaluation of the B = 256 jobs (warm start 33 s) and the s1 job (cold start) as spec 5-1 sec. 2;
--time = cap + 15 min + 1.5 x the unrounded step-1 estimate, rounded up to the minute, in integers.

Inputs (committed): results/p2_verdict.json (runs[].recorded.tokens_per_s, tag None or r1) and results/p4_stage1.json
(tau, sigma_m). Any error exits 1.
"""
import argparse
import json
import math
import re
import sys
from fractions import Fraction
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO / "experiments" / "exp01_pilot" / "results"
METHODS = ("adamw", "soap", "muon", "klsoap")
GROUP, SEED, OT, L, DECAY_FRAC, P = "exp01-pilot-P5", 101, 8, 1024, "0.1", 33_460_992
B_FIRST, B_U8 = (256, 4096), (512, 1024, 2048)
FIRST_LR = {("adamw", 256): "1e-3", ("adamw", 4096): "3e-4", ("soap", 256): "3e-3", ("soap", 4096): "3e-3",
            ("muon", 256): "0.02", ("muon", 4096): "0.06", ("klsoap", 256): "3e-3", ("klsoap", 4096): "1e-3"}
UPPER_W = {512: 0.25, 1024: 0.5, 2048: 0.75}  # LR = c256^(1-w) x c4096^w (README "P4: setup" step 4)
# Spec 5-1 sec. 1: S, K, S - K, N, last_allowed per B.
TABLE = {256: (20_423, 2_042, 18_381, 1_022, 12_512), 512: (10_211, 1_021, 9_190, 511, 6_256),
         1024: (5_106, 511, 4_595, 256, 3_128), 2048: (2_553, 255, 2_298, 128, 1_564),
         4096: (1_276, 128, 1_148, 64, 781)}
TAU = "19.785115694999902"  # README 1195: --clip-norm with all digits
SIGMA_MAX_7 = "0.4689655"  # README 1142
DEV_SEQS, POINTS, SEGMENTS, MICRO = 11_791, 200, 20, 32
EVAL_US = 309  # microseconds per evaluated sequence, all bf16, compile on (p4_check.PER_SEQ_S)
FINAL_EVAL_S, SAVE_S, COLD_S, WARM_S = 27.1, 0.85, 644, 33
STEP1_SEQS, STEP1_US, LOAD_US = 256 + 1024 + 2048 + DEV_SEQS, 1140 + 2150, 5_000_000  # bf16 + fp32, compile off
STEP1_TOTAL_US = 3 * STEP1_SEQS * STEP1_US + 3 * LOAD_US + WARM_S * 1_000_000  # after training, in the same job
S1_TOTAL_US = 3 * STEP1_SEQS * STEP1_US + 3 * LOAD_US + COLD_S * 1_000_000  # a job of its own
COLUMNS = ("method", "B", "lr", "tag", "S", "K", "save_every", "last_allowed", "eval_seqs", "eval_precision",
           "eval_compile", "clip_norm", "est_gpu_h", "cap_gpu_h", "step1_est_gpu_h", "time")
S1_COLUMNS = ("kind", "est_gpu_h", "est_gpu_h_unrounded", "time")
# Budget (spec 5-1 sec. 4; README 1169-1175, 1333-1335), SU.
USE_P1_P3, P3C7_SU, RESERVE_SU, PILOT_LIMIT, P5_LIMIT, SU_PER_GPU_HOUR = 60.43, 1.0, 3.9, 125.0, 34.0, 2.0
SACCT_START = "2026-10-20"


class RunsError(Exception):
    """The rows cannot be given (exit 1)."""


def up(x):
    """Rounded up to 0.01 (p3_check.up)."""
    return math.ceil(round(x * 100, 6)) / 100


def centi(text):
    """'2.65' -> 265 (hundredths of a GPU-hour)."""
    whole, _, frac = text.partition(".")
    return int(whole) * 100 + int((frac + "00")[:2])


# ----------------------------------------------------------------------------- inputs

def read_p4_stage1(path):
    """(tau string, max sigma_m) from P4 stage 1; tau must be 19.785115694999902 with all digits (README 1195) and max
    sigma_m 0.4689655 to 7 decimals (README 1142)."""
    v = json.loads(Path(path).read_text())["values"]
    tau = repr(v["tau"]["value"])
    sigma = max(x for x in v["sigma_m"].values() if x is not None)
    if tau != TAU:
        raise RunsError(f"{path}: tau {tau}, README 1195 says {TAU}")
    if f"{sigma:.7f}" != SIGMA_MAX_7:
        raise RunsError(f"{path}: max sigma_m {sigma!r}, README 1142 says {SIGMA_MAX_7}")
    return tau, sigma


def read_tokens_per_s(path):
    """{(method, B): tokens/s} of the P2 runs, as p4_check.upper_rows reads them (tag None or r1)."""
    p2 = json.loads(Path(path).read_text())
    return {(r["method"], r["batch"]): r["recorded"]["tokens_per_s"] for r in p2["runs"] if r["tag"] in (None, "r1")}


def rate(tps, m, b):
    """tokens/s at B; B = 512 and 2048 are the means of their neighbours (spec 5-1 F10)."""
    if b == 512:
        return (tps[(m, 256)] + tps[(m, 1024)]) / 2
    if b == 2048:
        return (tps[(m, 1024)] + tps[(m, 4096)]) / 2
    return tps[(m, b)]


# ----------------------------------------------------------------------------- rows

def horizon(b, sigma):
    """(S, K, S - K, N, last_allowed), as train.py's horizon_steps (spec 5-1 F2), checked against TABLE."""
    S = round(Fraction(OT) * 20 * P / (b * L))
    K = round(Fraction(DECAY_FRAC) * S)
    out = (S, K, S - K, -(-S // SEGMENTS), math.floor(Fraction(S - K) / (1 + Fraction(sigma))))
    if out != TABLE[b]:
        raise RunsError(f"B = {b}: S, K, S - K, N, last_allowed {out}; spec 5-1 sec. 1 says {TABLE[b]}")
    return out


def upper_lr(m, b):
    """p4_check.upper_lr: 6 significant digits."""
    w = UPPER_W[b]
    return f"{float(FIRST_LR[(m, 256)]) ** (1 - w) * float(FIRST_LR[(m, 4096)]) ** w:.6g}"


def est_hours(tps, m, b):
    """The unrounded GPU-hours of the training run (spec 5-1 sec. 2)."""
    S = TABLE[b][0]
    seconds = (S * b * L / rate(tps, m, b) + POINTS * DEV_SEQS * EVAL_US / 1e6 + FINAL_EVAL_S + SEGMENTS * SAVE_S
               + COLD_S)
    return seconds / 3600


def step1_hours(b):
    return STEP1_TOTAL_US / 3.6e9 if b == 256 else 0.0


def time_text(cap_centi, extra_us):
    """cap + 15 min + 1.5 x extra, rounded up to the minute, as hh:mm:00 (integer arithmetic)."""
    # In units of 1/120,000,000 of a minute: cap x 36 s per 0.01 GPU-h, 15 min, 1.5 x extra microseconds.
    num = cap_centi * 72_000_000 + 15 * 120_000_000 + 3 * extra_us
    minutes = -(-num // 120_000_000)
    return f"{minutes // 60:02d}:{minutes % 60:02d}:00"


def make_row(tps, tau, sigma, m, b):
    S, K, _, N, last = horizon(b, sigma)
    lr = FIRST_LR[(m, b)] if b in B_FIRST else upper_lr(m, b)
    est = est_hours(tps, m, b)
    cap = f"{up(1.5 * est):.2f}"
    s1 = step1_hours(b)
    return dict(row=(m, str(b), lr, f"lr{lr}", str(S), str(K), str(N), str(last), str(DEV_SEQS), "bf16", "on", tau,
                     f"{up(est):.2f}", cap, f"{up(s1):.2f}", time_text(centi(cap), STEP1_TOTAL_US if b == 256 else 0)),
                est=est, step1=s1)


class Runs:
    """The rows from the committed inputs."""

    def __init__(self, p2_verdict=None, p4_stage1=None):
        self.p2_verdict = Path(p2_verdict or RESULTS / "p2_verdict.json")
        self.p4_stage1 = Path(p4_stage1 or RESULTS / "p4_stage1.json")
        try:
            self.tau, self.sigma = read_p4_stage1(self.p4_stage1)
            self.tps = read_tokens_per_s(self.p2_verdict)
        except (OSError, ValueError, KeyError, TypeError) as e:
            raise RunsError(f"inputs not readable: {e!r}") from None
        for b in TABLE:
            horizon(b, self.sigma)

    def row(self, m, b):
        if m not in METHODS or b not in TABLE:
            raise RunsError(f"no P5 row for method {m!r} and B = {b}")
        try:
            return make_row(self.tps, self.tau, self.sigma, m, b)
        except KeyError as e:
            raise RunsError(f"{self.p2_verdict}: no P2 tokens/s for {e}") from None

    def first(self):
        return [self.row(m, b) for m in METHODS for b in B_FIRST]

    def u8x(self, U):
        if U not in B_U8:
            raise RunsError(f"U = {U}: U at 8x runs only at U = 512, 1024 or 2048 (README 1168)")
        return [self.row(m, U) for m in METHODS]

    def s1(self):
        est = S1_TOTAL_US / 3.6e9
        return dict(row=("s1", f"{up(est):.2f}", repr(est), time_text(0, S1_TOTAL_US)), est=est, step1=0.0)


def run_id(m, b, job, tag):
    """train.py's run_id (spec 5-1 F8)."""
    return f"{GROUP}_{m}_B{b}_ot{OT}_s{SEED}_j{job}_{tag}"


def parse_s1_run_id(runs, rid):
    """(method, tag) of a B = 256 run_id with the row's tag or <tag>_rerun (spec 5-1 sec. 3), else RunsError."""
    for m in METHODS:
        tag = runs.row(m, 256)["row"][3]
        mt = re.fullmatch(rf"{re.escape(GROUP)}_{m}_B256_ot{OT}_s{SEED}_j\d+_({re.escape(tag)}(?:_rerun)?)", rid)
        if mt:
            return m, mt[1]
    raise RunsError(f"{rid!r} is not the run_id of a P5 B = 256 run (<group>_<method>_B256_ot8_s101_j<job>_<tag>)")


def job_name(kind, m, b=None):
    """The job names of spec 5-1 sec. 3 (at most 24 characters)."""
    return {"first": f"exp01-P5-{m}-B{b}", "u8x": f"exp01-P5-U8-{m}-B{b}", "re": f"exp01-P5-re-{m}-B{b}",
            "s1": f"exp01-P5-s1-{m}"}[kind]


# ----------------------------------------------------------------------------- budget (spec 5-1 sec. 4; 10 Q1)

def elapsed_hours(text):
    """sacct Elapsed, [D-][HH:]MM:SS, in hours (p1_check.elapsed_hours); RunsError if it cannot be read."""
    days, _, clock = text.rpartition("-")
    try:
        seconds = 0.0
        for part in clock.split(":"):
            seconds = seconds * 60 + float(part)
        return (int(days) if days else 0) * 24 + seconds / 3600
    except ValueError:
        raise RunsError(f"sacct Elapsed {text!r} is not [D-][HH:]MM:SS") from None


def parse_sacct(text):
    """[(JobName, State, Elapsed)] from `sacct -X -P` output: with a header line (sacct.txt: JobID, JobName, State,
    ExitCode, Elapsed, NodeList) or without one (-n, the columns JobID, JobName, State, Elapsed)."""
    lines = [x for x in (text or "").splitlines() if x.strip()]
    if not lines:
        return []
    if lines[0].split("|")[0] == "JobID":
        header = lines[0].split("|")
        rows = [dict(zip(header, x.split("|"))) for x in lines[1:]]
        if any(len(x.split("|")) != len(header) for x in lines[1:]) or not {"JobName", "State", "Elapsed"} <= set(
                header):
            raise RunsError("sacct output: a row does not fit the header, or JobName, State or Elapsed is missing")
        out = [(r["JobName"], r["State"], r["Elapsed"]) for r in rows]
        for _, _, e in out:
            elapsed_hours(e)
        return out
    out = []
    for x in lines:
        cells = x.split("|")
        if len(cells) != 4:
            raise RunsError(f"sacct -n output: expected JobID|JobName|State|Elapsed, got {x!r}")
        elapsed_hours(cells[3])
        out.append((cells[1], cells[2], cells[3]))
    return out


def is_upper_rerun(name):
    """An exp01-P5-re- job at B = 512-2048 (outside the P5 limit, README 1333-1335)."""
    return re.fullmatch(r"exp01-P5-re-\w+-B(512|1024|2048)", name) is not None


def budget(form, jobs, sacct, u8x_due=None, u8x_rows=None, b=None):
    """The budget terms of a submission (spec 5-1 sec. 4). jobs: [(job name, unrounded GPU-hours)] being submitted;
    sacct: [(JobName, State, Elapsed)], every state; u8x_rows: the U-at-8x rows if --u8x-due; b: the B of a re job.
    Returns the terms and whether the pilot rule and the P5 limit pass (the P5 limit is None where it does not
    apply)."""
    used = [(n, elapsed_hours(e)) for n, _, e in sacct if n.startswith(("exp01-P4-", "exp01-P5-"))]
    use = USE_P1_P3 + SU_PER_GPU_HOUR * sum(h for _, h in used)
    submitting = SU_PER_GPU_HOUR * sum(h for _, h in jobs)
    u8x_in_sacct = any(n.startswith("exp01-P5-U8-") for n, _, _ in sacct)
    u8x = SU_PER_GPU_HOUR * sum(r["est"] for r in u8x_rows) if u8x_due and u8x_rows and not u8x_in_sacct else 0.0
    rerun_in_sacct = any(n.startswith("exp01-P5-re-") for n, _, _ in sacct)
    reserve = 0.0 if rerun_in_sacct or form == "re" else RESERVE_SU
    pilot = use + submitting + P3C7_SU + u8x + reserve
    out = dict(use=dict(constant_p1_p3=USE_P1_P3, sacct_gpu_hours=sum(h for _, h in used), sacct_rows=len(used),
                        total=use),
               submitting=dict(jobs=len(jobs), gpu_hours=sum(h for _, h in jobs), su=submitting), p3c7=P3C7_SU,
               u8x=dict(due=u8x_due, in_sacct=u8x_in_sacct, su=u8x),
               reserve=dict(su=reserve, rerun_in_sacct=rerun_in_sacct),
               pilot=dict(total=pilot, limit=PILOT_LIMIT, passes=pilot <= PILOT_LIMIT))
    if form in ("first", "s1") or (form == "re" and b in B_FIRST):
        p5_used = sum(h for n, h in used if n.startswith("exp01-P5-") and not n.startswith("exp01-P5-U8-")
                      and not is_upper_rerun(n))
        total = SU_PER_GPU_HOUR * p5_used + submitting
        out["p5"] = dict(sacct_gpu_hours=p5_used, total=total, limit=P5_LIMIT, passes=total <= P5_LIMIT)
    else:
        out["p5"] = None
    out["passes"] = out["pilot"]["passes"] and (out["p5"] is None or out["p5"]["passes"])
    return out


def plan(runs, args, sacct):
    """The jobs of one submission form and its budget: (lines to print, [(name, time, sbatch arguments)], passes)."""
    names = {n for n, _, _ in sacct}
    lines, jobs, skipped = [f"# p5_runs.py budget {' '.join(args.form)}"], [], []
    form = args.form[0]
    if form in ("first", "u8x"):
        if form == "first" and len(args.form) == 1:
            rows, kind = runs.first(), "first"
        elif form == "u8x" and len(args.form) == 2 and args.form[1].isdigit():
            rows, kind = runs.u8x(int(args.form[1])), "u8x"
        else:
            raise RunsError("usage: budget first | u8x <U>")
        for r in rows:
            m, b = r["row"][0], int(r["row"][1])
            name = job_name(kind, m, b)
            if name in names:
                skipped.append(name)
            else:
                jobs.append((name, r["row"][15], [kind, m, str(b)], r["est"] + r["step1"], float(r["row"][13])))
        if skipped:
            lines.append(f"already in sacct, not submitted again: {' '.join(skipped)}")
            lines.append("NOTE: not the single submission of README 1208" if jobs else
                         "every job of this form is already in sacct")
    elif form == "re" and len(args.form) == 3 and args.form[2].isdigit():
        m, b = args.form[1], int(args.form[2])
        r = runs.row(m, b)
        jobs.append((job_name("re", m, b), r["row"][15], ["re", m, str(b)], r["est"] + r["step1"],
                     float(r["row"][13])))
    elif form == "s1" and len(args.form) == 2:
        m, _ = parse_s1_run_id(runs, args.form[1])
        r = runs.s1()
        jobs.append((job_name("s1", m), r["row"][3], ["s1", m, "256", args.form[1]], r["est"], up(1.5 * r["est"])))
    else:
        raise RunsError("usage: budget first | u8x <U> | re <method> <B> FLAG | s1 <run_id> FLAG")
    if form in ("re", "s1") and args.u8x_due is None and not args.u8x_not_due:
        raise RunsError(f"{form}: give --u8x-due <U> (p5_check.py --stage 1 said 'U at 8x: due') or --u8x-not-due")
    if form in ("first", "u8x") and (args.u8x_due is not None or args.u8x_not_due):
        raise RunsError(f"{form}: --u8x-due and --u8x-not-due belong to the forms re and s1")
    u8x_rows = runs.u8x(args.u8x_due) if args.u8x_due is not None else None
    b = int(args.form[2]) if form == "re" else None
    res = budget(form, [(n, h) for n, _, _, h, _ in jobs], sacct, args.u8x_due, u8x_rows, b)
    u, s, x, rv, pl = res["use"], res["submitting"], res["u8x"], res["reserve"], res["pilot"]
    lines += [
        f"use: {u['constant_p1_p3']:.2f} (P1-P3) + 2 x {u['sacct_gpu_hours']:.4f} GPU-h ({u['sacct_rows']} sacct rows "
        f"exp01-P4-, exp01-P5-) = {u['total']:.2f} SU",
        f"jobs being submitted: {s['jobs']}, 2 x {s['gpu_hours']:.4f} GPU-h (unrounded) = {s['su']:.2f} SU",
        f"P3-C7 check: {P3C7_SU:.2f} SU",
        f"U at 8x: {x['su']:.2f} SU (" + ("the jobs being submitted" if form == "u8x" else "not due" if not x["due"]
                                          else "already in sacct" if x["in_sacct"] else f"due, U = {x['due']}") + ")",
        f"reserve: {rv['su']:.2f} SU" + (" (released: a P5 rerun is in sacct)" if rv["rerun_in_sacct"] else
                                         " (released: this is the rerun)" if form == "re" else ""),
        f"pilot rule: {pl['total']:.2f} <= {PILOT_LIMIT:.2f} SU: {'PASS' if pl['passes'] else 'REFUSED'}"]
    if res["p5"] is None:
        lines.append("P5 limit: not applied (U at 8x and its reruns, README 1333-1335)")
    else:
        p5 = res["p5"]
        lines.append(f"P5 limit: 2 x {p5['sacct_gpu_hours']:.4f} GPU-h (sacct exp01-P5-, without U8 and its reruns) + "
                     f"{s['su']:.2f} = {p5['total']:.2f} <= {P5_LIMIT:.2f} SU: {'PASS' if p5['passes'] else 'REFUSED'}")
    caps = sum(c for *_, c in jobs)
    lines.append(f"caps of the jobs being submitted: {caps:.2f} GPU-h = {2 * caps:.2f} SU (budget layer 1: spent + "
                 "caps + reserve 295 against `projects`, README 1338)")
    lines += [f"submit {n} {t} {' '.join(a)}" for n, t, a, _, _ in jobs]
    return lines, jobs, res["passes"] and bool(jobs)


# ----------------------------------------------------------------------------- command line

def rows_text(runs, kind, U=None):
    rows = runs.first() if kind == "first" else runs.u8x(U)
    head = f"# p5_runs.py rows {kind}" + (f" {U}" if U else "")
    est, s1 = sum(r["est"] for r in rows), sum(r["step1"] for r in rows)
    lines = [head, "# " + "\t".join(COLUMNS)] + ["\t".join(r["row"]) for r in rows]
    lines += [f"# est_unrounded {r['row'][0]} {r['row'][1]} {r['est']!r} {r['step1']!r}" for r in rows]
    lines.append(f"# expected_su {2 * (est + s1):.2f} (2 x unrounded GPU-h: training {est:.4f}, step-1 {s1:.4f})")
    return lines


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=("rows", "row", "s1", "budget"))
    p.add_argument("form", nargs="*")
    p.add_argument("--u8x-due", type=int, default=None)
    p.add_argument("--u8x-not-due", action="store_true")
    p.add_argument("--p2-verdict", default=None)
    p.add_argument("--p4-stage1", default=None)
    try:
        args = p.parse_args(argv)
    except SystemExit as e:
        return 1 if e.code else 0
    try:
        runs = Runs(args.p2_verdict, args.p4_stage1)
        if args.command == "rows":
            if args.form == ["first"]:
                print("\n".join(rows_text(runs, "first")))
            elif len(args.form) == 2 and args.form[0] == "u8x" and args.form[1].isdigit():
                print("\n".join(rows_text(runs, "u8x", int(args.form[1]))))
            else:
                raise RunsError("usage: rows first | rows u8x <U>")
        elif args.command == "row":
            if len(args.form) != 2 or not args.form[1].isdigit():
                raise RunsError("usage: row <method> <B>")
            print("\t".join(runs.row(args.form[0], int(args.form[1]))["row"]))
        elif args.command == "s1":
            r = runs.s1()
            print("\n".join(["# p5_runs.py s1", "# " + "\t".join(S1_COLUMNS), "\t".join(r["row"]),
                             f"# expected_su {2 * r['est']:.2f}"]))
        else:
            if args.u8x_due is not None and args.u8x_not_due:
                raise RunsError("--u8x-due and --u8x-not-due together")
            if not args.form:
                raise RunsError("usage: budget first | u8x <U> | re <method> <B> FLAG | s1 <run_id> FLAG")
            lines, jobs, passes = plan(runs, args, parse_sacct(sys.stdin.read()))
            print("\n".join(lines))
            if not passes:
                print("ERROR: " + ("nothing to submit" if not jobs else "a budget rule refuses this submission"),
                      file=sys.stderr)
                return 1
    except RunsError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
