"""P4 analysis (spec 4-1 sec. 4, with the decisions of sec. 6a): applies steps 1-5 and the completion criteria of
experiments/exp01_pilot/README.md "P4: setup" (with the clarifications P4-C1 to P4-C4) to copies of the P4 outputs and
of the P3 inputs, and records the values the README lists as recorded only. It adds, drops or loosens no rule. Run on
the Mac; it does not read W&B.

--stage 1 (steps 1-3): the evaluation setting (results/p4_eval.json); tau, the targets, V1, V2, sigma_m and m_m
  (results/p4_stage1.json); figures (a) and (b).
--stage 2 (step 4, B = 4096): the B = 4096 test (results/p4_upper4096.json) and, if B = 4096 fails, the upper-end run
  list experiments/exp01_pilot/p4_upper_runs.tsv.
--stage 3 (steps 4-5): the upper-end runs, U, the knee check, W / (S - K), the warmup records and the completion
  criteria (results/p4_verdict.json, with the stage-1 values); figure (c).
Stages 2 and 3 compute stage 1 again from the inputs and stop (exit 3) if it differs from the committed
results/p4_eval.json and results/p4_stage1.json (6a Q4); stage 3 also recomputes the committed upper-end run list. They
read p4_user_decisions.tsv only if it is committed (else exit 1). A stage 2 or 3 that ends waiting for the user's
decision writes p4_upper4096_decide_<commit>.json or p4_verdict_decide_<commit>.json (commit = the first 7 characters
of --commit) instead of the final name, so that the analysis after the decision can write the final name. P4 use is the
sum over every sacct row whose JobName starts with exp01-P4- (a job submitted again counts too).

Inputs: --in-dir (copies from Bridges-2 with a SHA-256 manifest): jeval_<job>.jsonl and jeval_compile_<job>.jsonl,
reeval4096_<job>.jsonl (if run), the upper-end runs' ledger/<run_id>.json, ckpt/<run_id>/eval_curve.jsonl and
ckpt/<run_id>/grad_norms.npy, slurm/<job-name>-<job id>.out (in the upper-end jobs a line 'cmd <n> <tag> <train.py
command>' before each run), sacct.txt (JobID, JobName, State, ExitCode, Elapsed, NodeList); --p3-dir (the P3 copies:
ledger/, ckpt/<run_id>/eval_curve.jsonl, ckpt/<run_id>/grad_norms.npy); --p3-verdict (the P3 run classes and centres);
--p2-verdict (tokens/s of the estimates); --user-decisions (read through p4_setting.py); git in --repo (code check
against f54abb7; the committed results and run list).

Exit codes: 0 = stage 1: every check passed and the chosen size is < 2048; stage 2: the run list written, or U = 4096;
stage 3: P4: COMPLETE (completion criteria 1-5 all PASS). 1 = the user decides, or a check failed: stage 1 no passing
setting, a size >= 2048 (compile), V1 or V2 failed, a code-check difference; stage 2 a decision missing, the
re-evaluated centre runs pass (spec 4-1b), the 16 SU limit of use (6a Q1) without budget_over_16 = proceed, a
code-check difference; stage 3 a completion criterion not PASS (a failed or incomplete run, a decision missing, a
code-check difference). 3 = no verdict: an argument error, an input that cannot be read, an existing output, a mismatch
with train.py, the README constants or the committed results, an upper-end run whose cmd line in the job log is missing
or differs from the run list, an unexpected exception. A figure layout problem is listed; it changes neither the
verdict nor the exit code.
"""
import argparse
import csv
import json
import math
import re
import shlex
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p1_check as PC  # noqa: E402  (also puts scripts/ on sys.path)
import p1_figures as PF  # noqa: E402  (figure rules of spec 1-4 sec. 3.1, layout check)
import p3_check as P3  # noqa: E402
import p4_setting as PS  # noqa: E402  (the evaluation setting after stage 1 and the user's decisions)

T = PC.T
REPO = PC.REPO
PASS, FAIL, NOT_CHECKED = PC.PASS, PC.FAIL, PC.NOT_CHECKED
ScriptError = PC.ScriptError

# README "P4: setup" and "P3: results", spec 4-1 sec. 2-4, written out.
METHODS, NAME = P3.METHODS, P3.NAME
B_REF, B_P3, B_UPPER = (16, 256), (16, 256, 4096), (2048, 1024, 512)  # B_UPPER in job order (README step 4)
L, OT, F_DECAY, W = P3.L, P3.OT, P3.DECAY_FRAC, P3.WARMUP
P4_GROUP = "exp01-pilot-P4"
P3_R2_JOBS = dict(adamw="49499450", soap="49499451", muon="49499452", klsoap="49499453")  # README line 795
CENTRE = {("adamw", 16): "1e-3", ("adamw", 256): "1e-3", ("adamw", 4096): "3e-4", ("soap", 16): "1e-3",
          ("soap", 256): "3e-3", ("soap", 4096): "3e-3", ("muon", 16): "0.006", ("muon", 256): "0.02",
          ("muon", 4096): "0.06", ("klsoap", 16): "1e-3", ("klsoap", 256): "3e-3", ("klsoap", 4096): "1e-3"}
# S, K, N (N = ceil(S / 20), the save interval of the round-2 centre runs) per B (spec 4-1 F7; P3-C1).
HORIZON_README = {16: (40_846, 4_085, 2_043), 256: (2_553, 255, 128), 4096: (160, 16, 8), 512: (1_276, 128, 64),
                  1024: (638, 64, 32), 2048: (319, 32, 16)}
SETTINGS = tuple(f"{size} {precision}" for size, precision in PS.SETTINGS)  # cost order (README step 1)
REFERENCE, P3_SETTING = "all fp32", "256 bf16"
SIZES, PRECISIONS = ("256", "1024", "2048", "all"), ("bf16", "fp32")
COMPILE_K, COMPILE_SIZES = 5, ("2048", "all")
CKPTS, BAND, ENDS = tuple(range(1, 11)), tuple(range(3, 11)), (3, 10)
REEVAL_CKPTS = tuple(range(1, 19))  # B = 4096: checkpoints 1-18 = updates 8-144
TARGET_K = {"0.15": 3, "0.25": 5, "0.5": 10}
PRIMARY = "0.25"
QUANTILE, FIRING_MULT = 0.999, (0.5, 1.0, 2.0)
QUANTILE_LABELS = ("q0.5", "q0.9", "q0.99", "q0.999", "max")
E_LIN, E_SAT = 0.8, 0.2
VRAM_LIMIT_GIB, LIMIT_SU, LOSS_RISE = 70.0, 16.0, 0.05
# F10: seconds per evaluated sequence (P2 evaluation measurement) by (precision, compile); final evaluation, one save,
# the start of the first run of a job (cold) and of the others (warm).
PER_SEQ_S = {("bf16", "off"): 1.14e-3, ("fp32", "off"): 2.15e-3, ("bf16", "on"): 0.309e-3, ("fp32", "on"): 1.87e-3}
FINAL_EVAL_S, SAVE_S, COLD_S, WARM_S = 27.1, 0.85, 644, 33
POINTS = 200  # point evaluations per run at every B <= 2048 (P4-C1)
UPPER_W = {512: 0.25, 1024: 0.5, 2048: 0.75}  # LR = c256^(1-w) x c4096^w (README step 4)
JOB_KINDS = ((re.compile(r"exp01-P4-jeval"), "jeval"), (re.compile(r"exp01-P4-reeval4096"), "reeval4096"),
             (re.compile(r"exp01-P4-upper-(adamw|soap|muon|klsoap)"), "upper"),
             (re.compile(r"exp01-P4-rerun-(adamw|soap|muon|klsoap)"), "rerun"))
RESULTS = Path("experiments") / "exp01_pilot" / "results"
EVAL_JSON, STAGE1_JSON, UPPER4096_JSON, VERDICT_JSON = ("p4_eval.json", "p4_stage1.json", "p4_upper4096.json",
                                                        "p4_verdict.json")
UPPER_TSV = REPO / "experiments" / "exp01_pilot" / "p4_upper_runs.tsv"
UPPER_COLUMNS = ("method", "B", "lr", "tag", "eval_seqs", "eval_precision", "eval_compile", "est_gpu_h", "cap_gpu_h")
CMD_LINE = re.compile(r"cmd (\d+) (\S+) (.+)")  # p4_upper.sbatch, before each run
CMD_OPTIONS = dict(lr="--lr", tag="--run-tag", eval_seqs="--eval-seqs", eval_precision="--eval-precision")
FIGURES = {1: ("p4_fig_a_eval_offsets", "p4_fig_b_grad_norms_tau"), 2: (), 3: ("p4_fig_c_reach_vs_b",)}
EXIT = {"OK": 0, "COMPLETE": 0, "DECIDE": 1, "STOP": 1, "FAIL": 1}


def horizon(b):
    S, K = T.horizon_steps(P3.P_README, b, L, OT, F_DECAY)
    return S, K, -(-S // P3.SEGMENTS)


def check_horizons():
    """S, K, N from train.py's own horizon_steps; they must equal the README's."""
    hz = {b: horizon(b) for b in HORIZON_README}
    if hz != HORIZON_README:
        raise ScriptError(f"computed S, K, N {hz}; the README and spec 4-1 F7 say {HORIZON_README}")
    return hz


def cell(m, b):
    return f"{m} B{b}"


def ref_id(m, b):
    """The round-2 centre run of a P3 cell (spec 4-1 sec. 2.2)."""
    return P3.run_id(m, b, P3_R2_JOBS[m], f"lr{CENTRE[(m, b)]}_c")


def upper_run_id(m, b, job, tag):
    return f"{P4_GROUP}_{m}_B{b}_ot{OT}_s{P3.SEED}_j{job}_{tag}"


def finite(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def roundtrip(obj):
    """obj as written to and read from a strict-JSON file."""
    return json.loads(json.dumps(T.finite_or_null(obj, "", []), allow_nan=False))


# ----------------------------------------------------------------------------- inputs

def read_jobs(inp, ids):
    """The P4 jobs of --jobs with their kind and method from the sacct job name, and their logs."""
    if len(set(ids)) != len(ids):
        raise ScriptError("--jobs lists a job twice")
    sacct = PC.read_sacct(inp)
    jobs = []
    for job in ids:
        row = sacct.get(job)
        if row is None:
            raise ScriptError(f"job {job} is not in sacct.txt")
        name = row.get("JobName", "")
        for rx, kind in JOB_KINDS:
            mt = rx.fullmatch(name)
            if mt:
                break
        else:
            raise ScriptError(f"job {job}: {name!r} is not a P4 job name")
        rel = f"slurm/{name}-{job}.out"
        text = inp.text(rel)
        commit = next((m[3] for m in (P3.COMMIT_LINE.fullmatch(x.strip()) for x in (text or "").splitlines()) if m),
                      None)
        jobs.append(dict(job=job, name=name, kind=kind, method=mt.group(1) if mt.groups() else None, log=rel,
                         log_found=text is not None, log_commit=commit, exits=PC.read_j2_log(inp, rel)))
    for kind in ("jeval", "reeval4096", "upper"):
        keys = [j["method"] for j in jobs if j["kind"] == kind]
        if len(keys) != len(set(keys)):
            raise ScriptError(f"two {kind} jobs{' of one method' if kind == 'upper' else ''} in --jobs")
    return jobs, sacct


def job_of(jobs, kind, method=None):
    return next((j for j in jobs if j["kind"] == kind and j["method"] == method), None)


def read_eval_rows(inp, rel, expected):
    """{(run_id, step, size, precision, compile): row} of an evaluation file; every expected row exactly once, all
    finite (else no verdict)."""
    lines = inp.jsonl(rel)
    if lines is None:
        raise ScriptError(f"{rel} missing")
    rows = {}
    for r in lines:
        key = (r.get("run_id"), r.get("step"), r.get("size"), r.get("precision"), bool(r.get("compile")))
        if key not in expected or key in rows:
            raise ScriptError(f"{rel}: unexpected or repeated row {key}")
        if not finite(r.get("loss")) or r.get("nonfinite_fields"):
            raise ScriptError(f"{rel}: non-finite loss in {key}")
        rows[key] = r
    if len(rows) != len(expected):
        raise ScriptError(f"{rel}: {len(expected) - len(rows)} of {len(expected)} rows missing, e.g. "
                          f"{sorted(expected - set(rows))[0]}")
    return rows


def jeval_expected():
    """Part 1: the 8 reference runs, checkpoints 1-10, 4 sizes x 2 precisions, compile off (640); part 2: checkpoint 5,
    sizes 2048 and all x 2 precisions, compile on (32) (README step 1; spec 4-1 sec. 2.3)."""
    part1, part2 = set(), set()
    for m in METHODS:
        for b in B_REF:
            n = horizon(b)[2]
            part1 |= {(ref_id(m, b), k * n, s, p, False) for k in CKPTS for s in SIZES for p in PRECISIONS}
            part2 |= {(ref_id(m, b), COMPILE_K * n, s, p, True) for s in COMPILE_SIZES for p in PRECISIONS}
    return part1, part2


def reeval_expected(setting):
    size, precision, comp = setting
    n = horizon(4096)[2]
    return {(ref_id(m, 4096), k * n, size, precision, comp == "on") for m in METHODS for k in REEVAL_CKPTS}


def tf32_summary(rows):
    """Review item 5: the tf32 state of every J-eval row, counted; bf16 rows must be True and fp32 rows False (the
    state of P3's in-run evaluations), else no verdict."""
    counts, bad = {}, []
    for key, r in rows.items():
        name = f"{key[3]} tf32={r.get('tf32')}"
        counts[name] = counts.get(name, 0) + 1
        if r.get("tf32") is not (key[3] == "bf16"):
            bad.append(key)
    if bad:
        raise ScriptError(f"{len(bad)} J-eval rows with an unexpected tf32 state, e.g. {bad[0]}")
    return counts


def check_eval_setting(inp, rid, setting, dev_seqs):
    """Review item 4: every point evaluation of an upper-end run in the chosen size and precision, else no verdict.
    The ledger does not record eval_compile (train.py lines 1165-1202), so compile is checked on the job log's cmd line
    instead (check_cmd)."""
    size, precision, _ = setting
    n = dev_seqs if size == "all" else int(size)
    found = {(e.get("eval_seqs"), e.get("eval_precision")) for e in inp.jsonl(f"ckpt/{rid}/eval_curve.jsonl") or []
             if e.get("kind") == "point"}
    if found != {(n, precision)}:
        raise ScriptError(f"{rid}: point evaluations with (sequences, precision) {sorted(found)}; the chosen "
                          f"setting is ({n}, {precision})")


def loss_of(rows, rid, step, setting, compile_on=False):
    size, precision = setting.split()
    return rows[(rid, step, size, precision, compile_on)]["loss"]


def p3_runs(p3v):
    """{(method, B): [run]} the valid centre-LR runs of the 12 P3 cells (p3_check's classes, replaced runs left out),
    from p3_verdict.json; the centres and the round-2 centre runs must be the README's."""
    out = {}
    for m in METHODS:
        for b in B_P3:
            c = p3v["cells"].get(cell(m, b))
            centre = ((c or {}).get("round2") or {}).get("centre")
            if centre != CENTRE[(m, b)]:
                raise ScriptError(f"--p3-verdict: centre of {cell(m, b)} is {centre}, the README says {CENTRE[(m, b)]}")
            runs = [r for r in c["runs"] if r["lr"] == centre and r["class"] == "valid" and not r["replaced_by"]]
            refs = [r for r in runs if r["tag"] == f"lr{centre}_c" and r["round"] == 2]
            if len(refs) != 1 or refs[0]["run_id"] != ref_id(m, b):
                raise ScriptError(f"--p3-verdict: no valid round-2 centre run {ref_id(m, b)}")
            out[(m, b)] = [dict(run_id=r["run_id"], tag=r["tag"], round=r["round"], origin_round=r["origin_round"],
                                method=m, batch=b, reference=r is refs[0]) for r in runs]
    return out


def curve_points(inp, rid, b, required=True):
    """The point evaluations of a run: [(step, tokens, k_first, loss)]; their steps must be train.py's token points."""
    lines = inp.jsonl(f"ckpt/{rid}/eval_curve.jsonl")
    if lines is None:
        if required:
            raise ScriptError(f"ckpt/{rid}/eval_curve.jsonl missing")
        return None
    S, _, _ = horizon(b)
    pts = [(e["step"], e["tokens"], e.get("k_first"), e.get("val/loss")) for e in lines if e.get("kind") == "point"]
    if [p[0] for p in pts] != T.token_point_steps(S * b * L, b * L):
        raise ScriptError(f"ckpt/{rid}/eval_curve.jsonl: point steps differ from train.py's token points (F5)")
    return pts


def load_p3(inp3, cells):
    """Ledger, point-evaluation curve and pre-clip gradient norms of every run of cells (spec 4-1 sec. 4.1)."""
    for (m, b), runs in cells.items():
        S, K, N = horizon(b)
        for r in runs:
            rid = r["run_id"]
            led = inp3.json(f"ledger/{rid}.json")
            if led is None or led.get("horizon_steps") != S:
                raise ScriptError(f"--p3-dir ledger/{rid}.json missing or horizon_steps != S = {S}")
            pts = curve_points(inp3, rid, b)
            if any(not finite(p[3]) or p[2] is None for p in pts):
                raise ScriptError(f"--p3-dir ckpt/{rid}/eval_curve.jsonl: a point without a finite loss or k")
            path = inp3.get(f"ckpt/{rid}/grad_norms.npy")
            if path is None:
                raise ScriptError(f"--p3-dir ckpt/{rid}/grad_norms.npy missing")
            r.update(S=S, K=K, N=N, points=pts, norms=np.load(path).astype(np.float64),
                     first=led.get("grad_norms_first_step") or 1, final=led.get("final_val_loss_full_fp32"),
                     protocol_revision=led.get("protocol_revision"))
    return cells


def committed(repo, path):
    """True if path is tracked in the git repository repo and unchanged against HEAD."""
    try:
        rel = Path(path).resolve().relative_to(Path(repo).resolve())
    except ValueError:
        return False
    git = ["git", "-C", str(repo), "--no-optional-locks"]
    tracked = subprocess.run(git + ["ls-files", "--error-unmatch", str(rel)], capture_output=True, text=True)
    return tracked.returncode == 0 and subprocess.run(git + ["diff", "--quiet", "HEAD", "--", str(rel)]).returncode == 0


def check_committed(repo, name, values):
    """6a Q4: the committed stage-1 file must hold the values computed again from the inputs."""
    path = Path(repo) / RESULTS / name
    if not path.is_file() or not committed(repo, path):
        raise ScriptError(f"{path} missing or not committed (stage 1 first, then commit it)")
    if json.loads(path.read_text()).get("values") != roundtrip(values):
        raise ScriptError(f"{path}: the committed values differ from the values computed again from the inputs")


# ----------------------------------------------------------------------------- step 1: evaluation setting

def references(p3):
    return {(m, b): next(r for r in p3[(m, b)] if r["reference"]) for m in METHODS for b in B_REF}


def first_at_fraction(run, num, den):
    """The first point evaluation at >= num/den of the horizon tokens, exactly."""
    horizon_tokens = run["S"] * run["batch"] * L
    for step, tokens, k, loss in run["points"]:
        if tokens * den >= num * horizon_tokens:
            return dict(step=step, k=k, loss=loss)
    raise ScriptError(f"{run['run_id']}: no point evaluation at {num}/{den} of the horizon")


def step1(rows, p3):
    """README step 1 on the J-eval rows and the P3 curves of the 8 reference runs."""
    refs = references(p3)
    offsets, ranges, ranges_ends = {}, {}, {}
    for s in SETTINGS:
        d = {f"{cell(m, b)} k{k}": loss_of(rows, r["run_id"], k * r["N"], s)
             - loss_of(rows, r["run_id"], k * r["N"], REFERENCE) for (m, b), r in refs.items() for k in BAND}
        ends = [v for key, v in d.items() if int(key.rsplit("k", 1)[1]) in ENDS]
        offsets[s], ranges[s], ranges_ends[s] = d, max(d.values()) - min(d.values()), max(ends) - min(ends)
    per_run = {}
    for (m, b), r in refs.items():
        p1, p2 = first_at_fraction(r, 2, 10), first_at_fraction(r, 3, 10)
        per_run[cell(m, b)] = dict(run_id=r["run_id"], p1=p1, p2=p2,
                                   value=(p1["loss"] - p2["loss"]) / (p2["k"] - p1["k"]))
    delta = min(v["value"] for v in per_run.values())
    chosen = next((s for s in SETTINGS if ranges[s] < delta), None)
    compile_diffs = [dict(run_id=r["run_id"], size=size, precision=prec,
                          compile_off=loss_of(rows, r["run_id"], COMPILE_K * r["N"], f"{size} {prec}"),
                          compile_on=loss_of(rows, r["run_id"], COMPILE_K * r["N"], f"{size} {prec}", True))
                     for r in refs.values() for size in COMPILE_SIZES for prec in PRECISIONS]
    for c in compile_diffs:
        c["diff"] = c["compile_on"] - c["compile_off"]
    agreement = []
    for (m, b), r in refs.items():
        at = {step: loss for step, _, _, loss in r["points"]}
        for k in CKPTS:
            if k * r["N"] in at:
                j = loss_of(rows, r["run_id"], k * r["N"], P3_SETTING)
                agreement.append(dict(run_id=r["run_id"], batch=b, k=k, step=k * r["N"], jeval_256_bf16=j,
                                      p3_point=at[k * r["N"]], diff=j - at[k * r["N"]]))
    dev_seqs = sorted({row["eval_seqs"] for key, row in rows.items() if key[2] == "all" and not key[4]})
    return dict(settings=list(SETTINGS), reference=REFERENCE, band=list(BAND), offsets=offsets, ranges=ranges,
                passes={s: ranges[s] < delta for s in SETTINGS}, ranges_3_10=ranges_ends,
                passes_3_10_alone={s: ranges_ends[s] < delta for s in SETTINGS},
                delta=dict(value=delta, per_run=per_run), chosen=chosen,
                needs_compile_decision=chosen is not None and PS.needs_compile(chosen.split()[0]),
                compile_diffs=compile_diffs, dev_seqs=dev_seqs[0] if len(dev_seqs) == 1 else None,
                agreement=dict(label="recorded only (6a Q5): J-eval 256 bf16 minus the P3 in-run point evaluation at "
                                     "the same step", rows=agreement))


# ----------------------------------------------------------------------------- step 2: clipping threshold

def split_warmup(run):
    """(norms, updates) after the warmup (update >= 21) and during it (updates 1-20)."""
    updates = np.arange(run["first"], run["first"] + len(run["norms"]))
    after = updates > W
    return (run["norms"][after], updates[after]), (run["norms"][~after], updates[~after])


def firing(after, during, thr):
    """Firing rate (norm > threshold, as train.py's clip_count) after and during the warmup, and the shrink factor
    min(1, threshold / ||g||) of the updates that fire (minimum and mean)."""
    def part(v):
        f = v[v > thr]
        return dict(n=int(len(v)), fired=int(len(f)), rate=len(f) / len(v) if len(v) else None,
                    shrink_min=float(thr / f.max()) if len(f) else 1.0,
                    shrink_mean=float(np.mean(thr / f)) if len(f) else None)
    return dict(after_warmup=part(after), during_warmup=part(during))


def step2(p3):
    """README step 2: tau = the largest per-cell 0.999 quantile (linear) of the pooled post-warmup pre-clip norms."""
    cells, pooled = {}, {}
    for (m, b), runs in p3.items():
        parts = [split_warmup(r) for r in runs]
        values = np.concatenate([a[0] for a, _ in parts])
        source = [(r["run_id"], int(u)) for r, (a, _) in zip(runs, parts) for u in a[1]]
        q = [float(np.quantile(values, x, method="linear")) for x in (0.5, 0.9, 0.99, QUANTILE)]
        cells[cell(m, b)] = dict(n=int(len(values)), quantiles=dict(zip(QUANTILE_LABELS, q + [float(values.max())])))
        pooled[cell(m, b)] = (values, source, parts, runs)
    tau_cell = max(cells, key=lambda c: cells[c]["quantiles"]["q0.999"])
    tau = cells[tau_cell]["quantiles"]["q0.999"]
    values, source, _, _ = pooled[tau_cell]
    order = np.argsort(values, kind="stable")
    h = QUANTILE * (len(values) - 1)
    set_by = [dict(run_id=source[order[i]][0], update=source[order[i]][1], norm=float(values[order[i]]))
              for i in sorted({math.floor(h), math.ceil(h)})]
    rates = {}
    for c, (values, _, parts, runs) in pooled.items():
        during = np.concatenate([d[0] for _, d in parts])
        rates[c] = {f"x{mult:g}": dict(cell=firing(values, during, tau * mult),
                                       runs={r["run_id"]: firing(a[0], d[0], tau * mult)
                                             for r, (a, d) in zip(runs, parts)}) for mult in FIRING_MULT}
    return dict(value=tau, cell=tau_cell, set_by=set_by, cells=cells, firing=rates)


# ----------------------------------------------------------------------------- step 3: targets and noise scales

def reach(points, target, end=None):
    """The first point evaluation at or below target (at or before update end, if given) and the point before it (the
    last point above). Not reached: censored at the last point considered, never given its step."""
    above = None
    for step, loss in points:
        if end is not None and step > end:
            break
        if loss <= target:
            return dict(reached=True, step=step, above=above, first_point=above is None)
        above = step
    return dict(reached=False, step=None, above=above, first_point=False, censored_at=above)


def step_loss(points):
    return [(p[0], p[3]) for p in points]


def last_at_or_before(points, end):
    return [(s, v) for s, v in points if s <= end][-1]


def step3(rows, p3):
    """README step 3: targets in every setting, V1, V2, sigma_m, m_m and the evaluation interval per reference cell."""
    refs = references(p3)
    targets = {s: {p: max(loss_of(rows, r["run_id"], k * r["N"], s) for r in refs.values())
                   for p, k in TARGET_K.items()} for s in SETTINGS}
    v1 = {}
    for s in SETTINGS:
        at1 = {r["run_id"]: loss_of(rows, r["run_id"], r["N"], s) for r in refs.values()}
        v1[s] = dict(target_0_15=targets[s]["0.15"], checkpoint_1=at1,
                     passes=all(v > targets[s]["0.15"] for v in at1.values()))
    t3 = targets[P3_SETTING][PRIMARY]
    v2_runs = {}
    for b in B_REF:
        for m in METHODS:
            for r in p3[(m, b)]:
                if not r["reference"]:
                    v2_runs[r["run_id"]] = reach(step_loss(r["points"]), t3, end=r["S"] - r["K"])
    sigma, margin, pairs, intervals = {}, {}, [], {}
    for m in METHODS:
        rel, diff = [], []
        for b in B_P3:
            runs = p3[(m, b)]
            ref = next(r for r in runs if r["reference"])
            r1 = [r for r in runs if r["origin_round"] == 1]
            couples = [(a, ref, "cross-job") for a in r1] + ([(r1[0], r1[1], "same-job")] if len(r1) == 2 else [])
            for a, c, kind in couples:
                pair = dict(method=m, batch=b, runs=[a["run_id"], c["run_id"]], kind=kind)
                if b in B_REF:
                    ra, rc = reach(step_loss(a["points"]), t3), reach(step_loss(c["points"]), t3)
                    value = (abs(ra["step"] - rc["step"]) / min(ra["step"], rc["step"])
                             if ra["reached"] and rc["reached"] else None)
                    pair.update(scale="sigma", reach=[ra["step"], rc["step"]], value=value)
                    if kind == "cross-job":
                        rel.append(value)
                if b != 16:
                    end = a["S"] - a["K"]
                    la, lc = last_at_or_before(step_loss(a["points"]), end), last_at_or_before(step_loss(c["points"]),
                                                                                              end)
                    pairs.append(dict(pair, scale="m", steps=[la[0], lc[0]], losses=[la[1], lc[1]],
                                      value=abs(la[1] - lc[1])))
                    if kind == "cross-job":
                        diff.append(abs(la[1] - lc[1]))
                if b in B_REF:
                    pairs.append(pair)
            if b in B_REF:
                rr = reach(step_loss(ref["points"]), t3)
                intervals[cell(m, b)] = dict(
                    reference_bracket=[rr["above"], rr["step"]],
                    interval=rr["step"] - rr["above"] if rr["reached"] and rr["above"] is not None else None,
                    cross_job_reach_differences=[p["reach"][1] - p["reach"][0] for p in pairs
                                                 if p["batch"] == b and p["method"] == m and p["kind"] == "cross-job"
                                                 and p["scale"] == "sigma" and p["value"] is not None])
        sigma[m] = None if not rel or None in rel else max(rel)
        margin[m] = max(diff) if diff else None
    return dict(targets=targets, v1=v1, v2=dict(target=t3, runs=v2_runs,
                                                passes=all(r["reached"] for r in v2_runs.values())),
                sigma_m=sigma, m_m=margin, pairs=pairs, intervals=intervals,
                limitations="decision H: the pairs of a cell share the round-2 run; all pairs share seed 101")


# ----------------------------------------------------------------------------- step 4: upper end

def passes_margin(points, target, margin, end):
    """README step 4: a point evaluation at or before update end (included) with loss <= target - margin."""
    hit = next(((s, v) for s, v in points if s <= end and v <= target - margin), None)
    return dict(passes=hit is not None, step=hit[0] if hit else None, loss=hit[1] if hit else None,
                min_loss_to_end=min((v for s, v in points if s <= end), default=None), threshold=target - margin)


def b4096_test(setting, s1, p3, reeval_rows):
    """B = 4096 with the margin m_m: on the P3 curves of every valid centre-LR run if the setting is the P3 setting,
    otherwise on the re-evaluated checkpoints of the round-2 centre run (README step 4; spec 4-1 sec. 4.3)."""
    s = f"{setting[0]} {setting[1]}"
    target = s1["targets"][s][PRIMARY]
    end = HORIZON_README[4096][0] - HORIZON_README[4096][1]
    methods = {}
    for m in METHODS:
        if reeval_rows is None:
            runs = {r["run_id"]: step_loss(r["points"]) for r in p3[(m, 4096)]}
        else:
            n = HORIZON_README[4096][2]
            runs = {ref_id(m, 4096): [(k * n, loss_of(reeval_rows, ref_id(m, 4096), k * n, s, setting[2] == "on"))
                                      for k in REEVAL_CKPTS]}
        res = {rid: passes_margin(pts, target, s1["m_m"][m], end) for rid, pts in runs.items()}
        methods[m] = dict(runs=res, passes=bool(res) and all(v["passes"] for v in res.values()))
    return dict(setting=" ".join(setting), source="P3 curves" if reeval_rows is None else "re-evaluation",
                target=target, m_m=s1["m_m"], end=end, methods=methods,
                passes=all(v["passes"] for v in methods.values()))


def upper_lr(m, b):
    w = UPPER_W[b]
    return f"{float(CENTRE[(m, 256)]) ** (1 - w) * float(CENTRE[(m, 4096)]) ** w:.6g}"


def upper_rows(setting, dev_seqs, p2):
    """The 12 upper-end runs (spec 4-1 sec. 3.2): LR string, tag, evaluation setting, estimate and cap."""
    size, precision, comp = setting
    n = dev_seqs if size == "all" else int(size)
    tps = {(r["method"], r["batch"]): r["recorded"]["tokens_per_s"] for r in p2["runs"] if r["tag"] in (None, "r1")}
    rows = []
    for m in METHODS:
        q = {512: (tps[(m, 256)] + tps[(m, 1024)]) / 2, 1024: tps[(m, 1024)],
             2048: (tps[(m, 1024)] + tps[(m, 4096)]) / 2}
        for i, b in enumerate(B_UPPER):
            S = HORIZON_README[b][0]
            est = (S * b * L / q[b] + POINTS * n * PER_SEQ_S[(precision, comp)] + FINAL_EVAL_S + SAVE_S
                   + (COLD_S if i == 0 else WARM_S)) / 3600
            lr = upper_lr(m, b)
            rows.append((m, str(b), lr, f"lr{lr}_B{b}", str(n), precision, comp, f"{P3.up(est):.2f}",
                         f"{P3.up(1.5 * est):.2f}"))
    return rows


def read_upper_tsv(path):
    if not path.is_file():
        raise ScriptError(f"{path} missing (written by --stage 2, then committed)")
    lines = path.read_text().splitlines()
    head = [x for x in lines if x.startswith("#")]
    rows = [tuple(x.split("\t")) for x in lines if x and not x.startswith("#")]
    if not any(re.fullmatch(r"# written_by p4_check\.py [0-9a-f]{40}", x) for x in head) or any(
            len(r) != len(UPPER_COLUMNS) for r in rows):
        raise ScriptError(f"{path}: needs a '# written_by p4_check.py <commit>' line and rows of {len(UPPER_COLUMNS)} "
                          "fields")
    return rows


def p4_use(sacct, jobs):
    """P4 use from sacct (elapsed x 2 on H100): every row whose JobName starts with exp01-P4- (a job submitted again
    counts too); the jobs of --jobs alone recorded separately (review item 3)."""
    rows = [dict(job=jid, name=r.get("JobName"), state=r.get("State"), elapsed=r.get("Elapsed"),
                 su=PC.elapsed_hours(r["Elapsed"]) * T.SU_PER_GPU_HOUR["H100"])
            for jid, r in sorted(sacct.items()) if (r.get("JobName") or "").startswith("exp01-P4-")]
    listed = {j["job"] for j in jobs}
    return dict(jobs=rows, total=math.fsum(r["su"] for r in rows),
                jobs_listed_total=math.fsum(r["su"] for r in rows if r["job"] in listed),
                basis="sacct rows with JobName exp01-P4-*, elapsed x 2")


# ----------------------------------------------------------------------------- step 5: knee

def bcrit_threshold(e, b1, b2):
    """The Bcrit at which the sec. 2.2 model S(B) = Sinf (1 + Bcrit / B) gives efficiency e on b1 -> b2."""
    f = lambda bc: math.log((1 + bc / b1) / (1 + bc / b2)) / math.log(b2 / b1)
    lo, hi = 1e-9, 1e12
    for _ in range(200):
        mid = math.sqrt(lo * hi)
        lo, hi = (mid, hi) if f(mid) < e else (lo, mid)
    return hi


def segment(b1, r1, b2, r2, sigma):
    """e = ln(S(B1)/S(B2)) / ln(B2/B1) at both ends of the reach brackets, delta_e and the interval (README step 5).
    A reach at the first point evaluation or not reached: e is not computed and the segment is undetermined (6a Q7)."""
    ln = math.log(b2 / b1)
    out = dict(B1=b1, B2=b2, reach1=r1, reach2=r2, e_min=None, e_max=None, delta_e=None, low=None, high=None,
               bcrit_thresholds={"e>=0.8": bcrit_threshold(E_LIN, b1, b2), "e<=0.2": bcrit_threshold(E_SAT, b1, b2)})
    notes = [f"B = {b} {why}" for b, r in ((b1, r1), (b2, r2))
             for why in (["not reached (censored)"] if not r["reached"] else
                         ["reached at the first point evaluation"] if r["first_point"] else [])]
    if notes:
        out.update(undetermined=True, note="; ".join(notes))
        return out
    out.update(undetermined=False, e_min=math.log(r1["above"] / r2["step"]) / ln,
               e_max=math.log(r1["step"] / r2["above"]) / ln)
    out.update(e_below_0=out["e_min"] < 0, e_above_1=out["e_max"] > 1)
    if sigma is None:
        out.update(undetermined=True, note="sigma_m missing")
        return out
    out["delta_e"] = 2 * math.log(1 + sigma) / ln
    out.update(low=out["e_min"] - out["delta_e"], high=out["e_max"] + out["delta_e"])
    return out


def outcome(segments):
    """README step 5 outcomes; an undetermined segment counts as (-inf, inf)."""
    lows = [s["low"] if s["low"] is not None else -math.inf for s in segments]
    highs = [s["high"] if s["high"] is not None else math.inf for s in segments]
    if all(x >= E_LIN for x in lows):
        return "all linear-scaling"
    if all(x <= E_SAT for x in highs):
        return "all saturation"
    if all(x >= E_LIN for x in highs) or all(x <= E_SAT for x in lows):
        return "undetermined"
    return "passes"


def knee(m, sources, upper_b, sigma, above=()):
    """Per target: the reach brackets, the main segments 16 -> 256 and 256 -> U (one segment if U = 256), the
    segments through the other B up to U recorded, and the outcome (README step 5). The segments from U through the
    tested B above it (above, which failed or lie above a failure) are recorded with the mark above_U and never enter
    the outcome (review item 6)."""
    out = {}
    for p in TARGET_K:
        reaches = {}
        for b, src in sources.items():
            r = reach(src["points"], src["targets"][p])
            r["in_decay"] = bool(r["reached"] and r["step"] > src["S"] - src["K"])  # item (i), G2a
            reaches[b] = dict(r, source=src["source"], target=src["targets"][p], S_minus_K=src["S"] - src["K"],
                              above_U=b in above)
        main = [(16, 256)] + ([(256, upper_b)] if upper_b > 256 else [])
        chain = sorted(b for b in reaches if b not in above)
        up = [upper_b] + sorted(above)
        segs = [segment(b1, reaches[b1], b2, reaches[b2], sigma) for b1, b2 in main]
        out[p] = dict(reaches={str(b): v for b, v in reaches.items()}, segments=segs,
                      chain=[segment(b1, reaches[b1], b2, reaches[b2], sigma) for b1, b2 in zip(chain, chain[1:])],
                      above_U=[dict(segment(b1, reaches[b1], b2, reaches[b2], sigma), above_U=True)
                               for b1, b2 in zip(up, up[1:])],
                      outcome=outcome(segs), primary=p == PRIMARY)
    return out


# ----------------------------------------------------------------------------- stage 3: upper-end runs

def upper_runs(inp, jobs, rows):
    """The expected upper-end runs (one job per method, rows in TSV order) and the reruns that replace them."""
    led = P3.read_ledgers(inp, {j["job"] for j in jobs if j["kind"] in ("upper", "rerun")})
    runs = []
    for m in METHODS:
        job = job_of(jobs, "upper", m)
        for n, r in enumerate([r for r in rows if r[0] == m], 1):
            rid = upper_run_id(m, int(r[1]), job["job"], r[3]) if job else None
            runs.append(dict(run_id=rid, job=job["job"] if job else None, n=n, method=m, batch=int(r[1]), lr=r[2],
                             tag=r[3], row=r, round="upper", replaced_by=None,
                             ledger=led[job["job"]].pop(rid, None) if job else None))
    for j in jobs:
        if j["kind"] == "upper" and led[j["job"]]:
            raise ScriptError(f"unexpected ledger(s) in job {j['job']}: {sorted(led[j['job']])}")
    for j in sorted((j for j in jobs if j["kind"] == "rerun"), key=lambda j: int(j["job"])):
        for rid, ledger in sorted(led[j["job"]].items()):
            tag = P3.tag_of(rid, j["job"])
            key = (j["method"], ledger.get("global_sequences"), (tag or "")[:-len("_rerun")])
            old = [r for r in runs if (r["method"], r["batch"], r["tag"]) == key]
            if not (tag or "").endswith("_rerun") or len(old) != 1 or old[0]["replaced_by"]:
                raise ScriptError(f"rerun job {j['job']}: {rid} replaces no single upper-end run")
            old[0]["replaced_by"] = rid
            runs.append(dict(old[0], run_id=rid, job=j["job"], n=None, tag=tag, round="rerun", replaced_by=None,
                             ledger=ledger))
    return runs


def classify(run):
    led = run["ledger"]
    if led is None:
        return "incomplete", "no ledger"
    if led.get("status") == "complete" and led.get("final_val_loss_full_fp32") is not None:
        return "valid", "complete"
    if led.get("status") == "diverged":
        return "unstable", f"diverged ({led.get('failure_reason')})"
    return "incomplete", f"status {led.get('status')} ({led.get('failure_reason')})"


def run_checks(run, jobs):
    """Completion criterion 4 for one upper-end run: ledger, job log line and commit, required fields, and for a valid
    run S steps, finite losses and peak reserved memory <= 70 GiB."""
    led, job = run["ledger"], next((j for j in jobs if j["job"] == run["job"]), None)
    S = HORIZON_README[run["batch"]][0]
    problems = []
    if led is None:
        return ["no ledger"]
    if job is None or job["log_commit"] is None or led.get("protocol_revision") != job["log_commit"]:
        problems.append("protocol_revision differs from the commit in the job log (or no job log)")
    lines = (sum(len(v) for (_, t, m), v in job["exits"].items() if (t, m) == (run["tag"], run["method"]))
             if job and run["round"] == "rerun" else len(job["exits"].get((run["n"], run["tag"], run["method"]), []))
             if job else 0)
    if lines != 1:
        problems.append(f"{lines} job-log lines 'run <n> {run['tag']} {run['method']} exit <code>'")
    nulls = [k for k in T.REQUIRED_AT_START if led.get(k) is None]
    if nulls:
        problems.append(f"null in REQUIRED_AT_START: {nulls}")
    if run["class"] == "valid":
        tp, bad = led.get("throughput") or {}, set(led.get("nonfinite_fields") or [])
        if tp.get("steps_done") != S or led.get("horizon_steps") != S:
            problems.append(f"steps_done {tp.get('steps_done')} or horizon_steps {led.get('horizon_steps')} != S = {S}")
        if any(tp.get(k) is None or f"throughput.{k}" in bad for k in ("first_train_loss", "final_train_loss")):
            problems.append("first or final training loss null or non-finite")
        if tp.get("peak_vram_reserved_gb") is None or tp["peak_vram_reserved_gb"] > VRAM_LIMIT_GIB:
            problems.append(f"peak_vram_reserved_gb {tp.get('peak_vram_reserved_gb')} > 70 GiB or null")
    return problems


def cmd_lines(text, rel):
    """{(n, run tag): [argument lists]} from the lines 'cmd <n> <tag> <train.py command, printf %q>' that
    p4_upper.sbatch prints before each run."""
    cmds = {}
    for line in (text or "").splitlines():
        mt = CMD_LINE.fullmatch(line.strip())
        if mt:
            try:
                argv = shlex.split(mt[3])
            except ValueError as e:
                raise ScriptError(f"{rel}: cmd line not readable ({e}): {line.strip()}") from None
            cmds.setdefault((int(mt[1]), mt[2]), []).append(argv)
    return cmds


def cmd_values(argv):
    """The LR, run tag and evaluation setting of a train.py command in the run-list columns; an option given twice or
    not at all is None (as are both or neither of --eval-compile and --no-eval-compile)."""
    out = {}
    for key, opt in CMD_OPTIONS.items():
        at = [i for i, a in enumerate(argv) if a == opt]
        out[key] = argv[at[0] + 1] if len(at) == 1 and at[0] + 1 < len(argv) else None
    flags = [a for a in argv if a in ("--eval-compile", "--no-eval-compile")]
    out["eval_compile"] = ("on" if flags[0] == "--eval-compile" else "off") if len(flags) == 1 else None
    return out


def check_cmd(run, cmds):
    """Review item 4 (compile): the run's cmd line in its job log against its run-list row (a rerun: the row of the run
    it replaces, with its own tag), else no verdict. A run without a ledger may have no cmd line (the job stopped
    before it)."""
    if run["round"] == "rerun":
        found = [a for (_, tag), v in cmds.items() if tag == run["tag"] for a in v]
    else:
        found = cmds.get((run["n"], run["tag"]), [])
    if not found and run["ledger"] is None:
        return None
    if len(found) != 1:
        raise ScriptError(f"{run['run_id']}: {len(found)} job-log lines 'cmd <n> {run['tag']} <command>', one expected")
    got = cmd_values(found[0])
    row = dict(zip(UPPER_COLUMNS, run["row"]))
    want = dict(lr=row["lr"], tag=run["tag"], eval_seqs=row["eval_seqs"], eval_precision=row["eval_precision"],
                eval_compile=row["eval_compile"])
    diff = [f"{k} {got[k]} (run list {v})" for k, v in want.items() if got[k] != v]
    if diff:
        raise ScriptError(f"{run['run_id']}: the train.py command in the job log differs from {UPPER_TSV.name}: "
                          + ", ".join(diff))
    return got


def warmup_record(run, tau):
    """Step 5 / decision E: the warmup gradient-norm maximum, loss rises > 0.05 between consecutive point evaluations
    (marked in the warmup or at the first point after it), and the would-be firing at tau (the runs are unclipped)."""
    (after, _), (during, _) = split_warmup(run)
    pts = step_loss(run["points"])
    first_after = next((s for s, _ in pts if s > W), None)
    rises = [dict(from_step=a[0], to_step=b[0], rise=b[1] - a[1], in_warmup=b[0] <= W, first_after_warmup=b[0] ==
                  first_after) for a, b in zip(pts, pts[1:]) if b[1] - a[1] > LOSS_RISE]
    return dict(warmup_grad_norm_max=float(during.max()) if len(during) else None, loss_rises=rises,
                firing={f"x{mult:g}": firing(after, during, tau * mult) for mult in FIRING_MULT})


# ----------------------------------------------------------------------------- figures

def finish(fig, title, subtitle, meta, source):
    """Title, subtitle and the source line (spec 1-4 sec. 3.1-4), on two lines when long."""
    fig.suptitle(f"{title}\n{subtitle}", fontsize=12, color=PF.INK)
    text = (f"exp01 P4 stage {meta['stage']}, P4 jobs {P3.ranges(meta['jobs']) if meta['jobs'] else '-'}, P3 round-2 "
            f"jobs {P3.ranges(P3_R2_JOBS.values())} and round 1, analysis commit {meta['commit'][:7]}, {source}")
    height = fig.get_figheight()
    if len(text) > 150:
        cut = text.rfind(", ", 0, 150)
        text = text[:cut + 1] + "\n" + text[cut + 2:]
        fig.get_layout_engine().set(rect=(0, 0.5 / height, 1, 1 - 0.5 / height))
    fig.text(0.01, 0.08 / height, text, fontsize=8, color=PF.MUTED, ha="left", va="bottom")


def fig_a(v1, meta):
    fig, (ax, bx) = PF.new_figure(15, 6.4, 1, 2)
    rows = []
    for i, s in enumerate(SETTINGS):
        d = sorted(v1["offsets"][s].items())
        xs = [i + (j / len(d) - 0.5) * 0.5 for j in range(len(d))]
        ax.plot(xs, [v for _, v in d], linestyle="none", marker="o", markersize=3,
                color=PF.METHOD_STYLE["adamw"]["color"])
        rows += [[s, key, v, v1["ranges"][s], v1["delta"]["value"]] for key, v in d]
    ax.axhline(0, color=PF.MUTED, linewidth=1)
    ax.set_xticks(range(len(SETTINGS)))
    ax.set_xticklabels(SETTINGS, rotation=30, ha="right")
    PF.style(ax, "d = loss(setting) - loss(all fp32), checkpoints 3-10", "evaluation setting (cost order)",
             "d (nats/token)")
    bx.bar(range(len(SETTINGS)), [v1["ranges"][s] for s in SETTINGS], color=PF.METHOD_STYLE["adamw"]["color"],
           label="range of d (64 checkpoints)")
    bx.axhline(v1["delta"]["value"], color=PF.INK, linestyle="--", linewidth=1.5, label="delta (passes below)")
    bx.set_xticks(range(len(SETTINGS)))
    bx.set_xticklabels(SETTINGS, rotation=30, ha="right")
    PF.style(bx, "range of d against delta", "evaluation setting (cost order)", "range or delta (nats/token)")
    bx.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=2)
    finish(fig, "P4 step 1: evaluation offsets per setting", f"chosen: {v1['chosen'] or 'none'}; 8 reference runs, "
           "checkpoints 3-10", meta, "J-eval rows, P3 point-evaluation curves")
    return fig, ["setting", "checkpoint", "d", "range", "delta"], rows


def fig_b(st1, meta):
    fig, axes = P3.panels()
    rows = []
    tau = st1["tau"]["value"]
    for ax, b in zip(axes, B_P3):
        for m in METHODS:
            q = st1["tau"]["cells"][cell(m, b)]["quantiles"]
            s = PF.METHOD_STYLE[m]
            ax.plot(range(5), [q[k] for k in QUANTILE_LABELS], color=s["color"], marker=s["marker"], linewidth=PF.LW,
                    markersize=PF.MS, label=NAME[m])
            rows.append([m, b, *(q[k] for k in QUANTILE_LABELS), tau])
        ax.axhline(tau, color=PF.INK, linestyle="--", linewidth=1.5, label=f"tau = {tau:.4g}")
        ax.set_xticks(range(5))
        ax.set_xticklabels(["median", "q0.9", "q0.99", "q0.999", "max"])
        ax.set_yscale("log")  # minor ticks keep their labels when the norms span less than a decade
        PF.style(ax, f"B = {b}", "statistic of the pooled post-warmup norms (updates >= 21)",
                 "pre-clip gradient norm (log scale)")
        ax.tick_params(which="minor", labelsize=8, colors=PF.MUTED)
        P3.legend(ax, ncol=3)
    finish(fig, "P4 step 2: pre-clip gradient norms per cell and tau",
           f"tau = the largest per-cell 0.999 quantile (cell {st1['tau']['cell']})", meta, "P3 grad_norms.npy")
    return fig, ["method", "B", *QUANTILE_LABELS, "tau"], rows


def fig_c(knees, meta):
    fig, axes = PF.new_figure(15, 6.4, 1, 4)
    rows = []
    for ax, m in zip(axes, METHODS):
        s = PF.METHOD_STYLE[m]
        reaches = knees[m][PRIMARY]["reaches"]
        bs = sorted(int(b) for b in reaches)
        for b in bs:
            r = reaches[str(b)]
            if r["reached"]:
                lo = r["above"] if r["above"] is not None else r["step"]
                ax.errorbar([b], [r["step"]], yerr=[[r["step"] - lo], [0]], color=s["color"], marker=s["marker"],
                            markersize=PF.MS, capsize=3, linestyle="none")
            else:
                ax.plot([b], [r["censored_at"]], color=s["color"], marker="^", markersize=PF.MS + 2, linestyle="none",
                        markerfacecolor="none")
            rows.append([m, b, r["source"], r["target"], r["reached"], r["above"], r["step"], r.get("censored_at"),
                         r["S_minus_K"]])
        ax.plot(bs, [reaches[str(b)]["S_minus_K"] for b in bs], color=PF.MUTED, linestyle="--", marker="x",
                label="S - K (decay start)")
        ax.plot([], [], color=s["color"], marker=s["marker"], linestyle="none", label="reach (bar: bracket)")
        ax.plot([], [], color=s["color"], marker="^", markerfacecolor="none", linestyle="none",
                label="not reached (censored)")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(bs)
        ax.set_xticklabels([str(b) for b in bs])
        ax.minorticks_off()
        PF.style(ax, f"{NAME[m]}: {knees[m][PRIMARY]['outcome']}", "B (sequences per update; log2)",
                 "update reaching target(0.25) (log)")
        P3.legend(ax, ncol=1)
    finish(fig, "P4 step 5: reach update to the primary target against B", "references (P3) and upper-end runs; "
           "bar from the last point above to the first at or below", meta, "P3 and P4 point-evaluation curves")
    return fig, ["method", "B", "source", "target", "reached", "above", "reach", "censored_at", "S_minus_K"], rows


def write_figures(figs, fig_dir):
    fig_dir.mkdir(parents=True, exist_ok=True)
    report = []
    for name, (fig, header, rows) in figs.items():
        fig.savefig(fig_dir / f"{name}.png", dpi=PF.DPI)
        with open(fig_dir / f"{name}.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(rows)
        problems = PF.text_problems(fig)
        PF.plt.close(fig)
        report.append(dict(figure=name, png=str(fig_dir / f"{name}.png"), rows=len(rows), text_problems=problems))
    return report


def make_figures(stage, data, meta):
    if stage == 1:
        return dict(zip(FIGURES[1], (fig_a(data["step1"], meta), fig_b(data["stage1"], meta))))
    if stage == 3:
        return {FIGURES[3][0]: fig_c(data["knee"], meta)}
    return {}


# ----------------------------------------------------------------------------- stages

def common(args):
    """Inputs and the stage-1 values, computed in every stage (6a Q4)."""
    inp, inp3 = PC.Inputs(args.in_dir), PC.Inputs(args.p3_dir)
    jobs, sacct = read_jobs(inp, [str(j) for j in args.jobs])
    jeval = job_of(jobs, "jeval")
    if jeval is None:
        raise ScriptError("--jobs has no exp01-P4-jeval job")
    part1, part2 = jeval_expected()
    rows = read_eval_rows(inp, f"jeval_{jeval['job']}.jsonl", part1)
    rows.update(read_eval_rows(inp, f"jeval_compile_{jeval['job']}.jsonl", part2))
    p3v = json.loads(Path(args.p3_verdict).read_text())
    p3 = load_p3(inp3, p3_runs(p3v))
    s1 = dict(step1(rows, p3), tf32=tf32_summary(rows))
    st1 = dict(tau=step2(p3), **step3(rows, p3))
    return dict(inp=inp, inp3=inp3, jobs=jobs, sacct=sacct, rows=rows, p3=p3, step1=s1, stage1=st1,
                p2=json.loads(Path(args.p2_verdict).read_text()))


def code_check_jobs(repo, jobs, kinds, extra=()):
    """6a Q11: the commit of each P4 job of these kinds (from its log) and of extra commits, against f54abb7."""
    commits = {j["log_commit"] for j in jobs if j["kind"] in kinds} | set(extra)
    missing = [j["job"] for j in jobs if j["kind"] in kinds and j["log_commit"] is None]
    checked = P3.code_check(repo, sorted(c for c in commits if c))
    return dict(commits=checked, jobs_without_commit=missing,
                passes=not missing and all(checked.values()))


def decisions_needed(setting_missing, st1, setting, decisions):
    missing = list(setting_missing)
    if setting:
        s = f"{setting[0]} {setting[1]}"
        if not st1["v1"][s]["passes"] and PS.decision(decisions, "accept_v1") != "yes":
            missing.append("accept_v1")
    if not st1["v2"]["passes"] and PS.decision(decisions, "accept_v2") != "yes":
        missing.append("accept_v2")
    return missing


def stage1(args, c):
    s1, st1 = c["step1"], c["stage1"]
    code = code_check_jobs(args.repo, c["jobs"], ("jeval",))
    decide = []
    if s1["chosen"] is None:
        decide.append("no setting passes (chosen_setting)")
    elif s1["needs_compile_decision"]:
        decide.append(f"chosen {s1['chosen']}: compile")
    if s1["chosen"] and not st1["v1"][s1["chosen"]]["passes"]:
        decide.append("V1 failed (accept_v1)")
    if not st1["v2"]["passes"]:
        decide.append("V2 failed (accept_v2)")
    if None in st1["sigma_m"].values() or None in st1["m_m"].values():
        decide.append("sigma_m or m_m not computable")
    verdict = "FAIL" if not code["passes"] else "DECIDE" if decide else "OK"
    detail = ["code check: a J-eval commit differs from f54abb7 or is missing"] if not code["passes"] else decide
    line = (f"P4 stage 1: OK (chosen {s1['chosen']}, compile off)" if verdict == "OK" else
            f"P4 stage 1: {'FAIL' if verdict == 'FAIL' else 'USER DECISION NEEDED'} ({'; '.join(detail)})")
    return dict(verdict=verdict, line=line, code_check=code, decide=decide)


def stage2(args, c, decisions):
    s1, st1 = c["step1"], c["stage1"]
    chosen = tuple(s1["chosen"].split()) if s1["chosen"] else None
    setting, missing = PS.effective_setting(chosen, decisions)
    missing = decisions_needed(missing, st1, setting, decisions)
    if missing:
        return dict(verdict="DECIDE", line=f"P4 stage 2: USER DECISION NEEDED ({', '.join(missing)})",
                    missing=missing), None
    reeval = job_of(c["jobs"], "reeval4096")
    reeval_rows = None
    if f"{setting[0]} {setting[1]}" != P3_SETTING:
        if reeval is None:
            raise ScriptError(f"setting {' '.join(setting)}: the B = 4096 re-evaluation (exp01-P4-reeval4096) is "
                              "needed")
        reeval_rows = read_eval_rows(c["inp"], f"reeval4096_{reeval['job']}.jsonl", reeval_expected(setting))
    test = b4096_test(setting, st1, c["p3"], reeval_rows)
    code = code_check_jobs(args.repo, c["jobs"], ("jeval", "reeval4096"))
    out = dict(setting=" ".join(setting), b4096=test, code_check=code, rows=None, budget=None)
    if not code["passes"]:
        return dict(out, verdict="FAIL", line="P4 stage 2: FAIL (code check)"), None
    if test["passes"]:
        if reeval_rows is not None:
            return dict(out, verdict="DECIDE", line="P4 stage 2: USER DECISION NEEDED (the re-evaluated B = 4096 "
                                                    "centre runs pass: the other valid runs are measured again, spec "
                                                    "4-1b)"), None
        return dict(out, verdict="OK", upper_end=4096, line="P4 stage 2: B = 4096 passes, U = 4096 (no upper-end "
                                                            "runs)"), None
    rows = upper_rows(setting, s1["dev_seqs"], c["p2"])
    use = p4_use(c["sacct"], c["jobs"])
    planned = 2 * math.fsum(float(r[7]) for r in rows)
    total = use["total"] + planned
    over = total > LIMIT_SU
    out.update(rows=[dict(zip(UPPER_COLUMNS, r)) for r in rows],
               budget=dict(use_su=use, planned_su=planned, total_su=total, limit_su=LIMIT_SU, over=over,
                           basis="use (sacct, every exp01-P4- job) + 2 x the sum of the estimates (6a Q1)",
                           decision=(decisions or {}).get("budget_over_16") if over else None))
    if over:
        d = PS.decision(decisions, "budget_over_16")
        if d is None:
            return dict(out, verdict="DECIDE", line=f"P4 stage 2: USER DECISION NEEDED (budget_over_16: {total:.2f} "
                                                    "SU > 16 SU, P-4)"), None
        if d == "stop":
            return dict(out, verdict="STOP", line=f"P4 stage 2: STOP by the user's decision budget_over_16 = stop "
                                                  f"({total:.2f} SU > 16 SU)"), None
    note = f"; {total:.2f} SU > 16 SU, budget_over_16 = proceed" if over else ""
    return dict(out, verdict="OK", line=f"P4 stage 2: B = 4096 fails; upper-end run list written ({len(rows)} rows, "
                                        f"{planned:.2f} SU expected{note})"), rows


def stage3(args, c, decisions):
    s1, st1 = c["step1"], c["stage1"]
    chosen = tuple(s1["chosen"].split()) if s1["chosen"] else None
    setting, missing = PS.effective_setting(chosen, decisions)
    missing = decisions_needed(missing, st1, setting, decisions)
    if missing:
        return dict(verdict="DECIDE", line=f"P4: USER DECISION NEEDED ({', '.join(missing)})", missing=missing)
    s = f"{setting[0]} {setting[1]}"
    reeval = job_of(c["jobs"], "reeval4096")
    reeval_rows = None
    if s != P3_SETTING:
        if reeval is None:
            raise ScriptError(f"setting {s}: the B = 4096 re-evaluation is needed")
        reeval_rows = read_eval_rows(c["inp"], f"reeval4096_{reeval['job']}.jsonl", reeval_expected(setting))
    test = b4096_test(setting, st1, c["p3"], reeval_rows)
    if test["passes"] and reeval_rows is not None:
        return dict(verdict="DECIDE", line="P4: USER DECISION NEEDED (spec 4-1b: B = 4096 re-evaluation passes)",
                    b4096=test)
    target = st1["targets"][s][PRIMARY]
    runs, status = [], {}
    if not test["passes"]:
        rows = read_upper_tsv(UPPER_TSV)
        if not committed(args.repo, UPPER_TSV) or rows != upper_rows(setting, s1["dev_seqs"], c["p2"]):
            raise ScriptError(f"{UPPER_TSV}: not committed, or its rows differ from the rows computed again")
        runs = upper_runs(c["inp"], c["jobs"], rows)
        cmds = {j["job"]: cmd_lines(c["inp"].text(j["log"]), j["log"]) for j in c["jobs"]
                if j["kind"] in ("upper", "rerun")}
        for r in runs:
            r["class"], r["class_note"] = classify(r)
            r["checks"] = run_checks(r, c["jobs"])
            r["cmd"] = check_cmd(r, cmds.get(r["job"], {}))
            pts = curve_points(c["inp"], r["run_id"], r["batch"], required=False) if r["ledger"] else None
            norms = c["inp"].get(f"ckpt/{r['run_id']}/grad_norms.npy") if r["ledger"] else None
            r.update(points=pts, S=HORIZON_README[r["batch"]][0], K=HORIZON_README[r["batch"]][1],
                     first=(r["ledger"] or {}).get("grad_norms_first_step") or 1,
                     norms=np.load(norms).astype(np.float64) if norms else None)
            if pts is not None:
                check_eval_setting(c["inp"], r["run_id"], setting, s1["dev_seqs"])
            if r["class"] == "valid" and (pts is None or norms is None):
                r["checks"].append("eval_curve.jsonl or grad_norms.npy missing")
        for b in B_UPPER:
            for m in METHODS:
                live = [r for r in runs if (r["method"], r["batch"]) == (m, b) and not r["replaced_by"]]
                r = live[0]
                if r["class"] == "valid" and r["points"] is not None:
                    t = passes_margin(step_loss(r["points"]), target, st1["m_m"][m], r["S"] - r["K"])
                    status[(m, b)] = dict(run_id=r["run_id"], state="pass" if t["passes"] else "fail", test=t)
                else:
                    d = PS.decision(decisions, f"upper_run_{r['run_id']}")
                    state = "fail" if d == "fails_b" else "pending"
                    status[(m, b)] = dict(run_id=r["run_id"], state=state, decision=d, note=r["class_note"])
    # U (README step 4, monotone rule): B = 4096 passing keeps U = 4096 without upper-end runs; otherwise the largest
    # of 512, 1024, 2048 that passes with every smaller one, 256 if none; a B with a pending run leaves U open (6a Q6).
    if test["passes"]:
        b_state, upper_b = {4096: "pass"}, 4096
    else:
        b_state, upper_b = {4096: "fail"}, 256
        for b in (512, 1024, 2048):
            states = [status[(m, b)]["state"] for m in METHODS]
            b_state[b] = "fail" if "fail" in states else "pending" if "pending" in states else "pass"
        for b in (512, 1024, 2048):
            if b_state[b] == "pending":
                upper_b = None
                break
            if b_state[b] == "fail":
                break
            upper_b = b
    # Knee (step 5): references from the P3 curves in the P3 setting, or from checkpoints 1-10 in the chosen setting
    # (P-1 (a)); upper-end runs from their curves in the chosen setting; U = 4096 from the P3 curve.
    knees = {}
    if upper_b is not None:
        refs = references(c["p3"])
        for m in METHODS:
            sources = {}
            for b in B_REF:
                r = refs[(m, b)]
                if s == P3_SETTING:
                    sources[b] = dict(points=step_loss(r["points"]), targets=st1["targets"][P3_SETTING],
                                      S=r["S"], K=r["K"], source="P3 curve (256 bf16)")
                else:
                    sources[b] = dict(points=[(k * r["N"], loss_of(c["rows"], r["run_id"], k * r["N"], s))
                                              for k in CKPTS], targets=st1["targets"][s], S=r["S"], K=r["K"],
                                      source=f"J-eval checkpoints 1-10 ({s}, P-1 (a))")
            for b in (512, 1024, 2048):
                if not test["passes"] and b <= upper_b:
                    r = next(x for x in runs if (x["method"], x["batch"]) == (m, b) and not x["replaced_by"])
                    sources[b] = dict(points=step_loss(r["points"]), targets=st1["targets"][s], S=r["S"], K=r["K"],
                                      source=f"upper-end run ({s})")
            ref4096 = next(x for x in c["p3"][(m, 4096)] if x["reference"])
            if upper_b == 4096:
                sources[4096] = dict(points=step_loss(ref4096["points"]), targets=st1["targets"][P3_SETTING],
                                     S=ref4096["S"], K=ref4096["K"], source="P3 curve (256 bf16)")
            above = []
            if not test["passes"]:  # review item 6: the tested B above U, recorded only
                for b in (512, 1024, 2048):
                    r = next(x for x in runs if (x["method"], x["batch"]) == (m, b) and not x["replaced_by"])
                    if b > upper_b and r["class"] == "valid" and r["points"] is not None:
                        sources[b] = dict(points=step_loss(r["points"]), targets=st1["targets"][s], S=r["S"],
                                          K=r["K"], source=f"upper-end run ({s}), above U")
                        above.append(b)
                if s == P3_SETTING:
                    pts4096, src = step_loss(ref4096["points"]), "P3 curve (256 bf16), above U"
                else:
                    n = HORIZON_README[4096][2]
                    pts4096 = [(k * n, loss_of(reeval_rows, ref_id(m, 4096), k * n, s, setting[2] == "on"))
                               for k in REEVAL_CKPTS]
                    src = f"re-evaluated checkpoints 1-18 ({s}), above U"
                sources[4096] = dict(points=pts4096, targets=st1["targets"][s], S=ref4096["S"], K=ref4096["K"],
                                     source=src)
                above.append(4096)
            knees[m] = knee(m, sources, upper_b, st1["sigma_m"][m], above)
    valid = [r for r in runs if r["class"] == "valid" and not r["replaced_by"] and r["points"] is not None]
    records = {r["run_id"]: dict(warmup_record(r, st1["tau"]["value"]), batch=r["batch"], method=r["method"])
               for r in valid if r["norms"] is not None}
    last_vs_final = [dict(run_id=r["run_id"], batch=r["batch"], last_point=r["points"][-1][3], final=r["ledger"].get(
        "final_val_loss_full_fp32"), diff=r["points"][-1][3] - r["ledger"]["final_val_loss_full_fp32"])
                     for r in valid]
    last_vs_final += [dict(run_id=r["run_id"], batch=b, last_point=r["points"][-1][3], final=r["final"],
                           diff=r["points"][-1][3] - r["final"]) for (m, b), rs in c["p3"].items() for r in rs
                      if finite(r["final"])]
    extra = {r["ledger"].get("protocol_revision") for r in runs if r["ledger"] and not r["replaced_by"]}
    code = code_check_jobs(args.repo, c["jobs"], ("jeval", "reeval4096"), extra - {None})
    bad = {r["run_id"]: r["checks"] for r in runs
           if not r["replaced_by"] and r["checks"] and r["class"] != "incomplete"}
    pending = [st["run_id"] for st in status.values() if st["state"] == "pending"]
    sk = HORIZON_README[upper_b][0] - HORIZON_README[upper_b][1] if upper_b else None
    fails = [f"{rid}: {'; '.join(p)}" for rid, p in bad.items()] + ([] if code["passes"] else [
        "code check: a P4 commit differs from f54abb7, or a job log has no commit"])
    live_valid = [r for r in runs if not r["replaced_by"] and r["class"] == "valid"]
    # Completion criteria 1-5 (README "P4: setup"); P4: COMPLETE only if all five pass (review item 1).
    notes = {
        3: [f"target {set_} p = {p} not finite" for set_, ts in st1["targets"].items() for p, v in ts.items()
            if not finite(v)]
           + [f"{name} not computable for {m}" for name in ("sigma_m", "m_m") for m, v in st1[name].items()
              if v is None],
        4: fails + ([f"U undetermined: upper-end runs without a decision: {', '.join(pending)}"] if pending else []),
        5: ([] if upper_b is not None and set(knees) == set(METHODS) else ["no knee outcome (U undetermined)"])
           + ([] if sk else ["W / (S - K) not computed"])
           + [f"no warmup record for {r['run_id']}" for r in live_valid if r["run_id"] not in records]}
    crit = [
        PC.criterion("1 J-eval complete, setting chosen", True, s, "J-eval rows, p4_setting"),
        PC.criterion("2 tau", st1["tau"]["value"] is not None, st1["tau"]["value"], "P3 grad_norms.npy"),
        PC.criterion("3 targets, V1, V2, sigma_m, m_m", not notes[3],
                     dict(v1=st1["v1"][s]["passes"], v2=st1["v2"]["passes"]), "J-eval rows, P3 curves",
                     "; ".join(notes[3]) or None),
        PC.criterion("4 B = 4096 tested; upper-end runs complete or decided; U", not notes[4],
                     dict(U=upper_b, failed_checks=bad), "ledgers, logs, curves", "; ".join(notes[4]) or None),
        PC.criterion("5 knee outcome per method; W / (S - K); warmup records", not notes[5],
                     {m: k[PRIMARY]["outcome"] for m, k in knees.items()}, "reach brackets",
                     "; ".join(notes[5]) or None)]
    verdict = "FAIL" if fails else "COMPLETE" if all(x["verdict"] == PASS for x in crit) else "DECIDE"
    reasons = fails if fails else [f"criterion {x['id']}: {x.get('note')}" for x in crit if x["verdict"] != PASS]
    word = verdict if verdict != "DECIDE" else "USER DECISION NEEDED"
    line = "P4: COMPLETE" if verdict == "COMPLETE" else f"P4: {word} ({'; '.join(reasons)})"
    return dict(verdict=verdict, line=line, setting=s, b4096=test, upper_end=upper_b,
                b_states={str(b): v for b, v in b_state.items()},
                upper_runs=[dict(run_id=r["run_id"], job=r["job"], n=r["n"], method=r["method"], batch=r["batch"],
                                 lr=r["lr"], tag=r["tag"], round=r["round"], replaced_by=r["replaced_by"],
                                 status=(r["ledger"] or {}).get("status"), **{"class": r["class"]},
                                 class_note=r["class_note"], checks=r["checks"], cmd=r["cmd"],
                                 protocol_revision=(r["ledger"] or {}).get("protocol_revision")) for r in runs],
                tests={f"{m} B{b}": v for (m, b), v in status.items()}, knee=knees,
                w_over_s_minus_k=dict(U=upper_b, value=W / sk if sk else None), pending=pending,
                warmup_records=records, last_point_minus_final=last_vs_final, code_check=code, criteria=crit)


def write_json(path, obj):
    found = []
    clean = T.finite_or_null(obj, "", found)  # strict JSON, as the ledger (spec 0-4 sec. 3.2.6)
    clean["nonfinite_fields"] = found
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean, indent=2, allow_nan=False) + "\n")


def main(argv=None):
    p = PC.Parser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", type=int, choices=(1, 2, 3), required=True)
    p.add_argument("--jobs", nargs="+", type=int, required=True, help="every P4 job so far")
    p.add_argument("--commit", required=True, help="full hash of the commit of this analysis (recorded)")
    p.add_argument("--in-dir", default=str(REPO / "logs" / "exp01_P4"))
    p.add_argument("--p3-dir", default=str(REPO / "logs" / "exp01_P3_r2"))
    p.add_argument("--p3-verdict", default=str(REPO / RESULTS / "p3_verdict.json"))
    p.add_argument("--p2-verdict", default=str(REPO / RESULTS / "p2_verdict.json"))
    p.add_argument("--user-decisions", default=str(REPO / PS.DECISIONS))
    p.add_argument("--repo", default=str(REPO), help="git repository of the code check and the committed results")
    p.add_argument("--out-dir", default=str(REPO / RESULTS))
    p.add_argument("--fig-dir", default=str(REPO / "experiments" / "exp01_pilot" / "figures"))
    args = p.parse_args(argv)
    if not re.fullmatch(r"[0-9a-f]{40}", args.commit):
        p.error("--commit must be the full 40-character hash")
    out_dir, fig_dir = Path(args.out_dir), Path(args.fig_dir)
    tail = f"_decide_{args.commit[:7]}"  # review item 2: a result waiting for the user's decision
    decide = {2: out_dir / f"{Path(UPPER4096_JSON).stem}{tail}.json",
              3: out_dir / f"{Path(VERDICT_JSON).stem}{tail}.json"}
    outputs = {1: [out_dir / EVAL_JSON, out_dir / STAGE1_JSON], 2: [out_dir / UPPER4096_JSON, UPPER_TSV, decide[2]],
               3: [out_dir / VERDICT_JSON, decide[3]]}[args.stage]
    outputs += [fig_dir / f"{n}{x}.{e}" for n in FIGURES[args.stage] for x in ("", tail) for e in ("png", "csv")]
    existing = [str(x) for x in outputs if x.exists()]
    if existing:
        p.error(f"never overwritten, exist: {', '.join(existing)}")
    for d in (args.in_dir, args.p3_dir):
        if not Path(d).is_dir():
            p.error(f"{d} is not a directory")

    check_horizons()
    c = common(args)
    meta = dict(stage=args.stage, commit=args.commit, jobs=[j["job"] for j in c["jobs"]])
    base = dict(script="experiments/exp01_pilot/p4_check.py", spec="specs/exp01/4-1_p4_eval_and_check.md",
                checked_at=T.iso_time(time.time()), stage=args.stage, commit=args.commit,
                jobs=[{k: v for k, v in j.items() if k != "exits"} for j in c["jobs"]])
    try:
        decisions = PS.read_decisions(args.user_decisions)
    except PS.DecisionError as e:
        raise ScriptError(str(e)) from None
    if args.stage == 1:
        res = stage1(args, c)
        figs = write_figures(make_figures(1, dict(step1=c["step1"], stage1=c["stage1"]), meta), fig_dir)
        inputs = dict(in_dir=str(Path(args.in_dir).resolve()), sha256=c["inp"].sha256, p3_sha256=c["inp3"].sha256,
                      p3_verdict=PC.sha256_file(args.p3_verdict))
        write_json(out_dir / EVAL_JSON, dict(base, values=c["step1"], code_check=res["code_check"], inputs=inputs))
        write_json(out_dir / STAGE1_JSON, dict(base, values=c["stage1"], overall=res, figures=figs, inputs=inputs))
        print_report(args.stage, c, res)
        return EXIT[res["verdict"]]
    for name, values in ((EVAL_JSON, c["step1"]), (STAGE1_JSON, c["stage1"])):
        check_committed(args.repo, name, values)
    if decisions is not None and not committed(args.repo, args.user_decisions):  # review item 7
        print(f"P4 stage {args.stage}: USER DECISION NOT USABLE ({args.user_decisions} is not committed)")
        return EXIT["DECIDE"]
    inputs = dict(in_dir=str(Path(args.in_dir).resolve()), sha256=c["inp"].sha256, p3_sha256=c["inp3"].sha256,
                  p3_verdict=PC.sha256_file(args.p3_verdict), p2_verdict=PC.sha256_file(args.p2_verdict),
                  user_decisions=decisions)
    if args.stage == 2:
        res, rows = stage2(args, c, decisions)
        final = res["verdict"] in ("OK", "FAIL")
        write_json(out_dir / UPPER4096_JSON if final else decide[2], dict(base, values=res, inputs=inputs))
        if rows is not None:
            UPPER_TSV.write_text(f"# written_by p4_check.py {args.commit}\n"
                                 + "".join("\t".join(r) + "\n" for r in rows))
        print_report(2, c, res)
        return EXIT[res["verdict"]]
    res = stage3(args, c, decisions)
    final = res["verdict"] in ("COMPLETE", "FAIL")
    figs = make_figures(3, res, meta) if res.get("knee") else {}
    res["figures"] = write_figures({n if final else f"{n}{tail}": f for n, f in figs.items()}, fig_dir)
    write_json(out_dir / VERDICT_JSON if final else decide[3],
               dict(base, values=res, stage1=dict(step1=c["step1"], steps_2_3=c["stage1"]), inputs=inputs))
    print_report(3, c, res)
    return EXIT[res["verdict"]]


def print_report(stage, c, res):
    fmt = PC.fmt
    s1, st1 = c["step1"], c["stage1"]
    out = [f"P4 check, stage {stage}"]
    out.append(PC.table(["setting", "range of d", "passes", "3 and 10 alone"],
                        [[s, s1["ranges"][s], s1["passes"][s], s1["passes_3_10_alone"][s]] for s in SETTINGS]))
    out.append(f"delta {fmt(s1['delta']['value'])}; chosen {fmt(s1['chosen'])}; tau {fmt(st1['tau']['value'])} "
               f"({st1['tau']['cell']}); targets in {P3_SETTING}: " + ", ".join(
                   f"p = {p}: {fmt(v)}" for p, v in st1["targets"][P3_SETTING].items()))
    out.append("sigma_m: " + ", ".join(f"{m} {fmt(v)}" for m, v in st1["sigma_m"].items()) + "; m_m: "
               + ", ".join(f"{m} {fmt(v)}" for m, v in st1["m_m"].items()))
    out.append(f"V2: {st1['v2']['passes']}")
    if stage >= 2 and res.get("b4096"):
        out.append(f"B = 4096 ({res['b4096']['source']}): "
                   + ", ".join(f"{m} {v['passes']}" for m, v in res["b4096"]["methods"].items()))
    if stage == 3 and res.get("upper_end") is not None:
        out.append(f"U = {res['upper_end']}; knee: " + ", ".join(
            f"{m} {k[PRIMARY]['outcome']}" for m, k in res["knee"].items()))
    out += ["", res["line"]]
    print("\n".join(out))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:  # no verdict: keep the exit codes 0-1 for verdicts
        traceback.print_exc()
        sys.exit(3)
