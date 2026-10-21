"""P5 analysis (spec 5-1 sec. 5, with the implementation-plan review of sec. 10): applies README "P5: setup" (steps 1-5,
run failures, records, completion criteria) to copies of the P5 outputs, and records the values the README lists as
recorded only. It adds, drops or loosens no rule. Run on the Mac; it does not read W&B.

--stage 1 (after the 8 first runs; README 1322-1324): the run classes, step 1 (8x evaluation setting), step 3 (8x
  targets, depth condition, V1, V3), step 4 for B = 256 and 4096 (the gate), the U-at-8x outcome with the budget check
  and the step-3 hold, the step-2 records and the records -> results/p5_stage1.json, figures (a) and (b). It reads
  neither the U-at-8x jobs nor the exploratory reruns (of unstable runs); they are listed as ignored and read in
  stage 2.
--stage 2 (after stage 1, and after U at 8x if it is run): stage 1 computed again over the jobs it used and compared
  with the committed results/p5_stage1.json (exit 3 if it differs; the budget terms, the decisions and the U-at-8x
  outcome are not compared, the outcome is taken from the file), the U-at-8x runs, U8 or its label, step 5 (e on one
  segment, recorded only), the completion criteria -> results/p5_verdict.json, figure (a) again.

Inputs: --in-dir (copies from Bridges-2 with a SHA-256 manifest): ledger/<run_id>.json, ckpt/<run_id>/eval_curve.jsonl,
ckpt/<run_id>/grad_norms.npy, step1_<job>.jsonl, slurm/<job-name>-<job id>.out (the lines 'job ... commit ...',
'cmd 1 <tag> <command>', 'run 1 <tag> <method> exit <code>', 'step1 exit <code>', 'step1 skipped: <files>'), sacct.txt
(sacct -X -P -S 2026-10-20 -o JobID,JobName,State,ExitCode,Elapsed,NodeList); --p3-dir (the 12 1x B = 256 curves,
SHA-256 equal to p4_stage1.json inputs.p3_sha256); committed in --repo: results/p4_stage1.json, results/p2_verdict.json
(through p5_runs.py), the --p4-verdict file (U), p5_user_decisions.tsv (spec 5-1 sec. 5.5).

Exit codes: 0 = stage 1 final without a missing decision (U at 8x due, no U-at-8x runs, or an outcome label); stage 2
P5: COMPLETE. 1 = something waits for a decision or an output (stage 1 STOP, HOLD, DECIDE or WAIT; stage 2 USER
DECISION NEEDED), written as p5_stage1_decide_<commit7>.json or p5_verdict_decide_<commit7>.json with any failed
checks too; or, with nothing waiting, a failed criterion-1 check (stage 1) or a criterion not PASS (stage 2): FAIL,
written under the final name (spec 5-1 sec. 10 Q2, sec. 11 item 7); an uncommitted decisions or --p4-verdict file
(nothing written).
3 = no verdict: an argument error, an input that cannot be read, an existing output, a mismatch with train.py,
p5_runs.py, the README constants or the committed stage 1, a cmd line or ledger setting that differs from the run list,
a case spec 5-1 does not define, an unexpected exception. A figure layout problem is listed; it changes neither the
verdict nor the exit code.
"""
import argparse
import json
import math
import re
import sys
import time
import traceback
from fractions import Fraction
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p1_check as PC  # noqa: E402  (also puts scripts/ on sys.path)
import p1_figures as PF  # noqa: E402  (figure rules of spec 1-4 sec. 3.1, layout check)
import p3_check as P3  # noqa: E402
import p4_check as P4  # noqa: E402
import p5_runs as R  # noqa: E402  (the run rows and the budget rules)

T = PC.T
REPO = PC.REPO
PASS = PC.PASS
ScriptError = PC.ScriptError
committed = P4.committed
finite = P4.finite
step_loss = P4.step_loss

# README "P5: setup" and spec 5-1, written out.
METHODS, NAME = P3.METHODS, P3.NAME
GROUP, L, W, DEV_SEQS = R.GROUP, R.L, P3.WARMUP, R.DEV_SEQS
B_FIRST, B_U8 = R.B_FIRST, R.B_U8
CKPTS, TARGET_K, PRIMARY = (3, 5, 10), {"0.15": 3, "0.25": 5, "0.5": 10}, "0.25"
SETTINGS, PRODUCTION, REFERENCE = P4.SETTINGS, "all bf16", "all fp32"  # cost order (p4_setting.SETTINGS)
STEP1_SIZES, STEP1_PRECISIONS = ("256", "1024", "2048", "all"), ("bf16", "fp32")
X1_UPDATE = 2_298  # the first 8x B = 256 update with >= 90% of the 1x tokens (README 1083)
U_C_README, U_C_POINT_README = 3375.7, 3_472  # README 1250
V1_UPDATE = 1_022  # point k = 10 = checkpoint 1 at B = 256 (spec 5-1 sec. 1, Q1 (a))
LOWER, LOSS_RISE, VRAM_LIMIT_GIB = 1e-4, 0.05, 70.0
M_MAX, PAIR_256 = 0.25224095582962036, 0.09424605965614319  # spec 5-1 F12 (README 1158: 0.252, 0.094)
SHARED_1X = 21  # 8x B = 256 points <= 2,298 that are 1x point steps (spec 5-1 sec. 1)
NOT_NOISE_PAIRS = ["different evaluation settings (256 bf16 at 1x, all bf16 at 8x)", "clipping only at 8x",
                   "different moment points (train.py lines 1160-1161)", "coarser 8x point spacing"]
JOB_KINDS = ((re.compile(r"exp01-P5-(adamw|soap|muon|klsoap)-B(256|4096)"), "first"),
             (re.compile(r"exp01-P5-U8-(adamw|soap|muon|klsoap)-B(512|1024|2048)"), "u8x"),
             (re.compile(r"exp01-P5-re-(adamw|soap|muon|klsoap)-B(256|512|1024|2048|4096)"), "re"),
             (re.compile(r"exp01-P5-s1-(adamw|soap|muon|klsoap)"), "s1"))
STEP1_EXIT, STEP1_SKIPPED = re.compile(r"step1 exit (-?\d+)"), re.compile(r"step1 skipped: (.*)")
NR_MODEL = "not run: predicted to fail under the sec. 2.2 model"
NR_BUDGET, NR_INCOMPLETE, NR_USER = "not run: budget", "not run: incomplete", "not run: user's decision"
UNCONFIRMED, ND_USER = "unconfirmed", "not determined (user's decision)"
TARGET_STATUS = {"ok": "determined", "user": ND_USER, "incomplete": "not determined (not run: incomplete)"}
HOLD_FLAG = ("flagged: the lowered primary target is at or below target(0.5), reported; the user decides at P6 "
             "(README 1088, 1254-1255)")
UNDEFINED = "spec 5-1 does not define this case"
# sacct State (first word; "CANCELLED by <uid>" is CANCELLED): the end states, and the states of a job that has not
# ended (its outputs may still change). Any other value, or none, is no verdict (spec 5-1 sec. 11).
ENDED_STATES = {"BOOT_FAIL", "CANCELLED", "COMPLETED", "DEADLINE", "FAILED", "NODE_FAIL", "OUT_OF_MEMORY", "PREEMPTED",
                "REVOKED", "TIMEOUT"}
ACTIVE_STATES = {"PENDING", "RUNNING", "REQUEUED", "RESIZING", "SUSPENDED", "CONFIGURING", "COMPLETING"}
NO_RESOLUTION = ("check the copy of the job log; if that does not resolve it, spec 5-1 has no way to resolve this "
                 "case: ask the user")
# Spec 5-1 sec. 5.5: decision keys and their values.
DECISION_VALUES = {"accept_v1": ("yes", "no"), "accept_v3": ("yes", "no"), "u8x_hold": ("submit", "not_submit"),
                   "u8x": ("not_submit",), "u8x_budget": ("refused",)}
RUN_DECISION = re.compile(r"(class|rerun|stop|s1)_(exp01-pilot-P5_\S+)")
RUN_DECISION_VALUES = {"class": ("unstable", "incomplete"), "rerun": ("approved", "declined"),
                       "stop": ("acknowledged",), "s1": ("approved", "declined")}
RESULTS = Path("experiments") / "exp01_pilot" / "results"
DECISIONS = Path("experiments") / "exp01_pilot" / "p5_user_decisions.tsv"
STAGE1_JSON, VERDICT_JSON = "p5_stage1.json", "p5_verdict.json"
FIGURES = {1: ("p5_fig_a_curves", "p5_fig_b_eval_offsets"), 2: ("p5_fig_a_curves_stage2",)}
# Stage 1 values compared in stage 2 (spec 5-1 sec. 5.4); the budget, the decisions and the outcome are not.
COMPARED = ("runs", "cells", "step1", "targets", "target_status", "step3", "step4", "recorded_only_tests", "step2",
            "records", "checks")
EXIT = {"FINAL": 0, "COMPLETE": 0, "FAIL": 1, "HOLD": 1, "STOP": 1, "DECIDE": 1, "WAIT": 1}
B_COLOR = {256: "#2a78d6", 4096: "#eb6834", 512: "#1baf7a", 1024: "#1baf7a", 2048: "#1baf7a"}


def decision(decisions, key):
    return (decisions or {}).get(key, {}).get("value")


def read_decisions(path):
    """{key: dict(value, decided_at, note)} of p5_user_decisions.tsv, or None if the file does not exist."""
    path = Path(path)
    if not path.is_file():
        return None
    lines = [x for x in path.read_text().splitlines() if x.strip()]
    if not lines or tuple(lines[0].split("\t")) != ("key", "value", "decided_at", "note"):
        raise ScriptError(f"{path}: the first line must be the header 'key<TAB>value<TAB>decided_at<TAB>note'")
    out = {}
    for line in lines[1:]:
        cells = line.split("\t")
        if len(cells) != 4 or cells[0] in out:
            raise ScriptError(f"{path}: bad or repeated row {line!r}")
        key, value = cells[:2]
        mt = RUN_DECISION.fullmatch(key)
        allowed = RUN_DECISION_VALUES[mt[1]] if mt else DECISION_VALUES.get(key)
        if allowed is None or value not in allowed:
            raise ScriptError(f"{path}: {key!r} = {value!r} is not a known key and value (spec 5-1 sec. 5.5)")
        out[key] = dict(value=value, decided_at=cells[2], note=cells[3])
    return out


# ----------------------------------------------------------------------------- committed inputs

def check_horizons(sigma):
    """S, K, N, last_allowed of p5_runs.py against train.py's horizon_steps and token points, and u_c (README 1250)."""
    for b, (S, K, _, N, last) in R.TABLE.items():
        if T.horizon_steps(R.P, b, L, float(R.OT), 0.10) != (S, K) or -(-S // P3.SEGMENTS) != N:
            raise ScriptError(f"B = {b}: train.py's horizon_steps differs from p5_runs.py {R.TABLE[b]}")
        pts = T.token_point_steps(S * b * L, b * L)
        if len(set(pts)) != 200 or pts[-1] != S:
            raise ScriptError(f"B = {b}: train.py's token points are not 200 distinct points ending at S")
    u_c = (1 + sigma) * X1_UPDATE
    first = min(u for u in T.token_point_steps(R.TABLE[256][0] * 256 * L, 256 * L) if u >= u_c)
    if round(u_c, 1) != U_C_README or first != U_C_POINT_README:
        raise ScriptError(f"u_c {u_c} and its first point {first}; README 1250 says {U_C_README} and 3,472")
    return u_c


def load_committed(args):
    repo = Path(args.repo)
    paths = dict(p4_stage1=repo / RESULTS / "p4_stage1.json", p2_verdict=repo / RESULTS / "p2_verdict.json")
    for name, path in paths.items():
        if not path.is_file() or not committed(repo, path):
            raise ScriptError(f"{path} missing or not committed")
    try:
        src = R.Runs(paths["p2_verdict"], paths["p4_stage1"])
    except R.RunsError as e:
        raise ScriptError(f"p5_runs.py: {e}") from None
    p4s1 = json.loads(paths["p4_stage1"].read_text())
    st = p4s1["values"]
    m_max = max(v for v in st["m_m"].values() if v is not None)
    pair = max(p["value"] for p in st["pairs"] if (p["batch"], p["kind"], p["scale"]) == (256, "cross-job", "m"))
    if (m_max, pair) != (M_MAX, PAIR_256):
        raise ScriptError(f"p4_stage1.json: max m_m {m_max!r} and largest B = 256 pair {pair!r}; spec 5-1 F12 says "
                          f"{M_MAX!r} and {PAIR_256!r}")
    rows = {(m, b): dict(zip(R.COLUMNS, src.row(m, b)["row"])) for m in METHODS for b in R.TABLE}
    return dict(src=src, rows=rows, tau=float(R.TAU), sigma=src.sigma, sigma_m=st["sigma_m"],
                p3_sha=p4s1["inputs"]["p3_sha256"], u_c=check_horizons(src.sigma),
                sha={k: PC.sha256_file(v) for k, v in paths.items()})


def p4_upper(repo, path):
    """U from the committed --p4-verdict file: values.upper_end if values.verdict is COMPLETE (spec 5-1 sec. 5.3
    item 4); a missing file means U not determined (sec. 10 I3). None if the file exists but is not committed."""
    path = Path(path)
    out = dict(path=str(path), found=path.is_file(), verdict=None, upper_end=None, U=None)
    if not out["found"]:
        return dict(out, note="file not found: U not determined")
    if not committed(repo, path):
        return None
    v = json.loads(path.read_text())["values"]
    out.update(verdict=v.get("verdict"), upper_end=v.get("upper_end"), sha256=PC.sha256_file(path))
    if out["verdict"] == "COMPLETE":
        if out["upper_end"] not in (256, 512, 1024, 2048, 4096):
            raise ScriptError(f"{path}: upper_end {out['upper_end']!r} is not a B of P4")
        out["U"] = out["upper_end"]
    else:
        out["note"] = f"P4 verdict {out['verdict']}: U not determined"
    return out


def load_p3_256(inp3, p3_sha):
    """The 12 1x B = 256 centre-LR curves of P4 stage 1, each with the SHA-256 recorded there (spec 5-1 F12)."""
    rels = sorted(k for k in p3_sha if "_B256_" in k and k.endswith("/eval_curve.jsonl"))
    if len(rels) != 12:
        raise ScriptError(f"p4_stage1.json inputs.p3_sha256 holds {len(rels)} B = 256 curves, 12 expected")
    out = {m: [] for m in METHODS}
    for rel in rels:
        inp3.get(rel)
        if inp3.sha256[rel] != p3_sha[rel]:
            raise ScriptError(f"--p3-dir {rel}: SHA-256 differs from p4_stage1.json inputs.p3_sha256")
        rid = rel.split("/")[1]
        m = next(x for x in METHODS if f"_{x}_B256_" in rid)
        out[m].append(dict(run_id=rid, points=P4.curve_points(inp3, rid, 256)))
    if any(len(v) != 3 for v in out.values()):
        raise ScriptError("--p3-dir: not 3 B = 256 centre-LR curves per method")
    return out


# ----------------------------------------------------------------------------- jobs and runs

def read_jobs(inp, ids, sacct):
    """The P5 jobs of ids with their kind, method and B from the sacct job name, and what their logs say."""
    if len(set(ids)) != len(ids):
        raise ScriptError("--jobs lists a job twice")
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
            raise ScriptError(f"job {job}: {name!r} is not a P5 job name")
        state = (row.get("State") or "").strip()
        if state.split(" ")[0] not in ENDED_STATES | ACTIVE_STATES:
            raise ScriptError(f"job {job}: sacct State {state!r} is neither an end state nor the state of a job that "
                              "has not ended")
        rel = f"slurm/{name}-{job}.out"
        text = inp.text(rel)
        lines = [x.strip() for x in (text or "").splitlines()]
        commit = next((m[3] for m in (P3.COMMIT_LINE.fullmatch(x) for x in lines) if m), None)
        jobs.append(dict(job=job, name=name, kind=kind, method=mt[1], batch=int(mt[2]) if kind != "s1" else 256,
                         log=rel, log_found=text is not None, log_commit=commit, state=state,
                         exits=PC.read_j2_log(inp, rel), cmds=P4.cmd_lines(text, rel),
                         step1_exits=[int(m[1]) for m in map(STEP1_EXIT.fullmatch, lines) if m],
                         step1_skipped=[m[1] for m in map(STEP1_SKIPPED.fullmatch, lines) if m]))
    for kind, key in (("first", "name"), ("u8x", "name"), ("re", "name"), ("s1", "method")):
        seen = [j[key] for j in jobs if j["kind"] == kind]
        twice = sorted({x for x in seen if seen.count(x) > 1})
        if twice:
            extra = f" ({UNDEFINED})" if kind in ("re", "s1") else ""
            raise ScriptError(f"two {kind} jobs of {', '.join(twice)} in --jobs{extra}")
    names = {j["name"] for j in jobs}
    missing = [R.job_name("first", m, b) for m in METHODS for b in B_FIRST if R.job_name("first", m, b) not in names]
    if missing:
        raise ScriptError(f"--jobs lacks the first job(s) {', '.join(missing)} (spec 5-1 sec. 10 I4)")
    return jobs


def new_run(c, job, tag, led, kind):
    m, b = job["method"], job["batch"]
    S, K, S_K, N, last = R.TABLE[b]
    return dict(run_id=R.run_id(m, b, job["job"], tag), job=job["job"], kind=kind, method=m, batch=b, tag=tag,
                row=c["rows"][(m, b)], ledger=led, S=S, K=K, S_minus_K=S_K, N=N, last_allowed=last, rerun_of=None,
                rerun=None, role=None)


def make_runs(c, jobs, led):
    """The first and U-at-8x runs of the jobs, with their ledgers (led: {job: {run_id: ledger}}, popped)."""
    runs = []
    for j in jobs:
        if j["kind"] in ("first", "u8x"):
            runs.append(new_run(c, j, c["rows"][(j["method"], j["batch"])]["tag"], None, j["kind"]))
            runs[-1]["ledger"] = led[j["job"]].pop(runs[-1]["run_id"], None)
    return runs


def rerun_of(c, j, runs, led, decisions):
    """The run of a re job: the rerun of the run of its method and B, approved by the user (spec 5-1 sec. 5.2)."""
    orig = [r for r in runs if (r["method"], r["batch"]) == (j["method"], j["batch"]) and r["kind"] != "re"]
    if not orig:
        raise ScriptError(f"rerun job {j['job']}: no run of {j['method']} at B = {j['batch']} in --jobs")
    orig = orig[0]
    if decision(decisions, f"rerun_{orig['run_id']}") != "approved":
        raise ScriptError(f"rerun job {j['job']}: rerun_{orig['run_id']} = approved is not in the decisions file "
                          "(spec 5-1 sec. 5.2)")
    run = new_run(c, j, c["rows"][(j["method"], j["batch"])]["tag"] + "_rerun", None, "re")
    run.update(ledger=led[j["job"]].pop(run["run_id"], None), rerun_of=orig["run_id"])
    orig["rerun"] = run
    return orig, run


def cmd_values(argv):
    """The compared options of a train.py command, None where given twice or not at all; the compile flags counted."""
    out = {}
    for opt in ("--optimizer", "--lr", "--run-tag", "--global-batch", "--micro-batch", "--horizon-ot", "--clip-norm",
                "--save-every", "--eval-seqs", "--eval-precision"):
        at = [i for i, a in enumerate(argv) if a == opt]
        out[opt] = argv[at[0] + 1] if len(at) == 1 and at[0] + 1 < len(argv) else None
    out["--eval-compile"], out["--no-eval-compile"] = argv.count("--eval-compile"), argv.count("--no-eval-compile")
    return out


def check_cmd(run, job):
    """The run's cmd line against its row (spec 5-1 sec. 5.1; README 1205, 1312), else no verdict. A run without a
    ledger may have no cmd line (its job stopped before it)."""
    found = job["cmds"].get((1, run["tag"]), [])
    if not found and run["ledger"] is None:
        return None
    if len(found) != 1:
        raise ScriptError(f"{run['run_id']}: {len(found)} job-log lines 'cmd 1 {run['tag']} <command>', one expected")
    row = run["row"]
    want = {"--optimizer": run["method"], "--lr": row["lr"], "--run-tag": run["tag"],
            "--global-batch": str(run["batch"]), "--micro-batch": "32", "--horizon-ot": "8",
            "--clip-norm": row["clip_norm"], "--save-every": row["save_every"], "--eval-seqs": row["eval_seqs"],
            "--eval-precision": row["eval_precision"], "--eval-compile": 1, "--no-eval-compile": 0}
    got = cmd_values(found[0])
    diff = [f"{k} {got[k]} (run list {v})" for k, v in want.items() if got[k] != v]
    if diff:
        raise ScriptError(f"{run['run_id']}: the train.py command in the job log differs from p5_runs.py row: "
                          + ", ".join(diff))
    return got


def check_ledger_inputs(run):
    """Ledger clip_norm, clipping, estimate and cap against the row (spec 5-1 sec. 5.1), else no verdict."""
    led, row = run["ledger"], run["row"]
    if led.get("clip_norm") != float(row["clip_norm"]) or led.get("clipping") is not True:
        raise ScriptError(f"{run['run_id']}: ledger clip_norm {led.get('clip_norm')!r} / clipping "
                          f"{led.get('clipping')!r}; the run list says {row['clip_norm']} / true")
    if (led.get("estimated_gpu_hours"), led.get("hard_gpu_hour_cap")) != (float(row["est_gpu_h"]),
                                                                          float(row["cap_gpu_h"])):
        raise ScriptError(f"{run['run_id']}: ledger estimated_gpu_hours / hard_gpu_hour_cap "
                          f"{led.get('estimated_gpu_hours')!r} / {led.get('hard_gpu_hour_cap')!r}; the run list says "
                          f"{row['est_gpu_h']} / {row['cap_gpu_h']}")


def read_curve(inp, run):
    """[(step, tokens, k_first, loss)] of the point evaluations: all of train.py's token points for a valid run, their
    first part for another run (spec 5-1 sec. 10 I1), each with 11791 sequences in bf16; else no verdict. Points
    without a finite loss of a run that is not valid are left out and counted."""
    lines = inp.jsonl(f"ckpt/{run['run_id']}/eval_curve.jsonl")
    if lines is None:
        return None
    rows = [e for e in lines if e.get("kind") == "point"]
    want = T.token_point_steps(run["S"] * run["batch"] * L, run["batch"] * L)
    steps = [e.get("step") for e in rows]
    if steps != (want if run["class"] == "valid" else want[:len(steps)]):
        raise ScriptError(f"ckpt/{run['run_id']}/eval_curve.jsonl: point steps differ from train.py's token points")
    bad = [e["step"] for e in rows if (e.get("eval_seqs"), e.get("eval_precision")) != (DEV_SEQS, "bf16")]
    if bad:
        raise ScriptError(f"ckpt/{run['run_id']}/eval_curve.jsonl: points {bad[:3]} not in {DEV_SEQS} sequences bf16")
    pts = [(e["step"], e.get("tokens"), e.get("k_first"), e.get("val/loss")) for e in rows]
    if run["class"] == "valid" and any(not finite(p[3]) or p[2] is None for p in pts):
        raise ScriptError(f"ckpt/{run['run_id']}/eval_curve.jsonl: a point without a finite loss or k")
    run["nonfinite_points"] = sum(not finite(p[3]) for p in pts)
    return [p for p in pts if finite(p[3])]


def load_run(c, run, jobs, decisions):
    job = next(j for j in jobs if j["job"] == run["job"])
    run["class"], run["class_note"] = P4.classify(run)
    led = run["ledger"]
    if led is None and 0 in job["exits"].get((1, run["tag"], run["method"]), []):
        raise ScriptError(f"{run['run_id']}: the job log says 'run 1 {run['tag']} {run['method']} exit 0' but "
                          f"ledger/{run['run_id']}.json is not in --in-dir (a copy that lacks a file)")
    if led is not None and led.get("status") == "failed":
        d = decision(decisions, f"class_{run['run_id']}")
        run["class"], run["class_note"] = (d, f"failed ({led.get('failure_reason')}), classed {d} by the user") if d \
            else ("undecided", f"failed ({led.get('failure_reason')}): class_{run['run_id']} needed")
    run["cmd"] = check_cmd(run, job)
    if led is not None:
        check_ledger_inputs(run)
    run["points"] = read_curve(c["inp"], run) if led is not None else None
    path = c["inp"].get(f"ckpt/{run['run_id']}/grad_norms.npy") if led is not None else None
    run["norms_raw"] = np.load(path) if path else None
    missing = [f for f, x in (("eval_curve.jsonl", run["points"]), ("grad_norms.npy", run["norms_raw"])) if x is None]
    if run["class"] == "valid" and missing:  # a copy that lacks a file (spec 5-1 sec. 11 item 6)
        raise ScriptError(f"ckpt/{run['run_id']}: {' and '.join(missing)} missing for a valid run")
    run["first"] = (led or {}).get("grad_norms_first_step") or 1
    run["job_info"] = job


def step1_file(inp, job, run):
    """{(k, size, precision): loss} of a step-1 output file of run, None if the file is missing; a row that is not one
    of the 24 expected ones, repeated, of another run or step, with compile on, an unexpected tf32 state, another
    number of sequences or a non-finite loss is no verdict (spec 5-1 sec. 10 I2)."""
    rel = f"step1_{job['job']}.jsonl"
    lines = inp.jsonl(rel)
    if lines is None:
        return None
    rows = {}
    for x in lines:
        k, size, prec = x.get("ckpt_index"), x.get("size"), x.get("precision")
        key = (k, size, prec)
        if k not in CKPTS or size not in STEP1_SIZES or prec not in STEP1_PRECISIONS or key in rows:
            raise ScriptError(f"{rel}: unexpected or repeated row {key}")
        problems = [name for name, ok in (
            ("run_id", x.get("run_id") == run["run_id"]), ("step", x.get("step") == k * run["N"]),
            ("compile", x.get("compile") is False), ("tf32", x.get("tf32") is (prec == "bf16")),
            ("eval_seqs", x.get("eval_seqs") == (DEV_SEQS if size == "all" else int(size))),
            ("loss", finite(x.get("loss")))) if not ok]
        if problems:
            raise ScriptError(f"{rel}: row {key}: {', '.join(problems)} not as expected for {run['run_id']}")
        rows[key] = x["loss"]
    return rows


def s1_problems(job, code):
    """Criterion 1 for an s1 job (as p4_check.code_check_jobs): a commit line in its log, and scripts/ and
    third_party/ at that commit equal to f54abb7."""
    if job["log_commit"] is None:
        return ["no commit line in the job log"]
    if code.get(job["log_commit"]) is False:
        return [f"scripts/ or third_party/ at {job['log_commit']} differ from f54abb7"]
    return []


def active(job):
    """True if the job has not ended (sacct State, checked in read_jobs)."""
    return job["state"].split(" ")[0] in ACTIVE_STATES


def step1_of(c, run, jobs, decisions, code):
    """The step-1 rows of a B = 256 run (spec 5-1 sec. 5.2, Q3 (a)): its own job's 24 rows, or those of an approved s1
    job (the partial rows of the training job recorded, never mixed); else hold (s1_<run_id>) or declined. An s1 job
    that has not ended is waited for before anything else; the rows of one that fails its commit check are not used
    (spec 5-1 sec. 11)."""
    rid = run["run_id"]
    own_job = next(j for j in jobs if j["job"] == run["job"])
    own = step1_file(c["inp"], own_job, run) or {}
    out = dict(own_rows=len(own), own_skipped=own_job["step1_skipped"], own_exits=own_job["step1_exits"])
    d = decision(decisions, f"s1_{rid}")
    if d == "declined":
        return dict(out, state="declined", note=f"s1_{rid} = declined: {NR_INCOMPLETE}")
    if d == "approved":
        s1 = [j for j in jobs if j["kind"] == "s1" and j.get("s1_run") == rid]
        if s1 and active(s1[0]):
            return dict(out, state="hold", key=None, note=f"s1_{rid} = approved; s1 job {s1[0]['job']} is "
                                                          f"{s1[0]['state']}: its rows are not final in --in-dir yet")
        if s1 and s1_problems(s1[0], code):
            return dict(out, state="hold", key=None, note=f"s1_{rid} = approved; the rows of s1 job {s1[0]['job']} are "
                                                          f"not used ({'; '.join(s1_problems(s1[0], code))}): "
                                                          + NO_RESOLUTION)
        rows = step1_file(c["inp"], s1[0], run) if s1 else None
        if not s1 or rows is None or len(rows) < 24 or s1[0]["step1_skipped"]:
            return dict(out, state="hold", key=None, note=f"s1_{rid} = approved; the s1 job's 24 rows are not in "
                                                          "--in-dir")
        return dict(out, state="complete", rows=rows, source=f"step1_{s1[0]['job']}.jsonl (s1 job)")
    if len(own) == 24 and not own_job["step1_skipped"]:
        return dict(out, state="complete", rows=own, source=f"step1_{own_job['job']}.jsonl")
    return dict(out, state="hold", key=f"s1_{rid}", note=f"{len(own)} of 24 step-1 rows")


def link_s1_jobs(jobs, runs, decisions):
    """Each s1 job belongs to the one B = 256 run of its method with s1_<run_id> = approved."""
    for j in jobs:
        if j["kind"] != "s1":
            continue
        owners = [r["run_id"] for r in runs if (r["method"], r["batch"]) == (j["method"], 256)
                  and decision(decisions, f"s1_{r['run_id']}") == "approved"]
        if len(owners) != 1:
            raise ScriptError(f"s1 job {j['job']}: {len(owners)} B = 256 runs of {j['method']} with s1_<run_id> = "
                              "approved, one expected")
        j["s1_run"] = owners[0]


def resolve(run, decisions):
    """The state of a cell from its run (spec 5-1 sec. 5.2): use, hold, stop, stopped, fail or not_determined, with the
    run used, the decision key that is missing and a note. A rerun replaces only an incomplete run."""
    rid, cls = run["run_id"], run["class"]
    if active(run["job_info"]):  # train.py writes a ledger with status running at its start (lines 1166, 1209)
        run["role"] = "pending"
        why = f"rerun_{run['rerun_of']} = approved; rerun job" if run["rerun_of"] else "job"
        return dict(state="hold", key=None, note=f"{why} {run['job']} is {run['job_info']['state']}: its outputs are "
                                                 "not final in --in-dir yet")
    if cls == "valid":
        run["role"] = "used"
        return dict(state="use", run=run, note="valid")
    if cls == "undecided":
        run["role"] = "pending"
        return dict(state="hold", key=f"class_{rid}", note=run["class_note"])
    if cls == "unstable":
        run["role"] = "unstable"
        if run["rerun"]:
            run["rerun"]["role"] = "exploratory"
        if run["batch"] == 256:
            if decision(decisions, f"stop_{rid}") == "acknowledged":
                return dict(state="stopped", note=f"diverged reference run, stop_{rid} = acknowledged: {ND_USER}")
            return dict(state="stop", key=f"stop_{rid}", note="diverged reference run: the analysis stops")
        return dict(state="fail", note=f"diverged: {run['class_note']}")
    d = decision(decisions, f"rerun_{rid}")
    if d is None:
        run["role"] = "pending"
        ended = f", job {run['job']} {run['job_info']['state']}" if run["rerun_of"] else ""
        return dict(state="hold", key=f"rerun_{rid}", note=f"incomplete ({run['class_note']}{ended})")
    if d == "approved" and run["rerun_of"]:  # a second rerun of the cell (spec 5-1 sec. 10 Q3)
        raise ScriptError(f"rerun_{rid} = approved asks for a second rerun of {run['rerun_of']} ({UNDEFINED})")
    if d == "declined":
        run["role"] = "incomplete"
        return dict(state="not_determined", note=f"incomplete, rerun_{rid} = declined: {NR_INCOMPLETE}")
    run["role"] = "replaced"
    if run["rerun"] is None:
        return dict(state="hold", key=None, note=f"rerun_{rid} = approved; the rerun's output is not in --in-dir "
                                                 "(its job is not in --jobs)")
    out = resolve(run["rerun"], decisions)
    return dict(out, note=f"rerun of {rid}: {out['note']}")


# ----------------------------------------------------------------------------- run checks (criterion 1)

def run_checks(run, code):
    """Criterion 1 for one run (spec 5-1 sec. 10 Q2, the scope of p4_check.run_checks): commit, job-log line, null
    fields and the code check for valid and unstable runs; steps, losses, memory and the outputs for valid runs."""
    led, job = run["ledger"], run["job_info"]
    problems = []
    if job["log_commit"] is None or led.get("protocol_revision") != job["log_commit"]:
        problems.append("protocol_revision differs from the commit in the job log (or no job log)")
    if code.get(led.get("protocol_revision")) is False:
        problems.append(f"scripts/ or third_party/ at {led.get('protocol_revision')} differ from f54abb7")
    lines = len(job["exits"].get((1, run["tag"], run["method"]), []))
    if lines != 1:
        problems.append(f"{lines} job-log lines 'run 1 {run['tag']} {run['method']} exit <code>'")
    nulls = [k for k in T.REQUIRED_AT_START if led.get(k) is None]
    if nulls:
        problems.append(f"null in REQUIRED_AT_START: {nulls}")
    if run["class"] == "valid":
        tp, bad = led.get("throughput") or {}, set(led.get("nonfinite_fields") or [])
        if tp.get("steps_done") != run["S"] or led.get("horizon_steps") != run["S"]:
            problems.append(f"steps_done {tp.get('steps_done')} or horizon_steps {led.get('horizon_steps')} != S")
        if any(tp.get(k) is None or f"throughput.{k}" in bad for k in ("first_train_loss", "final_train_loss")):
            problems.append("first or final training loss null or non-finite")
        if tp.get("peak_vram_reserved_gb") is None or tp["peak_vram_reserved_gb"] > VRAM_LIMIT_GIB:
            problems.append(f"peak_vram_reserved_gb {tp.get('peak_vram_reserved_gb')} > 70 GiB or null")
    return problems


def code_check(repo, jobs, runs):
    """The commit of every job log and of every run ledger against f54abb7 (git). A training job without a commit line
    and without a ledger (it never started) is recorded only (spec 5-1 sec. 11 item 5)."""
    commits = {j["log_commit"] for j in jobs} | {(r["ledger"] or {}).get("protocol_revision") for r in runs}
    checked = P3.code_check(repo, sorted(x for x in commits if x))
    started = {r["job"] for r in runs if r["ledger"] is not None}
    return dict(commits=checked, jobs_never_started_without_commit=[
        j["job"] for j in jobs if j["log_commit"] is None and j["kind"] != "s1" and j["job"] not in started])


def job_problems(jobs, runs, code, checked):
    """Criterion 1 for the jobs whose runs run_checks does not cover (an incomplete or undecided run with a ledger) and
    for the s1 jobs: a commit line, and the code at that commit. Keyed 'job <id>' or 's1 job <id>'."""
    out = {}
    for j in jobs:
        if j["kind"] == "s1":
            if active(j):  # not ended: its log and rows may still be incomplete
                continue
            p, key = s1_problems(j, code), f"s1 job {j['job']}"
        else:
            mine = [r for r in runs if r["job"] == j["job"]]
            if not any(r["ledger"] is not None for r in mine) or any(r["run_id"] in checked for r in mine) \
                    or any(r["role"] == "exploratory" for r in mine):
                continue
            p, key = (["no commit line in the job log"] if j["log_commit"] is None else
                      [f"scripts/ or third_party/ at {j['log_commit']} differ from f54abb7"]
                      if code.get(j["log_commit"]) is False else []), f"job {j['job']}"
        if p:
            out[key] = p
    return out


# ----------------------------------------------------------------------------- step 1 (README 1222-1236)

def step1_setting(refs):
    """d, range and delta over the four reference runs; the 8x production setting; the spread of d within the bins
    [0.2 k, 0.2 (k + 1)) of the all-fp32 loss."""
    offsets, ranges, bins = {}, {}, {}
    for s in SETTINGS:
        size, prec = s.split()
        d, by_bin = {}, {}
        for m, (run, rows) in refs.items():
            for k in CKPTS:
                ref = rows[(k, "all", "fp32")]
                d[f"{m} k{k}"] = rows[(k, size, prec)] - ref
                by_bin.setdefault(math.floor(5 * ref), []).append(d[f"{m} k{k}"])
        offsets[s], ranges[s] = d, max(d.values()) - min(d.values())
        bins[s] = {str(k): dict(low=k / 5, high=(k + 1) / 5, n=len(v), spread=max(v) - min(v))
                   for k, v in sorted(by_bin.items())}
    per_run = {}
    for m, (run, _) in refs.items():
        p1, p2 = P4.first_at_fraction(run, 2, 10), P4.first_at_fraction(run, 3, 10)
        per_run[m] = dict(run_id=run["run_id"], p1=p1, p2=p2, value=(p1["loss"] - p2["loss"]) / (p2["k"] - p1["k"]))
    delta = min(v["value"] for v in per_run.values())
    passes = {s: ranges[s] < delta for s in SETTINGS}
    production = PRODUCTION if passes[PRODUCTION] else next((s for s in SETTINGS if passes[s]), REFERENCE)
    report = None if production == PRODUCTION else (f"8x production setting {production}; production cost from "
                                                    "README 962-963; P6 decides")
    return dict(settings=list(SETTINGS), reference=REFERENCE, checkpoints=list(CKPTS), offsets=offsets, ranges=ranges,
                delta=dict(value=delta, per_run=per_run), passes=passes, passing=[s for s in SETTINGS if passes[s]],
                production=production, report=report, bins=bins,
                note="P5's targets, reaches and judgements stay in all bf16 (README 1231)")


def targets_of(refs):
    """target(p) = the largest step-1 loss of the four runs at checkpoint 3 / 5 / 10, in every setting (compile off)."""
    out = {}
    for s in SETTINGS:
        size, prec = s.split()
        out[s] = {p: max(rows[(k, size, prec)] for _, rows in refs.values()) for p, k in TARGET_K.items()}
    return out


# ----------------------------------------------------------------------------- step 3 (README 1246-1260)

def bracket(points, target):
    """The first reach and the loss drop over the interval that brackets it (README 1235-1236)."""
    r = P4.reach(points, target)
    at = dict(points)
    if r["reached"] and r["above"] is not None:
        r.update(drop=at[r["above"]] - at[r["step"]], interval=r["step"] - r["above"])
    return r


def step3(refs, targets, u_c, decisions):
    rule = targets[PRODUCTION]
    pts = {m: step_loss(run["points"]) for m, (run, _) in refs.items()}
    S_K = R.TABLE[256][2]
    first = {p: {m: P4.reach(pts[m], rule[p]) for m in pts} for p in TARGET_K}
    early = {p: [m for m, r in first[p].items() if r["reached"] and r["step"] < u_c] for p in TARGET_K}
    l_min = min(v for m in pts for s, v in pts[m] if s < u_c)
    lowered = l_min - LOWER if early[PRIMARY] else None
    primary = rule[PRIMARY] if lowered is None else lowered
    v1_runs = {m: next((v for s, v in pts[m] if s == V1_UPDATE), None) for m in pts}
    v1 = dict(update=V1_UPDATE, target=rule["0.15"], losses=v1_runs,
              passes=all(v is not None and v > rule["0.15"] for v in v1_runs.values()))
    v3 = None
    if lowered is not None:
        best = {m: min((v for s, v in pts[m] if s <= S_K), default=None) for m in pts}
        v3 = dict(target=lowered, end=S_K, lowest_to_end=best,
                  passes=all(v is not None and v <= lowered for v in best.values()))
    l_deep = max(min(v for s, v in pts[m] if s <= S_K) for m in pts)
    used = dict(rule, **{PRIMARY: primary})
    extra = [("lowered", lowered)] if lowered is not None else []
    brackets = {m: {p: bracket(pts[m], t) for p, t in list(rule.items()) + extra} for m in pts}
    out = dict(u_c=u_c, u_c_point=U_C_POINT_README, rule_targets=rule, targets_used=used, l_min=l_min, lowered=lowered,
               depth=dict(passes=not early[PRIMARY], early_reach=early[PRIMARY]),
               marked={p: bool(early[p]) for p in ("0.15", "0.5")},
               hold=lowered is not None and lowered <= rule["0.5"], v1=v1, v3=v3, l_deep=l_deep,
               l_deep_below_l_min=l_deep < l_min - LOWER, brackets=brackets, target_state="ok", missing=[])
    for name, check in (("accept_v1", v1), ("accept_v3", v3)):
        if check is None or check["passes"]:
            continue
        d = decision(decisions, name)
        check["decision"] = d
        if d is None:
            out["missing"].append(name)
        elif d == "no":
            out["target_state"] = "user"
    if out["missing"]:
        out["target_state"] = "stop"
    return out


# ----------------------------------------------------------------------------- step 4 (README 1262-1270)

def test_b(cells, b, target, decisions):
    """The rule of revision 1 at B: a point at or before last_allowed(B) at or below the primary target, per method;
    B fails if a method fails, else is held or not determined if a method is, else passes."""
    last = R.TABLE[b][4]
    per = {}
    for m in METHODS:
        cell = cells[(m, b)]
        if cell["state"] == "use":
            r = P4.reach(step_loss(cell["run"]["points"]), target, end=last)
            per[m] = dict(state="pass" if r["reached"] else "fail", run_id=cell["run"]["run_id"], reach=r)
        else:
            state = {"fail": "fail", "hold": "hold", "stop": "hold"}.get(cell["state"], "not determined")
            per[m] = dict(state=state, note=cell["note"])
    states = [v["state"] for v in per.values()]
    state = next((s for s in ("fail", "hold", "not determined") if s in states), "pass")
    return dict(B=b, last_allowed=last, target=target, methods=per, state=state)


def recorded_only(cells, b, target, sigma_m):
    """Recorded only, never used (README 1157-1160): the same test with the loss margins max m_m and the largest
    B = 256 pair, and with the time margin floor((S - K) / (1 + sigma_m)) per method."""
    S_K = R.TABLE[b][2]
    out = {}
    for m in METHODS:
        cell = cells[(m, b)]
        if cell["state"] != "use":
            continue
        pts = step_loss(cell["run"]["points"])
        end = math.floor(Fraction(S_K) / (1 + Fraction(sigma_m[m])))
        margins = {f"{x!r}": dict(margin=x, passes=any(s <= S_K and v <= target - x for s, v in pts))
                   for x in (M_MAX, PAIR_256)}
        out[m] = dict(run_id=cell["run"]["run_id"], loss_margins=margins,
                      time_margin=dict(sigma_m=sigma_m[m], end=end, passes=P4.reach(pts, target, end=end)["reached"]))
    return dict(B=b, S_minus_K=S_K, target=target, methods=out, note="recorded only; read by no decision")


# ----------------------------------------------------------------------------- U at 8x (README 1161-1168, 1265-1270)

def u8x_outcome(s, p4u, decisions, budget):
    """The first matching case of spec 5-1 sec. 5.3 item 4. s: hold (a STOP or HOLD of steps 1-3), target (ok,
    incomplete, user), b4096, gate, step3_hold. budget(U) gives the pilot-rule terms of the 4 U-at-8x rows."""
    U = p4u["U"]
    out = dict(U=U, p4_verdict=p4u, kind=None, label=None, extra=[], budget=None)
    if s["hold"] or s["b4096"] == "hold":
        return dict(out, kind="HOLD")
    if s["target"] == "incomplete":
        return dict(out, kind="label", label=NR_INCOMPLETE)
    if s["target"] == "user":
        return dict(out, kind="label", label=NR_USER)
    if s["b4096"] == "pass":
        return dict(out, kind="none", note="B = 4096 passes: no U-at-8x runs")
    if s["b4096"] == "not determined":
        return dict(out, kind="label", label=NR_INCOMPLETE, extra=["B = 256 fails"] if s["gate"] == "fail" else [])
    if U is None:
        if decision(decisions, "u8x") == "not_submit":
            return dict(out, kind="label", label=NR_USER, note="U not determined; u8x = not_submit")
        return dict(out, kind="WAIT", note="B = 4096 fails and U is not determined (P4 stage 3)")
    if U == 4096:
        return dict(out, kind="none", note="1x U = 4096: none (README 1168)")
    if U == 256:
        if s["gate"] == "fail":
            return dict(out, kind="label", label=UNCONFIRMED, extra=["B = 256 fails"])
        return dict(out, kind="none", note="1x U = 256: no U-at-8x runs (the reference runs are U at 8x, README 1168)")
    if s["gate"] == "fail":
        return dict(out, kind="label", label=NR_MODEL)
    if s["gate"] != "pass":
        return dict(out, kind="HOLD")
    if s["step3_hold"]:
        d = decision(decisions, "u8x_hold")
        if d is None:
            return dict(out, kind="DECIDE", note="the lowered primary target is at or below target(0.5): u8x_hold")
        if d == "not_submit":
            return dict(out, kind="label", label=NR_USER, note="u8x_hold = not_submit")
    out["budget"] = budget(U)
    if not out["budget"]["pilot"]["passes"]:
        return dict(out, kind="label", label=NR_BUDGET)
    return dict(out, kind="due")


# ----------------------------------------------------------------------------- step 2 and records

def step2_record(run, tau):
    """Step 2 (README 1238-1244) for one run; clip_count recomputed as train.py does (float32 against the Python
    float, sec. 10 I6) must equal the ledger, else no verdict."""
    led, rid = run["ledger"], run["run_id"]
    rec = dict(run_id=rid, method=run["method"], batch=run["batch"], **{"class": run["class"]},
               status=led.get("status"), failure_reason=led.get("failure_reason"),
               klsoap_clamp_fraction_mean=led.get("klsoap_clamp_fraction_mean"),
               nonfinite_fields=led.get("nonfinite_fields"), nonfinite_points=run.get("nonfinite_points", 0))
    if run["norms_raw"] is not None:
        count = int((run["norms_raw"] > tau).sum())
        if led.get("clip_count") is not None and led["clip_count"] != count:
            raise ScriptError(f"{rid}: clip_count {count} from grad_norms.npy, the ledger says {led['clip_count']}")
        (after, _), (during, _) = P4.split_warmup(dict(norms=run["norms_raw"].astype(np.float64), first=run["first"]))
        rec.update(clip_count=count, clip_count_ledger=led.get("clip_count"), firing=P4.firing(after, during, tau),
                   warmup_grad_norm_max=float(during.max()) if len(during) else None)
    pts = step_loss(run["points"] or [])
    if pts:
        half = next((p for p in run["points"] if p[1] * 2 >= run["S"] * run["batch"] * L), None)
        at = dict(pts)
        before = [s for s, _ in pts if s <= run["S_minus_K"]]
        if half:
            rec.update(u50=half[0], second_half_updates=run["S"] - half[0], loss_u50=half[3])
            if before and before[-1] >= half[0]:
                rec.update(last_before_decay=before[-1], change_u50_to_decay=at[before[-1]] - half[3])
                if pts[-1][0] == run["S"]:
                    rec["change_decay_to_end"] = at[run["S"]] - at[before[-1]]
        first_after = next((s for s, _ in pts if s > W), None)
        rec["loss_rises"] = [dict(from_step=a[0], to_step=b[0], rise=b[1] - a[1], in_warmup=b[0] <= W,
                                  first_after_warmup=b[0] == first_after)
                             for a, b in zip(pts, pts[1:]) if b[1] - a[1] > LOSS_RISE]
    return rec


def last_minus_final(runs):
    """README 969-970: the last point evaluation minus the final whole-dev fp32 loss, every run that has both."""
    return [dict(run_id=r["run_id"], batch=r["batch"], last_point=r["points"][-1][3],
                 final=r["ledger"]["final_val_loss_full_fp32"],
                 diff=r["points"][-1][3] - r["ledger"]["final_val_loss_full_fp32"])
            for r in runs if r["points"] and finite((r["ledger"] or {}).get("final_val_loss_full_fp32"))]


def vs_1x(refs, p3):
    """README 1305-1308, recorded only: per method, the 8x B = 256 point loss minus the 1x point loss of each of the
    three 1x B = 256 centre-LR runs at the shared updates <= 2,298."""
    out = {}
    for m, (run, _) in refs.items():
        x8 = dict(step_loss(run["points"]))
        per = {}
        for r1 in p3[m]:
            x1 = dict(step_loss(r1["points"]))
            shared = sorted(u for u in x8 if u <= X1_UPDATE and u in x1)
            if len(shared) != SHARED_1X:
                raise ScriptError(f"{m}: {len(shared)} shared updates <= 2,298, spec 5-1 sec. 1 says {SHARED_1X}")
            per[r1["run_id"]] = [dict(update=u, loss_8x=x8[u], loss_1x=x1[u], diff=x8[u] - x1[u]) for u in shared]
        out[m] = dict(run_id=run["run_id"], runs_1x=per)
    return dict(methods=out, not_noise_pairs=NOT_NOISE_PAIRS, note="recorded only")


# ----------------------------------------------------------------------------- analysis of one set of jobs

def analyse(c, ids, decisions, stage):
    """Jobs, runs and cells of one set of job ids. Stage 1 uses the first jobs, the reruns of incomplete first runs and
    the s1 jobs; the U-at-8x jobs, their reruns and the exploratory reruns (of unstable runs, or of runs not yet
    classed) are left to stage 2 and listed as ignored (spec 5-1 sec. 5.2, 5.4; sec. 11 item 1)."""
    jobs = read_jobs(c["inp"], ids, c["sacct"])
    ignored = [j["job"] for j in jobs if j["kind"] == "u8x" or (j["kind"] == "re" and j["batch"] in B_U8)] \
        if stage == 1 else []
    jobs = [j for j in jobs if j["job"] not in ignored]
    led = P3.read_ledgers(c["inp"], {j["job"] for j in jobs if j["kind"] != "s1"})
    runs = make_runs(c, jobs, led)
    for r in runs:
        load_run(c, r, jobs, decisions)
    for j in [j for j in jobs if j["kind"] == "re"]:
        orig = next((r for r in runs if (r["method"], r["batch"]) == (j["method"], j["batch"])), None)
        if stage == 1 and orig is not None and orig["class"] != "incomplete":
            ignored.append(j["job"])
            led.pop(j["job"], None)
            continue
        _, run = rerun_of(c, j, runs, led, decisions)
        load_run(c, run, jobs, decisions)
        runs.append(run)
    jobs = [j for j in jobs if j["job"] not in ignored]
    left = {job: sorted(v) for job, v in led.items() if v}
    if left:
        raise ScriptError(f"unexpected ledger(s): {left}")
    link_s1_jobs(jobs, runs, decisions)
    code = code_check(c["repo"], jobs, runs)
    first = {(r["method"], r["batch"]): r for r in runs if r["kind"] in ("first", "u8x")}
    cells = {key: resolve(r, decisions) for key, r in first.items()}
    for (m, b), cell in cells.items():
        if b == 256 and cell["state"] == "use":
            st1 = step1_of(c, cell["run"], jobs, decisions, code["commits"])
            cell["step1"] = {k: v for k, v in st1.items() if k != "rows"}
            if st1["state"] == "complete":
                cell["step1_rows"] = st1["rows"]
            elif st1["state"] == "declined":
                cell.update(state="not_determined", note=st1["note"])
            else:
                cell.update(state="hold", key=st1.get("key"), note=st1["note"])
    checks = {r["run_id"]: run_checks(r, code["commits"]) for r in runs
              if r["ledger"] is not None and r["class"] in ("valid", "unstable") and r["role"] != "exploratory"}
    return dict(jobs=jobs, ignored=ignored, runs=runs, cells=cells, code=code, checks=checks,
                job_checks=job_problems(jobs, runs, code["commits"], checks))


def run_summary(r):
    return dict(run_id=r["run_id"], job=r["job"], kind=r["kind"], method=r["method"], batch=r["batch"], tag=r["tag"],
                status=(r["ledger"] or {}).get("status"), **{"class": r["class"]}, class_note=r["class_note"],
                role=r["role"], rerun_of=r["rerun_of"], protocol_revision=(r["ledger"] or {}).get("protocol_revision"),
                cmd=r["cmd"])


def cell_summary(cell):
    return {k: (v["run_id"] if k == "run" else v) for k, v in cell.items() if k != "step1_rows"}


def stage1_values(c, a, p4u, decisions):
    """README 1322-1324 on the analysed jobs: the values compared in stage 2 (COMPARED) and the outcome."""
    cells, tau = a["cells"], c["tau"]
    refs_ok = all(cells[(m, 256)]["state"] == "use" for m in METHODS)
    refs = {m: (cells[(m, 256)]["run"], cells[(m, 256)]["step1_rows"]) for m in METHODS} if refs_ok else None
    v = dict(runs=[run_summary(r) for r in a["runs"]], cells={f"{m} B{b}": cell_summary(x) for (m, b), x in
                                                              cells.items()})
    v["step1"] = step1_setting(refs) if refs else None
    v["targets"] = targets_of(refs) if refs else None
    s3 = step3(refs, v["targets"], c["u_c"], decisions) if refs else None
    v["step3"] = s3
    target_state = s3["target_state"] if s3 else None
    states_256 = {cells[(m, 256)]["state"] for m in METHODS}
    if not refs:  # spec 5-1 sec. 5.3 item 4: incomplete (declined) comes before the user's decision (stop_)
        target_state = ("stop" if "stop" in states_256 else "hold" if "hold" in states_256 else
                        "incomplete" if "not_determined" in states_256 else "user")
    primary = s3["targets_used"][PRIMARY] if s3 and target_state == "ok" else None
    v["target_status"] = TARGET_STATUS.get(target_state, "not determined yet")
    v["step4"] = {str(b): test_b(cells, b, primary, decisions) for b in B_FIRST} if primary is not None else None
    if target_state == "user":  # spec 5-1 sec. 5.5: the target and every judgement that uses it
        v["step4"] = {str(b): dict(B=b, state="not determined", label=ND_USER) for b in B_FIRST}
    flag = HOLD_FLAG if s3 and s3["hold"] and target_state == "ok" else None
    for x in (v["step4"] or {}).values():
        if flag:
            x["flag"] = flag
    v["recorded_only_tests"] = ({str(b): recorded_only(cells, b, primary, c["sigma_m"]) for b in B_FIRST}
                                if primary is not None else None)
    stage_runs = [r for r in a["runs"] if r["role"] != "exploratory" and r["ledger"] is not None]
    v["step2"] = {r["run_id"]: step2_record(r, tau) for r in stage_runs}
    v["records"] = dict(last_point_minus_final=last_minus_final(stage_runs),
                        vs_1x=vs_1x({m: (cells[(m, 256)]["run"], None) for m in METHODS
                                     if cells[(m, 256)]["state"] == "use"}, c["p3"]))
    fails = dict({rid: p for rid, p in a["checks"].items() if p}, **a["job_checks"])
    v["checks"] = dict(code_check=a["code"], runs=a["checks"], jobs=a["job_checks"], failed=fails)
    # The outcome (README 1265-1270).
    missing = sorted({x["key"] for x in cells.values() if x["state"] in ("hold", "stop") and x.get("key")})
    pending = [f"{k}: {x['note']}" for k, x in v["cells"].items() if x["state"] in ("hold", "stop")]
    if s3:
        missing += s3["missing"]
    gate = v["step4"]["256"]["state"] if v["step4"] else "not determined"
    b4096 = v["step4"]["4096"]["state"] if v["step4"] else ("hold" if any(
        cells[(m, 4096)]["state"] == "hold" for m in METHODS) else "not determined")
    s = dict(hold=target_state in ("stop", "hold"), target=target_state, b4096=b4096, gate=gate,
             step3_hold=bool(s3 and s3["hold"]))
    budget = lambda U: R.budget("u8x", [(R.job_name("u8x", m, U), c["src"].row(m, U)["est"]) for m in METHODS],
                                c["sacct_rows"])
    out = u8x_outcome(s, p4u, decisions, budget)
    if out["kind"] == "DECIDE":
        missing.append("u8x_hold")
    if out["kind"] == "WAIT":
        missing.append("u8x (or the final P4 verdict)")
    # Spec 5-1 sec. 11 item 7: anything waiting (a decision or an output) gives the decide name, with the failed checks
    # too; failed checks alone give FAIL under the final name.
    if any(x["state"] == "hold" for x in cells.values()):
        verdict = "HOLD"
    elif target_state == "stop" or "stop" in states_256:
        verdict = "STOP"
    elif out["kind"] in ("HOLD", "WAIT", "DECIDE"):
        verdict = out["kind"]
    else:
        verdict = "FAIL" if fails else "FINAL"
    failed = [f"failed checks: " + "; ".join(f"{k}: {', '.join(p)}" for k, p in fails.items())] if fails else []
    if verdict == "FINAL":
        text = (f"U at 8x: due, U = {out['U']}" if out["kind"] == "due" else f"U at 8x: {out['label']}" if
                out["kind"] == "label" else out["note"])
        line = f"P5 stage 1: {text}" + (f" ({'; '.join(out['extra'])})" if out["extra"] else "")
    elif verdict == "FAIL":
        line = f"P5 stage 1: FAIL ({'; '.join(failed)})"
    else:
        needed = ["decisions needed: " + ", ".join(missing)] if missing else []
        line = f"P5 stage 1: {verdict} ({'; '.join(pending + needed + failed)})"
    if flag:
        line += f" [{flag}]"
    due = out["kind"] == "due" and verdict == "FINAL"
    v.update(u_at_8x=dict(out, gate=gate, b4096=b4096, target_state=target_state, flag=flag,
                          rows=[c["rows"][(m, out["U"])] for m in METHODS] if due else None, due=due),
             missing=missing, verdict=verdict, line=line)
    return v


# ----------------------------------------------------------------------------- stage 2 (README 1324-1325)

def e_segment(b1, r1, b2, r2):
    """e = ln(S(B1) / S(B2)) / ln(B2 / B1) from the reach brackets; right-censored if B2 does not reach (the bound
    from its last point); not computed if B1 does not reach or either reaches at its first point (sec. 10 Q4)."""
    ln = math.log(b2 / b1)
    out = dict(B1=b1, B2=b2, reach1=r1, reach2=r2, e_min=None, e_max=None, right_censored=False, notes=[])
    if not r1["reached"]:
        out["notes"].append(f"B = {b1} does not reach the primary target: e not computed")
    for b, r in ((b1, r1), (b2, r2)):
        if r["reached"] and r["first_point"]:
            out["notes"].append(f"B = {b}: reached at the first point evaluation: e not computed")
    if out["notes"]:
        return out
    if not r2["reached"]:
        out.update(e_max=math.log(r1["step"] / r2["censored_at"]) / ln, right_censored=True)
        out["notes"].append(f"B = {b2} does not reach: right-censored, the bound from its last point")
        return out
    out.update(e_min=math.log(r1["above"] / r2["step"]) / ln, e_max=math.log(r1["step"] / r2["above"]) / ln)
    return out


def step5(cells, b2, target):
    out = {}
    for m in METHODS:
        c1, c2 = cells[(m, 256)], cells.get((m, b2))
        if c1["state"] != "use" or not c2 or c2["state"] != "use":
            out[m] = dict(B1=256, B2=b2, reach1=None, reach2=None, e_min=None, e_max=None, right_censored=False,
                          notes=[f"no valid run at B = 256 and B = {b2}: e not computed"])
            continue
        r1, r2 = (P4.reach(step_loss(x["run"]["points"]), target) for x in (c1, c2))
        for r, x in ((r1, c1), (r2, c2)):
            r["in_decay"] = bool(r["reached"] and r["step"] > x["run"]["S_minus_K"])  # README 1040-1041
        out[m] = e_segment(256, r1, b2, r2)
    return dict(segment=f"256 -> {b2}", target=target, methods=out, note="recorded only (README 1282-1285)")


def stage2_values(c, args, p4u, decisions):
    path = Path(args.repo) / RESULTS / STAGE1_JSON
    if not path.is_file() or not committed(args.repo, path):
        raise ScriptError(f"{path} missing or not committed (stage 1 first, then commit it)")
    s1file = json.loads(path.read_text())
    s1v = s1file["values"]
    if s1v["verdict"] not in ("FINAL", "FAIL"):
        raise ScriptError(f"{path}: stage 1 verdict {s1v['verdict']}, not final")
    ids1 = [j["job"] for j in s1file["jobs"] if j["job"] not in s1v.get("ignored", [])]
    a1 = analyse(c, ids1, decisions, 1)
    again = stage1_values(c, a1, p4u, decisions)
    diff = [k for k in COMPARED if P4.roundtrip(again[k]) != s1v[k]]
    if diff:
        raise ScriptError(f"{path}: {', '.join(diff)} differ from stage 1 computed again over the jobs it used")
    out1 = s1v["u_at_8x"]
    ids = [str(j) for j in args.jobs]
    rest = [j for j in ids if j not in ids1]
    a = analyse(c, ids1 + rest, decisions, 2)
    cells = a["cells"]
    u8_jobs = [j for j in a["jobs"] if j["kind"] == "u8x"]
    v = dict(stage1=dict(path=str(path), verdict=s1v["verdict"], line=s1v["line"], u_at_8x=out1))
    U, u8x_state, missing, waiting = None, None, [], []
    if out1.get("due"):
        U = out1["U"]
        bad = [j["job"] for j in u8_jobs if j["batch"] != U]
        if bad:
            raise ScriptError(f"U-at-8x job(s) {bad} at a B other than U = {U} (stage 1)")
        if not u8_jobs:
            if decision(decisions, "u8x_budget") == "refused":
                u8x_state = NR_BUDGET
            else:
                u8x_state = "pending"
                missing.append("u8x_budget (U at 8x due, no U-at-8x job in --jobs)")
        elif len(u8_jobs) != len(METHODS):
            raise ScriptError(f"--jobs has {len(u8_jobs)} of the 4 U-at-8x jobs ({UNDEFINED})")
    elif u8_jobs:
        raise ScriptError(f"U-at-8x job(s) {[j['job'] for j in u8_jobs]} in --jobs, but stage 1 did not say due")
    target_ok = out1.get("target_state") == "ok"
    target = s1v["step3"]["targets_used"][PRIMARY] if target_ok else None
    flag = out1.get("flag")
    tu = None
    if U and u8_jobs:
        tu = test_b(cells, U, target, decisions)
        if flag:
            tu["flag"] = flag
        v["recorded_only_tests"] = recorded_only(cells, U, target, c["sigma_m"])
        missing += sorted({cells[(m, U)].get("key") for m in METHODS if cells[(m, U)]["state"] == "hold"} - {None})
        waiting = [f"{m} B{U}: {cells[(m, U)]['note']}" for m in METHODS if cells[(m, U)]["state"] == "hold"]
        u8x_state = tu["state"]
    v["u8x_test"] = tu
    gate = (s1v["step4"] or {}).get("256", {}).get("state") if s1v["step4"] else None
    b4096 = (s1v["step4"] or {}).get("4096", {}).get("state") if s1v["step4"] else None
    # U8 (README 1266-1271)
    if s1v["verdict"] == "FAIL":
        u8, reason = None, "stage 1 FAIL"
    elif out1.get("target_state") == "user":  # spec 5-1 sec. 5.2, 5.5
        u8, reason = None, ND_USER
    elif b4096 == "pass" and gate == "pass":
        u8, reason = 4096, None
    elif b4096 == "fail" and U and u8x_state == "pass":
        u8, reason = U, None
    elif b4096 == "fail" and U and u8x_state == "fail":
        u8, reason = None, UNCONFIRMED
    elif b4096 == "fail" and out1.get("U") == 256 and out1["kind"] == "none" and gate == "pass":
        u8, reason = 256, None
    elif b4096 == "pass" and gate == "fail":
        u8, reason = None, "B = 256 fails"
    elif U and u8x_state == "not determined":
        u8, reason = None, NR_INCOMPLETE
    elif U and u8x_state == NR_BUDGET:
        u8, reason = None, NR_BUDGET
    elif U and u8x_state in ("hold", "pending"):
        u8, reason = None, "pending"
    else:
        u8, reason = None, out1.get("label") or out1.get("note")
    v["u8"] = dict(value=u8, lower_bound=u8 is not None and u8 < 4096, not_obtained=reason if u8 is None else None,
                   option_2_unavailable=gate == "fail")
    if gate == "fail":
        v["u8"]["note"] = "B = 256 fails: option (2) of README 1271-1280 is not available"
    # Step 5 only with a usable target (spec 5-1 sec. 5.5; sec. 11 item 4).
    v["step5"] = step5(cells, U if U and u8_jobs else 4096, target) if target_ok else None
    for x in (v["u8"], v["step5"]):
        if flag and x is not None:
            x["flag"] = flag
    later = [r for r in a["runs"] if r["kind"] == "u8x" or r["role"] == "exploratory"
             or (r["kind"] == "re" and r["batch"] in B_U8)]
    # An exploratory rerun is recorded only: one whose job has not ended is waited for; one that ended without a
    # ledger is recorded, not held (spec 5-1 sec. 11, re-review item 2).
    waiting += [f"{r['run_id']}: exploratory rerun job {r['job']} is {r['job_info']['state']}: its outputs are not "
                "final in --in-dir yet" for r in later if r["role"] == "exploratory" and active(r["job_info"])]
    v["runs"] = [run_summary(r) for r in later]
    v["step2"] = {r["run_id"]: step2_record(r, c["tau"]) for r in later if r["ledger"] is not None}
    v["records"] = dict(last_point_minus_final=last_minus_final([r for r in later if r["ledger"]]))
    later_ids, later_jobs = {r["run_id"] for r in later}, {f"job {r['job']}" for r in later}
    jobs2 = {k: p for k, p in a["job_checks"].items() if k in later_jobs}
    fails = dict({rid: p for rid, p in a["checks"].items() if p and rid in later_ids}, **jobs2)
    v["checks"] = dict(runs={rid: p for rid, p in a["checks"].items() if rid in later_ids}, jobs=jobs2,
                       failed=fails, code_check=a["code"])
    # Completion criteria 1-5 (README 1310-1319).
    st3 = s1v["step3"]
    by_user = s1v["u_at_8x"].get("target_state") in ("user", "incomplete")
    notes = {
        1: ["stage 1 FAIL"] if s1v["verdict"] == "FAIL" else [],
        2: [] if s1v["step1"] or by_user else ["step 1 not done"],
        3: [] if (st3 and st3["target_state"] in ("ok", "user")) or by_user else ["targets, depth or V3 not done"],
        4: ([f"{rid}: {'; '.join(p)}" for rid, p in fails.items()] + waiting + missing
            + ([] if u8 is not None or reason not in (None, "pending") else ["U8 or its label not obtained"])),
        5: [] if v["step5"] is not None or by_user else ["step 5 not recorded"]}
    if s1v["verdict"] == "FAIL":
        notes[4].append("U8 not obtained: stage 1 FAIL")
    crit = [PC.criterion("1 the 8 runs complete or handled", not notes[1], s1v["verdict"], "stage 1",
                         "; ".join(notes[1]) or None),
            PC.criterion("2 step 1 done", not notes[2], (s1v["step1"] or {}).get("production"), "stage 1",
                         "; ".join(notes[2]) or None),
            PC.criterion("3 targets, depth condition, V3", not notes[3], (st3 or {}).get("targets_used"), "stage 1",
                         "; ".join(notes[3]) or None),
            PC.criterion("4 B = 256 and 4096 judged; U at 8x; U8 or its label", not notes[4],
                         dict(U8=u8, not_obtained=v["u8"]["not_obtained"]), "stages 1 and 2",
                         "; ".join(notes[4]) or None),
            PC.criterion("5 records", not notes[5], None, "stages 1 and 2", "; ".join(notes[5]) or None)]
    # Spec 5-1 sec. 11 item 7: anything waiting (a decision or an output) gives the decide name, with every criterion
    # not PASS; a criterion not PASS with nothing waiting gives FAIL under the final name.
    complete = all(x["verdict"] == PASS for x in crit)
    verdict = "COMPLETE" if complete else "DECIDE" if missing or waiting else "FAIL"
    reasons = [f"criterion {x['id']}: {x.get('note')}" for x in crit if x["verdict"] != PASS]
    line = {"COMPLETE": "P5: COMPLETE", "DECIDE": "P5: USER DECISION NEEDED", "FAIL": "P5: FAIL"}[verdict] + \
        (f" ({'; '.join(reasons)})" if reasons else "") + (f" [{flag}]" if flag else "")
    v.update(criteria=crit, missing=missing, waiting=waiting, verdict=verdict, line=line, jobs_stage1=ids1,
             targets_used=(st3 or {}).get("targets_used"), lowered=(st3 or {}).get("lowered"))
    return v, a


# ----------------------------------------------------------------------------- figures

def finish_p5(fig, title, subtitle, meta, source):
    """Title, subtitle and the P5 source line (spec 1-4 sec. 3.1-4), on two lines when long."""
    fig.suptitle(f"{title}\n{subtitle}", fontsize=12, color=PF.INK)
    text = (f"exp01 P5 stage {meta['stage']}, P5 jobs {P3.ranges(meta['jobs']) if meta['jobs'] else '-'}, analysis "
            f"commit {meta['commit'][:7]}, {source}")
    height = fig.get_figheight()
    if len(text) > 150:
        cut = text.rfind(", ", 0, 150)
        text = text[:cut + 1] + "\n" + text[cut + 2:]
        fig.get_layout_engine().set(rect=(0, 0.5 / height, 1, 1 - 0.5 / height))
    fig.text(0.01, 0.08 / height, text, fontsize=8, color=PF.MUTED, ha="left", va="bottom")


def fig_curves(cells, bs, targets, lowered, u_c, meta):
    fig, axes = PF.new_figure(15, 11, 2, 2)
    rows = []
    for ax, m in zip(axes, METHODS):
        for b in bs:
            cell = cells.get((m, b))
            if not cell or cell["state"] != "use":
                continue
            run = cell["run"]
            pts = step_loss(run["points"])
            ax.plot([s for s, _ in pts], [x for _, x in pts], color=B_COLOR[b], linewidth=PF.LW, label=f"B = {b}")
            ax.axvline(run["last_allowed"], color=B_COLOR[b], linestyle=":", linewidth=1,
                       label=f"last allowed, B = {b}")
            ax.axvline(run["S_minus_K"], color=B_COLOR[b], linestyle="--", linewidth=1, label=f"S - K, B = {b}")
            rows += [[m, b, run["run_id"], s, x] for s, x in pts]
        for p, t in (targets or {}).items():
            ax.axhline(t, color=PF.MUTED, linestyle={"0.15": ":", PRIMARY: "-", "0.5": (0, (5, 2, 1, 2))}[p],
                       linewidth=1, label=f"target({p})" + (" lowered" if p == PRIMARY and lowered is not None else ""))
        ax.axvline(u_c, color=PF.INK, linestyle="-.", linewidth=1, label=f"u_c = {u_c:.1f} (B = 256)")
        ax.set_xscale("log")
        PF.style(ax, NAME[m], "update (log)", "point-evaluation loss, all bf16 (nats/token)")
        P3.legend(ax, ncol=3)
    finish_p5(fig, "P5: point-evaluation curves at 8x and the targets",
              "B = " + ", ".join(str(b) for b in bs) + "; dotted: last allowed update, dashed: S - K", meta,
              "P5 eval_curve.jsonl")
    return fig, ["method", "B", "run_id", "update", "loss"], rows


def fig_offsets(s1, meta):
    fig, (ax, bx) = PF.new_figure(15, 6.4, 1, 2)
    rows = []
    for i, s in enumerate(SETTINGS):
        d = sorted(s1["offsets"][s].items())
        xs = [i + (j / len(d) - 0.5) * 0.5 for j in range(len(d))]
        ax.plot(xs, [x for _, x in d], linestyle="none", marker="o", markersize=3,
                color=PF.METHOD_STYLE["adamw"]["color"])
        rows += [[s, key, x, s1["ranges"][s], s1["delta"]["value"]] for key, x in d]
    ax.axhline(0, color=PF.MUTED, linewidth=1)
    ax.set_xticks(range(len(SETTINGS)))
    ax.set_xticklabels(SETTINGS, rotation=30, ha="right")
    PF.style(ax, "d = loss(setting) - loss(all fp32), checkpoints 3, 5, 10", "evaluation setting (cost order)",
             "d (nats/token)")
    bx.bar(range(len(SETTINGS)), [s1["ranges"][s] for s in SETTINGS], color=PF.METHOD_STYLE["adamw"]["color"],
           label="range of d (12 checkpoints)")
    bx.axhline(s1["delta"]["value"], color=PF.INK, linestyle="--", linewidth=1.5, label="delta (passes below)")
    bx.set_xticks(range(len(SETTINGS)))
    bx.set_xticklabels(SETTINGS, rotation=30, ha="right")
    PF.style(bx, "range of d against delta", "evaluation setting (cost order)", "range or delta (nats/token)")
    bx.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=2)
    finish_p5(fig, "P5 step 1: evaluation offsets per setting at 8x", f"8x production setting: {s1['production']}; "
              "4 reference runs (B = 256)", meta, "P5 step-1 rows, P5 point-evaluation curves")
    return fig, ["setting", "checkpoint", "d", "range", "delta"], rows


def make_figures(stage, a, v, u_c, meta, bs):
    st3 = (v["step3"] or {}) if stage == 1 else v
    figs = {}
    if any(x["state"] == "use" for x in a["cells"].values()):
        figs[FIGURES[stage][0]] = fig_curves(a["cells"], bs, st3.get("targets_used"), st3.get("lowered"), u_c, meta)
    if stage == 1 and v["step1"]:
        figs[FIGURES[1][1]] = fig_offsets(v["step1"], meta)
    return figs


# ----------------------------------------------------------------------------- main

def print_report(stage, v, p4u):
    out = [f"P5 check, stage {stage}"]
    if stage == 1:
        cells = ", ".join(f"{k} {x['state']}" for k, x in v["cells"].items())
        out.append(f"cells: {cells}")
        if v["step1"]:
            out.append(f"step 1: delta {PC.fmt(v['step1']['delta']['value'])}; passing {v['step1']['passing']}; "
                       f"production {v['step1']['production']}" + (f" ({v['step1']['report']})"
                                                                   if v['step1']['report'] else ""))
        if v["step3"]:
            s3 = v["step3"]
            out.append("targets (all bf16): " + ", ".join(f"p = {p}: {PC.fmt(t)}"
                                                         for p, t in s3["targets_used"].items())
                       + f"; lowered {PC.fmt(s3['lowered'])}; V1 {s3['v1']['passes']}; V3 "
                       f"{None if s3['v3'] is None else s3['v3']['passes']}")
        if v["step4"]:
            out.append("step 4: " + ", ".join(f"B = {b} {x['state']}" for b, x in v["step4"].items()))
        if v["u_at_8x"]["due"]:  # stage 1 final and due (spec 5-1 sec. 11 item 2)
            out += ["U-at-8x rows:"] + ["  " + "\t".join(r.values()) for r in v["u_at_8x"]["rows"]]
    else:
        out.append(f"U8: {v['u8']['value']} (not obtained: {v['u8']['not_obtained']})")
    pv = p4u
    out.append(f"--p4-verdict {pv['path']}: " + (f"verdict {pv['verdict']}, upper_end {pv['upper_end']}, U "
                                                 f"{pv['U']}" if pv["found"] else "file not found (U not determined)"))
    out += ["", v["line"]]
    print("\n".join(out))


def main(argv=None):
    p = PC.Parser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", type=int, choices=(1, 2), required=True)
    p.add_argument("--jobs", nargs="+", type=int, required=True, help="every P5 job so far")
    p.add_argument("--commit", required=True, help="full hash of the commit of this analysis (recorded)")
    p.add_argument("--in-dir", default=str(REPO / "logs" / "exp01_P5"))
    p.add_argument("--p3-dir", default=str(REPO / "logs" / "exp01_P3_r2"))
    p.add_argument("--repo", default=str(REPO), help="git repository of the code check and the committed inputs")
    p.add_argument("--out-dir", default=str(REPO / RESULTS))
    p.add_argument("--fig-dir", default=str(REPO / "experiments" / "exp01_pilot" / "figures"))
    p.add_argument("--user-decisions", default=str(REPO / DECISIONS))
    p.add_argument("--p4-verdict", default=str(REPO / RESULTS / "p4_verdict.json"))
    args = p.parse_args(argv)
    if not re.fullmatch(r"[0-9a-f]{40}", args.commit):
        p.error("--commit must be the full 40-character hash")
    out_dir, fig_dir = Path(args.out_dir), Path(args.fig_dir)
    tail = f"_decide_{args.commit[:7]}"
    name = {1: STAGE1_JSON, 2: VERDICT_JSON}[args.stage]
    outputs = [out_dir / name, out_dir / name.replace(".json", f"{tail}.json")]
    outputs += [fig_dir / f"{n}{x}.{e}" for n in FIGURES[args.stage] for x in ("", tail) for e in ("png", "csv")]
    existing = [str(x) for x in outputs if x.exists()]
    if existing:
        p.error(f"never overwritten, exist: {', '.join(existing)}")
    for d in (args.in_dir, args.p3_dir):
        if not Path(d).is_dir():
            p.error(f"{d} is not a directory")

    decisions = read_decisions(args.user_decisions)
    if decisions is not None and not committed(args.repo, args.user_decisions):
        print(f"P5 stage {args.stage}: USER DECISION NOT USABLE ({args.user_decisions} is not committed)")
        return 1
    p4u = p4_upper(args.repo, args.p4_verdict)
    if p4u is None:
        print(f"P5 stage {args.stage}: --p4-verdict {args.p4_verdict} is not committed; nothing is written")
        return 1
    c = load_committed(args)
    c.update(repo=args.repo, inp=PC.Inputs(args.in_dir), inp3=PC.Inputs(args.p3_dir))
    c["p3"] = load_p3_256(c["inp3"], c["p3_sha"])
    c["sacct"] = PC.read_sacct(c["inp"])
    try:
        c["sacct_rows"] = R.parse_sacct(c["inp"].text("sacct.txt"))
    except R.RunsError as e:
        raise ScriptError(str(e)) from None
    ids = [str(j) for j in args.jobs]
    meta = dict(stage=args.stage, commit=args.commit, jobs=ids)
    if args.stage == 1:
        a = analyse(c, ids, decisions, 1)
        v = stage1_values(c, a, p4u, decisions)
        v["ignored"] = a["ignored"]
        final = v["verdict"] in ("FINAL", "FAIL")
        bs = B_FIRST
    else:
        v, a = stage2_values(c, args, p4u, decisions)
        final = v["verdict"] in ("COMPLETE", "FAIL")
        U = v["stage1"]["u_at_8x"].get("U") if v["u8x_test"] else None
        bs = B_FIRST + ((U,) if U else ())
    figs = make_figures(args.stage, a, v, c["u_c"], meta, bs)
    v["figures"] = P4.write_figures({n if final else f"{n}{tail}": f for n, f in figs.items()}, fig_dir)
    base = dict(script="experiments/exp01_pilot/p5_check.py", spec="specs/exp01/5-1_p5_jobs_and_check.md",
                checked_at=T.iso_time(time.time()), stage=args.stage, commit=args.commit,
                jobs=[{k: x for k, x in j.items() if k not in ("exits", "cmds")} for j in a["jobs"]])
    inputs = dict(in_dir=str(Path(args.in_dir).resolve()), sha256=c["inp"].sha256, p3_sha256=c["inp3"].sha256,
                  committed=c["sha"], p4_verdict=p4u, user_decisions=decisions)
    P4.write_json(out_dir / (name if final else name.replace(".json", f"{tail}.json")),
                  dict(base, values=v, inputs=inputs))
    print_report(args.stage, v, p4u)
    return EXIT[v["verdict"]]


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:  # no verdict: keep the exit codes 0-1 for verdicts
        traceback.print_exc()
        sys.exit(3)
