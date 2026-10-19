"""P3 analysis (spec 3-1 sec. 5 with the decisions of sec. 6a): applies the pre-registered selection rule and completion
criteria of experiments/exp01_pilot/README.md ("P3: setup", with the clarifications P3-C1 to P3-C8) to copies of the
outputs of the P3 jobs, and records the values the README lists as recorded only. It adds, drops or loosens no
criterion. Run on the Mac; it does not read W&B.

--round 1 scores the round-1 runs (with the reruns that replace them) and writes the round-2 run list
experiments/exp01_pilot/p3_round2_runs.tsv, only if no cell is on hold and nothing failed. --round 2 applies the rule
once to all runs of both rounds: the centre of each cell, its flags, the interpolated centres, s and s_c.

Inputs under --in-dir (copied from Bridges-2 with a SHA-256 manifest): ledger/<run_id>.json,
ckpt/<run_id>/eval_curve.jsonl, ckpt/<run_id>/grad_norms.npy, ckpt_stat.txt (stat -c '%n %s' of the *.pt files),
slurm/<job-name>-<job id>.out, sacct.txt (JobID, JobName, State, ExitCode, Elapsed, NodeList). Also --p2-verdict
(P2 tokens/s and memory, and the sha256 of the P2 ledgers), the P2 ledger copies in --p2-ledger-dir (the env
comparison only), the user-classes file (optional, P3-C4), the committed round-2 run list (round 2), and git in --repo
(the code check, 6a-c).

Exit codes: 0 = round 1: run list written / round 2: P3: COMPLETE; 1 = P3: FAIL (a criterion failed for a run that is
not incomplete, the code check found a difference, or the round-1 jobs ran at different commits); 2 = P3: HOLD (no
failure, but a cell on hold); 3 = no verdict (an argument error, an input that cannot be read, an existing --out, run
list or figure, a mismatch of spec 3-1 sec. 5.1 or 6a-h, a constant of this script that disagrees with the README or
spec 3-1, an unexpected exception). A figure layout problem is listed; it changes neither the verdict nor the exit code.
"""
import argparse
import collections
import csv
import json
import math
import re
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p1_check as PC  # noqa: E402  (also puts scripts/ on sys.path)
import p1_figures as PF  # noqa: E402  (figure rules of spec 1-4 sec. 3.1, layout check)
from matplotlib.ticker import FuncFormatter, NullFormatter  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402

T = PC.T
REPO = PC.REPO
PASS, FAIL, NOT_CHECKED = PC.PASS, PC.FAIL, PC.NOT_CHECKED
ScriptError = PC.ScriptError

# README "P3: setup" and spec 3-1 sec. 3-5.
METHODS = ("adamw", "soap", "muon", "klsoap")
NAME = {"adamw": "AdamW", "soap": "SOAP", "muon": "Muon", "klsoap": "KL-SOAP"}
BATCHES = (16, 256, 4096)
GRID = dict(adamw=("1e-4", "3e-4", "1e-3", "3e-3", "1e-2"), soap=("1e-4", "3e-4", "1e-3", "3e-3", "1e-2"),
            muon=("0.002", "0.006", "0.02", "0.06", "0.2"), klsoap=("1e-4", "3e-4", "1e-3", "3e-3", "1e-2"))
OUTWARD = dict(adamw=("3e-5", "3e-2"), soap=("3e-5", "3e-2"), muon=("0.0006", "0.6"), klsoap=("3e-5", "3e-2"))
P2_LR = dict(adamw="1e-3", soap="3e-3", muon="0.02", klsoap="3e-3")
GROUP, SEED, OT, L, DECAY_FRAC, WARMUP = "exp01-pilot-P3-r1", 101, 1, 1024, 0.10, 20
P_README = 33_460_992
SEGMENTS = 20  # N = ceil(S / 20): 19 saves along the horizon, the final checkpoint saved once by --save-final
HORIZON_README = {16: (40_846, 4_085, 2_043), 256: (2_553, 255, 128), 4096: (160, 16, 8)}  # S, K, N (F11)
HORIZON_2048_README = (319, 32, 287)  # S, K, S - K (P3-C1)
# Spec 3-1 sec. 3.2: est run 1 (cold start), est runs 2-6, cap run 1, cap runs 2-6, in GPU-hours.
EST_CAP_README = {
    ("adamw", 16): ("0.40", "0.23", "0.60", "0.34"), ("adamw", 256): ("0.38", "0.21", "0.57", "0.31"),
    ("adamw", 4096): ("0.38", "0.21", "0.56", "0.31"), ("soap", 16): ("0.75", "0.58", "1.12", "0.87"),
    ("soap", 256): ("0.40", "0.23", "0.60", "0.34"), ("soap", 4096): ("0.38", "0.21", "0.56", "0.31"),
    ("muon", 16): ("0.55", "0.38", "0.83", "0.57"), ("muon", 256): ("0.39", "0.22", "0.58", "0.33"),
    ("muon", 4096): ("0.38", "0.21", "0.56", "0.31"), ("klsoap", 16): ("0.80", "0.63", "1.20", "0.94"),
    ("klsoap", 256): ("0.40", "0.23", "0.60", "0.35"), ("klsoap", 4096): ("0.38", "0.21", "0.56", "0.31")}
# The terms of the spec 3-1 sec. 3.2 estimate (seconds): one point evaluation of 256 sequences at 1.14 ms each, the
# final evaluation, the saves, the startup of the first run of a job (cold) and of the others (warm).
EVAL_S_PER_SEQ, EVAL_SEQS, MAX_POINTS, FINAL_EVAL_S, SAVES_S, COLD_S, WARM_S = 1.14e-3, 256, 200, 27.1, 3.4, 644, 33
CODE_BASE = "f54abb775514578718bbbbef238516413dd02ddd"  # README: code as f54abb7
VRAM_LIMIT_GIB = 70.0
ROUND1_CAPS_SU, ROUND2_LIMIT_SU = 69.6, 25.0
QUANTILES = (0.5, 0.9, 0.99, 0.999)
SOFTWARE_ENV = ("python", "torch", "torch_cuda", "cudnn", "numpy", "wandb", "nvidia_driver", "muon_commit",
                "tf32_matmul", "tf32_cudnn", "TORCH_COMPILE_DISABLE")
NODE_ENV = ("gpu_uuid", "node_jobs_at_start", "node_own_jobs_at_start", "node_jobs_at_end", "node_own_jobs_at_end",
            "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR")
R1_JOB = re.compile(r"exp01-P3-r1-(adamw|soap|muon|klsoap)-B(16|256|4096)")
R2_JOB = re.compile(r"exp01-P3-(r2|rerun)-(adamw|soap|muon|klsoap)")
COMMIT_LINE = re.compile(r"job (\S+) on (\S+), commit (\S+)")
TSV = REPO / "experiments" / "exp01_pilot" / "p3_round2_runs.tsv"
TSV_COLUMNS = ("method", "B", "lr", "tag", "save_every", "est", "cap", "reason")
USER_CLASSES_COLUMNS = ("run_id", "class", "decided_at", "note")
FIGURES = {1: ("p3_fig1_loss_vs_lr",), 2: ("p3_fig1_loss_vs_lr", "p3_fig2_curves", "p3_fig3_grad_norms",
                                           "p3_fig4_memory")}
EXIT = {"OK": 0, "COMPLETE": 0, "FAIL": 1, "HOLD": 2}


def round1_list(method):
    """(LR string, tag) of the six round-1 runs of a job, in job order (spec 3-1 sec. 3.1-4)."""
    return [(lr, f"lr{lr}") for lr in GRID[method]] + [(P2_LR[method], f"lr{P2_LR[method]}_r2")]


def run_id(method, batch, job, tag):
    return f"{GROUP}_{method}_B{batch}_ot{OT}_s{SEED}_j{job}_{tag}"


def tag_of(rid, job):
    """The part of the run_id after _j<job>_ (F4)."""
    marker = f"_j{job}_"
    i = (rid or "").find(marker)
    return rid[i + len(marker):] if i >= 0 else None


def base_tag(tag):
    while tag.endswith("_rerun"):
        tag = tag[:-len("_rerun")]
    return tag


def role(run):
    """What a run is within its cell, for the line styles of figures 2-4."""
    tag = base_tag(run["tag"])
    if tag.endswith("_c"):
        return "round-2 centre run"
    if re.search(r"_r\d+$", tag):
        return "repeat"
    return "round-1 run" if run["origin_round"] == 1 else "round-2 edge run"


def up(x):
    """Rounded up to 0.01 (spec 3-1 sec. 3.2)."""
    return math.ceil(round(x * 100, 6)) / 100


def match_lr(method, value):
    """The grid string (outward points included) of a ledger LR, within a relative 1e-9 (spec 3-1 sec. 5.1)."""
    ok = isinstance(value, (int, float)) and not isinstance(value, bool)
    hits = [s for s in GRID[method] + OUTWARD[method] if ok and abs(value - float(s)) <= 1e-9 * float(s)]
    if len(hits) != 1:
        raise ScriptError(f"{method}: ledger LR {value!r} is not on the grid {GRID[method] + OUTWARD[method]}")
    return hits[0]


# ----------------------------------------------------------------------------- constants against train.py and P2

def horizon():
    """{B: (S, K, N)} from train.py's own horizon_steps; they must equal the README's, B = 2048 included (P3-C1)."""
    out = {}
    for b in BATCHES:
        S, K = T.horizon_steps(P_README, b, L, OT, DECAY_FRAC)
        out[b] = (S, K, -(-S // SEGMENTS))
        if len(range(out[b][2], S, out[b][2])) != SEGMENTS - 1:
            raise ScriptError(f"B = {b}: --save-every {out[b][2]} does not give {SEGMENTS - 1} saves below S = {S}")
    S, K = T.horizon_steps(P_README, 2048, L, OT, DECAY_FRAC)
    if out != HORIZON_README or (S, K, S - K) != HORIZON_2048_README:
        raise ScriptError(f"computed S, K, N {out} and B = 2048 {(S, K, S - K)}; the README says {HORIZON_README} "
                          f"and {HORIZON_2048_README}")
    return out


def estimates(p2, hz):
    """Spec 3-1 sec. 3.2 recomputed from the P2 tokens/s (B = 16: run r1); it must equal the table of this script
    (6a-h). Returns {(method, B): (est cold, est warm, cap cold, cap warm)}."""
    tps = {(r["method"], r["batch"]): r["recorded"]["tokens_per_s"] for r in p2["runs"] if r["tag"] in (None, "r1")}
    out = {}
    for m in METHODS:
        for b in BATCHES:
            S = hz[b][0]
            if not isinstance(tps.get((m, b)), (int, float)):
                raise ScriptError(f"--p2-verdict: no tokens_per_s for {m} B{b}")
            base = (S * b * L / tps[(m, b)] + min(MAX_POINTS, S) * EVAL_SEQS * EVAL_S_PER_SEQ + FINAL_EVAL_S
                    + SAVES_S)
            cold, warm = (base + COLD_S) / 3600, (base + WARM_S) / 3600
            out[(m, b)] = tuple(f"{up(v):.2f}" for v in (cold, warm, 1.5 * cold, 1.5 * warm))
    if out != EST_CAP_README:
        diff = {f"{m} B{b}": dict(computed=out[(m, b)], table=EST_CAP_README[(m, b)]) for m, b in out
                if out[(m, b)] != EST_CAP_README[(m, b)]}
        raise ScriptError(f"the spec 3-1 sec. 3.2 table differs from its recomputation: {diff}")
    return out


# ----------------------------------------------------------------------------- inputs

def read_jobs(sacct, ids, round_):
    """The P3 jobs of --jobs with their round, method and B, from the sacct job name (spec 3-1 sec. 5.1)."""
    if len(set(ids)) != len(ids):
        raise ScriptError("--jobs lists a job twice")
    jobs = []
    for job in ids:
        row = sacct.get(str(job))
        if row is None:
            raise ScriptError(f"job {job} is not in sacct.txt, so its round is unknown")
        name = row.get("JobName", "")
        m1, m2 = R1_JOB.fullmatch(name), R2_JOB.fullmatch(name)
        if m1:
            jobs.append(dict(job=str(job), name=name, kind="r1", method=m1[1], batch=int(m1[2])))
        elif m2:
            jobs.append(dict(job=str(job), name=name, kind=m2[1], method=m2[2], batch=None))
        else:
            raise ScriptError(f"job {job}: {name!r} is not a P3 job name (6a-h)")
    for kind, key in (("r1", lambda j: (j["method"], j["batch"])), ("r2", lambda j: j["method"])):
        count = collections.Counter(key(j) for j in jobs if j["kind"] == kind)
        if any(n > 1 for n in count.values()):
            raise ScriptError(f"two {kind} jobs with the same job name: {[k for k, n in count.items() if n > 1]}")
    if round_ == 1 and any(j["kind"] == "r2" for j in jobs):
        raise ScriptError("--round 1 with a round-2 job in --jobs (6a-h)")
    return jobs


def read_log(inp, job):
    """The job log: the commit of its first line (F1) and its run lines by (n, tag, method)."""
    rel = f"slurm/{job['name']}-{job['job']}.out"
    text = inp.text(rel)
    commit = None
    for line in (text or "").splitlines():
        m = COMMIT_LINE.fullmatch(line.strip())
        if m:
            commit = m[3]
            break
    job.update(log=rel, log_found=text is not None, log_commit=commit, exits=PC.read_j2_log(inp, rel))


def read_ledgers(inp, job_ids):
    """{job id: {run_id: ledger}} of the ledger files whose slurm_job_id is a job of --jobs."""
    out = {j: {} for j in job_ids}
    for path in sorted((inp.root / "ledger").glob("*.json")):
        led = inp.json(f"ledger/{path.name}")
        job = str(led.get("slurm_job_id"))
        if job in out:
            if f"{led.get('run_id')}.json" != path.name:
                raise ScriptError(f"ledger/{path.name} holds run_id {led.get('run_id')!r}")
            out[job][led["run_id"]] = led
    return out


def read_ckpt_stat(inp):
    """{run_id: set of checkpoint file names} from ckpt_stat.txt (stat -c '%n %s')."""
    files = collections.defaultdict(set)
    for line in (inp.text("ckpt_stat.txt") or "").splitlines():
        if line.strip():
            name, _ = line.strip().rsplit(" ", 1)
            files[Path(name).parent.name].add(Path(name).name)
    return files


def read_user_classes(path):
    """{run_id: (class, decided_at, note)} from the committed user-classes file (P3-C4, 6a-i), or {} if it is absent."""
    if not path.is_file():
        return {}
    lines = [line for line in path.read_text().splitlines() if line.strip()]
    if not lines or tuple(lines[0].split("\t")) != USER_CLASSES_COLUMNS:
        raise ScriptError(f"{path}: the first line must be the header {chr(9).join(USER_CLASSES_COLUMNS)!r}")
    out = {}
    for line in lines[1:]:
        cells = line.split("\t")
        if len(cells) != 4 or cells[1] not in ("unstable", "incomplete") or cells[0] in out:
            raise ScriptError(f"{path}: bad row {line!r} (run_id, class unstable or incomplete, decided_at, note)")
        out[cells[0]] = tuple(cells[1:])
    return out


def read_tsv(path):
    """The committed round-2 run list: its round1_commit header and its rows (spec 3-1 sec. 4.1)."""
    if not path.is_file():
        raise ScriptError(f"{path} missing: round 2 is analysed against the committed run list")
    lines = path.read_text().splitlines()
    head = [line for line in lines if line.startswith("#")]
    rows = [tuple(line.split("\t")) for line in lines if line and not line.startswith("#")]
    commits = [line[len("# round1_commit "):] for line in head if line.startswith("# round1_commit ")]
    if len(commits) != 1 or any(len(r) != len(TSV_COLUMNS) for r in rows):
        raise ScriptError(f"{path}: needs one '# round1_commit' line and rows of {len(TSV_COLUMNS)} fields")
    return dict(round1_commit=commits[0], header=head, rows=rows)


# ----------------------------------------------------------------------------- runs

def new_run(job, round_, n, method, batch, lr, tag, reason=None):
    return dict(run_id=None if job is None else run_id(method, batch, job, tag), job=job, round=round_,
                origin_round=round_, n=n, method=method, batch=batch, lr=lr, tag=tag, reason=reason, ledger=None,
                replaced_by=None, replaces=None)


def expected_runs(jobs, ledgers, tsv_rows):
    """Round 1: the 72 runs of spec 3-1 sec. 3; round 2: the rows of the run list; reruns: every ledger of a rerun job.
    Every ledger of a round-1 or round-2 job must be an expected run (6a-h)."""
    by = {(j["kind"], j["method"], j["batch"]): j["job"] for j in jobs}
    runs = []
    for m in METHODS:
        for b in BATCHES:
            job = by.get(("r1", m, b))
            runs += [new_run(job, 1, n, m, b, lr, tag) for n, (lr, tag) in enumerate(round1_list(m), 1)]
    for m in METHODS:
        mine = [r for r in tsv_rows or [] if r[0] == m]
        job = by.get(("r2", m, None))
        runs += [new_run(job, 2, n, m, int(r[1]), r[2], r[3], r[7]) for n, r in enumerate(mine, 1)]
    for r in runs:
        if r["job"] is not None:
            r["ledger"] = ledgers[r["job"]].pop(r["run_id"], None)
    for j in jobs:
        if j["kind"] in ("r1", "r2") and ledgers[j["job"]]:
            raise ScriptError(f"unexpected ledger(s) in job {j['job']} ({j['name']}): {sorted(ledgers[j['job']])}")
    for j in sorted((j for j in jobs if j["kind"] == "rerun"), key=lambda j: int(j["job"])):
        for rid, led in sorted(ledgers[j["job"]].items()):
            tag = tag_of(rid, j["job"])
            if tag is None or not tag.endswith("_rerun") or led.get("method") != j["method"]:
                raise ScriptError(f"rerun job {j['job']}: ledger {rid} is not a rerun of {j['method']} "
                                  "(tag <tag>_rerun)")
            run = new_run(j["job"], "rerun", None, j["method"], led.get("global_sequences"),
                          match_lr(j["method"], (led.get("optimizer_config") or {}).get("lr")), tag)
            run["ledger"] = led
            runs.append(run)
    return runs


def check_ledger(run, hz):
    """The consistency checks of spec 3-1 sec. 5.1 and 6a-h for a run with a ledger; a mismatch is no verdict."""
    led, what = run["ledger"], run["run_id"]
    if (led.get("method"), led.get("global_sequences")) != (run["method"], run["batch"]):
        raise ScriptError(f"{what}: ledger method and B {led.get('method')} {led.get('global_sequences')} differ from "
                          f"the job name or the run list ({run['method']} {run['batch']})")
    if run["batch"] not in hz:
        raise ScriptError(f"{what}: B = {run['batch']} is not a P3 batch size")
    lr = match_lr(run["method"], (led.get("optimizer_config") or {}).get("lr"))
    if lr != run["lr"]:
        raise ScriptError(f"{what}: ledger LR {lr} differs from the LR {run['lr']} of its tag or run list row")
    S, K, _ = hz[run["batch"]]
    if led.get("horizon_steps") != S or (led.get("lr_schedule") or {}).get("decay_steps", K) != K:
        raise ScriptError(f"{what}: ledger S, K {led.get('horizon_steps')}, "
                          f"{(led.get('lr_schedule') or {}).get('decay_steps')} differ from train.py's {S}, {K}")
    if tag_of(led.get("run_id"), led.get("slurm_job_id")) != run["tag"]:
        raise ScriptError(f"{what}: the tag after _j<slurm_job_id>_ is not {run['tag']}")


def classify(run, user_classes):
    """Step 1 of the selection rule (README, P3-C4): valid, unstable or incomplete, with the reason."""
    led = run["ledger"]
    run["user_class"] = None
    if led is None:
        return "incomplete", "no ledger"
    status = led.get("status")
    if status == "complete" and led.get("final_val_loss_full_fp32") is not None:
        return "valid", "complete"
    if status == "diverged":
        return "unstable", f"diverged ({led.get('failure_reason')})"
    if status == "failed" and run["run_id"] in user_classes:
        run["user_class"] = dict(zip(USER_CLASSES_COLUMNS[1:], user_classes[run["run_id"]]))
        return user_classes[run["run_id"]][0], f"failed, classed {user_classes[run['run_id']][0]} by the user"
    if status == "failed":
        return "incomplete", "failed, not classed by the user yet"
    if status == "complete":
        return "incomplete", "complete without final_val_loss_full_fp32"
    return "incomplete", f"status {status}"


def apply_reruns(runs):
    """A <tag>_rerun replaces <tag> of the same cell in the scoring and in the criteria; the replaced run stays in the
    record (P3-C4)."""
    reruns = sorted((r for r in runs if r["round"] == "rerun"), key=lambda r: (r["tag"].count("_rerun"), int(r["job"])))
    for r in reruns:
        target = r["tag"][:-len("_rerun")]
        hits = [x for x in runs
                if x is not r and (x["method"], x["batch"], x["tag"]) == (r["method"], r["batch"], target)]
        if len(hits) != 1 or hits[0]["replaced_by"]:
            raise ScriptError(f"rerun {r['run_id']}: no single run {target} of {r['method']} B{r['batch']} to replace")
        old = hits[0]
        old["replaced_by"] = r["run_id"]
        r.update(replaces=old["run_id"] or f"{old['method']} B{old['batch']} {old['tag']} (no job)",
                 origin_round=old["origin_round"], reason=old["reason"])


def criteria(run, jobs, files, hz):
    """Completion criteria 1 and 2 of one run (README, P3-C3, P3-C4; spec 3-1 sec. 5.2)."""
    led, item = run["ledger"], f"{run['method']} B{run['batch']} {run['tag']}"
    job = jobs.get(run["job"])
    if job is None:
        c1 = PC.criterion(f"1 {item}", False, dict(ledger=False), "--jobs", "no job of --jobs runs it")
    else:
        if run["round"] == "rerun":  # n of a rerun job is not defined yet (6a-i): matched by (job, tag, method)
            lines = sum(len(v) for (_, t, m), v in job["exits"].items() if (t, m) == (run["tag"], run["method"]))
        else:
            lines = len(job["exits"].get((run["n"], run["tag"], run["method"]), []))
        rev = led.get("protocol_revision") if led else None
        notes = [PC.missing_note(f"ledger/{run['run_id']}.json", led),
                 PC.missing_note(job["log"], job["log_found"] or None),
                 job["log_found"] and job["log_commit"] is None and f"{job['log']}: no commit line",
                 led and job["log_commit"] and rev != job["log_commit"]
                 and "protocol_revision differs from the job log",
                 lines != 1 and f"{lines} log lines 'run {run['n'] or '<n>'} {run['tag']} {run['method']} exit <code>'"]
        notes = [n for n in notes if n]
        c1 = PC.criterion(f"1 {item}", not notes, dict(ledger=led is not None, protocol_revision=rev,
                                                       log_commit=job["log_commit"], log_lines=lines),
                          f"ledger, {job['log']}", "; ".join(notes) or None)
    if led is None:
        return [c1, PC.criterion(f"2 {item}", None, None, "ledger", "no ledger")]
    problems = []
    nulls = [k for k in T.REQUIRED_AT_START if led.get(k) is None]
    if nulls:
        problems.append(f"null in REQUIRED_AT_START: {nulls}")
    tp = led.get("throughput") or {}
    value = dict(steps_done=tp.get("steps_done"), horizon_steps=led.get("horizon_steps"),
                 peak_vram_reserved_gb=tp.get("peak_vram_reserved_gb"), checkpoints=None)
    if run["class"] == "valid":
        if tp.get("steps_done") != led.get("horizon_steps"):
            problems.append(f"steps_done {tp.get('steps_done')} != S {led.get('horizon_steps')}")
        nonfinite = set(led.get("nonfinite_fields") or [])
        for k in ("first_train_loss", "final_train_loss"):
            if tp.get(k) is None or f"throughput.{k}" in nonfinite:
                problems.append(f"{k} null or non-finite")
        vram = tp.get("peak_vram_reserved_gb")
        if vram is None or vram > VRAM_LIMIT_GIB:
            problems.append(f"peak_vram_reserved_gb {vram} > {VRAM_LIMIT_GIB:g} GiB or null")
        if run["reason"] == "centre":
            N = hz[run["batch"]][2]
            missing = [k * N for k in range(1, SEGMENTS) if f"step_{k * N:07d}.pt" not in files.get(run["run_id"], ())]
            value["checkpoints"] = SEGMENTS - 1 - len(missing)
            if missing:
                problems.append(f"{len(missing)} of {SEGMENTS - 1} checkpoints missing (steps {missing})")
    return [c1, PC.criterion(f"2 {item}", not problems, value, "ledger, ckpt_stat.txt", "; ".join(problems) or None)]


# ----------------------------------------------------------------------------- selection rule

def scores(runs):
    """Step 2: {LR: the mean final loss of its valid runs}, None if any run at the LR is unstable or none is valid."""
    by_lr = collections.defaultdict(list)
    for r in runs:
        by_lr[r["lr"]].append(r)
    out = {}
    for lr, rs in by_lr.items():
        valid = [r["final_loss"] for r in rs if r["class"] == "valid"]
        out[lr] = None if any(r["class"] == "unstable" for r in rs) or not valid else math.fsum(valid) / len(valid)
    return out


def ranked(sc):
    """Step 3: the scored LRs from best to worst; an exact tie goes to the smaller LR."""
    return sorted((lr for lr, s in sc.items() if s is not None), key=lambda lr: (sc[lr], float(lr)))


def find(runs, tag):
    """The run of a cell whose tag without _rerun suffixes is tag (the replacing run, if any), or None."""
    hits = [r for r in runs if base_tag(r["tag"]) == tag]
    return hits[0] if len(hits) == 1 else None


def pair_diff(a, b):
    ok = a is not None and b is not None and a["class"] == b["class"] == "valid"
    return abs(a["final_loss"] - b["final_loss"]) if ok else None


def noise_tag(lr, cell_runs):
    """lr<lr>_r<k>, k the smallest integer >= 2 not used yet for that LR in the cell (spec 3-1 sec. 4.1)."""
    used = {int(m[1]) for r in cell_runs for m in [re.fullmatch(rf"lr{re.escape(lr)}_r(\d+)", base_tag(r["tag"]))] if m}
    k = 2
    while k in used:
        k += 1
    return f"lr{lr}_r{k}"


def holds_of(runs):
    return [f"{r['run_id'] or r['tag']}: incomplete ({r['class_note']})" for r in runs if r["class"] == "incomplete"]


def round1_cell(method, cell_runs):
    """Steps 1-5 on the round-1 runs of a cell: scores, best, second, gap, s, the edge and noise triggers and the
    round-2 rows (centre, edge, noise)."""
    runs = [r for r in cell_runs if r["origin_round"] == 1 and not r["replaced_by"]]
    sc = scores(runs)
    order = ranked(sc)
    best, second = (order + [None, None])[:2]
    gap = sc[second] - sc[best] if second else None
    p2 = P2_LR[method]
    s = pair_diff(find(runs, f"lr{p2}"), find(runs, f"lr{p2}_r2"))
    edge = best in (GRID[method][0], GRID[method][-1])
    outward = (OUTWARD[method][0] if best == GRID[method][0] else OUTWARD[method][1]) if edge else None
    noise = second is not None and (s is None or gap < s)
    holds = holds_of(runs) + ([] if best else ["no scored LR in round 1"])
    # The suffixes used when round 1 is scored (replaced runs included), so that the recomputation after round 2
    # gives the same tag.
    used = [r for r in cell_runs if r["origin_round"] == 1]
    rows = []
    if best:
        rows.append((best, f"lr{best}_c", "centre"))
        if edge:
            rows.append((outward, f"lr{outward}", "edge"))
        if noise:
            rows.append((second, noise_tag(second, used), "noise"))
    report = [dict(run_id=r["run_id"], tag=r["tag"], note=r["class_note"]) for r in (find(runs, f"lr{p2}"),
                                                                                       find(runs, f"lr{p2}_r2"))
              if r is not None and r["class"] == "unstable"]
    return dict(scores=sc, best=best, second=second, gap=gap, s=s, s_label="same job, P2 LR",
                triggers=dict(edge=edge, noise=noise), outward=outward,
                flags=["single_scored_lr"] if best and not second else [], holds=holds, rows=rows,
                report_before_round2=report)


def round2_cell(method, cell_runs, r1):
    """Step 6 (with P3-C5) on all runs of both rounds; s_c and the gap_lt_s_c flags (5.3-8, 6a-e)."""
    runs = [r for r in cell_runs if not r["replaced_by"]]
    sc = scores(runs)
    order = ranked(sc)
    centre, second = (order + [None, None])[:2]
    gap = sc[second] - sc[centre] if second else None
    flags = []
    if centre and centre in OUTWARD[method]:
        flags.append("edge")
    if r1["outward"] and any(r["class"] == "unstable" for r in runs if r["lr"] == r1["outward"]):
        flags.append("bounded_by_instability")
    if r1["triggers"]["noise"]:
        flags.append("noisy")
    if centre and not second:
        flags.append("single_scored_lr")
    if centre and centre != r1["best"]:
        flags.append("centre_moved")
    x = r1["best"]
    s_c = s_c_r2 = None
    if x:
        c = find(runs, f"lr{x}_c")
        s_c = pair_diff(find(runs, f"lr{x}"), c)
        if x == P2_LR[method]:
            s_c_r2 = pair_diff(find(runs, f"lr{x}_r2"), c)
    lt = lambda v: None if gap is None or v is None else gap < v
    holds = holds_of(runs) + ([] if centre else ["no scored LR after round 2 (criterion 3)"])
    return dict(scores=sc, centre=centre, second=second, gap=gap, flags=flags, s_c=s_c,
                s_c_label="cross-job, saves on the centre run", s_c_r2=s_c_r2,
                s_c_r2_label="cross-job, saves on the centre run (P2-LR repeat against the centre run)",
                gap_lt_s_c=lt(s_c), gap_lt_s_c_r2=lt(s_c_r2), holds=holds)


def interpolated(centres):
    """5.3-7: B = 64 and 1024 as the geometric means of the neighbouring centres, B = 2048 log-linear (README)."""
    out = {}
    for m in METHODS:
        c = {b: float(centres[(m, b)]) if centres.get((m, b)) else None for b in BATCHES}
        ok = lambda *bs: all(c[b] is not None for b in bs)
        out[m] = {"64": math.sqrt(c[16] * c[256]) if ok(16, 256) else None,
                  "1024": math.sqrt(c[256] * c[4096]) if ok(256, 4096) else None,
                  "2048": c[256] ** 0.25 * c[4096] ** 0.75 if ok(256, 4096) else None}
    return out


def tsv_rows(cells, hz):
    """The round-2 rows in the order method, B, centre / edge / noise; est and cap the warm values of spec 3-1
    sec. 3.2, the cold ones for the first row of each method."""
    rows, seen = [], set()
    for m in METHODS:
        for b in BATCHES:
            est_cold, est_warm, cap_cold, cap_warm = EST_CAP_README[(m, b)]
            for lr, tag, reason in cells[(m, b)]["round1"]["rows"]:
                cold = m not in seen
                seen.add(m)
                rows.append((m, str(b), lr, tag, str(hz[b][2] if reason == "centre" else 0),
                             est_cold if cold else est_warm, cap_cold if cold else cap_warm, reason))
    return rows


def tsv_text(round1_commit, commit, rows):
    return "".join([f"# round1_commit {round1_commit}\n", f"# written_by p3_check.py {commit}\n"]
                   + ["\t".join(r) + "\n" for r in rows])


# ----------------------------------------------------------------------------- code check and recorded values

def code_check(repo, commits):
    """6a-c: {commit: True if scripts/ and third_party/ equal those of f54abb7}. A value that is not a commit (a
    -dirty tree) counts as a difference; a git error is no verdict."""
    out = {}
    for c in commits:
        if not re.fullmatch(r"[0-9a-f]{40}", str(c)):
            out[c] = False
            continue
        cmd = ["git", "-C", str(repo), "--no-optional-locks", "diff", "--quiet", CODE_BASE, c, "--", "scripts",
               "third_party"]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode not in (0, 1):
            raise ScriptError(f"{' '.join(cmd)}: exit {res.returncode}: {res.stderr.strip()}")
        out[c] = res.returncode == 0
    return out


def vs_p2(p2, runs):
    """5.4: tokens/s and peak reserved memory of every run with a ledger against P2 at the same method and B."""
    ref = {(r["method"], r["batch"]): r["recorded"] for r in p2["runs"] if r["tag"] in (None, "r1")}
    out = []
    for r in runs:
        if r["ledger"] is None:
            continue
        tp, p = r["ledger"].get("throughput") or {}, ref.get((r["method"], r["batch"]), {})
        row = dict(run_id=r["run_id"], method=r["method"], batch=r["batch"], tag=r["tag"],
                   memory_growth_judged=r["batch"] in (256, 4096))
        for k in ("tokens_per_s", "peak_vram_reserved_gb"):
            a, b = tp.get(k), p.get(k)
            row.update({k: a, f"{k}_p2": b, f"{k}_diff": None if a is None or b is None else a - b})
        out.append(row)
    return dict(label="a check against P2 (220-step runs), not a like-for-like measurement: at B = 4096 every P3 "
                      "update is a moment point; memory growth is judged at B = 256 and 4096 only (P3-C8)", runs=out)


def env_comparison(p2, p2_dir, runs):
    """6a-d: the ledger env of the P3 runs against the P2 ledgers (the Mac copy, each checked against the sha256 in
    p2_verdict.json). Recorded only; a missing directory or a hash mismatch is recorded as not compared."""
    sha = (p2.get("inputs") or {}).get("sha256") or {}
    p2_env = {}
    for r in p2["runs"]:
        path = Path(p2_dir) / f"{r['run_id']}.json"
        if not path.is_file():
            return dict(status="not compared", reason=f"{path} missing")
        if PC.sha256_file(path) != sha.get(f"ledger/{r['run_id']}.json"):
            return dict(status="not compared", reason=f"{path}: sha256 differs from p2_verdict.json")
        p2_env[r["run_id"]] = json.loads(path.read_text()).get("env") or {}
    p3_env = [r["ledger"].get("env") or {} for r in runs if r["ledger"]]
    values = lambda envs, k: [json.loads(v) for v in sorted({json.dumps(e.get(k)) for e in envs})]
    software = {k: dict(p2=values(p2_env.values(), k), p3=values(p3_env, k)) for k in SOFTWARE_ENV}
    return dict(status="compared", p2_ledgers=len(p2_env), software=software,
                differences=[k for k, v in software.items() if v["p2"] != v["p3"]],
                node={k: dict(p2=values(p2_env.values(), k), p3=values(p3_env, k)) for k in NODE_ENV})


def grad_norm_quantiles(inp, run):
    """5.4: quantiles 0.5, 0.9, 0.99, 0.999 and the max of the pre-clip gradient norms after the warmup (step > 20)."""
    rel = f"ckpt/{run['run_id']}/grad_norms.npy"
    path = inp.get(rel)
    if path is None:
        return dict(run_id=run["run_id"], note=f"{rel} missing", values=None)
    norms = np.load(path)
    first = run["ledger"].get("grad_norms_first_step") or 1
    after = norms[max(0, WARMUP + 1 - first):]
    if not len(after):
        return dict(run_id=run["run_id"], note="no step after the warmup", values=None)
    q = np.quantile(after.astype(np.float64), QUANTILES)
    return dict(run_id=run["run_id"], method=run["method"], batch=run["batch"], tag=run["tag"], role=role(run),
                steps=int(len(after)), values=dict(zip(("q0.5", "q0.9", "q0.99", "q0.999"), map(float, q)),
                                                   max=float(after.max())))


def su(sacct, jobs):
    """SU per job from sacct (elapsed x 2 on H100), and the totals of round 1, round 2 and the reruns (6a-i)."""
    per = PC.su_per_job(sacct, [(j["job"], j["job"]) for j in jobs])
    rows = [dict(per[j["job"]], name=j["name"], kind=j["kind"]) for j in jobs]
    total = lambda kind: (lambda v: None if None in v else math.fsum(v))([r["su"] for r in rows if r["kind"] == kind])
    return dict(jobs=rows, round1_su=total("r1"), round1_caps_su=ROUND1_CAPS_SU, round2_su=total("r2"),
                round2_limit_su=ROUND2_LIMIT_SU, rerun_su=total("rerun"))


# ----------------------------------------------------------------------------- figures

ROLE_STYLE = {"round-1 run": "-", "round-2 centre run": "--", "repeat": ":", "round-2 edge run": "-."}
LOSS = "(cross-entropy, nats/token)"


def ranges(ids):
    ids = sorted(int(i) for i in ids)
    out, start = [], None
    for i, v in enumerate(ids):
        if start is None:
            start = v
        if i + 1 == len(ids) or ids[i + 1] != v + 1:
            out.append(str(start) if start == v else f"{start}-{v}")
            start = None
    return ", ".join(out)


def finish(fig, title, subtitle, meta, source):
    """Title, subtitle and the source line (spec 1-4 sec. 3.1-4), on two lines when long (6a-i)."""
    fig.suptitle(f"{title}\n{subtitle}", fontsize=12, color=PF.INK)
    parts = [f"exp01 P3, {k} jobs {ranges(v)}" if i == 0 else f"{k} jobs {ranges(v)}"
             for i, (k, v) in enumerate((k, v) for k, v in meta["jobs"].items() if v)]
    parts += [f"run commits {' / '.join(c[:7] for c in meta['run_commits'])}", f"analysis commit {meta['commit'][:7]}",
              source]
    text = ", ".join(parts)
    height = fig.get_figheight()
    if len(text) > 150:
        cut = text.rfind(", ", 0, 150)
        text = text[:cut + 1] + "\n" + text[cut + 2:]
        fig.get_layout_engine().set(rect=(0, 0.5 / height, 1, 1 - 0.5 / height))
    fig.text(0.01, 0.08 / height, text, fontsize=8, color=PF.MUTED, ha="left", va="bottom")


def panels(n=3, height=6.4):
    return PF.new_figure(15, height, 1, n)


def legend(ax, ncol=2):
    """Below the panel, so that it never covers data (one legend per panel, spec 1-4 sec. 3.1-3)."""
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=7, ncol=ncol, loc="upper center", bbox_to_anchor=(0.5, -0.14))


def centre_runs(res, m, b):
    """The valid runs at the final centre LR of a cell (6a-f: every one is drawn)."""
    c = res["cells"][f"{m} B{b}"]
    centre = (c.get("round2") or {}).get("centre")
    return [r for r in res["runs"] if (r["method"], r["batch"], r["lr"]) == (m, b, centre) and r["class"] == "valid"
            and not r["replaced_by"]]


def fig1(res, meta):
    fig, axes = panels()
    rows = []
    for ax, b in zip(axes, BATCHES):
        top = blended_transform_factory(ax.transData, ax.transAxes)
        for m in METHODS:
            s = PF.METHOD_STYLE[m]
            p2 = float(P2_LR[m])
            cell = res["cells"][f"{m} B{b}"]
            final = cell.get("round2") or cell["round1"]
            runs = [r for r in res["runs"] if (r["method"], r["batch"]) == (m, b) and not r["replaced_by"]
                    and (res["round"] == 2 or r["origin_round"] == 1)]
            pts = sorted((float(lr) / p2, v) for lr, v in final["scores"].items() if v is not None)
            ax.plot([x for x, _ in pts], [v for _, v in pts], linewidth=PF.LW, markersize=PF.MS, label=NAME[m], **s)
            valid = [r for r in runs if r["class"] == "valid"]
            ax.plot([float(r["lr"]) / p2 for r in valid], [r["final_loss"] for r in valid], linestyle="none",
                    marker=s["marker"], markersize=4, color=s["color"], alpha=0.6)
            unstable = [float(r["lr"]) / p2 for r in runs if r["class"] == "unstable"]
            ax.plot(unstable, [0.97] * len(unstable), linestyle="none", marker="x", markersize=PF.MS, color=s["color"],
                    transform=top)
            centre = final.get("centre")
            if centre and final["scores"].get(centre) is not None:
                ax.plot([float(centre) / p2], [final["scores"][centre]], linestyle="none", marker="o", markersize=16,
                        markerfacecolor="none", markeredgecolor=s["color"], markeredgewidth=1.5)
            rows += [[m, b, r["lr"], float(r["lr"]) / p2, r["tag"], r["round"], r["class"], r["final_loss"],
                      final["scores"].get(r["lr"]), r["lr"] == centre] for r in runs]
        ax.plot([], [], linestyle="none", marker="x", color=PF.MUTED, label="unstable run (at the top edge)")
        if res["round"] == 2:
            ax.plot([], [], linestyle="none", marker="o", markersize=12, markerfacecolor="none",
                    markeredgecolor=PF.MUTED, label="centre LR")
        ax.set_xscale("log")
        PF.style(ax, f"B = {b}", "LR / P2 LR (log scale)", f"final whole-dev loss, fp32 {LOSS}")
        legend(ax)
    which = "rounds 1 and 2; centre circled" if res["round"] == 2 else "round 1"
    finish(fig, "P3: final 1x development loss against the LR",
           f"{which}; line: score (mean of the valid runs per LR), small marks: single runs; P2 LR: AdamW 1e-3, "
           "SOAP 3e-3, Muon 0.02, KL-SOAP 3e-3", meta, "ledger final_val_loss_full_fp32")
    header = ["method", "B", "lr", "lr_over_p2_lr", "tag", "round", "class", "final_loss", "score", "centre_lr"]
    return fig, header, rows


def fig2(res, meta, inp):
    fig, axes = panels()
    rows = []
    for ax, b in zip(axes, BATCHES):
        S, K, _ = res["horizon"][str(b)]
        for m in METHODS:
            s = PF.METHOD_STYLE[m]
            for r in centre_runs(res, m, b):
                curve = [e for e in inp.jsonl(f"ckpt/{r['run_id']}/eval_curve.jsonl") or [] if e.get("kind") == "point"]
                xs, ys = [e["tokens"] for e in curve], [e.get("val/loss") for e in curve]
                ax.plot(xs, ys, color=s["color"], marker=s["marker"], linestyle=ROLE_STYLE[role(r)],
                        linewidth=PF.LW, markersize=PF.MS, markevery=max(1, len(xs) // 8))
                rows += [[m, b, r["run_id"], r["tag"], e["step"], e["tokens"], e.get("val/loss")] for e in curve]
        ax.axvline((S - K) * b * L, color=PF.MUTED, linewidth=1, linestyle=(0, (1, 3)))
        for m in METHODS:
            ax.plot([], [], color=PF.METHOD_STYLE[m]["color"], marker=PF.METHOD_STYLE[m]["marker"], label=NAME[m])
        for name, ls in ROLE_STYLE.items():
            ax.plot([], [], color=PF.MUTED, linestyle=ls, label=name)
        ax.plot([], [], color=PF.MUTED, linewidth=1, linestyle=(0, (1, 3)), label="decay start (S - K)")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1e6:g}"))
        PF.style(ax, f"B = {b}", "tokens (millions)", f"validation loss, 256 sequences, bf16 {LOSS}")
        legend(ax, ncol=3)
    finish(fig, "P3: development curves at the centre LR", "every valid run at the final centre LR; point "
           "evaluations at the 200 token points", meta, "eval_curve.jsonl kind point")
    return fig, ["method", "B", "run_id", "tag", "step", "tokens", "val_loss"], rows


def fig3(res, meta):
    fig, axes = panels(height=5.0)
    labels = ["median", "q0.9", "q0.99", "q0.999", "max"]
    rows = []
    for ax, b in zip(axes, BATCHES):
        for q in res["recorded"]["grad_norm_quantiles"]:
            if q.get("batch") != b or q["values"] is None:
                continue
            s = PF.METHOD_STYLE[q["method"]]
            ys = [q["values"][k] for k in ("q0.5", "q0.9", "q0.99", "q0.999", "max")]
            ax.plot(range(5), ys, color=s["color"], marker=s["marker"], linestyle=ROLE_STYLE[q["role"]],
                    linewidth=PF.LW, markersize=PF.MS)
            rows.append([q["method"], b, q["run_id"], q["tag"], q["steps"], *ys])
        for m in METHODS:
            ax.plot([], [], color=PF.METHOD_STYLE[m]["color"], marker=PF.METHOD_STYLE[m]["marker"], label=NAME[m])
        for name, ls in ROLE_STYLE.items():
            ax.plot([], [], color=PF.MUTED, linestyle=ls, label=name)
        ax.set_xticks(range(5))
        ax.set_xticklabels(labels)
        ax.set_yscale("log")
        ax.yaxis.set_minor_formatter(NullFormatter())
        PF.style(ax, f"B = {b}", "statistic over the steps after the warmup (steps > 20)",
                 "pre-clip gradient norm (log scale)")
        legend(ax, ncol=3)
    finish(fig, "P3: pre-clip gradient norms at the centre LR", "every valid run at the final centre LR; runs "
           "unclipped (--clip-norm inf)", meta, "grad_norms.npy")
    return fig, ["method", "B", "run_id", "tag", "steps", *labels], rows


def fig4(res, meta, p2):
    fig, (ax,) = PF.new_figure(9, 6.8)
    rows = []
    ref = {(r["method"], r["batch"]): r["recorded"]["peak_vram_reserved_gb"] for r in p2["runs"]
           if r["tag"] in (None, "r1")}
    for m in METHODS:
        s = PF.METHOD_STYLE[m]
        by_role = collections.defaultdict(list)
        for b in BATCHES:
            for r in centre_runs(res, m, b):
                v = r["peak_vram_reserved_gb"]
                by_role[role(r)].append((b, v))
                rows.append([m, b, r["run_id"], r["tag"], v, "P3"])
        for name, pts in by_role.items():
            ax.plot([b for b, _ in pts], [v for _, v in pts], color=s["color"], marker=s["marker"],
                    linestyle=ROLE_STYLE[name], linewidth=PF.LW, markersize=PF.MS)
        pts = [(b, ref[(m, b)]) for b in BATCHES if ref.get((m, b)) is not None]
        ax.plot([b for b, _ in pts], [v for _, v in pts], linestyle="none", marker=s["marker"], markersize=PF.MS + 2,
                markerfacecolor="none", markeredgecolor=s["color"], markeredgewidth=1.4)
        rows += [[m, b, "", "", v, "P2 (reference value: 220-step runs)"] for b, v in pts]
        ax.plot([], [], color=s["color"], marker=s["marker"], label=NAME[m])
    for name, ls in ROLE_STYLE.items():
        ax.plot([], [], color=PF.MUTED, linestyle=ls, label=name)
    ax.plot([], [], linestyle="none", marker="o", markerfacecolor="none", markeredgecolor=PF.MUTED,
            label="P2 (reference values: 220-step runs)")
    ax.axhline(VRAM_LIMIT_GIB, color=PF.INK, linewidth=1, linestyle="--", label="70 GiB (criterion 2)")
    ax.set_xscale("log", base=2)
    ax.set_xticks(BATCHES)
    ax.set_xticklabels([str(b) for b in BATCHES])
    ax.minorticks_off()
    ax.set_ylim(0, 80)
    PF.style(ax, "peak reserved GPU memory of the runs at the centre LR", "global batch B (sequences; log2 scale)",
             "peak reserved memory (GiB)")
    legend(ax, ncol=3)
    finish(fig, "P3: peak GPU memory at the centre LR", "filled: P3 runs (final evaluation included); hollow: P2",
           meta, "ledger throughput.peak_vram_reserved_gb")
    return fig, ["method", "B", "run_id", "tag", "peak_vram_reserved_gb", "source"], rows


def figure_names(round_, out):
    stem = Path(out).stem
    suffix = stem[3:] if stem.startswith("p3_") else stem
    return [f"{name}_{suffix}" for name in FIGURES[round_]]


def make_figures(res, meta, names, inp, p2):
    """{file name: (figure, CSV header, CSV rows)}: figure 1 after round 1, figures 1-4 after round 2."""
    makers = [lambda: fig1(res, meta), lambda: fig2(res, meta, inp), lambda: fig3(res, meta),
              lambda: fig4(res, meta, p2)]
    return {name: make() for name, make in zip(names, makers)}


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
        report.append(dict(figure=name, png=str(fig_dir / f"{name}.png"), csv=str(fig_dir / f"{name}.csv"),
                           rows=len(rows), text_problems=problems))
    return report


# ----------------------------------------------------------------------------- output

def run_record(r):
    led = r["ledger"] or {}
    tp = led.get("throughput") or {}
    return dict(run_id=r["run_id"], job=r["job"], round=r["round"], origin_round=r["origin_round"], n=r["n"],
                method=r["method"], batch=r["batch"], lr=r["lr"], tag=r["tag"], reason=r["reason"],
                status=led.get("status"), **{"class": r["class"]}, class_note=r["class_note"],
                user_class=r["user_class"], failure_reason=led.get("failure_reason"), final_loss=r["final_loss"],
                protocol_revision=led.get("protocol_revision"), steps_done=tp.get("steps_done"),
                peak_vram_reserved_gb=tp.get("peak_vram_reserved_gb"), replaced_by=r["replaced_by"],
                replaces=r["replaces"], criteria=r["criteria"])


def overall(res):
    fails = list(res["failed_criteria"])
    if res["round1_commit_problem"]:
        fails.append(res["round1_commit_problem"])
    fails += [f"code check: {c} differs from f54abb7 in scripts/ or third_party/" for c, same in
              res["code_check"]["commits"].items() if not same]
    holds = [f"{k}: {h}" for k, c in res["cells"].items() for h in c["holds"]]
    if fails:
        verdict = "FAIL"
    elif holds:
        verdict = "HOLD"
    else:
        verdict = "OK" if res["round"] == 1 else "COMPLETE"
    if verdict == "OK":
        line = f"P3 round 1: round-2 run list written ({len(res['round2_rows'])} rows)"
    else:
        detail = "; ".join(fails if verdict == "FAIL" else holds)
        line = f"P3: {verdict}" + (f" ({detail})" if detail else "")
    return dict(verdict=verdict, line=line, failed=fails, holds=holds)


def report(res):
    fmt = PC.fmt
    out = [f"P3 check, round {res['round']}: analysis commit {res['commit']}, input {res['inputs']['in_dir']}",
           f"round-1 commit {fmt(res['round1_commit'])}; code check against f54abb7: "
           + ", ".join(f"{c[:12]} {'same' if s else 'DIFFERENT'}" for c, s in res["code_check"]["commits"].items()),
           ""]
    for key, c in res["cells"].items():
        final = c.get("round2") or c["round1"]
        out.append(key)
        out.append(PC.table(["LR", "tag", "round", "class", "final loss", "score"],
                            [[r["lr"], r["tag"] + (" (replaced)" if r["replaced_by"] else ""), r["round"],
                              r["class"], r["final_loss"], final["scores"].get(r["lr"])]
                             for r in c["runs"]]))
        r1 = c["round1"]
        out.append(f"  round 1: best {fmt(r1['best'])}, second {fmt(r1['second'])}, gap {fmt(r1['gap'])}, "
                   f"s {fmt(r1['s'])}; edge {r1['triggers']['edge']}, noise {r1['triggers']['noise']}; flags "
                   f"{', '.join(r1['flags']) or '-'}; round-2 rows {', '.join(t for _, t, _ in r1['rows']) or '-'}")
        if "round2" in c:
            r2 = c["round2"]
            out.append(f"  round 2: centre {fmt(r2['centre'])}, second {fmt(r2['second'])}, gap {fmt(r2['gap'])}, "
                       f"s_c {fmt(r2['s_c'])}, s_c_r2 {fmt(r2['s_c_r2'])}; flags {', '.join(r2['flags']) or '-'}; "
                       f"gap_lt_s_c {fmt(r2['gap_lt_s_c'])}, gap_lt_s_c_r2 {fmt(r2['gap_lt_s_c_r2'])}")
        for h in c["holds"]:
            out.append(f"  HOLD: {h}")
    out.append("")
    failed_runs = [r for r in res["runs"] if r["status"] == "failed"]
    if failed_runs:
        out.append("failed runs (class from the user-classes file; incomplete until classed):")
        out += [f"  {r['run_id']}: {r['class']} ({r['class_note']}); {r['failure_reason']}" for r in failed_runs]
    report_first = [x for c in res["cells"].values() for x in c["round1"]["report_before_round2"]]
    if report_first:
        out.append("report before round 2 (NaN/Inf or unstable at the P2 LR): "
                   + ", ".join(x["run_id"] for x in report_first))
    if res["round"] == 2:
        out.append("interpolated centres: " + "; ".join(
            f"{m} " + ", ".join(f"B{b} {fmt(v)}" for b, v in d.items()) for m, d in res["interpolated"].items()))
    s = res["recorded"]["su"]
    out.append(f"SU (sacct, elapsed x 2): round 1 {fmt(s['round1_su'])} (caps {s['round1_caps_su']:g}), round 2 "
               f"{fmt(s['round2_su'])} (limit {s['round2_limit_su']:g}), reruns {fmt(s['rerun_su'])}")
    env = res["recorded"]["env"]
    out.append(f"env against P2: {env['status']}" + (f", differences {env['differences'] or 'none'}"
                                                    if env["status"] == "compared" else f" ({env['reason']})"))
    for f in res["figures"]:
        if f["text_problems"]:
            out.append(f"figure {f['figure']}: layout problems: {'; '.join(f['text_problems'])}")
    out += ["", res["overall"]["line"]]
    return "\n".join(out)


def main(argv=None):
    p = PC.Parser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--round", type=int, choices=(1, 2), required=True)
    p.add_argument("--jobs", nargs="+", type=int, required=True, help="every P3 job so far (round 1, 2 and reruns)")
    p.add_argument("--commit", required=True, help="full hash of the commit of this analysis (recorded only)")
    p.add_argument("--in-dir", default=str(REPO / "logs" / "exp01_P3"))
    p.add_argument("--out", default=None, help="default results/p3_round1.json or results/p3_verdict.json")
    p.add_argument("--fig-dir", default=str(REPO / "experiments" / "exp01_pilot" / "figures"))
    p.add_argument("--p2-verdict", default=str(REPO / "experiments" / "exp01_pilot" / "results" / "p2_verdict.json"))
    p.add_argument("--p2-ledger-dir", default=str(REPO / "logs" / "exp01_P2" / "ledger"),
                   help="the Mac copy of the P2 ledgers, for the env comparison only (6a-d)")
    p.add_argument("--user-classes", default=str(REPO / "experiments" / "exp01_pilot" / "p3_user_classes.tsv"))
    p.add_argument("--repo", default=str(REPO), help="the repository whose git the code check uses (6a-c)")
    args = p.parse_args(argv)
    if not re.fullmatch(r"[0-9a-f]{40}", args.commit):
        p.error("--commit must be the full 40-character hash")
    out = Path(args.out or REPO / "experiments" / "exp01_pilot" / "results"
               / ("p3_round1.json" if args.round == 1 else "p3_verdict.json"))
    fig_dir, names = Path(args.fig_dir), figure_names(args.round, out)
    existing = [str(x) for x in [out, *(fig_dir / f"{n}.{e}" for n in names for e in ("png", "csv"))]
                + ([TSV] if args.round == 1 else []) if Path(x).exists()]
    if existing:
        p.error(f"never overwritten, exist: {', '.join(existing)}")
    if not Path(args.in_dir).is_dir():
        p.error(f"--in-dir {args.in_dir} is not a directory")

    hz = horizon()
    p2_path = Path(args.p2_verdict)
    p2 = json.loads(p2_path.read_text())
    est = estimates(p2, hz)
    inp = PC.Inputs(args.in_dir)
    sacct = PC.read_sacct(inp)
    jobs = read_jobs(sacct, [str(j) for j in args.jobs], args.round)
    for j in jobs:
        read_log(inp, j)
    by_job = {j["job"]: j for j in jobs}
    tsv = read_tsv(TSV) if args.round == 2 else None
    runs = expected_runs(jobs, read_ledgers(inp, by_job), tsv["rows"] if tsv else None)
    user_path = Path(args.user_classes)
    user_classes = read_user_classes(user_path)
    for r in runs:
        if r["ledger"] is not None:
            check_ledger(r, hz)
        r["class"], r["class_note"] = classify(r, user_classes)
        r["final_loss"] = (r["ledger"] or {}).get("final_val_loss_full_fp32") if r["class"] == "valid" else None
    for rid in user_classes:
        if not any(r["run_id"] == rid and (r["ledger"] or {}).get("status") == "failed" for r in runs):
            raise ScriptError(f"{user_path}: {rid} is not a failed P3 run (P3-C4)")
    apply_reruns(runs)
    files = read_ckpt_stat(inp)
    for r in runs:
        r["criteria"] = criteria(r, by_job, files, hz)

    # 6a-b: the round-1 commit is the commit of the 12 round-1 jobs, from their logs.
    r1_commits = sorted({j["log_commit"] for j in jobs if j["kind"] == "r1" and j["log_commit"]})
    round1_commit = r1_commits[0] if len(r1_commits) == 1 else None
    problem = (f"the round-1 jobs ran at different commits: {r1_commits}" if len(r1_commits) > 1 else
               None if round1_commit else "no round-1 commit in the round-1 job logs")
    if tsv and tsv["round1_commit"] != round1_commit:
        raise ScriptError(f"{TSV}: round1_commit {tsv['round1_commit']} is not the round-1 jobs' {round1_commit}")
    effective = [r for r in runs if not r["replaced_by"]]
    commits = sorted({r["ledger"].get("protocol_revision") for r in effective if r["ledger"]} - {None},
                     key=str)
    checked = code_check(args.repo, commits)

    cells = {}
    for m in METHODS:
        for b in BATCHES:
            cell_runs = [r for r in runs if (r["method"], r["batch"]) == (m, b)]
            r1 = round1_cell(m, cell_runs)
            cell = dict(method=m, batch=b, round1=r1, holds=r1["holds"])
            if args.round == 2:
                cell["round2"] = round2_cell(m, cell_runs, r1)
                cell["holds"] = cell["round2"]["holds"]
            cells[(m, b)] = cell
    rows = tsv_rows(cells, hz)
    if tsv and [tuple(r) for r in tsv["rows"]] != rows:
        raise ScriptError(f"{TSV}: the committed rows differ from the rows recomputed from the round-1 data")
    centres = {k: (c.get("round2") or {}).get("centre") for k, c in cells.items()}

    res = dict(script="experiments/exp01_pilot/p3_check.py", spec="specs/exp01/3-1_p3_jobs_and_check.md",
               checked_at=T.iso_time(time.time()), round=args.round, commit=args.commit,
               jobs=[{k: v for k, v in j.items() if k != "exits"} for j in jobs],
               horizon={str(b): v for b, v in hz.items()}, estimates={f"{m} B{b}": v for (m, b), v in est.items()},
               round1_commit=round1_commit, round1_commit_problem=problem,
               code_check=dict(base=CODE_BASE, commits=checked),
               runs=[run_record(r) for r in runs])
    res["failed_criteria"] = [c["id"] for r in effective if r["class"] != "incomplete" for c in r["criteria"]
                              if c["verdict"] == FAIL]
    res["criteria_summary"] = {f"criterion {i}": dict(
        judged=len(effective), passed=sum(r["criteria"][i - 1]["verdict"] == PASS for r in effective),
        failed=[r["criteria"][i - 1]["id"] for r in effective if r["criteria"][i - 1]["verdict"] == FAIL])
        for i in (1, 2)}
    by_id = {id(r): rec for r, rec in zip(runs, res["runs"])}
    res["cells"] = {}
    for (m, b), c in cells.items():
        cell_runs = [by_id[id(r)] for r in runs if (r["method"], r["batch"]) == (m, b)]
        res["cells"][f"{m} B{b}"] = dict(c, runs=cell_runs)
    if args.round == 2:
        res["criteria_summary"]["criterion 3"] = dict(cells_without_centre=[f"{m} B{b}" for (m, b), v in
                                                                            centres.items() if not v])
        res["interpolated"] = interpolated(centres)
        res["tsv"] = dict(path=str(TSV), sha256=PC.sha256_file(TSV), header=tsv["header"], rows_equal_recomputed=True)
    res["round2_rows"] = [dict(zip(TSV_COLUMNS, r)) for r in rows]
    res["recorded"] = dict(
        vs_p2=vs_p2(p2, effective), env=env_comparison(p2, args.p2_ledger_dir, effective),
        klsoap_clamp_fraction_mean=[dict(run_id=r["run_id"], batch=r["batch"], lr=r["lr"], tag=r["tag"],
                                         value=r["ledger"].get("klsoap_clamp_fraction_mean"))
                                    for r in effective if r["method"] == "klsoap" and r["ledger"]],
        grad_norm_quantiles=[grad_norm_quantiles(inp, r) for k in cells for r in effective
                             if args.round == 2 and centres[k] and r["class"] == "valid"
                             and (r["method"], r["batch"], r["lr"]) == (*k, centres[k])],
        su=su(sacct, jobs))
    res["overall"] = o = overall(res)
    meta = dict(commit=args.commit, run_commits=commits,
                jobs={k: [j["job"] for j in jobs if j["kind"] == kind]
                      for k, kind in (("round-1", "r1"), ("round-2", "r2"), ("rerun", "rerun"))})
    res["figures"] = write_figures(make_figures(res, meta, names, inp, p2), fig_dir)
    res["inputs"] = dict(in_dir=str(Path(args.in_dir).resolve()), sha256=inp.sha256,
                         p2_verdict=dict(path=str(p2_path), sha256=PC.sha256_file(p2_path)),
                         user_classes=dict(path=str(user_path), sha256=PC.sha256_file(user_path)
                                           if user_path.is_file() else None))

    found = []
    clean = T.finite_or_null(res, "", found)  # strict JSON, as the ledger (spec 0-4 sec. 3.2.6)
    clean["nonfinite_fields"] = found
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(clean, indent=2, allow_nan=False) + "\n")
    written = args.round == 1 and o["verdict"] == "OK"
    if written:
        TSV.write_text(tsv_text(round1_commit, args.commit, rows))
    print(report(res))
    print(f"result written to {out}" + (f"; round-2 run list written to {TSV}" if written else ""))
    return EXIT[o["verdict"]]


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:  # no verdict: keep the exit codes 0-2 for verdicts
        traceback.print_exc()
        sys.exit(3)
