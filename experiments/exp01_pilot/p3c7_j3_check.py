"""P3-C7 job 3 (P3C7-C2) analysis (spec 3-18 sec. 3.5, with the implementation-plan review of 2026-10-22; README "P3-C7
job 3 (P3C7-C2): where the KL-SOAP resume difference arises: setup"): applies the README section's validity conditions
and readings to SHA-256 checked copies of jobs 1 and 3. It adds, drops or loosens no rule. Run on the Mac; it does not
read W&B.

  python p3c7_j3_check.py <job 1 id> <job 3 id> --commit <hash>     results/p3c7_job3.json

Inputs (--in-dir, default logs/exp01_P3C7): job 3's copy j<job 3 id>/, whose MANIFEST.sha256 and absent.txt must list
exactly the files of p3c7_j3_runs.files (a missing file is a copy error, as in p3c7_check.py), and job 1's copy
j<job 1 id>/, read and checked as `p3c7_check.py 1` reads it (p3c7_check.read_jobdata).

Checked against the run list (else no verdict): job 3's sacct row; the log's commit line, its cmd lines (against the
commands p3c7_j3_runs.train_argv builds from p3c7_runs.PROJECT, never against the logged line) and run lines; the
ledgers (run_id, settings, commit, job); the compare JSON (job ids, PROJECT, the commit, $SLURM_JOB_ID, the files, one
'compare exit' line: 0 with a valid JSON, or 3 with a JSON that gives no verdict, which is a validity failure; none only
in a job cut by Slurm); the code at the job's commit (scripts/ and third_party/ equal to f54abb7; p3c7_runs.py,
p3c7_compare.py and p3c7_check.py equal to 5aa8058).
Read from the log, before the first cmd line: the line 'checks passed: ...'; the printed environment ('environ begin',
'environ NAME=VALUE', 'environ end'); the lines 'env default: automatic_dynamic_shapes True' and 'env S:
automatic_dynamic_shapes False'. Between each run's cmd line and its run line: the lines containing 'torch._dynamo hit
config.', each with the function named after 'function:' on the next line (torch's log prefix stands before it).

Validity (README "Validity"; a part whose condition fails is not read, and the failure is reported):
- All parts: every run of the part complete (ledger status complete, the job not cut by Slurm, no file absent) and
  without a determinism error (in failure_reason or final_eval_error); the 'checks passed' line; the comparison valid:
  the C0 self-test run and passed, every file's saved arguments as the run list, C1 equal to job 1's KL-SOAP R3-R1 pair.
- Y: C3 and C4 equal; Y1 against job 1's R1 on gradient norms 1-375 and on the 18 point evaluations 21-368, which both
  runs must hold; Y3 against Y1 on gradient norms 376-381; neither TORCH_COMPILE_JOB_ID nor TORCH_COMPILE_STICKY_PGO_KEY
  in the printed environment.
- S: the two env lines; no 'torch._dynamo hit config.' line in S1 or S3 (the function is recorded; the user decides
  whether S is repeated); the environment condition of Y. The variable on both S command lines is part of the run list.
Readings (README "Criteria and readings"):
- Z: C2 values and layout, three readings. Z runs no update, so its ledger has null or zero speed fields and a null
  clip_rate, its grad_norms.npy has shape (0,) and its eval_curve.jsonl only final_subset and final_dev_full_fp32 lines:
  expected, and not used.
- Y: P-Y1 on C5's full list, P-Y2 on C6's full list (spec 3-18 sec. 2 path rules; every differing item of kind value).
- S: S3 against S1 by job 1's criteria (p3c7_check.judge_pair on C7, the points 388 and 408, final_val_loss_full_fp32,
  the gradient norms 376-408, with sec. 10 Q-A (c) of spec 3-9 for a failed final evaluation).
- Combined line for P6, and `investigated`: true only when Z, Y and S have all been read (README "Purpose", decided
  15:07). Z values different stop whatever Y and S give; any other part not determined gives the not-determined line,
  which names every such part, and the user decides how P6 proceeds.
Records: C8 (S1 against job 1's R1) with the first differing gradient norm and the points; tokens/s of S1 and of R1;
elapsed and SU from sacct; cold start (import_s); the layout record of C2; the dynamo lines of every run.

Exit codes: 0 = results/p3c7_job3.json written, whatever the readings. 3 = not written: an argument error, a copy
error, an input that cannot be read, a job that has not ended, a run-list mismatch, an existing output, an unexpected
exception.
"""
import argparse
import json
import re
import shlex
import subprocess
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p1_check as PC  # noqa: E402  (also puts scripts/ on sys.path)
import p3_check as P3  # noqa: E402
import p4_check as P4  # noqa: E402
import p3c7_check as K  # noqa: E402
import p3c7_j3_compare as M  # noqa: E402
import p3c7_j3_runs as J  # noqa: E402

R = J.R
T = PC.T
REPO = PC.REPO
ScriptError = PC.ScriptError
code_check = P3.code_check
OUTPUT = "p3c7_job3.json"
CODE_5AA = "5aa8058"
CODE_FILES = tuple(f"experiments/exp01_pilot/{n}" for n in ("p3c7_runs.py", "p3c7_compare.py", "p3c7_check.py"))
TOKENS = R.B * R.L
HIT = "torch._dynamo hit config."  # torch 2.14.0 _dynamo/convert_frame.py 2009
CHECKS_LINE = re.compile(r"checks passed: .+")
ENVIRON_LINE = re.compile(r"environ ([A-Za-z_][A-Za-z0-9_]*)=(.*)")
ENV_LINE = re.compile(r"(env default|env S): (automatic_dynamic_shapes \S+|check failed.*)")
ENV_WANT = {"env default": "automatic_dynamic_shapes True", "env S": "automatic_dynamic_shapes False"}
JOB_ID_VARS = ("TORCH_COMPILE_JOB_ID", "TORCH_COMPILE_STICKY_PGO_KEY")
# Spec 3-18 sec. 2, as written: P-Y1 on C5's full list, P-Y2 on C6's.
P_Y1 = re.compile(r"^optimizer\.state\.[0-3]\.(GG|eigen_sqrt_inv)\.[0-9]+$")
P_Y2 = (re.compile(r"^optimizer\.state\.[0-3]\.(GG|eigen_sqrt_inv|Q)\.[0-9]+$"),
        re.compile(r"^optimizer\.state\.[0-3]\.exp_avg$"))
Q_PATH = re.compile(r"^optimizer\.state\.[0-3]\.Q\.[0-9]+$")
PARTS = dict(Z=("Z",), Y=("Y0", "Y1", "Y3"), S=("S1", "S3"))
Y1_R1_NORMS, Y1_R1_POINTS, Y3_Y1_NORMS = (1, 375), (21, 368), (376, 381)
STATES = ("equal", "different", "missing", "invalid_arguments")
# README "Criteria and readings", the readings as written there.
Z_READING = {
    (True, True): "values equal, layout equal: the state train.py loads from this checkpoint equals the saved state, in "
                  "values (model, full optimizer state, step, cursor, tokens_seen, torch and CUDA RNG) and in layout. "
                  "Then the KL-SOAP resume difference is not a state-restore mismatch of this checkpoint; by "
                  "elimination it comes from the computation in the resumed process (the code, the state and the data "
                  "cursor are the same)",
    (True, False): "values equal, layout different: the restore is exact in value but not in layout. This is not a "
                   "state-restore mismatch in the sense of protocol sec. 13.3, which concerns the values; it is "
                   "reported as a resume-path difference that can change the compiled kernels (guards include "
                   "strides). Job 3 does not separate it from the compile history; P6 decides",
    (False, None): "values different: a state-restore mismatch (protocol sec. 13.3). The sec. 9 cells that would "
                   "resume KL-SOAP checkpoints stop until it is fixed; Y and S are recorded and do not change this"}
Y_BOTH = ("both hold: consistent with ii-1: the difference first arises in update 376, in the preconditioner statistics "
          "of the first block's matrices, and reaches the basis at the refresh of 381 while the weights are still equal")
Y_REJECTED = ("ii-1 as stated is rejected: every differing item is reported, without a cap, and no mechanism is fitted "
              "afterwards")
S_READING = {
    "pass": "equal: at S1's checkpoint, with automatic dynamic shapes off, the resume is exact (one repeat). This is "
            "consistent with ii-1. S1's checkpoint is not R1's file: S1's history differs from R1's",
    "difference": "different: the difference does not need automatic dynamic shapes, or not only it; ii-1 is not "
                  "supported. The next check (all compilation off, (α)) needs its own pre-registration"}
COMBINED = {
    "z_different": "Z values different: stop (state-restore mismatch, protocol sec. 13.3); P6 decides (README "
                   "'Criteria')",
    "s_equal": "Z values equal and S equal: the restore is correct in value; with automatic dynamic shapes off, the "
               "resume was exact at S1's checkpoint. P6 chooses between KL-SOAP with automatic dynamic shapes off (its "
               "speed from S1) and comparisons only against runs resumed from the same checkpoint (R4 = R3)",
    "s_different": "Z values equal and S different: the restore is correct in value, and the difference is another "
                   "computation difference of the resumed process. P6 chooses between resumed controls and eager mode "
                   "(after (α))",
    "not_determined": "not determined ({parts}): the cause does not count as investigated; the user decides how P6 "
                      "proceeds (README 'Purpose')"}
LAYOUT_NOTE = "; the Z layout differs (a resume-path difference, named in P6's input)"


# ----------------------------------------------------------------------------- copies and the job log

class J3Copy(K.Copy):
    """Job 3's copy: as p3c7_check.Copy, with the files of p3c7_j3_runs.files."""

    def __init__(self, in_dir, job_id):
        self.root = Path(in_dir) / f"j{job_id}"
        self.job, self.job_id = 3, job_id
        expected = [rel for rel, _ in J.files(job_id)]
        manifest = self.read_manifest()
        absent = self.read_absent()
        both = sorted(set(manifest) & set(absent))
        missing = sorted(set(expected) - set(manifest) - set(absent))
        extra = sorted((set(manifest) | set(absent)) - set(expected))
        if both or missing or extra:
            raise ScriptError(f"copy error in {self.root}: {K.MANIFEST} and {K.ABSENT} must list exactly the files of "
                              f"p3c7_j3_runs.py files {job_id}; in both: {both}; in neither: {missing}; not expected: "
                              f"{extra}")
        self.inp = PC.Inputs(self.root)
        for rel, sha in manifest.items():
            self.inp.get(rel)
            if self.inp.sha256[rel] != sha:
                raise ScriptError(f"copy error: {self.root / rel} " + ("is missing" if self.inp.sha256[rel] is None
                                                                       else "has another SHA-256 than the manifest"))
        self.absent = set(absent)


def parse_log(text, rel):
    """The lines of job 3's log that this analysis reads (the formats of p3c7_j3.sbatch)."""
    lines = [x.strip() for x in (text or "").splitlines()]
    cmd_at, exit_at, exits, skipped = {}, {}, {}, {}
    for i, x in enumerate(lines):
        m = P4.CMD_LINE.fullmatch(x)
        if m:
            cmd_at.setdefault((int(m[1]), m[2]), i)
        m = PC.LOG_LINE.fullmatch(x)
        if m:
            exits.setdefault((int(m[1]), m[2], m[3]), []).append(int(m[4]))
            exit_at.setdefault((int(m[1]), m[2]), i)
        m = K.SKIPPED_LINE.fullmatch(x)
        if m:
            skipped[(int(m[1]), m[2], m[3])] = m[4]
    compare_at = [i for i, x in enumerate(lines) if K.COMPARE_CMD.fullmatch(x)]
    first_cmd = min(list(cmd_at.values()) + compare_at, default=len(lines))
    before = lines[:first_cmd]
    begin = [i for i, x in enumerate(before) if x == "environ begin"]
    end = [i for i, x in enumerate(before) if x == "environ end"]
    environ, environ_other = None, []
    if len(begin) == 1 and len(end) == 1 and begin[0] < end[0]:
        environ = {}
        for x in before[begin[0] + 1:end[0]]:
            m = ENVIRON_LINE.fullmatch(x)
            if m:
                environ[m[1]] = m[2]
            else:
                environ_other.append(x)
    env = {}
    for x in before:
        m = ENV_LINE.fullmatch(x)
        if m:
            env.setdefault(m[1], []).append(m[2])
    starts = sorted(list(cmd_at.values()) + compare_at)
    hits, inside = {}, set()
    for key, start in cmd_at.items():
        stop = exit_at.get(key)
        if stop is None or stop < start:
            stop = next((s for s in starts if s > start), len(lines))
        found = []
        for i in range(start + 1, stop):
            if HIT in lines[i]:
                # torch's TorchLogsFormatter puts its prefix ("W1022 10:00:00.123456 12345 torch/_dynamo/
                # convert_frame.py:2008] [0/8]") before every line of the message (torch 2.14.0 _logging/_internal.py
                # 1032-1046), so the function is what follows "function:" on the next line.
                nxt = lines[i + 1] if i + 1 < len(lines) else ""
                found.append(dict(line=lines[i], function=nxt.split("function:", 1)[1].strip() if "function:" in nxt
                                  else None))
                inside.add(i)
        hits[key] = found
    commit = next((m for m in map(P3.COMMIT_LINE.fullmatch, lines) if m), None)
    compare_cmds = []
    for i in compare_at:
        try:
            compare_cmds.append(shlex.split(K.COMPARE_CMD.fullmatch(lines[i])[1]))
        except ValueError as e:
            raise ScriptError(f"{rel}: cmd compare line not readable ({e})") from None
    return dict(commit=commit, cmds=P4.cmd_lines(text, rel), exits=exits, skipped=skipped,
                checks=[x for x in before if CHECKS_LINE.fullmatch(x)], environ=environ, environ_other=environ_other,
                env=env, hits=hits, hits_outside=[lines[i] for i, x in enumerate(lines) if HIT in x and i not in inside],
                compare_cmds=compare_cmds,
                compare_exits=[int(m[1]) for m in map(K.COMPARE_EXIT.fullmatch, lines) if m])


def read_job3(copy, job_id, job1_id, project=R.PROJECT):
    """Job 3's sacct row and log lines, checked against the run list (else no verdict)."""
    rel = f"slurm/{J.JOB_NAME}-{job_id}.out"
    for x in ("sacct.txt", rel):
        if x in copy.absent:
            raise ScriptError(f"{copy.root / x} is listed as absent; the job's log and sacct.txt are needed")
    row = PC.read_sacct(copy.inp).get(job_id)
    if row is None:
        raise ScriptError(f"job {job_id} is not in {copy.root / 'sacct.txt'}")
    try:
        R.elapsed_hours(row.get("Elapsed") or "")
        state = R.state_word(row.get("State"))
    except R.RunsError as e:
        raise ScriptError(f"job {job_id}: {e}") from None
    if row.get("JobName") != J.JOB_NAME:
        raise ScriptError(f"job {job_id}: sacct JobName {row.get('JobName')!r}, expected {J.JOB_NAME}")
    if state not in R.ENDED_STATES:
        raise ScriptError(f"job {job_id} has not ended (State {state}); its outputs may still change")
    log = parse_log(copy.text(rel), rel)
    commit = log["commit"]
    if commit is None or commit[1] != job_id:
        raise ScriptError(f"{rel}: no line 'job {job_id} on <host>, commit <commit>'")
    keys = {(r["n"], r["tag"]): r for r in J.RUNS3}
    for key in log["cmds"]:
        if key not in keys:
            raise ScriptError(f"{rel}: a cmd line for run {key}, which the run list of job 3 does not have")
    for (n, tag, method) in list(log["exits"]) + list(log["skipped"]):
        if (n, tag) not in keys or method != J.METHOD:
            raise ScriptError(f"{rel}: a run line for run {n} {tag} {method}, which the run list does not have")
    for (n, tag), r in keys.items():
        found = log["cmds"].get((n, tag), [])
        if len(found) > 1:
            raise ScriptError(f"{rel}: {len(found)} cmd lines for run {n} {tag}")
        want = J.train_argv(r, job_id, job1_id, project)
        if found and found[0] != want:
            diff = [f"{a!r} (run list {b!r})" for a, b in zip(found[0], want) if a != b]
            raise ScriptError(f"{rel}: the command of run {n} {tag} differs from p3c7_j3_runs.train_argv: "
                              + (", ".join(diff) or f"{len(found[0])} arguments, {len(want)} expected"))
    ccmds = log["compare_cmds"]
    if len(ccmds) > 1 or (ccmds and ccmds[0] != J.compare_argv(job_id, job1_id, project)):
        raise ScriptError(f"{rel}: the cmd compare line differs from p3c7_j3_runs.compare_argv (or is repeated)")
    return dict(job=3, job_id=job_id, name=row.get("JobName"), state=state, cut=state not in K.CUT_OK,
                elapsed=row.get("Elapsed"), su=R.SU_PER_GPU_HOUR * PC.elapsed_hours(row.get("Elapsed", "")),
                node=row.get("NodeList"), commit=commit[3], host=commit[2], cmds=log["cmds"], exits=log["exits"],
                skipped=log["skipped"], compare_cmd=bool(ccmds), compare_exits=log["compare_exits"], log=log)


def check_ledger3(r, led, job_id, job1_id, commit):
    """The ledger's settings against the run list (else no verdict), as p3c7_check.check_ledger."""
    first, last = J.updates(r)
    est, cap = J.est_cap(r)
    want = dict(run_id=J.run_id(r, job_id), experiment="exp01", role="pilot", method=J.METHOD, wandb_group=R.GROUP,
                global_sequences=R.B, seed=R.SEED, seed_role="development", horizon_ot=float(R.OT), horizon_steps=R.S,
                planned_tokens=last * TOKENS, estimated_gpu_hours=float(est), hard_gpu_hour_cap=float(cap),
                clip_norm=float(R.TAU), clipping=True, diag_every=R.TAGS[r["base"]][2],
                parent_checkpoint=J.resume_path(r, job_id, job1_id, R.PROJECT), slurm_job_id=job_id,
                grad_norms_first_step=first, protocol_revision=commit)
    diff = [f"{k} {led.get(k)!r} (run list {v!r})" for k, v in want.items() if led.get(k) != v]
    if diff:
        raise ScriptError(f"{want['run_id']}: ledger settings differ from the run list: {', '.join(diff)}")


def read_run3(copy, info, r, job1_id):
    """One run of job 3: ledger, point evaluations, gradient norms and its state, as p3c7_check.read_run reads a run.
    Z runs no update: its null speed fields, null clip_rate, empty gradient norms and curve without points are what
    train.py writes then (train.py 1388-1419), and nothing here reads them as an error."""
    job_id = copy.job_id
    rid = J.run_id(r, job_id)
    rels = (f"ledger/{rid}.json", f"ckpt/{rid}/eval_curve.jsonl", f"ckpt/{rid}/grad_norms.npy")
    led = copy.json(rels[0])
    unfinished = info["cut"] or led is None or led.get("status") != "complete"
    unreadable = []

    def soft(read, rel):
        try:
            return read(rel)
        except ScriptError as e:
            if not unfinished:
                raise
            unreadable.append(f"{rel} not readable ({e})")
            return None

    curve, norms = soft(copy.jsonl, rels[1]), soft(copy.npy, rels[2])
    first, last = J.updates(r)
    key = (r["n"], r["tag"], J.METHOD)
    out = dict(run_id=rid, job=3, job_id=job_id, n=r["n"], method=J.METHOD, tag=r["tag"],
               exits=info["exits"].get(key, []), skipped=info["skipped"].get(key),
               absent=[x for x in rels if x in copy.absent], status=(led or {}).get("status"),
               failure_reason=(led or {}).get("failure_reason"), first=first, last=last)
    if led is not None:
        check_ledger3(r, led, job_id, job1_id, info["commit"])
        if not info["cmds"].get((r["n"], r["tag"])):
            raise ScriptError(f"{rid}: a ledger without a cmd line in the job log (the command cannot be checked)")
    reasons = []
    if info["cut"]:
        reasons.append(f"job {job_id} was cut by Slurm (State {info['state']})")
    if out["absent"]:
        reasons.append(f"absent on Bridges-2: {', '.join(out['absent'])}")
    if led is None:
        reasons.append("no ledger" + (f" (skipped: no {out['skipped']})" if out["skipped"] else ""))
    elif led.get("status") != "complete":
        reasons.append(f"status {led.get('status')}: {led.get('failure_reason')}")
    reasons += unreadable
    out["state"] = "incomplete" if reasons else "complete"
    out["reasons"] = reasons
    out["final_eval_error"] = (led or {}).get("final_eval_error")
    out["determinism_errors"] = [f"{k}: {v}" for k, v in (("failure_reason", out["failure_reason"]),
                                                           ("final_eval_error", out["final_eval_error"]))
                                 if "deterministic" in str(v or "")]
    out["exit_note"] = None if out["state"] != "complete" or out["exits"] == [0] else (
        f"status complete, job-log exit lines {out['exits']} (recorded; the README judges by the ledger status)")
    points = {}
    for e in curve or []:
        if e.get("kind") == "point":
            if e.get("step") in points:
                raise ScriptError(f"{rid}: two point evaluations at update {e.get('step')}")
            points[e.get("step")] = e.get("val/loss")
    out.update(points=points, norms=norms, final=(led or {}).get("final_val_loss_full_fp32"),
               norms_first=(led or {}).get("grad_norms_first_step", first))
    tp = (led or {}).get("throughput") or {}
    if out["state"] == "complete":
        if tp.get("steps_done") != last:
            raise ScriptError(f"{rid}: complete with steps_done {tp.get('steps_done')}, the run list says {last}")
        if tuple(sorted(points)) != J.eval_points(r):
            raise ScriptError(f"{rid}: point evaluations at {sorted(points)}, the run list says {list(J.eval_points(r))}")
        if norms is None or norms.shape != (last - first + 1,):
            raise ScriptError(f"{rid}: grad_norms.npy shape {None if norms is None else norms.shape}, "
                              f"({last - first + 1},) expected")
        if "final_val_loss_full_fp32" not in led:
            raise ScriptError(f"{rid}: the ledger has no final_val_loss_full_fp32")
    est, cap = J.est_cap(r)
    out["record"] = dict(status=out["status"], exits=out["exits"], steps_done=tp.get("steps_done"),
                         measured_steps=tp.get("measured_steps"), tokens_per_s=tp.get("tokens_per_s"),
                         slowdown_vs_f14=(R.TPS[J.METHOD] / tp["tokens_per_s"]) if tp.get("tokens_per_s") else None,
                         startup_s=tp.get("startup_s"), import_s=tp.get("import_s"), wall_time_s=tp.get("wall_time_s"),
                         eval_time_total_s=tp.get("eval_time_total_s"),
                         checkpoint_time_total_s=tp.get("checkpoint_time_total_s"),
                         clip_rate=(led or {}).get("clip_rate"), actual_gpu_hours=(led or {}).get("actual_gpu_hours"),
                         est_gpu_h=est, cap_gpu_h=cap, gpu_model=(led or {}).get("gpu_model"),
                         host=(led or {}).get("host"), determinism_errors=out["determinism_errors"],
                         final_eval_error=out["final_eval_error"], exit_note=out["exit_note"])
    return out


def p3c7_code_check(repo, commit):
    """True if p3c7_runs.py, p3c7_compare.py and p3c7_check.py at commit equal those of 5aa8058 (a value that is not
    a commit counts as a difference; a git error is no verdict)."""
    if not re.fullmatch(r"[0-9a-f]{40}", str(commit)):
        return False
    cmd = ["git", "-C", str(repo), "--no-optional-locks", "diff", "--quiet", CODE_5AA, commit, "--", *CODE_FILES]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode not in (0, 1):
        raise ScriptError(f"{' '.join(cmd)}: exit {res.returncode}: {res.stderr.strip()}")
    return res.returncode == 0


def expected_files(job_id, job1_id):
    """{comparison: [file of a, file of b]} of p3c7_j3_compare under p3c7_runs.PROJECT."""
    files = M.job_files(job_id, job1_id, R.PROJECT)
    return {name: [str(files[x][0]), str(files[y][0])] for name, x, y in M.COMPARISONS}


def read_compare3(copy, info, job1_id):
    """Job 3's compare JSON, tied to the job and the run list (else no verdict); None if it is absent."""
    job_id = copy.job_id
    rel = f"compare_{job_id}.json"
    doc = copy.json(rel)
    if doc is None:
        return None
    if not info["compare_cmd"]:
        raise ScriptError(f"{rel} exists but the job log has no cmd compare line")
    exits = info["compare_exits"]
    if len(exits) > 1 or (exits and exits[0] not in (0, 3)) or (not exits and not info["cut"]):
        raise ScriptError(f"{rel}: the job log says 'compare exit' {exits}; one 'compare exit' 0 or 3 is expected (none "
                          "only in a job cut by Slurm)")
    head = dict(job=3, job_id=job_id, job1_id=job1_id, project=R.PROJECT, commit=info["commit"], slurm_job_id=job_id)
    diff = [f"{k} {doc.get(k)!r} (expected {v!r})" for k, v in head.items() if doc.get(k) != v]
    if diff:
        raise ScriptError(f"{rel}: not the comparison of this job: {', '.join(diff)}")
    comps = doc.get("comparisons") or {}
    files = {name: c.get("files") for name, c in comps.items()}
    if files != expected_files(job_id, job1_id):
        raise ScriptError(f"{rel}: the comparisons or their files differ from p3c7_j3_compare's for this job")
    for name, c in comps.items():
        if c.get("state") not in STATES + ("error",):
            raise ScriptError(f"{rel}: {name}: state {c.get('state')!r}")
        s = c.get("comparison")
        if name in M.FULL and s is not None and len(s.get("differences") or []) != s.get("n_different"):
            raise ScriptError(f"{rel}: {name}: the full list holds {len(s.get('differences') or [])} of "
                              f"{s.get('n_different')} differences")
    valid = bool(doc.get("valid")) and not doc.get("errors")
    if exits and (exits[0] == 0) != valid:
        raise ScriptError(f"{rel}: 'compare exit {exits[0]}' in the log, but valid {doc.get('valid')!r} and errors "
                          f"{doc.get('errors')!r} in the JSON")
    return doc


def read_jobdata3(in_dir, job_id, job1_id, repo):
    copy = J3Copy(in_dir, job_id)
    info = read_job3(copy, job_id, job1_id)
    if code_check(repo, [info["commit"]]).get(info["commit"]) is not True:
        raise ScriptError(f"job {job_id}: scripts/ or third_party/ at {info['commit']} differ from f54abb7")
    if not p3c7_code_check(repo, info["commit"]):
        raise ScriptError(f"job {job_id}: p3c7_runs.py, p3c7_compare.py or p3c7_check.py at {info['commit']} differ "
                          f"from {CODE_5AA}")
    runs = {r["tag"]: read_run3(copy, info, r, job1_id) for r in J.RUNS3}
    return dict(copy=copy, info=info, runs=runs, compare=read_compare3(copy, info, job1_id))


# ----------------------------------------------------------------------------- validity

def unique(xs):
    return list(dict.fromkeys(xs))


def self_test_ok(st):
    ch = st.get("changes") or []
    return (st.get("passed") is True and (st.get("unchanged") or {}).get("equal") is True
            and (st.get("unchanged") or {}).get("counts_match") is True
            and [c.get("part") for c in ch] == ["model", "optimizer", "rng"]
            and all(c.get("found") and c.get("restored") for c in ch))


def control_job1(d1):
    """Job 1's KL-SOAP R3-R1 pair from job 1's compare JSON (job 1's copy); None if the copy has none."""
    if d1["compare"] is None:
        return None
    pair = next(p for p in d1["compare"]["methods"][J.METHOD]["pairs"] if p["pair"] == "R3-R1")
    s = pair.get("comparison") or {}
    return dict(state=pair["state"], n_different=s.get("n_different"), first_difference=s.get("first_difference"))


def common_reasons(d3, d1):
    """The conditions of all parts outside the runs: the checks line and the comparison (README "Validity")."""
    info, compare, log = d3["info"], d3["compare"], d3["info"]["log"]
    out = []
    if len(log["checks"]) != 1:
        out.append(f"the log has {len(log['checks'])} 'checks passed' lines before the runs (one expected)")
    if compare is None:
        said = ("the job log says " + ", ".join(f"'compare exit {c}'" for c in info["compare_exits"])
                if info["compare_exits"] else "the job log has no 'compare exit' line")
        return out + [f"no compare JSON (absent on Bridges-2; {said})"]
    if not compare.get("valid") or compare.get("errors"):
        out.append(f"the comparison gave no verdict: {compare.get('errors')}")
    st = compare.get("self_test") or {}
    if st.get("state") != "run":
        out.append(f"C0 self-test not run: {st.get('reason') or st.get('error')}")
    elif not self_test_ok(st):
        out.append("C0 self-test failed")
    c1 = compare["comparisons"]["C1"]
    job3 = M.roundtrip(dict(state=c1.get("state"), n_different=(c1.get("comparison") or {}).get("n_different"),
                            first_difference=(c1.get("comparison") or {}).get("first_difference")))
    job1 = control_job1(d1)
    if job1 is None:
        out.append("C1 control: job 1's copy has no compare JSON")
    elif job3 != job1:
        out.append(f"C1 control: job 1's KL-SOAP R3-R1 comparison is not reproduced: job 1 {job1}, job 3 {job3}")
    bad = {k: v["mismatches"] for k, v in (compare.get("saved_args") or {}).items() if v.get("mismatches")}
    if bad:
        out.append(f"saved arguments differ from the run list: {bad}")
    return out


def run_reasons(runs, tags):
    return ([f"{t} ({runs[t]['run_id']}): {x}" for t in tags for x in runs[t]["reasons"]]
            + [f"{t} ({runs[t]['run_id']}): determinism error: {e}" for t in tags for e in runs[t]["determinism_errors"]])


def environ_state(log):
    """Y and S: neither TORCH_COMPILE_JOB_ID nor TORCH_COMPILE_STICKY_PGO_KEY in the printed environment."""
    if log["environ"] is None:
        return dict(ok=False, reason="the printed environment ('environ begin' ... 'environ end' before the runs) is "
                                     "missing", variables=None)
    found = [v for v in JOB_ID_VARS if v in log["environ"]]
    if found:
        return dict(ok=False, variables=log["environ"],
                    reason=f"{', '.join(found)} in the printed environment: with a job id the dynamic-shape profile "
                           "carries over between processes (torch 2.14.0 compiler/config.py 48-51, _dynamo/pgo.py "
                           "602-625), which voids the premise of ii-1")
    return dict(ok=True, reason=None, variables=log["environ"])


def norms_between(x, y, lo, hi):
    """x against y on the gradient norms of updates lo..hi, which both runs must hold."""
    for r in (x, y):
        a, f = r["norms"], r["norms_first"]
        if a is None or f > lo or f + len(a) - 1 < hi:
            return dict(range=[lo, hi], equal=None, note=f"{r['tag']}: gradient norms of {lo}-{hi} not all present")
    c = K.compare_norms(*(dict(norms=r["norms"][lo - r["norms_first"]:hi - r["norms_first"] + 1], norms_first=lo)
                          for r in (x, y)))
    return dict(c, range=[lo, hi])


def points_between(x, y, lo, hi):
    """x against y on the point evaluations lo..hi of the run list, which both runs must hold."""
    want = [u for u in R.EVAL_POINTS if lo <= u <= hi]
    missing = {r["tag"]: [u for u in want if u not in r["points"]] for r in (x, y)}
    if any(missing.values()):
        return dict(range=[lo, hi], points=want, equal=None, missing=missing)
    c = K.compare_points(*(dict(points={u: r["points"][u] for u in want}) for r in (x, y)))
    return dict(c, range=[lo, hi], points=want)


def p_y1(diffs):
    """P-Y1 on C5's full list: not empty, and every differing item a GG or eigen_sqrt_inv tensor of index 0-3 with
    kind value."""
    outside = [d["path"] for d in diffs if not (P_Y1.search(d["path"]) and d.get("kind") == "value")]
    holds = bool(diffs) and not outside
    reason = None if holds else "nothing differs at 376" if not diffs else (
        f"{len(outside)} differing item(s) outside the rule: {outside}")
    return dict(holds=holds, n_different=len(diffs), outside=outside, reason=reason, rule=P_Y1.pattern)


def p_y2(diffs):
    """P-Y2 on C6's full list: every differing item a GG, eigen_sqrt_inv, Q or exp_avg tensor of index 0-3 with kind
    value, and at least one Q."""
    outside = [d["path"] for d in diffs if not (any(p.search(d["path"]) for p in P_Y2) and d.get("kind") == "value")]
    q = [d["path"] for d in diffs if Q_PATH.search(d["path"])]
    holds = bool(q) and not outside
    reason = None if holds else (f"{len(outside)} differing item(s) outside the rule: {outside}" if outside
                                 else "no Q differs at 381")
    return dict(holds=holds, n_different=len(diffs), q_paths=q, outside=outside, reason=reason,
                rule=[p.pattern for p in P_Y2])


def comparison_info(compare, name):
    c = compare["comparisons"][name] if compare else None
    if c is None:
        return None
    s = c.get("comparison") or {}
    return dict(state=c["state"], files=c.get("files"), n_different=s.get("n_different"),
                first_difference=s.get("first_difference"), missing=c.get("missing"),
                saved_args_mismatch=c.get("saved_args_mismatch"), error=c.get("error"))


def pair_doc(compare, name, x_tag, y_tag):
    """Comparison `name` of job 3's compare JSON in the form p3c7_check.judge_pair reads (one method, one pair)."""
    st = compare.get("self_test") or {}
    c = compare["comparisons"][name]
    pair = dict(pair=f"{x_tag}-{y_tag}", state=c["state"], missing=c.get("missing"),
                saved_args_mismatch=c.get("saved_args_mismatch"), comparison=c.get("comparison"))
    return {"methods": {J.METHOD: {"self_test": dict(state=st.get("state"), reason=st.get("reason") or st.get("error")),
                                   "pairs": [pair]}}}


def judge(x, y, compare, name, exits):
    """p3c7_check.judge_pair on comparison `name`; None (with the reason) when it gave no verdict."""
    if compare is not None and compare["comparisons"][name]["state"] not in STATES:
        return None, f"{name}: {compare['comparisons'][name].get('error')}"
    doc = None if compare is None else pair_doc(compare, name, x["tag"], y["tag"])
    return K.judge_pair(x, y, doc, J.METHOD, name, exits), None


# ----------------------------------------------------------------------------- parts

def z_part(d3, common):
    runs, compare = d3["runs"], d3["compare"]
    nd = common + run_reasons(runs, PARTS["Z"])
    c2 = compare["comparisons"]["C2"] if compare else None
    if c2 is not None and c2["state"] not in ("equal", "different"):
        nd.append(f"C2 {c2['state']}: {c2.get('missing') or c2.get('saved_args_mismatch') or c2.get('error')}")
    out = dict(part="Z", comparison=comparison_info(compare, "C2"),
               differences=((c2 or {}).get("comparison") or {}).get("differences"),
               layout_differences=((c2 or {}).get("layout") or {}).get("differences"))
    if not nd and c2["state"] == "equal" and (c2.get("layout") or {}).get("equal") is None:
        nd.append("C2: no layout record")
    if nd:
        return dict(out, state="not determined", not_determined=unique(nd), reading=None, values_equal=None,
                    layout_equal=None)
    values_equal = c2["state"] == "equal"
    layout_equal = c2["layout"]["equal"] if values_equal else None
    return dict(out, state="read", not_determined=[], values_equal=values_equal, layout_equal=layout_equal,
                reading=Z_READING[(values_equal, layout_equal)])


def y_part(d3, d1, common, environ):
    runs, compare = d3["runs"], d3["compare"]
    r1 = d1["runs"][(J.METHOD, "R1")]
    nd = common + run_reasons(runs, PARTS["Y"])
    if not environ["ok"]:
        nd.append(environ["reason"])
    validity = dict(C3=comparison_info(compare, "C3"), C4=comparison_info(compare, "C4"),
                    y1_r1_grad_norms=norms_between(runs["Y1"], r1, *Y1_R1_NORMS),
                    y1_r1_points=points_between(runs["Y1"], r1, *Y1_R1_POINTS),
                    y3_y1_grad_norms=norms_between(runs["Y3"], runs["Y1"], *Y3_Y1_NORMS))
    for name, what in (("C3", "Y0's step_0000375.pt against job 1's R1 step_0000375.pt"),
                       ("C4", "Y0's final.pt (376) against Y1's step_0000376.pt")):
        if validity[name] is not None and validity[name]["state"] != "equal":
            nd.append(f"{name} ({what}) {validity[name]['state']}: Y1's starting state is not confirmed")
    for key, what in (("y1_r1_grad_norms", "Y1 against job 1's R1, gradient norms 1-375"),
                      ("y1_r1_points", "Y1 against job 1's R1, the 18 point evaluations 21-368"),
                      ("y3_y1_grad_norms", "Y3 against Y1, gradient norms 376-381")):
        v = validity[key]
        if v["equal"] is not True:
            nd.append(f"{what}: " + ("different" if v["equal"] is False else
                                     v.get("note") or f"points missing: {v.get('missing')}"))
    c5, c6 = (compare["comparisons"][n] if compare else None for n in ("C5", "C6"))
    for name, c in (("C5", c5), ("C6", c6)):
        if c is not None and c["state"] not in ("equal", "different"):
            nd.append(f"{name} {c['state']}: {c.get('missing') or c.get('saved_args_mismatch') or c.get('error')}")
    out = dict(part="Y", validity=validity, C5=comparison_info(compare, "C5"), C6=comparison_info(compare, "C6"))
    if nd:
        return dict(out, state="not determined", not_determined=unique(nd), reading=None, p_y1=None, p_y2=None)
    l5, l6 = c5["comparison"]["differences"], c6["comparison"]["differences"]
    a, b = p_y1(l5), p_y2(l6)
    return dict(out, state="read", not_determined=[], p_y1=a, p_y2=b, reading=Y_BOTH if a["holds"] and b["holds"]
                else Y_REJECTED, differences=dict(C5=l5, C6=l6))


def s_part(d3, common, environ):
    runs, compare, info, log = d3["runs"], d3["compare"], d3["info"], d3["info"]["log"]
    nd = common + [f"{t} ({runs[t]['run_id']}): determinism error: {e}" for t in PARTS["S"]
                   for e in runs[t]["determinism_errors"]]
    if not environ["ok"]:
        nd.append(environ["reason"])
    env_lines = {k: log["env"].get(k, []) for k in ENV_WANT}
    for label, want in ENV_WANT.items():
        if env_lines[label] != [want]:
            nd.append(f"the log has {env_lines[label] or 'no line'} for '{label}'; '{label}: {want}' expected once "
                      "before the runs")
    hits = {t: log["hits"].get((J.find(t)["n"], t), []) for t in PARTS["S"]}
    for t, found in hits.items():
        if found:
            nd.append(f"'{HIT}' in the log of {t} ({len(found)} line(s); function: "
                      f"{[h['function'] for h in found]}): the user decides whether S is repeated")
    pair, err = judge(runs["S3"], runs["S1"], compare, "C7", info["compare_exits"])
    if err:
        nd.append(err)
    out = dict(part="S", env_lines=env_lines, dynamo=hits, pair=pair)
    if pair is not None and pair["state"] == "not determined":
        nd += pair["not_determined"]
    if nd:
        return dict(out, state="not determined", not_determined=unique(nd), reading=None, equal=None)
    return dict(out, state="read", not_determined=[], equal=pair["state"] == "pass", reading=S_READING[pair["state"]])


def combined(z, y, s):
    """README "Purpose" (decided 15:07) and "Criteria and readings" 4: the cause counts as investigated only when Z, Y
    and S have all been read; a restore mismatch (Z values different) stops whatever Y and S give."""
    investigated = all(p["state"] == "read" for p in (z, y, s))
    if z["state"] == "read" and not z["values_equal"]:
        key = "z_different"
    elif investigated:
        key = "s_equal" if s["equal"] else "s_different"
    else:
        key = "not_determined"
    parts = ", ".join(p["part"] for p in (z, y, s) if p["state"] != "read")
    line = "P3-C7 job 3: " + COMBINED[key].format(parts=parts)
    if z["state"] == "read" and z["values_equal"] and not z["layout_equal"]:
        line += LAYOUT_NOTE
    y_text = {Y_BOTH: "consistent with ii-1", Y_REJECTED: "ii-1 as stated rejected"}.get(y["reading"], y["state"])
    return dict(case=key, investigated=investigated, line=f"{line}; Y: {y_text}")


def records(d3, d1):
    runs, compare, info = d3["runs"], d3["compare"], d3["info"]
    r1 = d1["runs"][(J.METHOD, "R1")]
    c8, err = judge(runs["S1"], r1, compare, "C8", info["compare_exits"])
    s1, ref = runs["S1"]["record"]["tokens_per_s"], r1["record"]["tokens_per_s"]
    return dict(
        c8=dict(note="S1 against job 1's R1: a record, not a test of ii-1 (README 'Criteria and readings' 3)",
                state=None if c8 is None else c8["state"], error=err, comparison=comparison_info(compare, "C8"),
                evidence=None if c8 is None else c8["evidence"],
                first_difference=None if c8 is None else c8.get("first_difference")),
        tokens_per_s=dict(S1=s1, job1_R1=ref, ratio_S1_to_R1=s1 / ref if s1 and ref else None,
                          source="ledger throughput.tokens_per_s"),
        job=dict(job=3, job_id=info["job_id"], name=info["name"], state=info["state"], cut_by_slurm=info["cut"],
                 elapsed=info["elapsed"], su=info["su"], node=info["node"], commit=info["commit"], host=info["host"],
                 compare_exits=info["compare_exits"], cold_start=K.cold_starts(runs.values())),
        layout_c2=((compare or {}).get("comparisons", {}).get("C2") or {}).get("layout"),
        dynamo=dict(runs={f"{n} {t}": v for (n, t), v in info["log"]["hits"].items()},
                    outside_runs=info["log"]["hits_outside"]),
        environment=info["log"]["environ"], environment_other_lines=info["log"]["environ_other"],
        env_lines=info["log"]["env"], self_test=None if compare is None else compare.get("self_test"),
        control=None if compare is None else compare.get("control"))


def values(d1, d3):
    common = common_reasons(d3, d1)
    environ = environ_state(d3["info"]["log"])
    z, y, s = z_part(d3, common), y_part(d3, d1, common, environ), s_part(d3, common, environ)
    comb = combined(z, y, s)
    return dict(line=comb["line"], investigated=comb["investigated"], combined=comb, z=z, y=y, s=s,
                validity=dict(all_parts=common, environment=environ),
                determinism_errors=K.determinism_errors(d3["runs"]), records=records(d3, d1),
                runs=K.run_rows(d3), job1=dict(job_id=d1["info"]["job_id"], commit=d1["info"]["commit"]))


def main(argv=None):
    p = PC.Parser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("job1_id")
    p.add_argument("job3_id")
    p.add_argument("--commit", required=True, help="full hash of the commit of this analysis (recorded)")
    p.add_argument("--in-dir", default=str(REPO / "logs" / "exp01_P3C7"))
    p.add_argument("--repo", default=str(REPO), help="git repository of the code checks")
    p.add_argument("--out-dir", default=str(REPO / K.RESULTS))
    args = p.parse_args(argv)
    if not re.fullmatch(r"[0-9a-f]{40}", args.commit):
        p.error("--commit must be the full 40-character hash")
    if not all(re.fullmatch(r"[1-9][0-9]*", j) for j in (args.job1_id, args.job3_id)):
        p.error("job ids: job 1's, then job 3's")
    out = Path(args.out_dir) / OUTPUT
    if out.exists():
        p.error(f"never overwritten, exists: {out}")
    if not Path(args.in_dir).is_dir():
        p.error(f"{args.in_dir} is not a directory")
    d1 = K.read_jobdata(args.in_dir, 1, args.job1_id, None, args.repo)
    d3 = read_jobdata3(args.in_dir, args.job3_id, args.job1_id, args.repo)
    v = values(d1, d3)
    doc = dict(script="experiments/exp01_pilot/p3c7_j3_check.py", spec="specs/exp01/3-18_p3c7_job3.md",
               checked_at=T.iso_time(time.time()), jobs=[args.job1_id, args.job3_id], commit=args.commit, values=v,
               inputs={f"j{x['copy'].job_id}": dict(dir=str(x["copy"].root.resolve()), sha256=x["copy"].inp.sha256,
                                                    absent=sorted(x["copy"].absent)) for x in (d1, d3)})
    K.write_new(out, doc)
    print(f"written: {out}")
    for part in (v["z"], v["y"], v["s"]):
        print(f"{part['part']}: {part['state']}: " + (part["reading"] if part["state"] == "read"
                                                       else "; ".join(part["not_determined"])))
    for e in v["determinism_errors"]:
        print(f"determinism error (a finding): {e}")
    print(f"cause investigated for P6 (Z, Y and S all read): {v['investigated']}")
    for row in v["runs"]:
        for key in ("final_eval_error", "exit_note"):
            if row.get(key):
                print(f"{row['run_id']}: {key} (recorded): {row[key]}")
    print(v["line"])
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except ScriptError as e:
        print(f"P3-C7 job 3: NO VERDICT: {e}", file=sys.stderr)
        sys.exit(3)
    except Exception:  # not written: keep exit 0 for a written file
        traceback.print_exc()
        sys.exit(3)
