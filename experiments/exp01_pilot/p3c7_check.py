"""P3-C7 analysis (spec 3-9 sec. 3.5, with the implementation-plan review of sec. 9 and the implementation review of
sec. 10; README "P3-C7 GPU check, with save/resume in the decay: setup"): applies the README's criteria, run failures
and records to SHA-256 checked copies of the job outputs. It adds, drops or loosens no rule. Run on the Mac; it does
not read W&B.

  python p3c7_check.py 0 <job 0 id> --commit <hash>             results/p3c7_job0.json: speed, job-1 cap margin
  python p3c7_check.py 1 <job 1 id> --commit <hash>             results/p3c7_verdict.json: the verdict
  python p3c7_check.py 2 <job 1 id> <job 2 id> --commit <hash>  results/p3c7_job2.json: the records of job 2, with job
                                                                1 computed again and compared with the committed
                                                                results/p3c7_verdict.json (sec. 9 Q4 (a))

Inputs: one copy per job under --in-dir (default logs/exp01_P3C7), j<job id>/: MANIFEST.sha256 (`shasum -a 256`
lines, paths relative to the copy) and absent.txt (one relative path per line: the files that did not exist on
Bridges-2). Together they must list exactly the files of p3c7_runs.files(job, job id), and every file of the manifest
must be in the copy with its SHA-256; otherwise it is a copy error (sec. 9 Q5 (a)). The files: sacct.txt (sacct -X -P
-S 2026-10-20 -o JobID,JobName,State,ExitCode,Elapsed,NodeList), slurm/exp01-P3C7-j<job>-<job id>.out (the lines 'job
... commit ...', 'cmd <n> <tag> <command>', 'run <n> <tag> <method> exit <code>', 'run <n> <tag> <method> skipped: no
<path>', 'cmd compare <command>', 'compare exit <code>'), compare_<job id>.json (jobs 1 and 2), and per run
ledger/<run_id>.json, ckpt/<run_id>/eval_curve.jsonl, ckpt/<run_id>/grad_norms.npy.

Rules (README "Criteria", "Run failures"; sec. 9 items 1-3, Q7, Q9 (d), (e); sec. 10 Q-A (c), Q-B (a)):
- The cmd lines are compared with the commands p3c7_runs.train_argv builds from PROJECT (CLAUDE.md sec. 10), never
  with the logged line; the ledgers with the run list; the compare JSON with the job (job, job ids, PROJECT, the
  commit of the job log, $SLURM_JOB_ID, one 'compare exit 0' in the log unless the job was cut, the run_ids).
- Recorded, not judged: a non-zero exit line of a run whose status is complete (Q-B (a)), the Python and numpy RNG
  states, speed and cold starts. A determinism error, in failure_reason or in final_eval_error, is listed as a finding
  in every job.
- A run is complete when its ledger status is complete, its job was not cut by Slurm and none of its files is absent.
  A pair with a run that is not complete, a final.pt missing, saved arguments that differ from the run list, no compare
  JSON (the reason names the log's 'compare exit' code), or no self-test for its method is "not determined", whatever
  the comparison says.
- Otherwise a pair passes when the checkpoints are equal (p3c7_compare.py) and the shared point evaluations,
  final_val_loss_full_fp32 and the shared gradient norms (aligned by update with grad_norms_first_step) are exactly
  equal (null and NaN at both: equal, counted; null or NaN against a number: different).
- A final evaluation that failed (final_eval_error in either ledger; the run stays complete with a null final loss)
  measured no final loss, which is then not compared (Q-A (c)): the pair is a difference if the checkpoints, the shared
  point evaluations or the shared gradient norms differ, and otherwise not determined, also when both failed.
- Per method: saves R1 = R0, diagnostics R2 = R0, resume R3 = R1. P3-C7 check: PASS when all twelve pass. R3 = R0 and
  job 2 (R4 = R1, R4 = R0, R5 = R0) are recorded only.
- Job 0 projects, for each job-1 run, the time from the process start to its last GPU-hour cap check from job 0's
  ledgers and curves (job0_measured, project; sec. 10 S1); margin = cap / projected time.

Exit codes: 0 = PASS (job 1), the records written with every run complete, no final evaluation failed and every
job-1 margin >= 1.1 (job 0), every recorded pair equal (job 2). 1 = a difference (a train.py finding) or not
determined (job 1; the user decides), a run not complete, a failed final evaluation, or a job-1 margin below 1.1 or
not projected (job 0; the user decides before job 1), a recorded pair not equal (job 2): the file is written. 3 = no
verdict: an argument error, a copy error, an input that cannot be read, a job that has not ended, an existing output,
a cmd line, ledger setting or compare JSON that differs from the run list, a failed self-test, job 1's committed
verdict missing or different (job 2), an unexpected exception.
"""
import argparse
import json
import math
import re
import shlex
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p1_check as PC  # noqa: E402  (also puts scripts/ on sys.path)
import p3_check as P3  # noqa: E402
import p4_check as P4  # noqa: E402
import p3c7_runs as R  # noqa: E402

T = PC.T
REPO = PC.REPO
ScriptError = PC.ScriptError
code_check = P3.code_check
committed = P4.committed
RESULTS = Path("experiments") / "exp01_pilot" / "results"
OUTPUT = {0: "p3c7_job0.json", 1: "p3c7_verdict.json", 2: "p3c7_job2.json"}
MANIFEST, ABSENT = "MANIFEST.sha256", "absent.txt"
MANIFEST_LINE = re.compile(r"([0-9a-f]{64}) [ *](.+)")
SKIPPED_LINE = re.compile(r"run (\d+) (\S+) (\S+) skipped: no (.+)")
COMPARE_CMD, COMPARE_EXIT = re.compile(r"cmd compare (.+)"), re.compile(r"compare exit (-?\d+)")
CUT_OK = ("COMPLETED", "FAILED")  # a job that ended by itself (the job script exits 1 after a failed run)
COLD_IMPORT_S = 10.0  # reading aid for the records: P2 cold start import_s 117.5 s, warm 1.0-1.4 s (README 518-519)
MIN_MARGIN = 1.1  # job 0 exits 1 if a job-1 cap is below 1.1 x its projected time (sec. 10 S1)
LOAD_S = 10.0  # checkpoint load of R3 in the projection, a guess (sec. 10 S1)
LOAD_LABEL = "【推測】 R3 checkpoint load allowance, not measured (spec 3-9 sec. 10 S1)"
TOKENS = R.B * R.L
LIMIT = ("job 1 has no repeat of the same configuration; job 2 (R5 = R0, recorded only) is the repeat (README "
         "'Jobs and runs', 'What this check can and cannot show')")
ATTRIBUTION = "if R5 differs from R0, a difference of R4 is not attributed to the resume (README 'Criteria')"


# ----------------------------------------------------------------------------- copies

class Copy:
    """One job's copy: the files of the manifest (SHA-256 checked) and those listed as absent."""

    def __init__(self, in_dir, job, job_id):
        self.root = Path(in_dir) / f"j{job_id}"
        self.job, self.job_id = job, job_id
        expected = [rel for rel, _ in R.files(job, job_id)]
        manifest = self.read_manifest()
        absent = self.read_absent()
        both = sorted(set(manifest) & set(absent))
        missing = sorted(set(expected) - set(manifest) - set(absent))
        extra = sorted((set(manifest) | set(absent)) - set(expected))
        if both or missing or extra:
            raise ScriptError(f"copy error in {self.root}: {MANIFEST} and {ABSENT} must list exactly the files of "
                              f"p3c7_runs.py files {job} {job_id}; in both: {both}; in neither: {missing}; not "
                              f"expected: {extra}")
        self.inp = PC.Inputs(self.root)
        for rel, sha in manifest.items():
            self.inp.get(rel)
            if self.inp.sha256[rel] != sha:
                raise ScriptError(f"copy error: {self.root / rel} " + ("is missing" if self.inp.sha256[rel] is None
                                                                       else "has another SHA-256 than the manifest"))
        self.absent = set(absent)

    def read_manifest(self):
        path = self.root / MANIFEST
        if not path.is_file():
            raise ScriptError(f"copy error: {path} is missing")
        out = {}
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            mt = MANIFEST_LINE.fullmatch(line.strip())
            if not mt or mt[2] in out:
                raise ScriptError(f"copy error: {path}: bad or repeated line {line!r}")
            out[mt[2].removeprefix("./")] = mt[1]
        return out

    def read_absent(self):
        path = self.root / ABSENT
        if not path.is_file():
            raise ScriptError(f"copy error: {path} is missing")
        lines = [x.strip().removeprefix("./") for x in path.read_text().splitlines() if x.strip()]
        if len(set(lines)) != len(lines):
            raise ScriptError(f"copy error: {path} lists a file twice")
        return lines

    def text(self, rel):
        return None if rel in self.absent else self.inp.text(rel)

    def json(self, rel):
        text = self.text(rel)
        try:
            return None if text is None else json.loads(text)
        except ValueError as e:
            raise ScriptError(f"{self.root / rel}: not JSON ({e})") from None

    def jsonl(self, rel):
        text = self.text(rel)
        try:
            return None if text is None else [json.loads(x) for x in text.splitlines() if x.strip()]
        except ValueError as e:
            raise ScriptError(f"{self.root / rel}: not JSON lines ({e})") from None

    def npy(self, rel):
        if rel in self.absent:
            return None
        try:
            return np.load(self.inp.get(rel))
        except (OSError, ValueError) as e:
            raise ScriptError(f"{self.root / rel}: not readable ({e!r})") from None


# ----------------------------------------------------------------------------- jobs and runs

def read_job(copy, job_id, job1_id):
    """The job's sacct row, log lines and compare JSON, checked against the run list (else no verdict)."""
    job = copy.job
    for rel in ("sacct.txt", f"slurm/{R.job_name(job)}-{job_id}.out"):
        if rel in copy.absent:
            raise ScriptError(f"{copy.root / rel} is listed as absent; the job's log and sacct.txt are needed")
    row = PC.read_sacct(copy.inp).get(job_id)
    if row is None:
        raise ScriptError(f"job {job_id} is not in {copy.root / 'sacct.txt'}")
    try:
        R.elapsed_hours(row.get("Elapsed") or "")
    except R.RunsError as e:
        raise ScriptError(f"job {job_id}: {e}") from None
    if row.get("JobName") != R.job_name(job):
        raise ScriptError(f"job {job_id}: sacct JobName {row.get('JobName')!r}, expected {R.job_name(job)}")
    try:
        state = R.state_word(row.get("State"))
    except R.RunsError as e:
        raise ScriptError(f"job {job_id}: {e}") from None
    if state not in R.ENDED_STATES:
        raise ScriptError(f"job {job_id} has not ended (State {state}); its outputs may still change")
    rel = f"slurm/{R.job_name(job)}-{job_id}.out"
    text = copy.text(rel)
    lines = [x.strip() for x in text.splitlines()]
    commit = next((m for m in (P3.COMMIT_LINE.fullmatch(x) for x in lines) if m), None)
    if commit is None or commit[1] != job_id:
        raise ScriptError(f"{rel}: no line 'job {job_id} on <host>, commit <commit>'")
    runs = R.runs_of(job)
    keys = {(r["n"], r["tag"]): r for r in runs}
    cmds = P4.cmd_lines(text, rel)
    exits = PC.read_j2_log(copy.inp, rel)
    skipped = {(int(m[1]), m[2], m[3]): m[4] for m in map(SKIPPED_LINE.fullmatch, lines) if m}
    for key in cmds:
        if key not in keys:
            raise ScriptError(f"{rel}: a cmd line for run {key}, which the run list of job {job} does not have")
    for (n, tag, method) in list(exits) + list(skipped):
        if keys.get((n, tag), {}).get("method") != method:
            raise ScriptError(f"{rel}: a run line for run {n} {tag} {method}, which the run list does not have")
    for (n, tag), r in keys.items():
        found = cmds.get((n, tag), [])
        if len(found) > 1:
            raise ScriptError(f"{rel}: {len(found)} cmd lines for run {n} {tag}")
        want = R.train_argv(r, job_id, job1_id, R.PROJECT)
        if found and found[0] != want:
            diff = [f"{a!r} (run list {b!r})" for a, b in zip(found[0], want) if a != b]
            raise ScriptError(f"{rel}: the command of run {n} {tag} differs from p3c7_runs.train_argv: "
                              + (", ".join(diff) or f"{len(found[0])} arguments, {len(want)} expected"))
    ccmds = []
    for x in lines:
        mt = COMPARE_CMD.fullmatch(x)
        if mt:
            try:
                ccmds.append(shlex.split(mt[1]))
            except ValueError as e:
                raise ScriptError(f"{rel}: cmd compare line not readable ({e})") from None
    if job == 0 and ccmds:
        raise ScriptError(f"{rel}: job 0 runs no comparison")
    if len(ccmds) > 1 or (ccmds and ccmds[0] != R.compare_argv(job, job_id, job1_id, R.PROJECT)):
        raise ScriptError(f"{rel}: the cmd compare line differs from p3c7_runs.compare_argv (or is repeated)")
    return dict(job=job, job_id=job_id, name=row.get("JobName"), state=state, cut=state not in CUT_OK,
                elapsed=row.get("Elapsed"), su=R.SU_PER_GPU_HOUR * PC.elapsed_hours(row.get("Elapsed", "")),
                node=row.get("NodeList"), commit=commit[3], host=commit[2], cmds=cmds, exits=exits, skipped=skipped,
                compare_cmd=bool(ccmds), compare_exits=[int(m[1]) for m in map(COMPARE_EXIT.fullmatch, lines) if m])


def check_ledger(r, led, job_id, job1_id, commit):
    """The ledger's settings against the run list (else no verdict)."""
    _, _, diag, _, _ = R.TAGS[r["tag"]]
    first, last = R.updates(r["tag"])
    est, cap = R.est_cap(r)
    want = dict(run_id=R.run_id(r, job_id), experiment="exp01", role="pilot", method=r["method"],
                wandb_group=R.GROUP, global_sequences=R.B, seed=R.SEED, seed_role="development",
                horizon_ot=float(R.OT), horizon_steps=R.S, planned_tokens=last * TOKENS,
                estimated_gpu_hours=float(est), hard_gpu_hour_cap=float(cap), clip_norm=float(R.TAU), clipping=True,
                diag_every=diag, parent_checkpoint=R.resume_path(r, job_id, job1_id, R.PROJECT), slurm_job_id=job_id,
                grad_norms_first_step=first, protocol_revision=commit)
    diff = [f"{k} {led.get(k)!r} (run list {v!r})" for k, v in want.items() if led.get(k) != v]
    if diff:
        raise ScriptError(f"{want['run_id']}: ledger settings differ from the run list: {', '.join(diff)}")


def read_run(copy, info, r, job1_id):
    """One run: ledger, point evaluations, gradient norms and its state (README "Run failures")."""
    job_id = copy.job_id
    rid = R.run_id(r, job_id)
    rels = (f"ledger/{rid}.json", f"ckpt/{rid}/eval_curve.jsonl", f"ckpt/{rid}/grad_norms.npy")
    led = copy.json(rels[0])
    # A run cut by Slurm may leave a truncated curve or gradient-norm file: for a run that is not complete anyway this
    # is a reason more for "not determined" (Q9 (d)), not a missing verdict.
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
    first, last = R.updates(r["tag"])
    out = dict(run_id=rid, job=r["job"], job_id=job_id, n=r["n"], method=r["method"], tag=r["tag"],
               exits=info["exits"].get((r["n"], r["tag"], r["method"]), []),
               skipped=info["skipped"].get((r["n"], r["tag"], r["method"])),
               absent=[x for x in rels if x in copy.absent], status=(led or {}).get("status"),
               failure_reason=(led or {}).get("failure_reason"), first=first, last=last)
    if led is not None:
        check_ledger(r, led, job_id, job1_id, info["commit"])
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
    # The README judges a run by its ledger status (sec. 10 Q-B (a)): a failed final evaluation keeps it complete with
    # a null final loss (train.py 1367-1383), which judge_pair does not compare (Q-A (c)); an exit after the ledger
    # write keeps it complete too and is recorded.
    out["final_eval_error"] = (led or {}).get("final_eval_error")
    out["determinism_errors"] = [f"{k}: {v}" for k, v in (("failure_reason", out["failure_reason"]),
                                                           ("final_eval_error", out["final_eval_error"]))
                                 if "deterministic" in str(v or "")]
    out["exit_note"] = None if out["state"] != "complete" or out["exits"] == [0] else (
        f"status complete, job-log exit lines {out['exits']} (recorded; the README judges by the ledger status)")
    points, point_seconds = {}, {}
    for e in curve or []:
        if e.get("kind") == "point":
            if e.get("step") in points:
                raise ScriptError(f"{rid}: two point evaluations at update {e.get('step')}")
            points[e.get("step")] = e.get("val/loss")
            point_seconds[e.get("step")] = e.get("eval_seconds")
    out.update(points=points, point_seconds=point_seconds, norms=norms,
               final=(led or {}).get("final_val_loss_full_fp32"),
               norms_first=(led or {}).get("grad_norms_first_step", first))
    if out["state"] == "complete":
        tp = led.get("throughput") or {}
        if tp.get("steps_done") != last:
            raise ScriptError(f"{rid}: complete with steps_done {tp.get('steps_done')}, the run list says {last}")
        if tuple(sorted(points)) != R.eval_points(r["tag"]):
            raise ScriptError(f"{rid}: point evaluations at {sorted(points)}, the run list says "
                              f"{list(R.eval_points(r['tag']))}")
        if norms is None or norms.shape != (last - first + 1,):
            raise ScriptError(f"{rid}: grad_norms.npy shape {None if norms is None else norms.shape}, "
                              f"({last - first + 1},) expected")
        if "final_val_loss_full_fp32" not in led:
            raise ScriptError(f"{rid}: the ledger has no final_val_loss_full_fp32")
    tp = (led or {}).get("throughput") or {}
    out["record"] = dict(status=out["status"], exits=out["exits"], tokens_per_s=tp.get("tokens_per_s"),
                         slowdown_vs_f14=(R.TPS[r["method"]] / tp["tokens_per_s"]) if tp.get("tokens_per_s") else None,
                         startup_s=tp.get("startup_s"), import_s=tp.get("import_s"), wall_time_s=tp.get("wall_time_s"),
                         eval_time_total_s=tp.get("eval_time_total_s"),
                         checkpoint_time_total_s=tp.get("checkpoint_time_total_s"),
                         actual_gpu_hours=(led or {}).get("actual_gpu_hours"), est_gpu_h=R.est_cap(r)[0],
                         cap_gpu_h=R.est_cap(r)[1], gpu_model=(led or {}).get("gpu_model"),
                         host=(led or {}).get("host"), determinism_errors=out["determinism_errors"],
                         final_eval_error=out["final_eval_error"], exit_note=out["exit_note"])
    return out


def read_compare(copy, info, job1_id):
    """The compare JSON of a job (jobs 1 and 2), checked against the run list; None if it is absent."""
    job, job_id = copy.job, copy.job_id
    rel = f"compare_{job_id}.json"
    doc = copy.json(rel)
    if doc is None:
        return None
    if not info["compare_cmd"]:
        raise ScriptError(f"{rel} exists but the job log has no cmd compare line")
    exits = info["compare_exits"]
    if len(exits) > 1 or (exits and exits[0] != 0) or (not exits and not info["cut"]):
        raise ScriptError(f"{rel}: the job log says 'compare exit' {exits}; one 'compare exit 0' is expected (none only "
                          "in a job cut by Slurm)")
    head = dict(job=job, job_id=job_id, job1_id=job1_id, project=R.PROJECT, commit=info["commit"],
                slurm_job_id=job_id)
    diff = [f"{k} {doc.get(k)!r} (expected {v!r})" for k, v in head.items() if doc.get(k) != v]
    if diff or set(doc.get("methods") or {}) != set(R.METHODS):
        raise ScriptError(f"{rel}: not the comparison of this job: {', '.join(diff) or 'methods differ'}")
    if not doc.get("valid") or doc.get("errors"):
        raise ScriptError(f"{rel}: the comparison gave no verdict: {doc.get('errors')}")
    for m in R.METHODS:
        e = doc["methods"][m]
        st = e.get("self_test") or {}
        if st.get("state") == "run":
            ch = st.get("changes") or []
            ok = (st.get("passed") is True and st["unchanged"]["equal"] and st["unchanged"]["counts_match"]
                  and [c["part"] for c in ch] == ["model", "optimizer", "rng"] and all(c["found"] and c["restored"]
                                                                                       for c in ch))
            if not ok:
                raise ScriptError(f"{rel}: {m}: the self-test failed (the comparison is not valid)")
        elif st.get("state") != "not_run":
            raise ScriptError(f"{rel}: {m}: self-test state {st.get('state')!r}")
        refs = method_refs(job, m, job_id, job1_id)
        names = [(p.get("pair"), p.get("run_ids")) for p in e.get("pairs") or []]
        want = [(f"{x}-{y}", [refs[x], refs[y]]) for x, y in R.PAIRS[job]]
        if names != want:
            raise ScriptError(f"{rel}: {m}: pairs {names}, expected {want}")
        for p in e["pairs"]:
            if p.get("state") not in ("equal", "different", "missing", "invalid_arguments"):
                raise ScriptError(f"{rel}: {m} {p.get('pair')}: state {p.get('state')!r}")
    return doc


def method_refs(job, method, job_id, job1_id):
    """{tag: run_id} of the runs a job's pairs read (job 2: R0 and R1 of job 1)."""
    out = {r["tag"]: R.run_id(r, job_id) for r in R.runs_of(job) if r["method"] == method}
    if job == 2:
        out.update({r["tag"]: R.run_id(r, job1_id) for r in R.runs_of(1) if r["method"] == method})
    return out


def read_jobdata(in_dir, job, job_id, job1_id, repo):
    copy = Copy(in_dir, job, job_id)
    info = read_job(copy, job_id, job1_id)
    if code_check(repo, [info["commit"]]).get(info["commit"]) is not True:
        raise ScriptError(f"job {job_id}: scripts/ or third_party/ at {info['commit']} differ from f54abb7")
    runs = {(r["method"], r["tag"]): read_run(copy, info, r, job1_id) for r in R.runs_of(job)}
    compare = read_compare(copy, info, job1_id) if job else None
    return dict(copy=copy, info=info, runs=runs, compare=compare)


# ----------------------------------------------------------------------------- pairs

def missing_value(v):
    return v is None or (isinstance(v, float) and math.isnan(v))


def same_value(a, b):
    """README: exactly the same value; null and NaN at both count as equal (sec. 9 Q9 (e))."""
    if missing_value(a) or missing_value(b):
        return missing_value(a) and missing_value(b)
    return a == b


def compare_points(x, y):
    shared = sorted(set(x["points"]) & set(y["points"]))
    diff = [dict(update=u, run=x["points"][u], reference=y["points"][u]) for u in shared
            if not same_value(x["points"][u], y["points"][u])]
    both = sum(missing_value(x["points"][u]) and missing_value(y["points"][u]) for u in shared)
    return dict(shared=shared, equal=not diff, differences=diff, n_both_null=both)


def compare_final(x, y):
    errors = dict(run=x["final_eval_error"], reference=y["final_eval_error"])
    if errors["run"] or errors["reference"]:
        # Sec. 10 Q-A (c): the final loss of a failed final evaluation was not measured, so it is not compared (the run
        # list passes no --eval-test-at-end, so the error comes from the dev evaluation and the loss is null).
        return dict(run=x["final"], reference=y["final"], equal=None, compared=False, final_eval_error=errors)
    return dict(run=x["final"], reference=y["final"], equal=same_value(x["final"], y["final"]), compared=True,
                both_null=missing_value(x["final"]) and missing_value(y["final"]), final_eval_error=errors)


def compare_norms(x, y):
    a, b = x["norms"], y["norms"]
    if a is None or b is None:
        return dict(shared=None, equal=None, note="grad_norms.npy absent")
    fa, fb = x["norms_first"], y["norms_first"]
    lo, hi = max(fa, fb), min(fa + len(a), fb + len(b)) - 1
    if a.dtype != b.dtype:
        return dict(shared=[lo, hi], equal=False, note=f"dtype {a.dtype} / {b.dtype}")
    if hi < lo:
        return dict(shared=None, equal=True, n_shared=0)
    xa, xb = a[lo - fa:hi - fa + 1], b[lo - fb:hi - fb + 1]
    na, nb = np.isnan(xa), np.isnan(xb)
    bad = ~((xa == xb) | (na & nb))
    first = int(np.flatnonzero(bad)[0]) if bad.any() else None
    return dict(shared=[lo, hi], n_shared=int(hi - lo + 1), equal=not bad.any(), n_different=int(bad.sum()),
                n_both_nan=int((na & nb).sum()),
                first_difference=None if first is None else dict(update=lo + first, run=repr(float(xa[first])),
                                                                 reference=repr(float(xb[first]))))


def judge_pair(x, y, compare, method, name=None, compare_exits=()):
    """A pair (run x against reference y): pass / difference / not determined, with the evidence. compare_exits: the
    'compare exit' codes of the job log, named when the compare JSON is absent (sec. 10 N1)."""
    nd = [f"{r['tag']} ({r['run_id']}): {reason}" for r in (x, y) for reason in r["reasons"]]
    entry, st = None, None
    if compare is None:
        log = ("the job log says " + ", ".join(f"'compare exit {c}'" for c in compare_exits) if compare_exits
               else "the job log has no 'compare exit' line")
        nd.append(f"no compare JSON (absent on Bridges-2; {log})")
    else:
        m = compare["methods"][method]
        st = m["self_test"]
        entry = next(p for p in m["pairs"] if p["pair"] == f"{x['tag']}-{y['tag']}")
        if st.get("state") != "run":
            nd.append(f"self-test not run: {st.get('reason')}")
        if entry["state"] == "missing":
            nd.append(f"final.pt missing: {', '.join(entry.get('missing') or [])}")
        elif entry["state"] == "invalid_arguments":
            nd.append(f"saved arguments differ from the run list: {entry.get('saved_args_mismatch')}")
    ck = None if entry is None or entry["state"] not in ("equal", "different") else dict(
        equal=entry["state"] == "equal", n_different=entry["comparison"]["n_different"],
        first_difference=entry["comparison"]["first_difference"], bit_identical=entry["comparison"]["bit_identical"],
        n_both_nan=entry["comparison"]["n_both_nan"],
        n_bits_differ_value_equal=entry["comparison"]["n_bits_differ_value_equal"], items=entry["comparison"]["items"])
    ev = dict(checkpoint=ck, points=compare_points(x, y), final=compare_final(x, y), grad_norms=compare_norms(x, y))
    parts = [ev["checkpoint"] and ev["checkpoint"]["equal"], ev["points"]["equal"], ev["grad_norms"]["equal"]]
    failed_final = [f"{r['tag']} ({r['run_id']}): the final evaluation failed, the final loss was not measured "
                    f"(final_eval_error {r['final_eval_error']})" for r in (x, y) if r["final_eval_error"]]
    if nd:
        state = "not determined"
    elif failed_final:
        # Sec. 10 Q-A (c): without the final loss a pair cannot pass, but a difference in what was compared stays a
        # difference (a train.py finding).
        state = "difference" if any(p is False for p in parts) else "not determined"
        if state == "not determined":
            nd = failed_final
    elif all(p is True for p in parts + [ev["final"]["equal"]]):
        state = "pass"
    else:
        state = "difference"
    out = dict(name=name, pair=f"{x['tag']}-{y['tag']}", run=x["run_id"], reference=y["run_id"], state=state,
               not_determined=nd, evidence=ev)
    if entry is not None and entry["state"] in ("equal", "different"):
        out["rng_recorded"] = entry["comparison"]["recorded"]
    if state == "difference":
        out["first_difference"] = first_difference(ev)
    return out


def first_difference(ev):
    """The evidence of a difference in README order: the first differing tensor and the size of the difference."""
    ck = ev["checkpoint"]
    if ck and not ck["equal"]:
        return dict(where="checkpoint", **ck["first_difference"])
    for key in ("points", "final", "grad_norms"):
        if ev[key]["equal"] is False:
            return dict(where=key, detail=ev[key].get("differences", ev[key].get("first_difference", ev[key])))
    return None


# ----------------------------------------------------------------------------- the three analyses

def cold_starts(runs):
    """Per job, the import_s and startup_s of every run (sec. 9 Q3 (a): the cold start from import_s, not from the
    position)."""
    rows = [dict(n=r["n"], method=r["method"], tag=r["tag"], import_s=r["record"]["import_s"],
                 startup_s=r["record"]["startup_s"]) for r in sorted(runs, key=lambda r: r["n"])]
    return dict(runs=rows, cold=[f"{x['n']} {x['method']} {x['tag']}" for x in rows
                                 if x["import_s"] is not None and x["import_s"] >= COLD_IMPORT_S],
                rule=f"import_s >= {COLD_IMPORT_S} s marks a cold start (reading aid; P2 cold 117.5 s, warm 1.0-1.4 s)")


def determinism_errors(runs):
    """README "Run failures": a determinism error is a finding, in failure_reason or in final_eval_error (sec. 10)."""
    return [f"{r['run_id']}: {e}" for r in sorted(runs.values(), key=lambda r: r["n"]) for e in r["determinism_errors"]]


def job_record(d):
    i = d["info"]
    return dict(job=i["job"], job_id=i["job_id"], name=i["name"], state=i["state"], cut_by_slurm=i["cut"],
                elapsed=i["elapsed"], su=i["su"], node=i["node"], commit=i["commit"], host=i["host"],
                compare_exits=i["compare_exits"], cold_start=cold_starts(d["runs"].values()))


def run_rows(d):
    return [dict(run_id=r["run_id"], n=r["n"], method=r["method"], tag=r["tag"], state=r["state"], reasons=r["reasons"],
                 **r["record"]) for r in sorted(d["runs"].values(), key=lambda r: r["n"])]


def job1_values(d):
    """The verdict of job 1 (README "Criteria")."""
    runs, compare, exits = d["runs"], d["compare"], d["info"]["compare_exits"]
    methods, crit = {}, []
    for m in R.METHODS:
        res = {name: judge_pair(runs[(m, x)], runs[(m, y)], compare, m, name, exits) for name, x, y in R.CRITERIA}
        rec = {f"{x}-{y}": judge_pair(runs[(m, x)], runs[(m, y)], compare, m, None, exits) for x, y in R.RECORDED[1]}
        crit += [v["state"] for v in res.values()]
        methods[m] = dict(criteria=res, recorded=rec, self_test=None if compare is None else dict(
            state=compare["methods"][m]["self_test"]["state"], passed=compare["methods"][m]["self_test"].get("passed")),
            rng_recorded={k: res[n].get("rng_recorded") for k, n in (("R1-R0", "saves"), ("R3-R1", "resume"))})
    verdict = "PASS" if all(s == "pass" for s in crit) else "DIFFERENCE" if "difference" in crit else \
        "NOT DETERMINED"
    found = [f"{m} {n}: {methods[m]['criteria'][n]['first_difference']}" for m in R.METHODS for n, _, _ in R.CRITERIA
             if methods[m]["criteria"][n]["state"] == "difference"]
    nd = [f"{m} {n}" for m in R.METHODS for n, _, _ in R.CRITERIA if methods[m]["criteria"][n]["state"] ==
          "not determined"]
    line = {"PASS": "P3-C7 check: PASS",
            "DIFFERENCE": "P3-C7 check: DIFFERENCE (a train.py finding: stop, report, investigate before P6 and sec. "
                          "9C; README 'Criteria', spec 3-9 sec. 0 item 7)",
            "NOT DETERMINED": "P3-C7 check: NOT DETERMINED (no automatic rerun; the user decides)"}[verdict]
    return dict(verdict=verdict, line=line, differences=found, not_determined=nd, methods=methods,
                determinism_errors=determinism_errors(runs), job=job_record(d), runs=run_rows(d), limit=LIMIT)


def job0_measured(r):
    """What a complete J0 run measured for the projection of sec. 10 S1, seconds; None if it is not complete or a
    ledger value is missing. Ledger throughput (train.py 1388-1407): startup_s runs from the process start to the end of
    update 1 (1316-1317, 1395); tokens_per_s is the speed of the updates after --measure-skip (default 20, 999),
    timed without the evaluations, saves and logging after each update (1283-1312, 1388, 1398); wall_time_s ends after
    the final evaluations (1407); eval_time_total_s and checkpoint_time_total_s hold every evaluation and save,
    final ones included (1257, 1277, 1406). So, over updates 2-40,
      one_time_s = wall_time_s - startup_s - eval_time_total_s - checkpoint_time_total_s - 39 x TOKENS / tokens_per_s
    is the time of updates 2-20 beyond the measured speed, together with the work after each update outside the timed
    step (logging, diagnostics) of the 40 updates, which cannot be separated in the ledger."""
    rec = r["record"]
    need = ("tokens_per_s", "startup_s", "wall_time_s", "eval_time_total_s", "checkpoint_time_total_s")
    if r["state"] != "complete" or any(rec[k] is None for k in need) or not rec["tokens_per_s"]:
        return None
    rest = rec["wall_time_s"] - rec["startup_s"] - rec["eval_time_total_s"] - rec["checkpoint_time_total_s"] - (
        r["last"] - r["first"]) * TOKENS / rec["tokens_per_s"]
    seconds = [s for s in r["point_seconds"].values() if s is not None]
    return dict(tokens_per_s=rec["tokens_per_s"], startup_s=rec["startup_s"], one_time_s=max(rest, 0.0),
                one_time_raw_s=rest, point_s=max(seconds) if seconds else R.POINT_S,
                point_source="eval_curve.jsonl eval_seconds (largest)" if seconds else "F14",
                # J0 saves only final.pt (--save-final), with the same checkpoint() as a step save (train.py 1264-1278)
                save_s=rec["checkpoint_time_total_s"] / (len(R.saves("J0")) + 1),
                save_source="ledger checkpoint_time_total_s (final.pt)")


def project(r, measured):
    """Sec. 10 S1: the time of job-1 run r from the process start to its last GPU-hour cap check (train.py 119, 1351):
    the startup, the updates, and the point evaluations and saves inside the loop; not the final evaluations and
    final.pt. None if a job-0 value it needs is missing."""
    m = measured[r["method"]]
    warm = [measured[x["method"]] for x in R.runs_of(0) if x["n"] in (2, 3, 4)]
    first_of_method = r["tag"] == R.JOB_TAGS[1][0]
    if m is None or (not first_of_method and None in warm):
        return None
    if r["n"] == 1:
        start, start_from = max(R.COLD_S, m["startup_s"]), "max(F14 cold 511.1 s, J0 adamw startup_s)"
    elif first_of_method:
        start, start_from = m["startup_s"], f"J0 {r['method']} startup_s"
    else:
        start, start_from = max(x["startup_s"] for x in warm), "largest J0 startup_s of runs 2-4"
    first, last = R.updates(r["tag"])
    terms = dict(startup_s=start, startup_from=start_from,
                 updates_s=(last - first) * TOKENS / m["tokens_per_s"],  # update `first` is in the startup
                 one_time_s=m["one_time_s"], points_s=len(R.eval_points(r["tag"])) * m["point_s"],
                 saves_s=len(R.saves(r["tag"])) * m["save_s"],
                 load_s=LOAD_S if R.TAGS[r["tag"]][4] else 0.0)
    return sum(v for k, v in terms.items() if k != "startup_from"), terms


def job0_values(d):
    """Job 0 (README "Jobs and runs"): runs, speed against F14, and the margin of each job-1 cap over the time to its
    last cap check projected from job 0's measurements (sec. 10 S1; the caps are not changed, sec. 9 Q4 (a))."""
    runs = d["runs"]
    speed = {m: runs[(m, "J0")]["record"]["tokens_per_s"] if runs[(m, "J0")]["state"] == "complete" else None
             for m in R.METHODS}
    measured = {m: job0_measured(runs[(m, "J0")]) for m in R.METHODS}
    proj = []
    for r in R.runs_of(1):
        cap = float(R.est_cap(r)[1])
        got = project(r, measured)
        row = dict(n=r["n"], method=r["method"], tag=r["tag"], cap_gpu_h=cap)
        if got is None:
            proj.append(dict(row, projected_s=None, margin=None, note="a job-0 run it needs is not complete"))
            continue
        seconds, terms = got
        proj.append(dict(row, projected_s=seconds, margin=cap * 3600 / seconds,
                         below=cap * 3600 / seconds < MIN_MARGIN, terms=terms))
    below = [f"{p['n']} {p['method']} {p['tag']} ({p['margin']:.2f})" for p in proj if p.get("below")]
    unprojected = [f"{p['n']} {p['method']} {p['tag']}" for p in proj if p["projected_s"] is None]
    incomplete = [r["run_id"] for r in runs.values() if r["state"] != "complete"]
    failed_final = [r["run_id"] for r in runs.values() if r["final_eval_error"]]
    ok = not (below or unprojected or incomplete or failed_final)
    line = (f"P3-C7 job 0: all four runs complete; every job-1 cap has a margin >= {MIN_MARGIN} at job 0's "
            "measurements" if ok else
            "P3-C7 job 0: " + "; ".join(([f"not complete: {', '.join(incomplete)}"] if incomplete else [])
                                        + ([f"final evaluation failed: {', '.join(failed_final)}"] if failed_final
                                           else [])
                                        + ([f"cap margin below {MIN_MARGIN}: {', '.join(below)}"] if below else [])
                                        + ([f"not projected: {', '.join(unprojected)}"] if unprojected else []))
            + " (the user decides before job 1; the caps are not changed)")
    return dict(ok=ok, line=line, speed={m: dict(tokens_per_s=v, f14_tokens_per_s=R.TPS[m],
                                                 slowdown_vs_f14=R.TPS[m] / v if v else None)
                                         for m, v in speed.items()},
                job1_projection=dict(runs=proj, below_margin=below, not_projected=unprojected, min_margin=MIN_MARGIN,
                                     job0_measured=measured, load_s=LOAD_S, load_label=LOAD_LABEL, time=R.time_text(1),
                                     note="margin = cap / projected time from the process start to the last cap check "
                                          "(train.py 119, 1351): startup + (updates - 1) x TOKENS / J0 tokens_per_s + "
                                          "J0 one_time_s + points x J0 point_s + saves x J0 save_s (+ load_s for R3); "
                                          "the final evaluations and final.pt come after the last check"),
                determinism_errors=determinism_errors(runs), job=job_record(d), runs=run_rows(d))


def job2_values(d1, d2):
    """Job 2 (recorded only, README "Criteria"): R4 against R1 and R0, R5 against R0."""
    runs = {**{k: v for k, v in d1["runs"].items() if k[1] in ("R0", "R1")}, **d2["runs"]}
    methods, states = {}, []
    for m in R.METHODS:
        rec = {f"{x}-{y}": judge_pair(runs[(m, x)], runs[(m, y)], d2["compare"], m, None, d2["info"]["compare_exits"])
               for x, y in R.RECORDED[2]}
        states += [v["state"] for v in rec.values()]
        r5 = rec["R5-R0"]["state"]
        methods[m] = dict(recorded=rec, attribution=None if r5 == "pass" else (
            f"R5-R0 {r5}: {ATTRIBUTION}"), self_test=None if d2["compare"] is None else dict(
            state=d2["compare"]["methods"][m]["self_test"]["state"],
            passed=d2["compare"]["methods"][m]["self_test"].get("passed")))
    ok = all(s == "pass" for s in states)
    line = "P3-C7 job 2 (recorded only): " + ("R4 = R1, R4 = R0, R5 = R0 for all four methods" if ok else ", ".join(
        f"{m} {k} {v['state']}" for m in R.METHODS for k, v in methods[m]["recorded"].items() if v["state"] != "pass"))
    return dict(ok=ok, line=line, methods=methods, rule=ATTRIBUTION, job=job_record(d2), runs=run_rows(d2),
                determinism_errors=determinism_errors(d2["runs"]))


def roundtrip(values):
    return json.loads(json.dumps(T.finite_or_null(values, "", []), allow_nan=False))


def write_new(path, obj):
    found = []
    clean = T.finite_or_null(obj, "", found)
    clean["nonfinite_fields"] = found
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x") as f:
        f.write(json.dumps(clean, indent=2, allow_nan=False) + "\n")


def main(argv=None):
    p = PC.Parser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("job", type=int, choices=(0, 1, 2))
    p.add_argument("job_ids", nargs="+", help="job 0: its id; job 1: its id; job 2: job 1's id, then job 2's id")
    p.add_argument("--commit", required=True, help="full hash of the commit of this analysis (recorded)")
    p.add_argument("--in-dir", default=str(REPO / "logs" / "exp01_P3C7"))
    p.add_argument("--repo", default=str(REPO), help="git repository of the code check and the committed verdict")
    p.add_argument("--out-dir", default=str(REPO / RESULTS))
    args = p.parse_args(argv)
    if not re.fullmatch(r"[0-9a-f]{40}", args.commit):
        p.error("--commit must be the full 40-character hash")
    if len(args.job_ids) != (2 if args.job == 2 else 1) or not all(re.fullmatch(r"[1-9][0-9]*", j)
                                                                  for j in args.job_ids):
        p.error("job ids: one for job 0 or 1; job 1's and job 2's for job 2")
    out = Path(args.out_dir) / OUTPUT[args.job]
    if out.exists():
        p.error(f"never overwritten, exists: {out}")
    if not Path(args.in_dir).is_dir():
        p.error(f"{args.in_dir} is not a directory")
    if args.job == 2:
        j1, j2 = args.job_ids
        d1 = read_jobdata(args.in_dir, 1, j1, None, args.repo)
        d2 = read_jobdata(args.in_dir, 2, j2, j1, args.repo)
        verdict = Path(args.out_dir) / OUTPUT[1]
        if not verdict.is_file() or not committed(args.repo, verdict):
            raise ScriptError(f"{verdict} missing or not committed (job 1's verdict first, then commit it)")
        if json.loads(verdict.read_text()).get("values") != roundtrip(job1_values(d1)):
            raise ScriptError(f"{verdict}: the committed values differ from job 1 computed again from the copy")
        v = job2_values(d1, d2)
        datas, code = (d1, d2), 0 if v["ok"] else 1
    else:
        d = read_jobdata(args.in_dir, args.job, args.job_ids[0], None, args.repo)
        v = job0_values(d) if args.job == 0 else job1_values(d)
        datas = (d,)
        code = (0 if v["ok"] else 1) if args.job == 0 else (0 if v["verdict"] == "PASS" else 1)
    doc = dict(script="experiments/exp01_pilot/p3c7_check.py", spec="specs/exp01/3-9_p3c7_gpu_check.md",
               checked_at=T.iso_time(time.time()), job=args.job, jobs=args.job_ids, commit=args.commit, values=v,
               inputs={f"j{x['copy'].job_id}": dict(dir=str(x["copy"].root.resolve()), sha256=x["copy"].inp.sha256,
                                                    absent=sorted(x["copy"].absent)) for x in datas})
    write_new(out, doc)
    print(f"written: {out}")
    for m, x in (v.get("methods") or {}).items():
        for name, c in list((x.get("criteria") or {}).items()) + list(x["recorded"].items()):
            if c["state"] != "pass":
                print(f"{m} {name} ({c['pair']}): {c['state']}: " + (
                    str(c["first_difference"]) if c["state"] == "difference" else "; ".join(c["not_determined"])))
    for e in v.get("determinism_errors") or []:
        print(f"determinism error (a finding): {e}")
    for row in v.get("runs") or []:
        for key in ("final_eval_error", "exit_note"):
            if row.get(key):
                print(f"{row['run_id']}: {key} (recorded): {row[key]}")
    print(v["line"])
    return code


if __name__ == "__main__":
    try:
        sys.exit(main())
    except ScriptError as e:
        print(f"P3-C7: NO VERDICT: {e}", file=sys.stderr)
        sys.exit(3)
    except Exception:  # no verdict: keep the exit codes 0-1 for verdicts
        traceback.print_exc()
        sys.exit(3)
