"""exp03 TODO12 stages 3-2 and 3-3 (spec 14-6 sec. 6, todo/todo12.md "段階3-2・3-3"): the ledger commands of the
runs of the six Anvil jobs and of the check job. scripts/track3_cmp_ledger.py (one of the 27 files of revision 7 (7))
and scripts/track3_cmp_ledger_anvil.py (frozen for stage 3-1) are not changed; of the latter only in_replica and the
place of the replica's ledgers are read (its main() is never called).

patched() replaces, for the call only, and puts back afterwards (after an exception too):
  - EXPECTED_CLUSTER: anvil;
  - slurm_out: <run parent>/copy.out, two levels above the run directory (spec 14-6 sec. 3), where the driver writes the
    output of the run's copy, in place of logs/<job name>-<job id>.out;
  - train_start_record, wrapped: (a) the job name and the test must have the form of sec. 3 for T12S33_KIND; (b) the
    original is called with train_job_name giving that job name (the original's check of the run directory stays);
    (c) wandb_group is the group of sec. 3; (d) the field t12s33 is added from the T12S33_* the copy inherited, and
    code_sha256_t12s33, the SHA-256 of the files spec 14-6 sec. 0 freezes at the first submission (the tool left out),
    computed here from the files; (e) a ledger of the same run_id in the replica of Bridges-2's ledgers stops it.
The driver, the plan, the tool and main() call the frozen ledger's functions inside patched() only: a module that
calls them directly gets the originals.

    T12S33_KIND=<job|check> PROJECT=<dir> python scripts/track3_cmp_ledger_t12s33.py <sub-command> ...

Sub-commands: train-code-check, train-run-id, train-env, train-precheck, train-start, train-finish, train-cluster, as
scripts/track3_cmp_ledger.py. train-list, invalidate, train-blocked and stage 1's are refused (sec. 6: runs are marked
invalid and stops released one run at a time with scripts/track3_cmp_t12s33.py). Every sub-command is refused without
T12S33_KIND job or check. --ledger-dir must be $PROJECT/ledger/runs_t12s33 (job) or $PROJECT/ledger/runs_t12s33_check
(check), compared after resolve(); train-finish ends only a ledger whose cluster is anvil. Standard library only.
"""
import argparse
import contextlib
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import track3_cmp_ledger as CL  # noqa: E402
import track3_cmp_ledger_anvil as LA  # noqa: E402  (in_replica and REPLICA_LEDGER only)
from track3_ledger import LedgerError, read_ledger, sha256_file  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
CLUSTER = "anvil"
KINDS = ("job", "check")
# Spec 14-6 sec. 3: the names and places of the production jobs (job) and of the check job (check)
LEDGER_SUB = {"job": "runs_t12s33", "check": "runs_t12s33_check"}
GROUP = {"job": "exp03-step6-muoncmp-s33-anvil", "check": "exp03-step6-muoncmp-s33-check"}
TESTS = {"job": ("q95", "q975", "q929"), "check": ("chk",)}
JOB_NAME = {"job": re.compile(r"t12s33-[wh][123](r[1-9][0-9]?)?"), "check": re.compile(r"t12s33-check")}
LABELS = ("w1", "h1", "w2", "h2", "w3", "h3")
PURPOSES = ("first", "s32", "krule", "div_retry", "fail_retry", "stop_retry", "check")  # stop_retry: sec. 20-1
POINT = re.compile(r"(?P<method>muonw|muon1|muonh|muon2)_(?P<beta>95|975|929)_(?P<batch>[1-9][0-9]*)")
# Spec 14-6 sec. 0: the files frozen at the first submission, the tool (scripts/track3_cmp_t12s33.py) left out
DIR = "experiments/exp03_track3_baseline"
FROZEN = (f"{DIR}/todo12_s33_anvil_job.sbatch", f"{DIR}/todo12_s33_anvil_run.sh", "scripts/track3_cmp_ledger_t12s33.py",
          "scripts/track3_cmp_t12s33_upload.py", "scripts/track3_cmp_t12s33_plan.py",
          "scripts/track3_cmp_t12s33_driver.py", f"{DIR}/todo12_s33_anvil_submit.sh",
          f"{DIR}/results/todo12_s31_select.json", f"{DIR}/results/todo12_s33_lr_table.json",
          f"{DIR}/results/todo12_s33_step_seconds.json", "scripts/track3_sweep_plan.py",
          "scripts/track3_cmp_s33_lr_match.py")
ALLOWED = ("train-code-check", "train-run-id", "train-env", "train-precheck", "train-start", "train-finish",
           "train-cluster")
# The variables of sec. 6 (d) that the driver gives the copy, which hands them on to this file (spec 14-6 sec. 9-4)
ENV_NAMES = ("T12S33_KIND", "T12S33_JOB_LABEL", "T12S33_RESUME_N", "T12_RUN_SERIAL", "T12S33_POINT", "T12S33_PURPOSE",
             "T12S33_LR_TABLE_COMMIT", "T12S33_LR_TABLE_SHA256", "T12S33_SB_TABLE_SHA256", "T12S33_PLAN_LOG",
             "T12S33_PLAN_LINE")


def kind_of(environ):
    kind = environ.get("T12S33_KIND")
    if kind not in KINDS:
        raise LedgerError(f"T12S33_KIND is {kind!r}, not job or check (spec 14-6 sec. 6); nothing is done")
    return kind


def ledger_dir_of(kind, environ):
    project = environ.get("PROJECT")
    if not project:
        raise LedgerError("PROJECT is not set; the ledger directory of spec 14-6 sec. 3 cannot be told")
    return Path(project) / "ledger" / LEDGER_SUB[kind]


def check_names(kind, job_name, test):
    """Sec. 6 (a): the job name and the test of sec. 3 for the kind."""
    if not JOB_NAME[kind].fullmatch(str(job_name)):
        raise LedgerError(f"the job name {job_name!r} is not one of a {kind} job of spec 14-6 sec. 3")
    if test not in TESTS[kind]:
        raise LedgerError(f"the test {test!r} is not one of {', '.join(TESTS[kind])} (spec 14-6 sec. 3)")


def _text(environ, name, pattern):
    v = environ.get(name)
    if v is None or not re.fullmatch(pattern, v):
        raise LedgerError(f"{name} is {v!r}, not of the form of spec 14-6 sec. 6 (d); the ledger is not started")
    return v


def t12s33_field(kind, environ):
    """Sec. 6 (d): the field t12s33, from the T12S33_* (and T12_RUN_SERIAL) the copy inherited."""
    label = environ.get("T12S33_JOB_LABEL")
    if label not in (LABELS if kind == "job" else ("check",)):
        raise LedgerError(f"T12S33_JOB_LABEL is {label!r}, not a label of a {kind} job (spec 14-6 sec. 3)")
    purpose = environ.get("T12S33_PURPOSE")
    if purpose not in (PURPOSES[:-1] if kind == "job" else ("check",)):
        raise LedgerError(f"T12S33_PURPOSE is {purpose!r}, not a purpose of a {kind} run (spec 14-6 sec. 6 (d))")
    point = POINT.fullmatch(environ.get("T12S33_POINT") or "")
    if point is None:
        raise LedgerError(f"T12S33_POINT is {environ.get('T12S33_POINT')!r}, not <method>_<beta>_<batch tokens>")
    log = environ.get("T12S33_PLAN_LOG")
    if not log:
        raise LedgerError("T12S33_PLAN_LOG is not set; the ledger is not started")
    return dict(
        kind=kind, job_label=label, resume_n=int(_text(environ, "T12S33_RESUME_N", r"0|[1-9][0-9]*")),
        run_serial=_text(environ, "T12_RUN_SERIAL", r"[0-9]{3}"),
        point=dict(method=point["method"], beta=point["beta"], batch=int(point["batch"])), purpose=purpose,
        lr_table_commit=_text(environ, "T12S33_LR_TABLE_COMMIT", r"[0-9a-f]{40}"),
        lr_table_sha256=_text(environ, "T12S33_LR_TABLE_SHA256", r"[0-9a-f]{64}"),
        sb_table_sha256=_text(environ, "T12S33_SB_TABLE_SHA256", r"[0-9a-f]{64}"),
        plan_log=dict(file=log, line=int(_text(environ, "T12S33_PLAN_LINE", r"[1-9][0-9]*"))))


def frozen_sha256(repo=None):
    """code_sha256_t12s33 (sec. 6 (d), review 1 K11): {path: SHA-256} of the files of sec. 0, from the files."""
    repo = Path(repo) if repo else REPO
    try:
        return {rel: sha256_file(repo / rel) for rel in FROZEN}
    except OSError as e:
        raise LedgerError(f"a file of spec 14-6 sec. 0 cannot be read ({type(e).__name__}: {e}); the ledger is not "
                          "started")


def wrap_start(orig):
    def train_start_record(tid, job_id, job_name, *args, **kw):
        environ = kw.get("environ")
        environ = os.environ if environ is None else environ
        kind = kind_of(environ)
        check_names(kind, job_name, tid.test)
        saved = CL.train_job_name
        CL.train_job_name = lambda stage, test: job_name
        try:
            rec = orig(tid, job_id, job_name, *args, **kw)
        finally:
            CL.train_job_name = saved
        rec["wandb_group"] = GROUP[kind]
        rec["t12s33"] = t12s33_field(kind, environ)
        rec["code_sha256_t12s33"] = frozen_sha256()
        same = Path(LA.REPLICA_LEDGER) / f"{rec['run_id']}.json"
        if same.exists():
            raise LedgerError(f"{same} exists: a ledger of the same run_id is in the replica of Bridges-2's ledgers; "
                              "W&B would resume that run (spec 14-6 sec. 6 (e))")
        return rec
    return train_start_record


def copy_out(rec, repo=None):
    """The output of the run's copy: <run parent>/copy.out (spec 14-6 sec. 3 and 6), the run directory being
    <run parent>/<job name>_j<job id>/run."""
    return Path(rec["work_dir"]).parent.parent / "copy.out"


@contextlib.contextmanager
def patched():
    saved = CL.EXPECTED_CLUSTER, CL.slurm_out, CL.train_start_record, CL.train_job_name
    CL.EXPECTED_CLUSTER = CLUSTER
    CL.slurm_out = copy_out
    CL.train_start_record = wrap_start(saved[2])
    try:
        yield
    finally:
        CL.EXPECTED_CLUSTER, CL.slurm_out, CL.train_start_record, CL.train_job_name = saved


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    cmd = argv[0] if argv else ""
    try:
        kind = kind_of(os.environ)
        if cmd not in ALLOWED:
            raise LedgerError(f"sub-command {cmd!r} is refused (only {', '.join(ALLOWED)}; spec 14-6 sec. 6)")
        ap = argparse.ArgumentParser(add_help=False)
        ap.add_argument("--ledger-dir")
        ap.add_argument("--run-id")
        known, _ = ap.parse_known_args(argv[1:])
        if known.ledger_dir is not None:
            if LA.in_replica(known.ledger_dir):
                raise LedgerError(f"--ledger-dir {known.ledger_dir} is inside a replica of Bridges-2; it is read only")
            want = ledger_dir_of(kind, os.environ)
            if Path(known.ledger_dir).resolve() != want.resolve():
                raise LedgerError(f"--ledger-dir {known.ledger_dir} is not {want}, the ledgers of the {kind} runs "
                                  "(spec 14-6 sec. 3)")
        if cmd == "train-finish" and known.run_id and known.ledger_dir:
            rec = read_ledger(Path(known.ledger_dir) / f"{known.run_id}.json")
            if rec.get("cluster") != CLUSTER:
                raise LedgerError(f"{known.run_id} has the cluster {rec.get('cluster')!r}, not {CLUSTER}; this "
                                  "command ends only Anvil's runs (spec 14-6 sec. 6)")
    except (LedgerError, OSError, ValueError, KeyError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    with patched():
        return CL.main(argv)


if __name__ == "__main__":
    sys.exit(main())
