"""exp03 TODO13 (E1, todo/todo13.md), spec 15-1 sec. 3: the ledger commands of E1's training jobs on DeltaAI.
scripts/track3_cmp_ledger.py is not changed (it is one of TODO12's frozen files); this file runs its main() with
these replaced for the call only, and puts them back afterwards (try/finally), as scripts/track3_cmp_ledger_anvil.py
does:

  0. the names: TODO todo13, GROUP_PREFIX exp03-step7-e1beta, group() that gives exp03-step7-e1beta for every stage,
     TRAIN_ROLE step7_e1beta_{test}, TRAIN_JOB_NAME exp03-todo13-{test}, TRAIN_RUN_ID the run name of sec. 2. So the
     run_id, the role, the job name, the ledger's todo, the ledgers load_all reads and the run_id train-finish takes
     have E1's form;
  1. EXPECTED_CLUSTER delta-gh (DeltaAI's SLURM_CLUSTER_NAME): train-start passes only there and train-cluster prints
     it. The ledger's cluster is written deltaai; the original's value stays in slurm_cluster_name;
  2. train_start_record, after the original has made the record: (a) wandb_group exp03-step7-e1beta, (b) seed_role
     check for chk*, development for lr* and t*, repeat for k* and sg*, (c) e1_code_sha256 (this file, the DeltaAI
     job and track3_e1_names.py), (d) a stop if the test name is not of sec. 2's form.

Sub-commands: train-code-check, train-run-id, train-env, train-precheck, train-start, train-finish, train-list,
train-cluster, train-blocked. invalidate is refused (the rule of invalid marks is spec 15-2's), and so are stage 1's.
A --ledger-dir other than $PROJECT/ledger/e1/runs is refused by every sub-command; so are $PROJECT/ledger/runs and
anything under $PROJECT/q2 or $PROJECT/q2_transfer (TODO12's places). Standard library only (a login node runs it).
"""
import argparse
import contextlib
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import track3_cmp_ledger as CL  # noqa: E402
import track3_e1_names as N  # noqa: E402
from track3_ledger import LedgerError, sha256_file  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
SLURM_CLUSTER = "delta-gh"  # scontrol's ClusterName and the jobs' SLURM_CLUSTER_NAME on DeltaAI (spec 15-1 sec. 1-2)
CLUSTER = "deltaai"  # the ledger's cluster, the name Q2's records use
TODO = "todo13"
# Spec 15-1 sec. 3 (c): the files of E1's job that are not in the ledger's code_sha256
E1_CODE = ("scripts/track3_e1_ledger.py", "experiments/exp03_track3_baseline/todo13_deltaai_train.sbatch",
           "scripts/track3_e1_names.py")
LEDGER_PARTS = ("ledger", "e1", "runs")
# TODO12's places under $PROJECT that no E1 command may use as its ledger directory
FORBIDDEN_PARTS = (("ledger", "runs"), ("q2",), ("q2_transfer",))
ALLOWED = ("train-code-check", "train-run-id", "train-env", "train-precheck", "train-start", "train-finish",
           "train-list", "train-cluster", "train-blocked")
STAGE1 = ("s1-plan", "s1-env", "s1-precheck", "start", "finish", "run-id", "cap-h")
# The names of CL that the call replaces (sec. 3, 0 to 2)
REPLACED = ("TODO", "GROUP_PREFIX", "group", "TRAIN_ROLE", "TRAIN_JOB_NAME", "TRAIN_RUN_ID", "EXPECTED_CLUSTER",
            "train_start_record")


def e1_group(stage):
    """CL.group for E1: one W&B group for every stage, without the stage's number."""
    return N.GROUP


def wrap_start(orig):
    def train_start_record(tid, job_id, *args, **kw):
        rec = orig(tid, job_id, *args, **kw)
        if not N.is_test(tid.test):
            raise LedgerError(f"the test name {tid.test!r} is not of the form of spec 15-1 sec. 2")
        rec["cluster"] = CLUSTER
        rec["wandb_group"] = N.GROUP
        rec["seed_role"] = N.seed_role(tid.test)
        rec["e1_code_sha256"] = {rel: sha256_file(REPO / rel) for rel in E1_CODE}
        return rec
    return train_start_record


@contextlib.contextmanager
def e1_names():
    """CL with the replacements of sec. 3 for the block only (also when the block ends with an exception)."""
    saved = {name: getattr(CL, name) for name in REPLACED}
    try:
        CL.TODO = TODO
        CL.GROUP_PREFIX = N.GROUP
        CL.group = e1_group
        CL.TRAIN_ROLE = N.ROLE
        CL.TRAIN_JOB_NAME = N.JOB_PREFIX + "{test}"
        CL.TRAIN_RUN_ID = N.RUN_ID_RE
        CL.EXPECTED_CLUSTER = SLURM_CLUSTER
        CL.train_start_record = wrap_start(saved["train_start_record"])
        yield
    finally:
        for name, value in saved.items():
            setattr(CL, name, value)


def ledger_dir_of(project):
    return Path(project).joinpath(*LEDGER_PARTS)


def check_ledger_dir(ledger_dir, environ=None):
    """LedgerError unless ledger_dir is $PROJECT/ledger/e1/runs (paths compared after resolve())."""
    environ = os.environ if environ is None else environ
    project = environ.get("PROJECT")
    if not project:
        raise LedgerError("PROJECT is not set, so $PROJECT/ledger/e1/runs cannot be told (spec 15-1 sec. 3)")
    got = Path(ledger_dir).resolve()
    for parts in FORBIDDEN_PARTS:
        bad = Path(project).joinpath(*parts).resolve()
        if got == bad or got.is_relative_to(bad):
            raise LedgerError(f"--ledger-dir {ledger_dir} is in $PROJECT/{'/'.join(parts)}, TODO12's place; E1 uses "
                              "only $PROJECT/ledger/e1/runs (spec 15-1 sec. 3)")
    if got != ledger_dir_of(project).resolve():
        raise LedgerError(f"--ledger-dir {ledger_dir} is not $PROJECT/ledger/e1/runs, the only place of E1's "
                          "ledgers (spec 15-1 sec. 3)")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    cmd = argv[0] if argv else ""
    try:
        if cmd in STAGE1:
            raise LedgerError(f"{cmd} is a stage 1 command of TODO12; E1 has no stage 1 (spec 15-1 sec. 3)")
        if cmd == "invalidate":
            raise LedgerError("invalidate is refused: the rule of E1's invalid marks is decided in spec 15-2 "
                              "(spec 15-1 sec. 3)")
        if cmd not in ALLOWED:
            raise LedgerError(f"unknown sub-command {cmd!r} (only {', '.join(ALLOWED)})")
        ap = argparse.ArgumentParser(add_help=False)
        ap.add_argument("--ledger-dir")
        known, _ = ap.parse_known_args(argv[1:])
        if known.ledger_dir is not None:
            check_ledger_dir(known.ledger_dir)
    except (LedgerError, OSError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    with e1_names():
        return CL.main(argv)


if __name__ == "__main__":
    sys.exit(main())
