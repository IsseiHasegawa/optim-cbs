"""exp03 TODO12 stage 3-1 case C (spec 14-5 sec. 3, todo/todo12.md revisions 7 and 8): the ledger commands of the
training jobs on Anvil AI. scripts/track3_cmp_ledger.py is not changed (it is one of the 27 files of revision 7 (7));
this file runs its main() with two things replaced for the call only, and puts them back afterwards:

  - EXPECTED_CLUSTER is anvil, so that train-start passes only with SLURM_CLUSTER_NAME anvil and writes cluster anvil,
    and train-cluster prints anvil;
  - train_start_record, after the original has made the record: wandb_group exp03-step6-muoncmp-s<stage>-anvil,
    seed_role check for the test anvrec (the others keep theirs), anvil_code_sha256 (this file and the Anvil job), and a
    stop if a ledger of the same run_id is in the replica of Bridges-2's ledgers (A and B differ only by the job id, and
    W&B resumes a run of the same id).

Sub-commands: train-code-check, train-run-id, train-env, train-precheck, train-start, train-finish, train-list,
train-cluster, train-blocked, invalidate (as scripts/track3_cmp_ledger.py). Stage 1's are refused (its start writes
the cluster bridges2 as a constant). Every sub-command is refused with a --ledger-dir inside the replicas of
Bridges-2. train-finish is refused for a ledger whose cluster is not anvil. invalidate is run here, not through the
original main(): a ledger of the 20 points' tests needs a reason that starts with one of [caseC:D3a], [caseC:div],
[caseC:rerun] (spec 14-5 sec. 7-5-2); for a dref or anvrec run only the queued jobs of the same name and method stop
it (squeue -u $USER -h -o "%j|%k"; a comment that cannot be read counts as the same method). On Anvil, runs are marked
invalid only with this command. Standard library only (a login node runs it too).
"""
import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import track3_cmp_ledger as CL  # noqa: E402
from track3_ledger import LedgerError, read_ledger, sha256_file  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
CLUSTER = "anvil"
# Spec 14-5 sec. 3 (c): the files of Anvil's job that are not in the ledger's code_sha256
ANVIL_CODE = ("scripts/track3_cmp_ledger_anvil.py", "experiments/exp03_track3_baseline/todo12_anvil_train.sbatch")
# The replicas of Bridges-2's Ocean and home on Anvil (read only; spec 14-5 sec. 1-3 and 2)
REPLICAS = (Path("/anvil/projects/x-cis261753/bridges2_backup_2026-11"),
            Path("/anvil/projects/x-cis261753/bridges2_home_backup_2026-11"))
REPLICA_LEDGER = REPLICAS[0] / "ledger" / "runs"
REC_TEST = "anvrec"
# Spec 14-5 sec. 5: the tests of the 20 points (the A and O of the 8 conditions, dref, anvrec)
POINT_TESTS = ("lr95p1", "lr95p2", "lr95n1", "lr95n2", "lr975n1", "lr975n2", "lr929p1", "lr929p2", CL.DREF_TEST,
               REC_TEST)
# Spec 14-5 sec. 3 and 7-5-2 (revision 8 (3)): the heads of the reason of an invalid mark
HEADS = ("[caseC:D3a]", "[caseC:div]", "[caseC:rerun]")
ALLOWED = ("train-code-check", "train-run-id", "train-env", "train-precheck", "train-start", "train-finish",
           "train-list", "train-cluster", "train-blocked", "invalidate")
STAGE1 = ("s1-plan", "s1-env", "s1-precheck", "start", "finish", "run-id", "cap-h")


def reason_head(reason):
    """The head of an invalid mark's reason (its first word, one of HEADS), or None."""
    words = reason.split(maxsplit=1) if isinstance(reason, str) else []
    return words[0] if words and words[0] in HEADS else None


def in_replica(path):
    p = Path(path).resolve()
    return any(p == r.resolve() or p.is_relative_to(r.resolve()) for r in REPLICAS)


def wrap_start(orig):
    def train_start_record(tid, job_id, *args, **kw):
        rec = orig(tid, job_id, *args, **kw)
        rec["wandb_group"] = f"{CL.GROUP_PREFIX}{tid.stage}-{CLUSTER}"
        if tid.test == REC_TEST:
            rec["seed_role"] = "check"
        rec["anvil_code_sha256"] = {rel: sha256_file(REPO / rel) for rel in ANVIL_CODE}
        same = REPLICA_LEDGER / f"{rec['run_id']}.json"
        if same.exists():
            raise LedgerError(f"{same} exists: a ledger of the same run_id is in the replica of Bridges-2's ledgers; "
                              "W&B would resume that run (spec 14-5 sec. 3 (d))")
        return rec
    return train_start_record


def ledgers_of(ledger_dir, job):
    return [r for r in CL.load_all(ledger_dir) if r.get("job_id") == str(job)]


def same_method_names(ledger_dir, job, read_queue):
    """The queue_names of CL.invalidate for a dref or anvrec run (spec 14-5 sec. 3): the queued jobs of the run's job
    name whose comment names the run's method, or whose comment cannot be read (they refuse the mark)."""
    def names():
        recs = [r for r in ledgers_of(ledger_dir, job) if CL.is_train(r)]
        if len(recs) != 1 or not recs[0].get("cmp_method"):
            raise LedgerError(f"job {job} has {len(recs)} training ledgers (1 with a cmp_method expected); the jobs of "
                              "its method in the queue cannot be told")
        rec = recs[0]
        name, method = CL.train_job_name(rec["stage"], rec["test"]), rec["cmp_method"]
        out = []
        for n, comment in read_queue():
            if n != name:
                continue
            words = comment.split()
            readable = (len(words) == 4 and words[1] in CL.PAIR_OF and re.fullmatch(r"B[1-9][0-9]*", words[2])
                        and words[3] == rec["test"])
            if not readable or words[1] == method:
                out.append(n)
        return out
    return names


def invalidate(ledger_dir, job, reason, read_queue=None):
    """CL.invalidate with the head of the reason checked for the 20 points' ledgers (spec 14-5 sec. 3, 7-5-2)."""
    read_queue = read_queue or CL.queue_name_comments
    mine = [r for r in ledgers_of(ledger_dir, job) if r.get("stage") == 3 and r.get("test") in POINT_TESTS]
    head = reason_head(reason)
    if mine and head is None:
        raise LedgerError(f"job {job} is a run of case C ({', '.join(r['run_id'] for r in mine)}); its reason must "
                          f"start with {', '.join(HEADS)} (spec 14-5 sec. 7-5-2, todo12.md revision 8 (3)); nothing "
                          "is written")
    # Decision 22: the original refuses to mark a ledger again, so a wrong head on a check_failed run (S.run_state's
    # form, read from the ledger only) could never be undone. S.run_state does not take a divergence of a run whose
    # tree changed as a divergence (track3_cmp_s31.py line 452), so such a run is check_failed too (revision 5)
    failed = [r["run_id"] for r in mine if r.get("run_check_ok") is False and r.get("final_step") == r.get("train_steps")
              and (r.get("diverged") is not True or r.get("tree_changed") is True)]
    if failed and head in (HEADS[1], HEADS[2]):
        raise LedgerError(f"{', '.join(failed)} reached step K and its record check did not pass (check_failed): D4 "
                          f"ends only with {HEADS[0]}; {head} is refused (spec 14-5 sec. 3, decision 22); nothing is "
                          "written")
    return CL.invalidate(ledger_dir, job, reason, queue_names=same_method_names(ledger_dir, job, read_queue),
                         queue_jobs=read_queue)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    cmd = argv[0] if argv else ""
    try:
        if cmd in STAGE1:
            raise LedgerError(f"{cmd} is a stage 1 command; stage 1 does not run on Anvil (its start writes the cluster "
                              "bridges2, spec 14-5 sec. 3)")
        if cmd not in ALLOWED:
            raise LedgerError(f"unknown sub-command {cmd!r} (only {', '.join(ALLOWED)})")
        ap = argparse.ArgumentParser(add_help=False)
        ap.add_argument("--ledger-dir")
        ap.add_argument("--run-id")
        known, _ = ap.parse_known_args(argv[1:])
        if known.ledger_dir is not None and in_replica(known.ledger_dir):
            raise LedgerError(f"--ledger-dir {known.ledger_dir} is inside a replica of Bridges-2; it is read only "
                              "(spec 14-5 sec. 2 and 3)")
        if cmd == "invalidate":
            ip = argparse.ArgumentParser(prog="track3_cmp_ledger_anvil.py invalidate")
            for name in ("--job", "--reason", "--ledger-dir"):
                ip.add_argument(name, required=True)
            args = ip.parse_args(argv[1:])
            _, warnings = invalidate(args.ledger_dir, args.job, args.reason)
            for w in warnings:
                print(f"WARNING: {w}", file=sys.stderr)
            return 0
        if cmd == "train-finish" and known.run_id and known.ledger_dir:
            rec = read_ledger(Path(known.ledger_dir) / f"{known.run_id}.json")
            if rec.get("cluster") != CLUSTER:
                raise LedgerError(f"{known.run_id} has the cluster {rec.get('cluster')!r}, not {CLUSTER}; this "
                                  "command ends only Anvil's runs (spec 14-5 sec. 3)")
    except (LedgerError, OSError, ValueError, KeyError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    saved = CL.EXPECTED_CLUSTER, CL.train_start_record
    CL.EXPECTED_CLUSTER, CL.train_start_record = CLUSTER, wrap_start(saved[1])
    try:
        return CL.main(argv)
    finally:
        CL.EXPECTED_CLUSTER, CL.train_start_record = saved


if __name__ == "__main__":
    sys.exit(main())
