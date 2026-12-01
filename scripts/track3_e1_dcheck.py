"""exp03 TODO13 (E1, todo/todo13.md), spec 15-1 sec. 7: the verdict of the DeltaAI check (todo13 sec. 13), the two
runs chkrec (muonh, rec, 1x, K 3,250, seed 0) and chkdref (muonh, dang, 4x, K 813, seed 0) against the Anvil runs of
todo12.md revision 7 (4), rec_muonh (job 22145734) and dref_muonh (job 22145736) in the four of
results/todo12_s31_select.json. Standard library only (a DeltaAI login node runs it).

    status [--ledger-dir <dir>]
        one line per test from the ledgers only (no value is read): test=<t> state=<s> runs=<n> valid=<n>
        running=<n> counted=<yes|no> diverged=<yes|no> latest_valid_job=<job or ->
    judge --out <json> [--ledger-dir <dir>]
        the verdict: PASS, NEEDS_CHECK, INCOMPLETE or DIVERGED. Unless it is INCOMPLETE, <json> (the file committed as
        experiments/exp03_track3_baseline/results/todo13_dcheck.json) and $PROJECT/e1/dcheck/dcheck_values.json are
        written; neither is overwritten.

A counted run (todo12.md line 775, read with DeltaAI's counted conditions, the block of expected values of
todo13_deltaai_train.sbatch): a ledger in $PROJECT/ledger/e1/runs without an invalid mark, cluster deltaai and
slurm_cluster_name, pip freeze's SHA-256, the versions (torch, CUDA, cuDNN, NCCL, triton, of their types) and the GPU's
name as expected, the identity of the test (muonh, its setting, B, K, seed 0, no CMP_MU, multiplier 1, the record on,
no saves), the seven files training reads as stage 3's table, the manifest's SHA-256, status complete, run_check_ok,
code_in_log_matches, K rows of the matrix record and tree_changed not true. Of several, the smallest job id.
A test's runs, valid and invalid, are at most 3 (U12); a test with 3 runs and no counted run is exhausted.
The verdict: DIVERGED if a valid run of either test diverged; else INCOMPLETE unless both tests have a counted run;
else for each test d = DeltaAI - Anvil (the 5-decimal texts), and |d| / sqrt(2) >= 0.004 (d * d / 2 >= 0.004^2, as E4)
needs a check; NEEDS_CHECK if either needs one, else PASS.
What the screen and <json> hold (todo13 sec. 12, spec 15-1 sec. 7): the verdict, each test's state and whether it needs
a check, run_id, DeltaAI's counted conditions (the versions, the GPU's name, pip freeze's SHA-256,
SLURM_CLUSTER_NAME) and the seconds per step (the ledger's step_seconds, from train_time). No loss value and no d: those
go to $PROJECT/e1/dcheck/dcheck_values.json only, which is not committed before E1's values are opened.
"""
import argparse
import json
import os
import re
import sys
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import track3_cmp_ledger as CL  # noqa: E402
import track3_e1_ledger as LE  # noqa: E402
import track3_sweep_ledger as SL  # noqa: E402
from track3_ledger import LedgerError, now_text  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
JOB = REPO / "experiments" / "exp03_track3_baseline" / "todo13_deltaai_train.sbatch"
SELECT = REPO / "experiments" / "exp03_track3_baseline" / "results" / "todo12_s31_select.json"
BLOCK = ("# --- expected values (spec 15-1 sec. 4) ---", "# --- end of expected values ---")
VALUES_PARTS = ("e1", "dcheck", "dcheck_values.json")
BOUND = Fraction(1, 250) ** 2
MAX_RUNS = 3
LOSS_TEXT = re.compile(r"[0-9]+\.[0-9]{5}")
# test -> its identity and the Anvil run it is compared with (todo12.md revision 7 (4), spec 15-1 sec. 1-1)
CHECKS = {
    "chkrec": dict(setting="rec", batch=524288, steps=3250, anvil="rec_muonh", anvil_job="22145734"),
    "chkdref": dict(setting="dang", batch=2097152, steps=813, anvil="dref_muonh", anvil_job="22145736"),
}
VERSION_KEYS = ("torch", "cuda", "cudnn", "nccl", "triton")


def expected(job=None):
    """{name: value} of the block of expected values of the DeltaAI job (the values its checks use)."""
    lines = Path(job or JOB).read_text().splitlines()
    try:
        i, j = lines.index(BLOCK[0]), lines.index(BLOCK[1])
    except ValueError:
        raise LedgerError(f"{job or JOB} has no block of expected values (spec 15-1 sec. 4)")
    out = {}
    for line in lines[i + 1:j]:
        m = re.fullmatch(r'([A-Z_]+)=(?:"([^"]*)"|(\S*))', line)
        if m:
            out[m[1]] = m[2] if m[2] is not None else m[3]
    want = ("WANT_TORCH", "WANT_CUDA", "WANT_CUDNN", "WANT_NCCL", "WANT_TRITON", "WANT_PIP_SHA", "WANT_MANIFEST_SHA",
            "WANT_GPU", "WANT_CLUSTER")
    missing = [k for k in want if not out.get(k)]
    if missing:
        raise LedgerError(f"the block of expected values has no {', '.join(missing)}")
    return out


def counted_problems(rec, test, want):
    """[why] the ledger is not a counted run of test (empty: counted)."""
    c = CHECKS[test]
    versions = dict(torch=want["WANT_TORCH"], cuda=want["WANT_CUDA"], cudnn=int(want["WANT_CUDNN"]),
                    nccl=want["WANT_NCCL"], triton=want["WANT_TRITON"])
    software = rec.get("software") if isinstance(rec.get("software"), dict) else {}
    rules = [
        ("invalid", SL.is_invalid(rec)),
        ("cluster", rec.get("cluster") != LE.CLUSTER),
        ("slurm_cluster_name", rec.get("slurm_cluster_name") != want["WANT_CLUSTER"]),
        ("pip_freeze_sha256", rec.get("pip_freeze_sha256") != want["WANT_PIP_SHA"]),
        ("gpu_name", rec.get("gpu_name") != want["WANT_GPU"]),
        ("manifest_sha256", rec.get("manifest_sha256") != want["WANT_MANIFEST_SHA"]),
    ]
    for k, v in versions.items():
        got = software.get(k)
        rules.append((f"software.{k}", type(got) is not type(v) or got != v))
    ident = (rec.get("stage"), rec.get("test"), rec.get("cmp_method"), rec.get("setting"), rec.get("batch_tokens"),
             rec.get("train_steps"), rec.get("seed"), rec.get("mu"), rec.get("lr_mult"), rec.get("record_matrix"),
             rec.get("save_steps"))
    rules.append(("identity", ident != (3, test, "muonh", c["setting"], c["batch"], c["steps"], 0, None, 1.0, True,
                                        [])))
    code = rec.get("code_sha256") if isinstance(rec.get("code_sha256"), dict) else {}
    rules.append(("code_sha256", any(code.get(p) != h for p, h in CL.TRAIN_CODE_SHA256_S3.items())))
    rules += [
        ("status", rec.get("status") != "complete"),
        ("run_check_ok", rec.get("run_check_ok") is not True),
        ("code_in_log_matches", rec.get("code_in_log_matches") is not True),
        ("matrix_rows", rec.get("matrix_rows") != rec.get("train_steps")),
        ("tree_changed", rec.get("tree_changed") is True),
    ]
    return [name for name, bad in rules if bad]


def load(ledger_dir):
    """{test: [ledgers, valid and invalid]} of the two tests, read with E1's names."""
    with LE.e1_names():
        recs = CL.train_runs(ledger_dir, valid_only=False)
    out = {t: [] for t in CHECKS}
    for r in recs:
        if r.get("stage") == 3 and r.get("test") in out:
            out[r["test"]].append(r)
    for t in out:
        out[t].sort(key=lambda r: int(r.get("job_id") or 0))
    return out


def test_state(test, runs, want):
    valid = [r for r in runs if not SL.is_invalid(r)]
    counted = [r for r in valid if not counted_problems(r, test, want)]
    diverged = [r for r in valid if r.get("diverged") is True]
    running = [r for r in valid if r.get("status") == "running"]
    if diverged:
        state = "diverged"
    elif counted:
        state = "counted"
    elif running:
        state = "running"
    elif len(runs) >= MAX_RUNS:
        state = "exhausted"
    elif runs:
        state = "not_counted"
    else:
        state = "none"
    return dict(test=test, state=state, runs=len(runs), valid=len(valid), running=len(running),
                counted=counted[0] if counted else None, diverged=bool(diverged),
                latest_valid_job=valid[-1]["job_id"] if valid else None)


def states(ledger_dir, want):
    runs = load(ledger_dir)
    return [test_state(t, runs[t], want) for t in CHECKS]


def status_line(s):
    return (f"test={s['test']} state={s['state']} runs={s['runs']} valid={s['valid']} running={s['running']} "
            f"counted={'yes' if s['counted'] else 'no'} diverged={'yes' if s['diverged'] else 'no'} "
            f"latest_valid_job={s['latest_valid_job'] or '-'}")


def anvil_values(select=None):
    """{test: (Anvil run_id, its loss text)} from the four of results/todo12_s31_select.json; LedgerError (without a
    value in it) if an entry is missing, not usable, of another job or not a 5-decimal text."""
    path = Path(select or SELECT)
    data = json.loads(path.read_text())
    four = {e.get("name"): e for e in data.get("four") or [] if isinstance(e, dict)}
    out = {}
    for t, c in CHECKS.items():
        e = four.get(c["anvil"])
        if e is None:
            raise LedgerError(f"{path}: the four has no {c['anvil']}")
        rid = e.get("run_id")
        if e.get("state") != "usable" or not isinstance(rid, str) or not rid.endswith(f"_j{c['anvil_job']}"):
            raise LedgerError(f"{path}: {c['anvil']} is not the usable run of job {c['anvil_job']} (todo12.md "
                              "revision 7 (4))")
        if not isinstance(e.get("anvil"), str) or not LOSS_TEXT.fullmatch(e["anvil"]):
            raise LedgerError(f"{path}: the value of {c['anvil']} is not a 5-decimal text")
        out[t] = (rid, e["anvil"])
    return out


def judge(ledger_dir, want, select=None):
    """(verdict, [state], {test: values}) where values hold the loss texts and d (never shown or committed)."""
    sts = states(ledger_dir, want)
    if any(s["diverged"] for s in sts):
        return "DIVERGED", sts, {}
    if not all(s["counted"] for s in sts):
        return "INCOMPLETE", sts, {}
    anvil = anvil_values(select)
    values = {}
    for s in sts:
        rec = s["counted"]
        text = rec.get("final_val_loss_text")
        if not isinstance(text, str) or not LOSS_TEXT.fullmatch(text):
            raise LedgerError(f"{rec['run_id']}: its final_val_loss_text is not a 5-decimal text")
        d = Fraction(text) - Fraction(anvil[s["test"]][1])
        need = d * d / 2 >= BOUND
        s["needs_check"] = need
        values[s["test"]] = dict(deltaai_run_id=rec["run_id"], deltaai=text, anvil_run_id=anvil[s["test"]][0],
                                 anvil=anvil[s["test"]][1], d=str(Decimal(text) - Decimal(anvil[s["test"]][1])),
                                 needs_check=need)
    verdict = "NEEDS_CHECK" if any(s["needs_check"] for s in sts) else "PASS"
    return verdict, sts, values


def public(verdict, sts):
    """What the screen and the committed JSON hold: no loss value, no d."""
    tests = {}
    for s in sts:
        rec = s["counted"]
        row = dict(state=s["state"], runs=s["runs"], needs_check=s.get("needs_check"),
                   run_id=rec["run_id"] if rec else None)
        if rec:
            row["counted_conditions"] = dict(
                versions={k: (rec.get("software") or {}).get(k) for k in VERSION_KEYS}, gpu_name=rec.get("gpu_name"),
                pip_freeze_sha256=rec.get("pip_freeze_sha256"), slurm_cluster_name=rec.get("slurm_cluster_name"))
            row["step_seconds"] = rec.get("step_seconds")
        tests[s["test"]] = row
    return dict(spec="15-1 sec. 7", todo="todo13", verdict=verdict, tests=tests)


def write_new(path, obj):
    path = Path(path)
    if path.exists():
        raise LedgerError(f"{path} exists; it is not overwritten")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x") as f:
        f.write(json.dumps(obj, indent=2, sort_keys=True) + "\n")


def main(argv=None, environ=None):
    environ = os.environ if environ is None else environ
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("status", "judge"):
        p = sub.add_parser(name)
        p.add_argument("--ledger-dir", default="")
        if name == "judge":
            p.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    try:
        project = environ.get("PROJECT")
        if not project:
            raise LedgerError("PROJECT is not set")
        ledger_dir = args.ledger_dir or str(LE.ledger_dir_of(project))
        LE.check_ledger_dir(ledger_dir, environ)
        want = expected()
        if args.cmd == "status":
            for s in states(ledger_dir, want):
                print(status_line(s))
            return 0
        verdict, sts, values = judge(ledger_dir, want)
        pub = public(verdict, sts)
        print(f"verdict {verdict}")
        for t, row in pub["tests"].items():
            need = {True: "yes", False: "no", None: "-"}[row["needs_check"]]
            print(f"{t} state {row['state']} runs {row['runs']} needs_check {need} run {row['run_id'] or '-'}")
        if verdict == "INCOMPLETE":
            print("INCOMPLETE: nothing is written")
            return 0
        out = Path(args.out)
        values_path = Path(project).joinpath(*VALUES_PARTS)
        for p in (out, values_path):
            if p.exists():
                raise LedgerError(f"{p} exists; it is not overwritten")
        stamp = now_text()
        write_new(values_path, dict(spec="15-1 sec. 7", todo="todo13", verdict=verdict, written_at=stamp,
                                    tests=values))
        write_new(out, dict(pub, written_at=stamp))
        print(f"written: {out} (no value), {values_path} (the values; not committed before E1's values are opened)")
        return 0
    except (LedgerError, OSError, ValueError, KeyError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
