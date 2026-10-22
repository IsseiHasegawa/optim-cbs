"""P3-C7 diagnostic of README "P3-C7: clarification before job 2 (P3C7-C1)" (decided 2026-10-22 03:02 EDT): the final.pt
of R4 (job 2) against R3 (job 1) for the four methods, by the bit-identity rule of "Criteria", with the validity checks
(i) the self-test on R3 (R3 loaded twice), (ii) the saved arguments of R3 and R4 against the run list, and (iii) job 1's
R3-R1 comparison reproduced here (equal, n_different and first difference as in job 1's compare JSON). Only functions
of p3c7_compare.py and p3c7_runs.py (unchanged since 5aa8058) are used.

Run once on a Bridges-2 login node after job 2 has ended, from the repository root (~/soap-cbs):
  $PROJECT/envs/soap/bin/python experiments/exp01_pilot/explore/p3c7_diag_2026-10-22/diag_r4_r3_ckpt.py \
      <job 1 id> <job 2 id>
Writes $PROJECT/exp01/P3C7/diag_R4_R3_<job 2 id>.json (never overwritten; non-finite values as null). One method's
checkpoints are loaded at a time (at most two final.pt in memory).
A method whose files cannot be loaded or compared is recorded with its error and valid false; the others go on.
The code check (p3c7_compare.py and p3c7_runs.py equal to 5aa8058, a clean tree) and the identity of job 1's compare
JSON are part of "valid". Before the run: sha256sum -c $PROJECT/exp01/P3C7/sha256_job1_ckpt_before_job2.txt.
Exit 0: written, every check passed for every method. 1: written, a check failed (no reading, P3C7-C1). 3: not
written (an argument error, an existing output, an unexpected exception before writing).
"""
import json
import socket
import subprocess
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2]))  # experiments/exp01_pilot

import torch  # noqa: E402

import p3c7_compare as C  # noqa: E402
import p3c7_runs as R  # noqa: E402

KEYS = ("equal", "n_different", "first_difference")
CODE_COMMIT = "5aa80585960576ee96d4a7f0529a114d874edf44"
CODE_FILES = ("experiments/exp01_pilot/p3c7_compare.py", "experiments/exp01_pilot/p3c7_runs.py")


def final_pt(project, job, method, tag, job_id):
    return Path(R.ckpt_dir(project)) / R.run_id(R.find_run(job, method, tag), job_id) / "final.pt"


def as_json(x):
    return json.loads(json.dumps(C.strict(x, "", []), allow_nan=False))


def code_check():
    def git(*a):
        return subprocess.run(["git", "-C", str(R.REPO), "--no-optional-locks", *a], capture_output=True, text=True)
    same = git("diff", "--quiet", CODE_COMMIT, "HEAD", "--", *CODE_FILES)
    status = git("status", "--porcelain")
    return dict(code_commit=CODE_COMMIT, files=list(CODE_FILES), same_as_code_commit=same.returncode == 0,
                status_porcelain=status.stdout, clean=status.returncode == 0 and status.stdout == "",
                ok=same.returncode == 0 and status.returncode == 0 and status.stdout == "")


def compare_method(project, ref, m, j1, j2):
    e = dict(files={t: str(final_pt(project, job, m, t, jid))
                    for t, job, jid in (("R1", 1, j1), ("R3", 1, j1), ("R4", 2, j2))})
    a3 = C.load(final_pt(project, 1, m, "R3", j1))
    b3 = C.load(final_pt(project, 1, m, "R3", j1))
    st = C.self_test(a3, b3, m, True)  # (i)
    del b3
    e["self_test"] = st
    e["saved_args_R3"] = C.check_saved_args(a3, R.saved_args(R.find_run(1, m, "R3"), j1, None, project))  # (ii)
    a1 = C.load(final_pt(project, 1, m, "R1", j1))
    ctrl = as_json(C.compare_checkpoints(a3, a1, True))  # (iii)
    del a1
    job1 = next(p for p in ref["methods"][m]["pairs"] if p["pair"] == "R3-R1")["comparison"]
    e["control_R3_R1"] = {k: ctrl[k] for k in KEYS}
    e["control_job1"] = {k: job1[k] for k in KEYS}
    e["control_matches_job1"] = all(ctrl[k] == job1[k] for k in KEYS)
    a4 = C.load(final_pt(project, 2, m, "R4", j2))
    e["saved_args_R4"] = C.check_saved_args(a4, R.saved_args(R.find_run(2, m, "R4"), j2, j1, project))  # (ii)
    e["valid"] = bool(st["passed"] and not e["saved_args_R3"] and not e["saved_args_R4"]
                      and e["control_matches_job1"])
    e["R4_R3"] = C.compare_checkpoints(a4, a3, True)
    return e


def main(argv):
    if len(argv) != 2:
        print("usage: diag_r4_r3_ckpt.py <job 1 id> <job 2 id>", file=sys.stderr)
        return 3
    j1, j2 = R.check_id(argv[0], None), R.check_id(argv[1], None)
    project = R.environ_project()
    out = Path(project) / "exp01" / "P3C7" / f"diag_R4_R3_{j2}.json"
    if out.exists():
        print(f"ERROR: {out} exists; never overwritten", file=sys.stderr)
        return 3
    ref = json.loads(Path(R.compare_json(project, j1)).read_text())
    ref_ok = (ref.get("job") == 1 and ref.get("job_id") == j1 and ref.get("valid") is True
              and set(ref.get("methods") or {}) == set(R.METHODS))
    code = code_check()
    t0, methods = time.time(), {}
    all_valid = ref_ok and code["ok"] and project == R.PROJECT
    for m in R.METHODS:
        try:
            e = compare_method(project, ref, m, j1, j2)
        except Exception as exc:  # recorded, the other methods go on (P3C7-C1: a failed check is reported)
            e = dict(valid=False, error=repr(exc), traceback=traceback.format_exc())
        all_valid = all_valid and e["valid"]
        methods[m] = e
        if "error" in e:
            print(f"{m}: valid False, error {e['error']}", flush=True)
        else:
            print(f"{m}: valid {e['valid']} (self-test {e['self_test']['passed']}, saved args R3 "
                  f"{len(e['saved_args_R3'])} / R4 {len(e['saved_args_R4'])} mismatches, control R3-R1 as job 1: "
                  f"{e['control_matches_job1']}); R4-R3 equal {e['R4_R3']['equal']}, n_different "
                  f"{e['R4_R3']['n_different']}", flush=True)
    doc = dict(script=str(HERE.relative_to(HERE.parents[4])), readme="P3-C7: clarification before job 2 (P3C7-C1)",
               written_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"), host=socket.gethostname().split(".")[0],
               torch=torch.__version__, commit=C.head_commit(), job1_id=j1, job2_id=j2, project=project,
               project_is_run_list_project=project == R.PROJECT, job1_compare_json_ok=ref_ok, code_check=code,
               seconds=time.time() - t0, valid=all_valid, methods=methods)
    C.write_new(out, doc)
    print(f"written: {out}")
    return 0 if all_valid else 1


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except Exception:
        traceback.print_exc()
        sys.exit(3)
