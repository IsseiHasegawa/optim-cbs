"""exp03 TODO12 stage 2 (spec 14-3 sec. 8, todo/todo12.md "段階2"): the verdicts of the reproduction of MuonW and MuonH.
Standard library only.

    python scripts/track3_cmp_s2_check.py --ledger-dir <dir> --out <path>

Run on a Bridges-2 login node in ~/soap-cbs-muoncmp with $PROJECT/envs/soap/bin/python after the 6 stage 2 jobs have
all ended, with --out outside the tree ($PROJECT/runs/exp03/todo12_s2/); the output is never overwritten. It does not
run while a stage 2 job (exp03-todo12-s2-repro) is in squeue -u $USER (spec 14-3 revision 2, R13), and it reads the
runs' directories and the Slurm outputs under logs/ of this tree (R4, R9, R14); what it needs and cannot read stops it.

The stage 2 runs: ledgers with todo=todo12, stage=2, role=step6_muoncmp_s2_repro and no invalid mark. A run is judged
(todo12.md stage 2 "判定") if its status is complete and cluster=bridges2, setting=rec, batch_tokens=524288,
train_steps=3250, mu null, lr_mult 1, record_matrix true, save_steps empty, the seven files of code_sha256 equal to
track3_cmp_ledger.TRAIN_CODE_SHA256, code_in_log_matches true, run_check_ok true and tree_changed not true; one run of
each method (muonw, muonh) and seed (0, 1, 2). Of two or more such runs of one method and seed, the one with the
smallest job id is judged and the others are left out as duplicates (R3, a rule that does not look at the values).
Per method (J1), in this order:
  - stopped if one of its valid stage 2 runs diverged (the ledger's mark, or for a run that is not complete NaN or Inf
    in its Track 3 log's val lines, R9), or ran to step K but run_check_ok is not true;
  - incomplete if a valid run of it reached step K but is not judged (other than a duplicate; R4), or if it has an
    invalid run that reached step K or diverged (revision 4, R16) and one of its judged runs did not start
    (start_epoch) after the latest invalidated_at of such runs (revision 3, R14, which revised revision 2's R5);
  - incomplete with fewer than 3 judged runs;
  - else, with the 3 seeds: mean of the 3 final_val_loss_text values (exact fractions), diff = mean - the reference
    (the mean of the record's 10 logs at step 3,250), and pass if diff^2 x 30/13 < (1/250)^2, fail otherwise (either
    side): |diff| / sqrt(1/3 + 1/10) < 0.004 without a square root; the statistic itself is shown as a float only.
"Reached step K" is track3_cmp_ledger.step_k_state: the ledger, the Track 3 log, metrics.jsonl, the Slurm output.
Before any verdict, for every invalid run that reached step K or diverged: its invalidated_at must be a time with its
offset (R14) and later than the run's end_time, or its start_time without one (R21, a clock that is far off); else
the check stops with no verdict. So does an invalid run whose state cannot be told (R16).
The machinery (J3, todo12.md stage 2 "仕組みの判定"), per method, over its judged runs: status complete, run_check_ok
true, matrix_rows 3,250, wandb_status ok and a wandb_url (R11). incomplete if fewer than 3 (R6) or if the method's J1
is stopped or incomplete (revision 3, R15; the runs and items that do not hold are still listed), else fail (with the
runs and items) if one does not hold, else pass. A pair goes to stage 3 only if both J1 and J3 of its method pass.
Recorded only (not in the verdicts): each value, the standard deviation of the 3 (n - 1), whether each value lies within
the record's 10, the elapsed time, step_seconds, the largest GPU memory, val_curve, each run's commit and whether the
judged runs' commits are all the same (R13).
"""
import argparse
import getpass
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import track3_cmp_ledger as CL  # noqa: E402  (standard library only)

REPO = Path(__file__).resolve().parent.parent
STAGE, TEST = 2, "repro"
ROLE = CL.train_role(STAGE, TEST)
METHODS = ("muonw", "muonh")
PAIR_OF = {"muonw": "w", "muonh": "h"}
SEEDS = (0, 1, 2)
SETTING, B, K = "rec", 524288, 3250
THRESHOLD = Fraction(1, 250)  # 0.004 (T2)
SCALE = Fraction(30, 13)  # 1 / (1/3 + 1/10): 3 of ours against the record's 10
PASS, FAIL, INCOMPLETE, STOPPED = "pass", "fail", "incomplete", "stopped"
JOB_NAME = CL.train_job_name(STAGE, TEST)

# todo12.md stage 2 "参照値" (T3): Modded-NanoGPT 4ea6b93, each log's step:3250/3250 val_loss value as printed (5
# decimals), in the order of third_party/modded_nanogpt/SOURCE.md, with the SHA-256 SOURCE.md gives for the whole log
REFERENCE = {
    "muonw": dict(
        record="#36", folder="records/track_3_optimization/results/20260610_tuned_baseline_3250",
        mean=Fraction(3278659, 1000000),
        logs=(
            ("263ea3c4-2b13-4adf-8a71-0410386b20e1.txt",
             "0755b91d9ac3ff993da40dedffa71515c644b2c0c61850d878e00713d0319646", "3.27722"),
            ("556e61b9-efe1-44af-a16c-58e4a3371aea.txt",
             "00ec5da65eb0854d19a811f383ee4d25408d4aeabec7f5087e1c7e9d2b87121e", "3.27941"),
            ("55cb8434-a6e6-4056-aeca-e105682c8ff7.txt",
             "539001bc238b672e130e29ba25737ef6efa0b6b9f5cc6b3bc11b859ebb2b70a4", "3.27699"),
            ("629ead24-9ba5-4853-b60f-2fc4344fe066.txt",
             "516bec49c3ae477cb3d33e10031c0f84fb8be08e636045c324a7460f31d2a974", "3.28091"),
            ("78db13a0-5ec8-46bd-871c-8a19e9f61015.txt",
             "3c4134269210ceb58f110f2a56d82ed584065b816360c3fdff0751d538ffb17f", "3.27822"),
            ("a7c375e8-c0f3-404b-8522-7b1fd91c7236.txt",
             "4dddba4f068e7d0eb625ca9f338f662dd8151fd98f4e4fafceb65b905202509f", "3.28034"),
            ("b199590f-f4a3-47a6-bc5a-aeef94b92000.txt",
             "b3cb9fb940c207076eae1f458f18bb4ede1f7875c85b87503aaf75c1cdbe96ff", "3.27873"),
            ("c67512ee-2070-4733-9769-573116e14ad5.txt",
             "0d6a2b69a55634f306463fa50226e75e2eb55efabbcc9f93af6117350f8bdbc1", "3.27932"),
            ("f0bcca7d-a146-4cf8-a7c3-ba36733928f4.txt",
             "0ea6ab1e0e057efff674f1b4c1c92577e66f78dcae04a14e59066a297a90c7b8", "3.27720"),
            ("fc5b73a0-d67d-4b00-a5dc-934fa01c1505.txt",
             "5628e7b555b80931b4384bbfd545b5838ecd709760fdfa5b15838b888433f57d", "3.27825"),
        )),
    "muonh": dict(
        record="#37", folder="records/track_3_optimization/results/20260611_muonh_tuned_aux_3250",
        mean=Fraction(655727, 200000),
        logs=(
            ("50b78dd2-73fc-4762-a232-ef3c0af7b214.txt",
             "3f3f55598e13f71e23de415652e4a2b2595f89419e208bbf184478652e361eac", "3.27796"),
            ("6a9f2a78-47e2-4153-b817-8727d4d19bd8.txt",
             "3b891427dcc15ade4cef8166d80e3e90c470dab5637be311d668406292330aba", "3.27833"),
            ("6e92fa16-0420-4f78-adf8-c02cfc4b4ea5.txt",
             "f3182fbfd8aa2cf3ace8e38f9c1c06ed533781c879c2ed3b8c66d24c4dd2eb3f", "3.27826"),
            ("8a063d14-af51-4efc-a1db-beb115251a21.txt",
             "0266f15492bcdfd88312a3012a4490cb3b853d0cf75eca60dffdbaf3592b103c", "3.27747"),
            ("93140757-20a2-4f9a-92d3-af71f1a6baad.txt",
             "7016302e24eea1a5b3e88a36118a5986f65cc3eda07194897fcecb6f49fb70df", "3.28087"),
            ("9e0afb2c-4fb8-446e-a6b9-e876d191d2bd.txt",
             "86d8395aa0c89fd2458a5813c61593e082a41af9c976e94240eb4201b952d707", "3.27716"),
            ("bb99661c-92e0-4691-8168-246d3b47a340.txt",
             "23879b6455b4fd8c3c41c21ebdd54a87f3bdd28bb4a64ab72a36b33eb73eb19a", "3.28056"),
            ("eeb36a9a-3a2f-4b6b-bebc-0bc1e37997a0.txt",
             "de4a0416c0484f5dd51c8abb8706994e74d4325866e6965e4cc6ec61d680a8e5", "3.27945"),
            ("f02084f1-2e1e-403c-8ba9-812017e6e638.txt",
             "cbd0ec586f5377bbce81f607d20df8099216abc0ea42ae7cd979086a723fb370", "3.27802"),
            ("f6649181-6de2-4d67-b243-2b18adb9d594.txt",
             "30ea192771f8624bed67c08f7617b394365d9d83dc73cd0df41f5c52547090e9", "3.27827"),
        )),
}


class S2Error(Exception):
    pass


def ref_values(method):
    return [Fraction(v) for _, _, v in REFERENCE[method]["logs"]]


def check_reference():
    """The constant means are the means of the 10 texts (a typo in either stops here)."""
    for m, ref in REFERENCE.items():
        vals = ref_values(m)
        if len(vals) != 10 or sum(vals) / len(vals) != ref["mean"]:
            raise S2Error(f"the reference of {m}: the mean of its {len(vals)} values is {sum(vals) / len(vals)}, "
                          f"the constant is {ref['mean']}")


def below_threshold(diff_squared):
    """The comparison of T2: diff^2 x 30/13 < (1/250)^2, in exact fractions. Taking the square lets the tests put a
    value exactly on the boundary (|diff| itself is irrational there)."""
    return diff_squared * SCALE < THRESHOLD * THRESHOLD


def passes(diff):
    """|diff| / sqrt(1/3 + 1/10) < 0.004, without a square root (T2)."""
    return below_threshold(diff * diff)


def statistic(diff):
    """|diff| / sqrt(1/3 + 1/10) as a float, for display only."""
    return abs(float(diff)) / math.sqrt(13 / 30)


def std(values):
    """The standard deviation (n - 1) of exact fractions, as a float."""
    n = len(values)
    mean = sum(values) / n
    return math.sqrt(float(sum((v - mean) ** 2 for v in values) / (n - 1)))


def load(ledger_dir):
    """[(path, record)] of the stage 2 ledgers (invalid ones included; the callers leave them out)."""
    out = []
    for path in sorted(Path(ledger_dir).glob(f"{CL.group(STAGE)}_*.json")):
        rec = json.loads(path.read_text())
        if (rec.get("experiment") == CL.EXPERIMENT and rec.get("todo") == CL.TODO and rec.get("stage") == STAGE
                and rec.get("role") == ROLE):
            out.append((path, rec))
    return out


def exclusion_reasons(rec):
    """Why a valid stage 2 run is not judged (empty if it is judged); todo12.md stage 2 "判定"."""
    out = []
    if rec.get("status") != "complete":
        out.append(f"status {rec.get('status')!r}, not complete")
    if rec.get("cmp_method") not in METHODS:
        out.append(f"method {rec.get('cmp_method')!r}, not {' or '.join(METHODS)}")
    if rec.get("seed") not in SEEDS or isinstance(rec.get("seed"), bool):
        out.append(f"seed {rec.get('seed')!r}, not one of {SEEDS}")
    for key, want in (("cluster", CL.CLUSTER), ("setting", SETTING), ("batch_tokens", B), ("train_steps", K)):
        if rec.get(key) != want:
            out.append(f"{key} {rec.get(key)!r}, not {want!r}")
    if rec.get("mu") is not None:
        out.append(f"mu {rec.get('mu')!r}, not null")
    if rec.get("lr_mult") != 1 or isinstance(rec.get("lr_mult"), bool):
        out.append(f"lr_mult {rec.get('lr_mult')!r}, not 1")
    if rec.get("record_matrix") is not True:
        out.append(f"record_matrix {rec.get('record_matrix')!r}, not true")
    if rec.get("save_steps") != []:
        out.append(f"save_steps {rec.get('save_steps')!r}, not empty")
    code = rec.get("code_sha256") if isinstance(rec.get("code_sha256"), dict) else {}
    differ = [p for p, sha in CL.TRAIN_CODE_SHA256.items() if code.get(p) != sha]
    if differ:
        out.append(f"code_sha256 of {differ} not that of TRAIN_CODE_SHA256")
    if rec.get("code_in_log_matches") is not True:
        out.append(f"code_in_log_matches {rec.get('code_in_log_matches')!r}, not true")
    if rec.get("run_check_ok") is not True:
        out.append(f"run_check_ok {rec.get('run_check_ok')!r}, not true")
    if rec.get("tree_changed") is True:
        out.append(f"tree_changed (HEAD {rec.get('head_after')} after the run)")
    return out


def value(rec):
    text = rec.get("final_val_loss_text")
    if not isinstance(text, str):
        raise S2Error(f"{rec.get('run_id')} is judged but has no final_val_loss_text ({text!r})")
    return Fraction(text)


def stops(rec):
    """Why a stage 2 run stops its method (protocol sec. 13.3; todo12.md stage 2 "止めた"), or None. A run that is not
    complete is also read from its Track 3 log (R9): its ledger's end may never have been written."""
    if rec.get("diverged") is True:
        return "diverged (NaN or Inf)"
    if rec.get("status") != "complete":
        try:
            bad = CL.log_state(rec).nonfinite
        except (CL.LedgerError, KeyError, TypeError) as e:
            raise S2Error(f"{rec.get('run_id')}: whether its Track 3 log has NaN or Inf cannot be told ({e}); ask the "
                          "user") from e
        if bad:
            return f"val_loss {bad[0][1]} at step {bad[0][0]} in its Track 3 log (diverged; spec 14-3 revision 2 R9)"
    has_k = rec.get("final_step") == rec.get("train_steps") and rec.get("final_step") is not None
    if has_k and rec.get("run_check_ok") is not True:
        return f"ran to step {rec.get('train_steps')} but the record check did not pass ({rec.get('run_check_note')})"
    return None


def counted_invalid(rec, repo):
    """Where an invalid run reached step K or diverged (track3_cmp_ledger.invalid_marks; R14, R16), [] if neither;
    S2Error if that cannot be told."""
    marks, unknown = CL.invalid_marks(rec, repo)
    if unknown:
        raise S2Error(f"{rec.get('run_id')}: whether it reached step {K} or diverged cannot be told "
                      f"({'; '.join(unknown)}); ask the user (spec 14-3 revision 4 R16)")
    return marks


def reached_k(rec, repo):
    """Where the run reached step K (track3_cmp_ledger.step_k_state), [] if nowhere; S2Error if that cannot be told."""
    st = CL.step_k_state(rec, repo)
    if st.unreadable and not st.where:
        raise S2Error(f"{rec.get('run_id')}: whether it reached step {K} cannot be told ({'; '.join(st.unreadable)}); "
                      "ask the user")
    return st.where


def j1(method, valid, judged, not_judged_k=(), invalid_k=()):
    """The verdict of one method (J1). not_judged_k and invalid_k: [(record, where)] of the valid runs that reached
    step K but are not judged (R4) and of the invalid runs that reached step K or diverged (R14, R16), of every method;
    the invalid runs' times are checked by check_marks first."""
    ref = REFERENCE[method]
    out = dict(method=method, record=ref["record"], reference_mean=str(ref["mean"]),
               reference_mean_float=float(ref["mean"]))
    stopped = [dict(run_id=r["run_id"], why=stops(r)) for r in valid if r.get("cmp_method") == method and stops(r)]
    runs = sorted((r for r in judged if r["cmp_method"] == method), key=lambda r: r["seed"])
    out["runs"] = [dict(run_id=r["run_id"], seed=r["seed"], final_val_loss_text=r["final_val_loss_text"]) for r in runs]
    if stopped:
        return dict(out, verdict=STOPPED, stopped_by=stopped)
    why = [f"{r['run_id']} reached step {K} ({'; '.join(w)}) but is not judged: its seed is not filled again (spec "
           "14-3 revision 2 R4)" for r, w in not_judged_k if r.get("cmp_method") == method]
    mine = [r for r, _ in invalid_k if r.get("cmp_method") == method]
    if mine:
        # R14: by time, not job id; the mark is made only with no stage 2 job in the queue (invalidate), so every run
        # of the earlier generation started before it
        last = max(mine, key=lambda r: CL.epoch_of(r["invalidated_at"]))
        early = [r["run_id"] for r in runs if not CL.started_after(r, CL.epoch_of(last["invalidated_at"]))]
        if early:
            why.append(f"the invalid run(s) {', '.join(r['run_id'] for r in mine)} reached step {K} or diverged, the "
                       f"latest marked at {last['invalidated_at']}, and the judged run(s) {', '.join(early)} did not "
                       "start after it: judged only when all 3 seeds were run anew (spec 14-3 revision 3 R14, revision "
                       "4 R16)")
    if why:
        return dict(out, verdict=INCOMPLETE, seeds_judged=[r["seed"] for r in runs], incomplete_because=why)
    if [r["seed"] for r in runs] != list(SEEDS):
        return dict(out, verdict=INCOMPLETE, seeds_judged=[r["seed"] for r in runs],
                    incomplete_because=[f"judged seeds {[r['seed'] for r in runs]}, not {list(SEEDS)}"])
    vals = [value(r) for r in runs]
    mean = sum(vals) / len(vals)
    diff = mean - ref["mean"]
    lhs = diff * diff * SCALE
    return dict(out, verdict=PASS if passes(diff) else FAIL, mean=str(mean), mean_float=float(mean), diff=str(diff),
                diff_float=float(diff), statistic=statistic(diff), compared=dict(
                    lhs="diff^2 x 30/13", lhs_value=str(lhs), rhs="(1/250)^2", rhs_value=str(THRESHOLD * THRESHOLD),
                    lhs_less=lhs < THRESHOLD * THRESHOLD), threshold=float(THRESHOLD))


def j3(method, judged, j1_verdict=None):
    """The machinery (J3) of one method, over its judged runs; j1_verdict is the method's J1 (R15)."""
    runs = [r for r in judged if r["cmp_method"] == method]
    failed = []
    for r in runs:
        items = []
        if r.get("status") != "complete":
            items.append(f"status {r.get('status')!r}")
        if r.get("run_check_ok") is not True:
            items.append(f"run_check_ok {r.get('run_check_ok')!r}")
        if r.get("matrix_rows") != K:
            items.append(f"matrix_rows {r.get('matrix_rows')!r}, not {K}")
        if r.get("wandb_status") != "ok":
            items.append(f"wandb_status {r.get('wandb_status')!r}, not ok")
        if not (isinstance(r.get("wandb_url"), str) and r["wandb_url"]):
            items.append(f"wandb_url {r.get('wandb_url')!r}: no W&B run (R11)")
        if items:
            failed.append(dict(run_id=r["run_id"], items=items))
    # R6: with fewer than 3 judged runs J3 is incomplete first; R15: so it is when J1 stopped or is incomplete, even
    # with 3 (todo12.md stage 2 "仕組みの判定"); failed stays listed
    verdict = (INCOMPLETE if len(runs) < len(SEEDS) or j1_verdict in (STOPPED, INCOMPLETE)
               else FAIL if failed else PASS)
    return dict(method=method, verdict=verdict, runs=[r["run_id"] for r in runs], failed=failed)


def recorded(method, judged):
    """Recorded only: not in any verdict."""
    ref = ref_values(method)
    lo, hi = min(ref), max(ref)
    runs = sorted((r for r in judged if r["cmp_method"] == method), key=lambda r: r["seed"])
    rows = []
    for r in runs:
        v = value(r)
        rows.append(dict(run_id=r["run_id"], seed=r["seed"], final_val_loss_text=r["final_val_loss_text"],
                         within_record_range=lo <= v <= hi, elapsed_s=r.get("elapsed_s"),
                         step_seconds=r.get("step_seconds"), gpu_memory_used_max_mib=r.get("gpu_memory_used_max_mib"),
                         commit=r.get("commit"), job_id=r.get("job_id"), retry_of=r.get("retry_of"),
                         val_curve=r.get("val_curve")))
    vals = [value(r) for r in runs]
    return dict(runs=rows, std_n_minus_1=std(vals) if len(vals) >= 2 else None, record_min=str(lo),
                record_max=str(hi), record_std_n_minus_1=std(ref))


def script_commit():
    def git(*args):
        return subprocess.run(["git", "-C", str(REPO), "--no-optional-locks", *args], capture_output=True, text=True,
                              check=True).stdout.strip()
    try:
        return dict(commit=git("rev-parse", "HEAD"), tree_clean=git("status", "--porcelain") == "")
    except (OSError, subprocess.CalledProcessError) as e:
        return dict(commit=None, tree_clean=None, note=f"git: {type(e).__name__}: {e}")


def check_marks(invalid_k):
    """Before any verdict (spec 14-3 revision 3, R14; revision 4, R21): each counted invalid run's invalidated_at is a
    time with its offset, later than the run's end_time (its start_time if it has none); S2Error otherwise. A clock far
    off on the machine that marked it would make the comparison of R14 meaningless."""
    for r, _ in invalid_k:
        t = CL.epoch_of(r.get("invalidated_at"))
        if t is None:
            raise S2Error(f"the invalidated_at of {r['run_id']} ({r.get('invalidated_at')!r}), an invalid run of "
                          f"{r.get('cmp_method')} that reached step {K} or diverged, cannot be read as a time with its "
                          "offset; no verdict, ask the user (spec 14-3 revision 3 R14)")
        key = "end_time" if CL.epoch_of(r.get("end_time")) is not None else "start_time"
        end = CL.epoch_of(r.get(key))
        if end is None:
            raise S2Error(f"{r['run_id']} has neither an end_time nor a start_time that can be read "
                          f"({r.get('end_time')!r}, {r.get('start_time')!r}), so its invalidated_at cannot be checked; "
                          "no verdict, ask the user (spec 14-3 revision 4 R21)")
        if not t > end:
            raise S2Error(f"{r['run_id']} was marked invalid at {r['invalidated_at']}, not after its {key} "
                          f"{r.get(key)}: a clock is off; no verdict, ask the user (spec 14-3 revision 4 R21)")


def stage2_queue():
    """The lines 'id name' of the stage 2 jobs of this user in squeue (R13); S2Error if squeue cannot tell."""
    user = os.environ.get("USER") or getpass.getuser()
    try:
        res = subprocess.run(["squeue", "-u", user, "-h", "-o", "%i %j"], capture_output=True, text=True)
    except OSError as e:
        raise S2Error(f"squeue cannot be run ({type(e).__name__}: {e}); whether a stage 2 job is in the queue is "
                      "unknown") from e
    if res.returncode != 0:
        raise S2Error(f"squeue -u {user} failed (exit {res.returncode}: {res.stderr.strip()}); whether a stage 2 job is "
                      "in the queue is unknown")
    return [x.strip() for x in res.stdout.splitlines() if x.split()[1:2] == [JOB_NAME]]


def check(ledger_dir, repo=None):
    check_reference()
    found = load(ledger_dir)
    valid = [(p, r) for p, r in found if not CL.SL.is_invalid(r)]
    candidates, excluded, invalid_k, not_judged_k = [], [], [], []
    for p, r in found:
        if CL.SL.is_invalid(r):
            excluded.append(dict(run_id=r.get("run_id"), reasons=[f"marked invalid: {r.get('invalid_reason')}"]))
            where = counted_invalid(r, repo)
            if where:
                invalid_k.append((r, where))
            continue
        reasons = exclusion_reasons(r)
        if reasons:
            excluded.append(dict(run_id=r.get("run_id"), reasons=reasons))
            where = reached_k(r, repo)
            if where:
                not_judged_k.append((r, where))
        else:
            candidates.append((p, r))
    # R3: of one method and seed, the smallest job id is judged; a rule fixed before the values, not chosen by them
    judged = []
    for p, r in sorted(candidates, key=lambda x: int(x[1]["job_id"])):
        first = next((q for _, q in judged if (q["cmp_method"], q["seed"]) == (r["cmp_method"], r["seed"])), None)
        if first is None:
            judged.append((p, r))
        else:
            excluded.append(dict(run_id=r["run_id"], reasons=[f"duplicate: {first['run_id']} of the same method and "
                                                              "seed has the smaller job id and is judged (spec 14-3 "
                                                              "revision 2 R3)"]))
    jr = [r for _, r in judged]
    vr = [r for _, r in valid]
    check_marks(invalid_k)
    verdicts = {m: j1(m, vr, jr, not_judged_k, invalid_k) for m in METHODS}
    machinery = {m: j3(m, jr, verdicts[m]["verdict"]) for m in METHODS}
    pairs = {PAIR_OF[m]: dict(method=m, j1=verdicts[m]["verdict"], j3=machinery[m]["verdict"],
                              to_stage3=verdicts[m]["verdict"] == PASS and machinery[m]["verdict"] == PASS)
             for m in METHODS}
    reference = {m: dict(record=ref["record"], commit="4ea6b937337a4889b8cfe3f38a93d120048d8f71",
                         logs=[dict(path=f"{ref['folder']}/{f}", sha256=sha, val_loss_3250=v) for f, sha, v in ref["logs"]],
                         mean=str(ref["mean"]), mean_float=float(ref["mean"])) for m, ref in REFERENCE.items()}
    return dict(
        todo="todo12", stage=STAGE, test=TEST, ledger_dir=str(ledger_dir), made=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        script=dict(path="scripts/track3_cmp_s2_check.py", **script_commit()),
        rule=dict(j1="pass if (mean of the 3 - reference)^2 x 30/13 < (1/250)^2 in exact fractions, fail otherwise; "
                     "stopped if a run diverged or ran to step K with the record check not passed; incomplete with "
                     "fewer than 3 judged runs",
                  j3="every judged run: status complete, run_check_ok, matrix_rows 3250, wandb_status ok and a "
                     "wandb_url; incomplete with fewer than 3 judged runs or when J1 is stopped or incomplete"),
        verdicts=verdicts, machinery=machinery, pairs=pairs,
        judged_runs=[dict(run_id=r["run_id"], method=r["cmp_method"], seed=r["seed"], job_id=r["job_id"],
                          ledger=str(p), ledger_sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p, r in judged],
        excluded_runs=excluded,
        step_k_not_judged=[dict(run_id=r["run_id"], method=r.get("cmp_method"), seed=r.get("seed"), where=w,
                                reasons=exclusion_reasons(r)) for r, w in not_judged_k],
        invalid_step_k_or_diverged=[dict(run_id=r["run_id"], method=r.get("cmp_method"), seed=r.get("seed"),
                                         job_id=r["job_id"], where=w, invalid_reason=r.get("invalid_reason"),
                                         invalidated_at=r.get("invalidated_at")) for r, w in invalid_k],
        reference=reference,
        recorded_only={m: recorded(m, jr) for m in METHODS},
        judged_commits=dict(commits=sorted({str(r.get("commit")) for r in jr}),
                            all_same=len({r.get("commit") for r in jr}) == 1 if jr else None),
    )


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ledger-dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    out = Path(args.out)
    if out.exists():
        print(f"ERROR: {out} exists; it is not overwritten", file=sys.stderr)
        return 1
    try:
        queued = stage2_queue()
        if queued:
            raise S2Error(f"stage 2 jobs are still in the queue ({'; '.join(queued)}); run this after all have ended "
                          "(spec 14-3 revision 2 R13)")
        result = check(args.ledger_dir)
    except (S2Error, OSError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "x") as f:
        f.write(json.dumps(result, indent=1, allow_nan=False) + "\n")
    for m in METHODS:
        v, j = result["verdicts"][m], result["machinery"][m]
        print(f"{m}: J1 {v['verdict']}" + (f" (mean {v['mean_float']:.6f}, diff {v['diff_float']:+.6f}, statistic "
                                           f"{v['statistic']:.6f})" if "mean" in v else "") + f", J3 {j['verdict']}")
    for p, x in result["pairs"].items():
        print(f"pair {p}: {'to stage 3' if x['to_stage3'] else 'not to stage 3'} (J1 {x['j1']}, J3 {x['j3']})")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
