"""Spec 15-1 sec. 8 (exp03 TODO13, E1, todo/todo13.md): the names, the ledger wrapper, the DeltaAI training job, the
submit script and the verdict of the DeltaAI check. CPU only, no Slurm, no network: Slurm, nvidia-smi and uname are
stand-ins, and every loss value is a marker that must not be shown."""
import difflib
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
import test_cmp_s2 as T2  # noqa: E402  (the Tree, the Slurm stand-ins and a finished training run)
import track3_cmp_ledger as CL  # noqa: E402
import track3_e1_dcheck as D  # noqa: E402
import track3_e1_ledger as LE  # noqa: E402
import track3_e1_names as N  # noqa: E402

EXP = REPO / "experiments" / "exp03_track3_baseline"
ANVIL_JOB = "experiments/exp03_track3_baseline/todo12_anvil_train.sbatch"
E1_JOB = "experiments/exp03_track3_baseline/todo13_deltaai_train.sbatch"
SUBMIT = "experiments/exp03_track3_baseline/todo13_deltaai_submit.sh"
CHECK_JOB = "checks/deltaai_e1_job_check/deltaai_job_check.sbatch"
E1_FILES = ("scripts/track3_e1_names.py", "scripts/track3_e1_ledger.py", "scripts/track3_e1_dcheck.py", E1_JOB, SUBMIT)
C40 = "c" * 40
WANT = D.expected()
VERSIONS = dict(cuda="13.0", cudnn=92400, nccl="2.30.7", python="3.12.14", torch="2.14.0+cu130", triton="3.8.0")
ORIGINAL = {name: getattr(CL, name) for name in LE.REPLACED}
TIME_KEYS = ("start_time", "start_epoch")
DELTA = {"slurm": dict(SLURM_CLUSTER_NAME="delta-gh")}
KINDS = {  # one test of each kind of sec. 2: (test, setting, B, K, CMP_MU, CMP_LR_MULT)
    "check": ("chkrec", "rec", 524288, 3250, None, None),
    "lr1": ("lrb00g1", "dang", 2097152, 1275, "0", "0.25"),
    "lrout": ("lrb99go", "dang", 524288, 3250, "0.99", "8.0"),
    "lr2": ("lrb90fp", "dang", 524288, 3250, "0.9", "1.4142135623730951"),
    "kstar": ("kb80", "dang", 2097152, 4800, "0.8", "2.0"),
    "sigma": ("sgb95", "dang", 524288, 3250, "0.95", None),
    "t942": ("tb975n1", "dang", 131072, 13000, "0.975", "0.7071067811865476"),
}


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *args],
                          capture_output=True, text=True, check=True).stdout.strip()


# ----------------------------------------------------------------------------- 1. the names (sec. 2)

def test_1_every_test_name_passes_the_originals_rules():
    tests = N.all_tests()
    assert len(tests) == len(set(tests)) == 62
    for t in tests:
        assert len(t) <= 7 and CL.TEST_NAME.fullmatch(t) and N.is_test(t), t
        kind, beta, _ = N.parse(t)
        mu = None if kind == "check" else N.beta_text(beta)
        CL.train_id(3, t, "muonh", "rec" if t == "chkrec" else "dang", 0, 524288, 3250, 1, mu, "0.125")
        assert not CL.is_s31_test(t) and CL.s31_condition(CL.train_id(3, t, "muonh", "dang", 0, 524288, 3250, 1)) \
            is None  # none of them is a test of TODO12's stage 3-1
    for t in ("dref", "anvrec", "lr95p1", "lr975n1", "lrb85g1", "lrb90g6", "lrb90g0", "tb95c", "kb975", "sgb929",
              "chk", "lrb90", "tb975n3", "LRB90G1"):
        assert not N.is_test(t), t


def test_1_the_run_name_fits_64_characters():
    longest = 0
    for t in N.all_tests():
        kind = N.parse(t)[0]
        cases = {"check": [(524288, 3250), (2097152, 813)], "t942": [(131072, 13000)]}.get(
            kind, [(524288, 19475), (2097152, 4800)])
        for B, K in cases:
            rid = N.run_name(t, B, K, 20, "12345678")
            assert N.RUN_ID_RE.fullmatch(rid) and len(rid) <= 64, rid
            longest = max(longest, len(rid))
    assert longest == 61  # spec 15-1 sec. 2: lrb00go_..._B524288_K19475_s20_j12345678
    assert len(N.run_name("lrb00go", 524288, 19475, 20, "12345678")) == 61
    with pytest.raises(ValueError, match="at most 64"):
        N.run_name("lrb00go", 524288, 19475, 20, "1234567890123")
    assert N.job_name("chkrec") == "exp03-todo13-chkrec" and N.role("kb90") == "step7_e1beta_kb90"
    assert N.method_name("dang") == "muonh_dang" and N.method_name("rec") == "muonh_rec37"


def test_1_the_codes_of_beta_and_the_multipliers():
    assert N.BETAS == {"b00": "0", "b80": "0.8", "b90": "0.9", "b95": "0.95", "b99": "0.99"}
    assert N.BETAS_942 == {"b975": "0.975", "b929": "0.929"}
    assert N.LR1 == {"g1": 0.25, "g2": 0.5, "g3": 1.0, "g4": 2.0, "g5": 4.0} and N.LR_OUT == (0.125, 8.0)
    assert N.LR2["fn"] == pytest.approx(1 / math.sqrt(2)) and N.LR2["fp"] == pytest.approx(math.sqrt(2))
    assert N.T942 == pytest.approx({"n1": 1 / math.sqrt(2), "c": 1.0, "p1": math.sqrt(2), "n2": 0.5, "p2": 2.0})
    assert N.parse("lrb90g3") == ("lr1", "b90", "g3") and N.parse("tb929p2") == ("t942", "b929", "p2")
    assert N.parse("lrb00go") == ("lrout", "b00", "go") and N.parse("kb99") == ("kstar", "b99", None)
    assert {N.seed_role(KINDS[k][0]) for k in ("lr1", "lrout", "lr2", "t942")} == {"development"}
    assert N.seed_role("chkdref") == "check" and N.seed_role("kb90") == N.seed_role("sgb90") == "repeat"


# ----------------------------------------------------------------------------- 2. the ledger wrapper (sec. 3)

def inputs(tmp, test="chkrec", setting="rec", batch=524288, steps=3250, mu=None, lr=None, job="3681001",
           job_name=None, cluster="delta-gh"):
    tmp.mkdir(parents=True, exist_ok=True)
    (tmp / "manifest_103.json").write_text("{}\n")
    (tmp / "pip_freeze.txt").write_text("torch==2.14.0\n")
    tid = CL.train_id(3, test, "muonh", setting, 0, batch, steps, 1, mu, lr)
    name = job_name or N.job_name(test)
    work = tmp / "project" / "runs" / "exp03" / "e1" / f"{name}_j{job}" / "run"
    args = (tid, job, name, C40, C40, "NVIDIA GH200 120GB", 180, tmp / "manifest_103.json", VERSIONS,
            tmp / "pip_freeze.txt", work, "gh059", tmp / "project", tmp / "project" / "ledger" / "e1" / "runs")
    kw = dict(tree_clean=True, environ=dict(SLURM_CLUSTER_NAME=cluster, SLURM_JOB_ID=job))
    return tid, args, kw


def wrapped(*args, **kw):
    with LE.e1_names():
        return CL.train_start_record(*args, **kw)


def original_delta(*args, **kw):
    """The original train_start_record with EXPECTED_CLUSTER delta-gh only (its own names)."""
    saved = CL.EXPECTED_CLUSTER
    CL.EXPECTED_CLUSTER = "delta-gh"
    try:
        return ORIGINAL["train_start_record"](*args, **kw)
    finally:
        CL.EXPECTED_CLUSTER = saved


def write(led, rec):
    led.mkdir(parents=True, exist_ok=True)
    (led / f"{rec['run_id']}.json").write_text(json.dumps(rec, indent=2) + "\n")
    return rec


def unchanged():
    return all(getattr(CL, name) is value for name, value in ORIGINAL.items())


def test_2_main_puts_back_what_it_replaced(monkeypatch, capsys):
    import importlib
    importlib.reload(LE)  # reading the module changes nothing
    assert unchanged() and CL.TODO == "todo12" and CL.EXPECTED_CLUSTER == "bridges2"
    assert LE.main(["train-cluster"]) == 0 and capsys.readouterr().out == "delta-gh\n"
    assert unchanged()

    def boom(argv):
        assert CL.TODO == "todo13" and CL.GROUP_PREFIX == "exp03-step7-e1beta" and CL.group(3) == "exp03-step7-e1beta"
        assert CL.train_role(3, "kb90") == "step7_e1beta_kb90" and CL.train_job_name(3, "kb90") == "exp03-todo13-kb90"
        assert CL.TRAIN_RUN_ID is N.RUN_ID_RE and CL.EXPECTED_CLUSTER == "delta-gh"
        raise RuntimeError("inside")
    monkeypatch.setattr(CL, "main", boom)
    monkeypatch.setenv("PROJECT", "/p")
    with pytest.raises(RuntimeError):
        LE.main(["train-list", "--stage", "3", "--test", "chkrec", "--ledger-dir", "/p/ledger/e1/runs"])
    assert unchanged()


@pytest.mark.parametrize("kind", KINDS)
def test_2_the_ledger_differs_from_the_originals_only_in_the_listed_fields(tmp_path, kind):
    test, setting, batch, steps, mu, lr = KINDS[kind]
    tid, args, kw = inputs(tmp_path / "e1", test, setting, batch, steps, mu, lr)
    got = wrapped(*args, **kw)
    old_name = CL.train_job_name(3, test)  # the original refuses E1's job name, so it gets its own
    _, old_args, old_kw = inputs(tmp_path / "e1", test, setting, batch, steps, mu, lr, job_name=old_name)
    want = original_delta(*old_args, **old_kw)
    assert got["run_id"] == N.run_name(test, batch, steps, 0, "3681001") and got["wandb_run_name"] == got["run_id"]
    assert want["run_id"] == CL.tid_run_id(tid, "3681001")
    assert (got["role"], got["todo"], got["job_name"]) == (N.role(test), "todo13", N.job_name(test))
    assert (got["wandb_group"], got["cluster"], got["slurm_cluster_name"]) == ("exp03-step7-e1beta", "deltaai",
                                                                               "delta-gh")
    assert want["cluster"] == want["slurm_cluster_name"] == "delta-gh"
    assert got["seed_role"] == N.seed_role(test)
    assert got["e1_code_sha256"] == {rel: CL.sha256_file(REPO / rel) for rel in LE.E1_CODE}
    assert got["method"] == ("muonh_rec37" if setting == "rec" else "muonh_dang") == want["method"]

    def norm(rec):  # the fields that only carry the run_id or the job name (work_dir, wandb_run_name, ...) are equal
        text = json.dumps({k: v for k, v in rec.items() if k not in TIME_KEYS})
        return json.loads(text.replace(rec["run_id"], "<run_id>").replace(rec["job_name"], "<job_name>"))
    g, w = norm(got), norm(want)
    assert set(g) - set(w) == {"e1_code_sha256"} and not set(w) - set(g)
    differ = {k for k in w if g[k] != w[k]}
    allowed = {"role", "todo", "wandb_group", "seed_role", "cluster"}
    assert differ <= allowed and {"role", "todo", "wandb_group", "cluster"} <= differ


def run_main(monkeypatch, capsys, argv, project, job="3681001", cluster="delta-gh"):
    monkeypatch.setenv("PROJECT", str(project))
    monkeypatch.setenv("SLURM_CLUSTER_NAME", cluster)
    monkeypatch.setenv("SLURM_JOB_ID", job)
    rc = LE.main(argv)
    out = capsys.readouterr()
    return rc, out.out, out.err


def ident(test="chkrec", setting="rec", batch=524288, steps=3250, mu=None, lr=None):
    out = ["--stage", "3", "--test", test, "--method", "muonh", "--setting", setting, "--seed", "0",
           "--batch-tokens", str(batch), "--train-steps", str(steps), "--record-matrix", "1"]
    return out + (["--mu", mu] if mu else []) + (["--lr-mult", lr] if lr else [])


def start_argv(tmp, project, led, test="chkrec", setting="rec", batch=524288, steps=3250, mu=None, lr=None,
               job="3681001", name=None):
    tmp.mkdir(parents=True, exist_ok=True)
    (tmp / "m.json").write_text("{}\n")
    (tmp / "p.txt").write_text("torch==2.14.0\n")
    name = name or N.job_name(test)
    work = project / "runs" / "exp03" / "e1" / f"{name}_j{job}" / "run"
    return ["train-start", *ident(test, setting, batch, steps, mu, lr), "--job-id", job, "--job-name", name,
            "--commit", C40, "--submit-commit", C40, "--gpu-model", "NVIDIA GH200 120GB", "--manifest",
            str(tmp / "m.json"), "--versions", json.dumps(VERSIONS), "--pip-freeze", str(tmp / "p.txt"), "--work-dir",
            str(work), "--host", "gh059", "--project", str(project), "--ledger-dir", str(led), "--cap-min", "180"], work


def test_2_the_commands_pass_with_e1s_names(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(CL, "tree_is_clean", lambda: True)  # this working tree may have changes while testing
    project = tmp_path / "project"
    led = project / "ledger" / "e1" / "runs"
    rid = N.run_name("chkrec", 524288, 3250, 0, "3681001")
    rc, out, err = run_main(monkeypatch, capsys, ["train-run-id", *ident(), "--job-id", "3681001"], project)
    assert rc == 0 and out.strip() == rid
    rc, out, _ = run_main(monkeypatch, capsys, ["train-precheck", *ident(), "--ledger-dir", str(led)], project)
    assert rc == 0 and out.strip() == "no valid ledger of this run"
    argv, work = start_argv(tmp_path / "in", project, led, name="exp03-todo12-s3-chkrec")
    rc, _, err = run_main(monkeypatch, capsys, argv, project)
    assert rc == 1 and "the job name is exp03-todo13-chkrec, not exp03-todo12-s3-chkrec" in err
    argv, work = start_argv(tmp_path / "in", project, led)
    rc, out, err = run_main(monkeypatch, capsys, argv, project)
    assert rc == 0, err
    assert out.strip() == f"ledger {led / (rid + '.json')}"
    rec = json.loads((led / f"{rid}.json").read_text())
    assert (rec["role"], rec["job_name"], rec["todo"], rec["cluster"]) == ("step7_e1beta_chkrec", "exp03-todo13-chkrec",
                                                                          "todo13", "deltaai")
    rc, out, _ = run_main(monkeypatch, capsys, ["train-list", "--stage", "3", "--test", "chkrec", "--ledger-dir",
                                                 str(led)], project)
    assert rc == 0 and out.strip() == f"valid 3681001 muonh 0 running {rid}"
    rc, _, err = run_main(monkeypatch, capsys, ["train-precheck", *ident(), "--ledger-dir", str(led)], project)
    assert rc == 1 and "a valid ledger of the same run exists" in err
    check = T2.fake_train_run(work, rec, value="3.27654")
    rc, out, err = run_main(monkeypatch, capsys, ["train-finish", "--run-id", rid, "--ledger-dir", str(led),
                                                   "--torchrun-exit", "0", "--run-check", str(check)], project)
    assert rc == 0 and out.strip() == f"run {rid} complete", err
    rc, out, _ = run_main(monkeypatch, capsys, ["train-blocked", "--stage", "3", "--test", "chkrec", "--ledger-dir",
                                                 str(led)], project)
    assert rc == 0 and out == ""
    # a TODO12 run_id is not taken by train-finish
    rc, _, err = run_main(monkeypatch, capsys, ["train-finish", "--run-id", rid.replace(
        "exp03-step7-e1beta_", "exp03-step6-muoncmp-s3_"), "--ledger-dir", str(led), "--torchrun-exit", "0",
        "--run-check", str(check)], project)
    assert rc == 1 and "is not a training run_id of TODO12" in err  # the original's text, E1's form
    assert unchanged()


def test_2_load_all_reads_e1s_ledgers_and_not_todo12s(tmp_path):
    led = tmp_path / "project" / "ledger" / "e1" / "runs"
    _, args, kw = inputs(tmp_path / "a")
    e1 = write(led, wrapped(*args, **kw))
    _, args, kw = inputs(tmp_path / "b", job_name="exp03-todo12-s3-chkrec", job="3681002")
    old = write(led, original_delta(*args, **kw))
    with LE.e1_names():
        assert [r["run_id"] for r in CL.load_all(led)] == [e1["run_id"]]
        assert [r["run_id"] for r in CL.train_runs(led)] == [e1["run_id"]]
    assert [r["run_id"] for r in CL.load_all(led)] == [old["run_id"]]


@pytest.mark.parametrize("kind", KINDS)
def test_2_no_function_of_stage_3_1_runs_for_e1(tmp_path, monkeypatch, capsys, kind):
    """s31_condition is the gate train_precheck asks (it gives None for E1's tests, test 1); nothing behind it runs."""
    monkeypatch.setattr(CL, "tree_is_clean", lambda: True)
    for name in ("s31_generation", "s31_runs", "s31_blocked", "s31_queue_condition", "s31_beta", "latest_mark",
                 "queue_name_comments"):
        monkeypatch.setattr(CL, name, lambda *a, _n=name, **k: pytest.fail(f"{_n} ran for an E1 test"))
    test, setting, batch, steps, mu, lr = KINDS[kind]
    project = tmp_path / "project"
    led = project / "ledger" / "e1" / "runs"
    for argv in (["train-precheck", *ident(test, setting, batch, steps, mu, lr), "--ledger-dir", str(led)],
                 start_argv(tmp_path / "in", project, led, test, setting, batch, steps, mu, lr)[0],
                 ["train-list", "--stage", "3", "--test", test, "--ledger-dir", str(led)],
                 ["train-blocked", "--stage", "3", "--test", test, "--ledger-dir", str(led)],
                 ["train-precheck", *ident(test, setting, batch, steps, mu, lr), "--ledger-dir", str(led)]):
        rc, _, err = run_main(monkeypatch, capsys, argv, project)
        assert "ran for an E1 test" not in err
    assert rc == 1 and "a valid ledger of the same run exists" in err


def test_2_the_ledger_places(tmp_path, monkeypatch, capsys):
    project = tmp_path / "project"
    for d in ("ledger/runs", "ledger/e1/runs", "q2/x", "q2_transfer", "ledger/other"):
        (project / d).mkdir(parents=True)
    (tmp_path / "link").symlink_to(project / "ledger" / "runs")
    monkeypatch.setenv("PROJECT", str(project))
    for d, why in ((project / "ledger" / "runs", "TODO12's place"), (project / "q2", "TODO12's place"),
                   (project / "q2" / "x", "TODO12's place"), (project / "q2_transfer", "TODO12's place"),
                   (tmp_path / "link", "TODO12's place"), (project / "ledger" / "other", "is not $PROJECT"),
                   (tmp_path / "elsewhere", "is not $PROJECT")):
        for cmd in (["train-list", "--stage", "3", "--test", "chkrec"], ["train-blocked", "--stage", "3", "--test",
                                                                          "chkrec"],
                    ["train-precheck", *ident()], ["train-finish", "--run-id", "x", "--torchrun-exit", "0",
                                                   "--run-check", "x"]):
            assert LE.main([*cmd, "--ledger-dir", str(d)]) == 1
            assert why in capsys.readouterr().err
    assert LE.main(["train-list", "--stage", "3", "--test", "chkrec", "--ledger-dir",
                    str(project / "ledger" / "e1" / "runs")]) == 0
    monkeypatch.delenv("PROJECT")
    assert LE.main(["train-list", "--stage", "3", "--test", "chkrec", "--ledger-dir", "/x/ledger/e1/runs"]) == 1
    assert "PROJECT is not set" in capsys.readouterr().err


@pytest.mark.parametrize("cmd", ["s1-plan", "s1-env", "s1-precheck", "start", "finish", "run-id", "cap-h", "invalidate",
                                 "other"])
def test_2_refused_sub_commands(cmd, monkeypatch, capsys):
    monkeypatch.setattr(CL, "main", lambda argv: pytest.fail("CL.main must not run"))
    assert LE.main([cmd, "--job", "1", "--reason", "r", "--ledger-dir", "/p/ledger/e1/runs"]) == 1
    err = capsys.readouterr().err
    assert ("stage 1 command" in err if cmd not in ("invalidate", "other") else
            "spec 15-2" in err if cmd == "invalidate" else "unknown sub-command" in err)


def test_2_train_start_stops_on_a_test_name_not_of_sec_2(tmp_path):
    _, args, kw = inputs(tmp_path, test="lr95p1", setting="dang", lr="2.0")
    with pytest.raises(CL.LedgerError, match="not of the form of spec 15-1 sec. 2"):
        wrapped(*args, **kw)
    _, args, kw = inputs(tmp_path, cluster="anvil")
    with pytest.raises(CL.LedgerError, match="SLURM_CLUSTER_NAME is 'anvil', not 'delta-gh'"):
        wrapped(*args, **kw)


# ----------------------------------------------------------------------------- 3. the training job (sec. 4)

BLOCK_OLD = ("# --- expected values (spec 14-5 sec. 4-1) ---", "# --- end of expected values ---")
ENV_LINES = [
    "# Spec 15-1 sec. 4: what Q2's job did on DeltaAI (todo12_q2_job.sbatch, 4.), so that the run sees only WANT_PY's",
    "# environment. module is a shell function that may read unset variables, hence set +u around it",
    "set +u",
    "if module purge > /dev/null 2>&1; then PURGED=yes; else PURGED=no; fi",
    "set -u",
    'echo "environment: module purge passed: $PURGED"',
    "DROPPED=$(compgen -e | grep -E '^(CONDA_|PIP_|VIRTUAL_ENV$)' || true)",
    'for v in $DROPPED; do',
    '    unset "$v"',
    "done",
    'echo "environment: unset $(echo ${DROPPED:-<none>})"',
    'export PATH="$(dirname "$WANT_PY"):$PATH"',
    "export PYTHONNOUSERSITE=1",
    'echo "environment: PATH=$PATH PYTHONNOUSERSITE=$PYTHONNOUSERSITE"',
]
CLUSTER_LINES = [
    '[ "${PROJECT-}" = "$WANT_PROJECT" ] || fail "PROJECT is \'${PROJECT-}\', not $WANT_PROJECT"',
    "# Spec 15-1 sec. 4, the cluster: uname -m, and SLURM_CLUSTER_NAME (train-start compares it again). A login node in",
    "# DRY_RUN, with no SLURM_JOB_ID, has no SLURM_CLUSTER_NAME; only then is the name not checked (as the CPUs below)",
    "ARCH=$(uname -m)",
    '[ "$ARCH" = "$WANT_ARCH" ] || fail "uname -m is \'$ARCH\', not $WANT_ARCH"',
    'if [ -n "${SLURM_CLUSTER_NAME:-}" ]; then',
    '    [ "$SLURM_CLUSTER_NAME" = "$WANT_CLUSTER" ] || fail "SLURM_CLUSTER_NAME is $SLURM_CLUSTER_NAME, not '
    '$WANT_CLUSTER"',
    '    echo "cluster: uname -m $ARCH, SLURM_CLUSTER_NAME $SLURM_CLUSTER_NAME"',
    'elif [ -n "${DRY_RUN:-}" ] && [ -z "${SLURM_JOB_ID:-}" ]; then',
    '    echo "DRY_RUN: no SLURM_JOB_ID and no SLURM_CLUSTER_NAME; the cluster\'s name is not checked (uname -m $ARCH)"',
    "else",
    '    fail "SLURM_CLUSTER_NAME is not set; the cluster cannot be checked"',
    "fi",
]
# Spec 15-1 sec. 4: every difference from the Anvil job outside the block, with its row of the table
ROWS = [
    ("#SBATCH", ["#SBATCH --partition=ai", "#SBATCH --account=cis261753-ai"],
     ["#SBATCH --partition=ghx4", "#SBATCH --account=bjyc-dtai-gh"]),
    ("#SBATCH", ["#SBATCH --cpus-per-task=12"], ["#SBATCH --cpus-per-task=16", "#SBATCH --mem=100g"]),
    ("job name", ['# The submit script gives --job-name=exp03-todo12-s<stage>-<test>, --time, --comment="<HEAD> <method> '
                  's<seed>" and'],
     ['# The submit script gives --job-name=exp03-todo13-<test>, --time, --comment="<HEAD> <method> s<seed>" and']),
    ("tree", ["# Checks before anything is made: the tree is $HOME/soap-cbs-muoncmp, clean, at SUBMIT_COMMIT; "
              "third_party's"],
     ["# Checks before anything is made: the tree is $HOME/soap-cbs-e1, clean, at SUBMIT_COMMIT; third_party's"]),
    ("run directory", ["# The run directory is $PROJECT/runs/exp03/<job name>_j<jobid>/run/ (logs/<uuid>.txt, "
                       "data/fineweb10B ->"],
     ["# The run directory is $PROJECT/runs/exp03/e1/<job name>_j<jobid>/run/ (logs/<uuid>.txt, data/fineweb10B ->"]),
    ("environment", [], ENV_LINES),
    ("tree", ['[ -f scripts/track3_cmp_ledger.py ] || { echo "submit from the repository root (~/soap-cbs-muoncmp)" '
              '>&2; exit 1; }'],
     ['[ -f scripts/track3_cmp_ledger.py ] || { echo "submit from the repository root (~/soap-cbs-e1)" >&2; exit 1; }']),
    ("tree", ['WANT=$(cd "$HOME/soap-cbs-muoncmp" 2> /dev/null && pwd -P || true)'],
     ['WANT=$(cd "$HOME/soap-cbs-e1" 2> /dev/null && pwd -P || true)']),
    ("tree", ['    fail "the repository is $TOP, not \\$HOME/soap-cbs-muoncmp; TODO12 jobs run only from there"'],
     ['    fail "the repository is $TOP, not \\$HOME/soap-cbs-e1; E1 jobs run only from there"']),
    ("job name (T12_STAGE 3)", ["[[ $STAGE =~ ^[23]$ ]] || fail \"T12_STAGE must be 2 or 3, not '$STAGE'\""],
     ["[[ $STAGE =~ ^3$ ]] || fail \"T12_STAGE must be 3 (E1, spec 15-1 sec. 4), not '$STAGE'\""]),
    ("the block's $PROJECT, and the cluster",
     ['[ "${PROJECT-}" = "$ANVIL_PROJECT" ] || fail "PROJECT is \'${PROJECT-}\', not $ANVIL_PROJECT"'], CLUSTER_LINES),
    ("environment (the table's Python)", ["PY=$PROJECT/envs/soap/bin/python", "TORCHRUN=$PROJECT/envs/soap/bin/torchrun"],
     ["PY=$WANT_PY", 'TORCHRUN=$(dirname "$WANT_PY")/torchrun']),
    ("ledger", ["LEDGER_DIR=$PROJECT/ledger/runs"], ["LEDGER_DIR=$PROJECT/ledger/e1/runs"]),
    ("job name", ["WANT_NAME=exp03-todo12-s$STAGE-$TEST"], ["WANT_NAME=exp03-todo13-$TEST"]),
    ("ledger", ['LEDGER=("$PY" scripts/track3_cmp_ledger_anvil.py)'], ['LEDGER=("$PY" scripts/track3_e1_ledger.py)']),
    ("run directory", ["WORK=$PROJECT/runs/exp03/${JOB_NAME}_j$JOB_ID"], ["WORK=$PROJECT/runs/exp03/e1/${JOB_NAME}_j$JOB_ID"]),
]


def without_block(text, block):
    lines = text.splitlines()
    i, j = lines.index(block[0]), lines.index(block[1])
    return lines[:i] + ["<the block of expected values>"] + lines[j + 1:]


def job_diff():
    old = without_block((REPO / ANVIL_JOB).read_text(), BLOCK_OLD)
    new = without_block((REPO / E1_JOB).read_text(), D.BLOCK)
    out = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=old, b=new, autojunk=False).get_opcodes():
        if op != "equal":
            out.append((old[i1:i2], new[j1:j2]))
    return out


def test_3_the_job_differs_from_anvils_only_in_the_rows_of_sec_4():
    got = job_diff()
    assert got == [(old, new) for _, old, new in ROWS]
    body = "\n".join(without_block((REPO / E1_JOB).read_text(), D.BLOCK))
    assert all(v not in body for v in ("/work/hdd/bjyc", "/projects/bjyc", "d14a0a46", "a9c63e45", "92400", "GH200",
                                       "delta-gh", "aarch64"))  # the values are used only through the block
    assert set(WANT) == {"WANT_PROJECT", "WANT_PY", "WANT_TORCH", "WANT_CUDA", "WANT_CUDNN", "WANT_NCCL", "WANT_TRITON",
                         "WANT_PIP_SHA", "WANT_MANIFEST_SHA", "WANT_GPU", "WANT_CPUS", "WANT_CLUSTER", "WANT_ARCH"}
    assert (WANT["WANT_PROJECT"], WANT["WANT_PY"], WANT["WANT_GPU"], WANT["WANT_CPUS"], WANT["WANT_CLUSTER"],
            WANT["WANT_ARCH"]) == ("/work/hdd/bjyc/ihasegawa", "/projects/bjyc/ihasegawa/envs/soap/bin/python",
                                   "NVIDIA GH200 120GB", "16", "delta-gh", "aarch64")
    assert (WANT["WANT_PIP_SHA"], WANT["WANT_MANIFEST_SHA"]) == (
        "d14a0a46c1925978853a76c5d94a21e2b48553232c816b0fc0e52ca80f7899b0",
        "a9c63e452b31436a6b98056e737645a12f02ca43932728e2c0364b9fa442cd28")
    assert (WANT["WANT_TORCH"], WANT["WANT_CUDA"], WANT["WANT_CUDNN"], WANT["WANT_NCCL"], WANT["WANT_TRITON"]) == (
        "2.14.0+cu130", "13.0", "92400", "2.30.7", "3.8.0")


FAKE_PYTHON = """#!/bin/sh
case "$1" in
    -c) case "$2" in *triton_version*)
        if [ -n "$FAKE_VERSIONS" ]; then echo "$FAKE_VERSIONS"; else
            echo '{"cuda": "13.0", "cudnn": 92400, "nccl": "2.30.7", "python": "3.12.14", "torch": "2.14.0+cu130", "triton": "3.8.0"}'
        fi
        exit 0 ;; esac ;;
    -m) echo "torch==2.14.0"; exit 0 ;;
    scripts/upload_track3_cmp_wandb.py) echo "upload stand-in: nothing sent"; exit 1 ;;
esac
exec REALPY -B "$@"
""".replace("REALPY", sys.executable)
FAKE_NVIDIA_SMI = """#!/bin/sh
case "$*" in
    -L) echo "GPU 0: NVIDIA GH200 120GB (UUID: GPU-x)" ;;
    *"-l "*) exec sleep 60 ;;
    *noheader*) echo "NVIDIA GH200 120GB, 97871 MiB, 595.71.05" ;;
    *) echo "name, memory.total [MiB], driver_version"; echo "NVIDIA GH200 120GB, 97871 MiB, 595.71.05" ;;
esac
"""
FAKE_UNAME = """#!/bin/sh
if [ "$1" = "-m" ]; then echo "${FAKE_ARCH:-aarch64}"; exit 0; fi
exec /usr/bin/uname "$@"
"""


class Tree(T2.Tree):
    """T2's tree moved to $HOME/soap-cbs-e1, with E1's files; the block of expected values (and the submit script's
    table) rewritten for this $PROJECT and these stand-ins (spec 15-1 sec. 4: the tests rewrite only that block)."""

    def __init__(self, tmp, **want):
        super().__init__(tmp, stage3=True)
        repo = self.home / "soap-cbs-e1"
        self.repo.rename(repo)
        self.repo = repo
        for rel in E1_FILES:
            (self.repo / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(REPO / rel, self.repo / rel)
        py = self.project / "envs" / "soap" / "bin" / "python"
        py.write_text(FAKE_PYTHON)
        for name, body in (("nvidia-smi", FAKE_NVIDIA_SMI), ("uname", FAKE_UNAME)):
            (self.bin / name).write_text(body)
            (self.bin / name).chmod(0o755)
        (self.project / "wandb").mkdir()
        values = dict(WANT_PROJECT=str(self.project), WANT_PY=str(py),
                      WANT_PIP_SHA=hashlib.sha256(b"torch==2.14.0\n").hexdigest(),
                      WANT_MANIFEST_SHA=hashlib.sha256(b"{}\n").hexdigest())
        values.update(want)
        self.rewrite(E1_JOB, D.BLOCK, values)
        self.rewrite(SUBMIT, ("# --- the DeltaAI table (spec 15-1 sec. 4 and 6; the training job holds the same Python "
                              "and arch) ---", "# --- end of the DeltaAI table ---"), dict(WANT_PY=str(py)))
        self.commit("e1")
        git(self.repo, "update-ref", "refs/remotes/origin/main", "HEAD")

    def rewrite(self, rel, block, values):
        lines = (self.repo / rel).read_text().splitlines(keepends=True)
        i, j = lines.index(block[0] + "\n"), lines.index(block[1] + "\n")
        for k in range(i + 1, j):
            name = lines[k].split("=", 1)[0]
            if name in values:
                v = values[name]
                lines[k] = f'{name}="{v}"\n' if " " in v else f"{name}={v}\n"
        (self.repo / rel).write_text("".join(lines))

    def e1_job(self, **kw):
        env = {k: None for k in os.environ if k.startswith(("CONDA_", "PIP_")) or k == "VIRTUAL_ENV"}
        env.update(T12_STAGE="3", T12_TEST="chkrec", CMP_METHOD="muonh", CMP_SETTING="rec", CMP_SEED="0",
                   CMP_RECORD_MATRIX="1", T12_B="524288", T12_K="3250", CAP_MIN="180", SUBMIT_COMMIT=self.head,
                   RETRY_OF="", SLURM_CLUSTER_NAME="delta-gh", SLURM_CPUS_ON_NODE="16", FAKE_LIMIT="3:00:00",
                   LD_LIBRARY_PATH="/sw/lib", CC="cc1", CXX="cxx1", CONDA_PREFIX="/c", PIP_INDEX_URL="u",
                   VIRTUAL_ENV="/v")
        env.update(kw)
        return self.run(E1_JOB.split("/")[-1], **env)


def test_3_dry_run_on_a_compute_node(tmp_path):
    t = Tree(tmp_path)
    res = t.e1_job()
    assert res.returncode == 0, res.stderr
    out = res.stdout
    assert out.rstrip().splitlines()[-1] == "DRY_RUN: nothing was run"
    assert "LD_LIBRARY_PATH=/sw/lib CC=cc1 CXX=cxx1 (unset now)" in out
    assert "environment: module purge passed: no" in out  # module is not defined here
    unset_line = next(x for x in out.splitlines() if x.startswith("environment: unset "))
    assert sorted(unset_line.split()[2:]) == ["CONDA_PREFIX", "PIP_INDEX_URL", "VIRTUAL_ENV"]
    assert "PYTHONNOUSERSITE=1" in out
    assert "cluster: uname -m aarch64, SLURM_CLUSTER_NAME delta-gh" in out and "CPUs 16 (SLURM_CPUS_ON_NODE) = 16" in out
    assert "versions = the expected values" in out and "pip freeze sha256" in out
    rid = N.run_name("chkrec", 524288, 3250, 0, "4321")
    assert f"job 4321 (exp03-todo13-chkrec) on" in out and f"run {rid}," in out
    assert "scripts/track3_e1_ledger.py train-start" in out and f"--ledger-dir {t.project}/ledger/e1/runs" in out
    assert f"work dir: {t.project}/runs/exp03/e1/exp03-todo13-chkrec_j4321/run" in out
    assert f"{t.project}/envs/soap/bin/torchrun --standalone --nproc_per_node=1" in out


def test_3_dry_run_on_a_login_node(tmp_path):
    t = Tree(tmp_path)
    res = t.e1_job(SLURM_JOB_ID=None, SLURM_CPUS_ON_NODE=None, SLURM_CLUSTER_NAME=None)
    assert res.returncode == 0, res.stderr
    assert "the cluster's name is not checked (uname -m aarch64)" in res.stdout
    assert "the number of CPUs is not checked" in res.stdout and "the time limit is not checked" in res.stdout


@pytest.mark.parametrize("kw,err", [
    (dict(FAKE_ARCH="x86_64"), "uname -m is 'x86_64', not aarch64"),
    (dict(SLURM_CLUSTER_NAME="anvil"), "SLURM_CLUSTER_NAME is anvil, not delta-gh"),
    (dict(SLURM_CLUSTER_NAME=None), "SLURM_CLUSTER_NAME is not set"),  # SLURM_JOB_ID is set: a compute node
    (dict(PROJECT="/elsewhere"), "PROJECT is '/elsewhere', not "),
    (dict(SLURM_CPUS_ON_NODE="12"), "SLURM_CPUS_ON_NODE is 12, not 16"),
    (dict(T12_STAGE="2"), "T12_STAGE must be 3"),
    (dict(FAKE_VERSIONS='{"cuda": "13.0", "cudnn": "92400", "nccl": "2.30.7", "torch": "2.14.0+cu130", '
                        '"triton": "3.8.0"}'), "cudnn '92400' (str), not 92400 (int)"),
])
def test_3_refusals(tmp_path, kw, err):
    t = Tree(tmp_path)
    res = t.e1_job(**kw)
    assert res.returncode == 1 and err in res.stderr, res.stderr


def test_3_the_manifest(tmp_path):
    t = Tree(tmp_path)
    (t.project / "data" / "track3" / "manifest_103.json").write_text("{ }\n")
    res = t.e1_job()
    assert res.returncode == 1 and "the SHA-256 of" in res.stderr and "revision 7 (3)(iv)" in res.stderr


def test_3_another_tree_is_refused(tmp_path):
    t = Tree(tmp_path)
    other = t.home / "soap-cbs-muoncmp"
    t.repo.rename(other)
    t.repo = other
    res = t.e1_job()
    assert res.returncode == 1 and "not $HOME/soap-cbs-e1; E1 jobs run only from there" in res.stderr


# ----------------------------------------------------------------------------- the check job (sec. 5)

def test_5_the_check_job():
    sb = lambda p: [x for x in p.read_text().splitlines() if x.startswith("#SBATCH")]  # noqa: E731
    train, check = sb(REPO / E1_JOB), sb(REPO / CHECK_JOB)
    assert [x for x in check if not x.startswith(("#SBATCH --job-name", "#SBATCH --time"))] == \
        [x for x in train if not x.startswith("#SBATCH --signal")]
    assert "#SBATCH --job-name=exp03-todo13-djobcheck" in check and "#SBATCH --time=00:20:00" in check
    assert (REPO / "checks/deltaai_e1_job_check/nccl_allreduce.py").read_bytes() == \
        (REPO / "checks/anvil_s31_job_check/nccl_allreduce.py").read_bytes()
    text = (REPO / CHECK_JOB).read_text()
    for v in ("WANT_PY", "WANT_GPU", "WANT_CPUS", "WANT_CLUSTER", "WANT_ARCH"):  # the job's expected values
        line = next(x for x in text.splitlines() if x.startswith(v + "="))
        assert line.split("=", 1)[1].strip('"') == WANT[v], v
    dry = text.index("bash experiments/exp03_track3_baseline/todo13_deltaai_train.sbatch")
    assert "T12_TEST=chkrec CMP_METHOD=muonh CMP_SETTING=rec" in text and "CAP_MIN=180" in text
    assert text.index("export TORCHINDUCTOR_CACHE_DIR") > text.index("(\n", dry) > dry  # inside the subshell, after 2
    assert subprocess.run(["/bin/bash", "-n", str(REPO / CHECK_JOB)]).returncode == 0


# ----------------------------------------------------------------------------- 4. the submit script (sec. 6)

FAKE_SQUEUE = """#!/bin/sh
case "$*" in
    *"-j "*) exit 0 ;;
    *"-o %j"*) [ -n "$FAKE_QUEUE" ] && printf '%s\\n' "$FAKE_QUEUE"; exit 0 ;;
    *) echo "JOBID PARTITION NAME USER ST"; [ -n "$FAKE_QUEUE" ] && printf '%s\\n' "$FAKE_QUEUE" | sed 's/^/1 ghx4 /'
       exit 0 ;;
esac
"""
FAKE_SACCT = """#!/bin/sh
[ -n "$FAKE_SACCT" ] && printf '%s\\n' "$FAKE_SACCT"
exit 0
"""
FAKE_ACCOUNTS = """#!/bin/sh
echo "Project       Allocation   Used  Remaining"
echo "bjyc-dtai-gh  1000         609   391"
echo "other-acct    10           0     10"
"""
SACCT_ROWS = "exp03-todo13-chkrec|3600\nexp03-todo13-djobcheck|900\nq2_muonh_95_s1|7200\nexp03-todo12-s3-x|1800"


class Submit(Tree):
    """The tree for the submit script; the job's block keeps the real pip freeze and manifest values, which the
    status of track3_e1_dcheck.py reads as the counted conditions."""

    def __init__(self, tmp):
        super().__init__(tmp, WANT_PIP_SHA=WANT["WANT_PIP_SHA"], WANT_MANIFEST_SHA=WANT["WANT_MANIFEST_SHA"])
        self.sbin = tmp / "sbin"
        self.sbin.mkdir()
        for name, body in (("squeue", FAKE_SQUEUE), ("sacct", FAKE_SACCT), ("accounts", FAKE_ACCOUNTS),
                           ("uname", FAKE_UNAME)):
            (self.sbin / name).write_text(body)
            (self.sbin / name).chmod(0o755)
        self.led = self.project / "ledger" / "e1" / "runs"

    def submit(self, *args, dry=True, stdin="", **extra):
        env = dict(SLURM_SUBMIT_DIR=None, SLURM_JOB_ID=None, SLURM_CLUSTER_NAME=None, FAKE_SACCT=SACCT_ROWS,
                   PATH=f"{self.sbin}:{self.bin}:{os.environ['PATH']}")
        env.update(extra)
        return self.run(SUBMIT.split("/")[-1], *args, dry=dry, stdin=stdin, **env)


def sbatch_lines(out):
    return [x for x in out.splitlines() if x.startswith(("DRY_RUN: sbatch ", "sbatch "))]


def test_4_dry_run_shows_the_checks_and_the_two_lines(tmp_path):
    s = Submit(tmp_path)
    res = s.submit("dcheck")
    assert res.returncode == 0, res.stderr
    out, head = res.stdout, s.head
    lines = sbatch_lines(out)
    assert len(lines) == 2 and out.rstrip().endswith("DRY_RUN: nothing was submitted") and not s.calls()
    for line, (t, setting, B, K) in zip(lines, (("chkrec", "rec", 524288, 3250), ("chkdref", "dang", 2097152, 813))):
        argv = __import__("shlex").split(line[len("DRY_RUN: sbatch "):])
        assert argv == [f"--job-name=exp03-todo13-{t}", "--time=03:00:00", f"--comment={head} muonh B{B} {t}",
                        "--output=logs/%x-%j.out",
                        f"--export=ALL,T12_STAGE=3,T12_TEST={t},CMP_METHOD=muonh,CMP_SETTING={setting},CMP_SEED=0,"
                        f"CMP_RECORD_MATRIX=1,T12_B={B},T12_K={K},CAP_MIN=180,SUBMIT_COMMIT={head},RETRY_OF=", E1_JOB]
    assert f"HEAD {head}" in out and "squeue --me:" in out and "bjyc-dtai-gh  1000         609   391" in out
    assert "other-acct" not in out
    assert "E1 used (sacct from 2026-12-01, jobs named exp03-todo13-*): 2 jobs, 1.25 GPU hours" in out


@pytest.mark.parametrize("case,err", [
    ("dirty", "the working tree is not clean"),
    ("not_in_main", "is not in origin/main"),
    ("arch", "uname -m is 'x86_64', not aarch64"),
    ("r7", "TORCHINDUCTOR_CACHE_DIR"),
    ("cmp", "CMP_MU"),
    ("other_tree", "not the root of $HOME/soap-cbs-e1"),
    ("mode", "usage"),
])
def test_4_refused_for_the_whole_mode(tmp_path, case, err):
    s = Submit(tmp_path)
    extra, args = {}, ["dcheck"]
    if case == "dirty":
        (s.repo / "x.txt").write_text("x\n")
    elif case == "not_in_main":
        (s.repo / "x.txt").write_text("x\n")
        s.commit("ahead of origin/main")
    elif case == "arch":
        extra["FAKE_ARCH"] = "x86_64"
    elif case == "r7":
        extra["TORCHINDUCTOR_CACHE_DIR"] = "/tmp/x"
    elif case == "cmp":
        extra["CMP_MU"] = "0.9"
    elif case == "other_tree":
        extra["HOME"] = str(tmp_path / "otherhome")
    elif case == "mode":
        args = ["run"]
    res = s.submit(*args, **extra)
    assert res.returncode == 2 and err in res.stderr and not sbatch_lines(res.stdout), res.stderr


def e1_ledger(project, test, job, value="3.28411", **over):
    """A ledger of an E1 check run made by the wrapper's train-start, then ended as a counted run (the job's expected
    values); over changes fields."""
    c = D.CHECKS[test]
    tmp = project / "inputs" / str(job)
    tmp.mkdir(parents=True, exist_ok=True)
    (tmp / "manifest_103.json").write_text("{}\n")
    (tmp / "pip.txt").write_text("torch==2.14.0\n")
    tid = CL.train_id(3, test, "muonh", c["setting"], 0, c["batch"], c["steps"], 1)
    name = N.job_name(test)
    work = project / "runs" / "exp03" / "e1" / f"{name}_j{job}" / "run"
    rec = wrapped(tid, str(job), name, C40, C40, WANT["WANT_GPU"], 180, tmp / "manifest_103.json", VERSIONS,
                  tmp / "pip.txt", work, "gh059", project, project / "ledger" / "e1" / "runs", tree_clean=True,
                  environ=dict(SLURM_CLUSTER_NAME="delta-gh", SLURM_JOB_ID=str(job)))
    rec.update(pip_freeze_sha256=WANT["WANT_PIP_SHA"], manifest_sha256=WANT["WANT_MANIFEST_SHA"], status="complete",
               run_check_ok=True, code_in_log_matches=True, matrix_rows=c["steps"], tree_changed=False,
               diverged=False, final_step=c["steps"], final_val_loss_text=value, step_seconds=0.61)
    rec.update(over)
    return write(project / "ledger" / "e1" / "runs", rec)


def test_4_refused_for_one_test(tmp_path):
    s = Submit(tmp_path)
    res = s.submit("dcheck", FAKE_QUEUE="exp03-todo13-chkdref")
    assert res.returncode == 0, res.stderr
    assert "chkdref: not submitted: a job named exp03-todo13-chkdref is in the queue" in res.stdout
    assert [("exp03-todo13-chkrec" in x) for x in sbatch_lines(res.stdout)] == [True]
    e1_ledger(s.project, "chkrec", 3681001)  # counted
    for job in (3681002, 3681003, 3681004):  # three runs
        e1_ledger(s.project, "chkdref", job, status="failed")
    res = s.submit("dcheck")
    assert res.returncode == 0, res.stderr
    assert "chkrec: not submitted: it has a counted run" in res.stdout
    assert "chkdref: not submitted: it has 3 runs, valid and invalid; at most 3 (U12)" in res.stdout
    assert not sbatch_lines(res.stdout) and "no test to submit" in res.stdout


def test_4_a_retry_of_the_latest_valid_run(tmp_path):
    s = Submit(tmp_path)
    rec = e1_ledger(s.project, "chkdref", 3681002, status="failed", final_step=400, final_val_loss_text=None)
    Path(rec["work_dir"]).mkdir(parents=True)  # the run directory, without a Track 3 log
    (s.repo / "logs" / f"exp03-todo13-chkdref-3681002.out").write_text("node failure\n")
    res = s.submit("dcheck")
    assert res.returncode == 0, res.stderr
    lines = sbatch_lines(res.stdout)
    assert len(lines) == 2 and lines[0].endswith(f"RETRY_OF= {E1_JOB}")
    assert lines[1].endswith(f"RETRY_OF=3681002 {E1_JOB}") and "retry of " in res.stdout
    # a run that reached step K is not retried (train-precheck refuses; T11)
    e1_ledger(s.project, "chkrec", 3681005, run_check_ok=False)
    res = s.submit("dcheck")
    assert "chkrec: not submitted: train-precheck: ERROR:" in res.stdout and "is complete" in res.stdout


def test_4_only_yes_submits(tmp_path):
    s = Submit(tmp_path)
    res = s.submit("dcheck", dry=False, stdin="no\n")
    assert res.returncode == 0 and "not submitted" in res.stdout and not s.calls()
    res = s.submit("dcheck", dry=False, stdin="yes\n")
    assert res.returncode == 0, res.stderr
    calls = s.calls()
    assert [c[0] for c in calls] == ["--job-name=exp03-todo13-chkrec", "--job-name=exp03-todo13-chkdref"]
    assert calls[1][-1] == E1_JOB and calls[1][2] == f"--comment={s.head} muonh B2097152 chkdref"


TERMINAL_SIZE_SET = re.compile(r"(?<![A-Za-z0-9_])(LINES|COLUMNS)(\[[^\]]*\])?\+?=")
TERMINAL_SIZE_READ = re.compile(r"\$\{?#?(LINES|COLUMNS)(?![A-Za-z0-9_])")


def terminal_size_uses(text):
    """(line number, text) of each assignment to or expansion of LINES or COLUMNS in a shell script."""
    return [(text.count("\n", 0, m.start()) + 1, m.group(0))
            for pat in (TERMINAL_SIZE_SET, TERMINAL_SIZE_READ) for m in pat.finditer(text)]


def test_4_no_e1_shell_script_uses_lines_or_columns():
    """spec 15-1 rev. 2: bash 5 writes the terminal size into LINES and COLUMNS (checkwinsize), after every external
    command, so a value kept under either name is lost (DRY_RUN on DeltaAI showed a line 'sbatch 56')."""
    uses = {rel: terminal_size_uses((REPO / rel).read_text()) for rel in (SUBMIT, E1_JOB, CHECK_JOB)}
    assert uses == {rel: [] for rel in uses}


# ----------------------------------------------------------------------------- 5. the verdict (sec. 7)

ANVIL = {"chkrec": "3.28111", "chkdref": "3.30222"}  # markers: no screen and no committed file may hold them
FOUR = [dict(name="rec_muonw", state="usable", run_id="exp03-step6-muoncmp-s3_anvrec_muonw_B524288_K3250_s0_j22145731",
             anvil="3.27999"),
        dict(name="rec_muonh", state="usable", run_id="exp03-step6-muoncmp-s3_anvrec_muonh_B524288_K3250_s0_j22145734",
             anvil=ANVIL["chkrec"]),
        dict(name="dref_muonh", state="usable", run_id="exp03-step6-muoncmp-s3_dref_muonh_B2097152_K813_s0_j22145736",
             anvil=ANVIL["chkdref"])]


@pytest.fixture
def judge(tmp_path, monkeypatch, capsys):
    project = tmp_path / "project"
    (project / "ledger" / "e1" / "runs").mkdir(parents=True)
    select = tmp_path / "select.json"
    select.write_text(json.dumps(dict(four=FOUR)))
    monkeypatch.setattr(D, "SELECT", select)

    class J:
        def __init__(self):
            self.project, self.select, self.n = project, select, 0

        def run(self, cmd="judge"):
            self.n += 1
            out = tmp_path / f"out{self.n}.json"
            argv = [cmd] + (["--out", str(out)] if cmd == "judge" else [])
            rc = D.main(argv, environ=dict(PROJECT=str(project)))
            res = capsys.readouterr()
            return rc, res.out, res.err, out

        @property
        def values(self):
            return project / "e1" / "dcheck" / "dcheck_values.json"
    return J()


def no_values(*texts, values=()):
    for text in texts:
        for v in (*ANVIL.values(), *values):
            assert v not in text, v


@pytest.mark.parametrize("rec,dref,verdict,needs", [
    ("3.28411", "3.30122", "PASS", (False, False)),  # d 0.003 and -0.001
    ("3.28676", "3.30222", "PASS", (False, False)),  # d 0.00565: d * d / 2 just below 0.004^2
    ("3.28677", "3.30222", "NEEDS_CHECK", (True, False)),  # d 0.00566: just above
    ("3.28111", "3.29656", "NEEDS_CHECK", (False, True)),  # d -0.00566
])
def test_5_pass_and_needs_check(judge, rec, dref, verdict, needs):
    e1_ledger(judge.project, "chkrec", 3681001, value=rec)
    e1_ledger(judge.project, "chkdref", 3681002, value=dref)
    rc, out, err, path = judge.run()
    assert rc == 0, err
    assert out.splitlines()[0] == f"verdict {verdict}"
    data = json.loads(path.read_text())
    assert data["verdict"] == verdict and [data["tests"][t]["needs_check"] for t in D.CHECKS] == list(needs)
    row = data["tests"]["chkrec"]
    assert row["run_id"] == N.run_name("chkrec", 524288, 3250, 0, "3681001") and row["step_seconds"] == 0.61
    assert row["counted_conditions"] == dict(versions={k: VERSIONS[k] for k in D.VERSION_KEYS},
                                             gpu_name="NVIDIA GH200 120GB", pip_freeze_sha256=WANT["WANT_PIP_SHA"],
                                             slurm_cluster_name="delta-gh")
    d = {t: v["d"] for t, v in json.loads(judge.values.read_text())["tests"].items()}
    no_values(out, err, path.read_text(), values=(rec, dref, *d.values()))
    vals = json.loads(judge.values.read_text())["tests"]
    assert vals["chkrec"]["deltaai"] == rec and vals["chkrec"]["anvil"] == ANVIL["chkrec"]
    assert [vals[t]["needs_check"] for t in D.CHECKS] == list(needs)
    # neither file is overwritten
    rc, _, err, _ = judge.run()
    assert rc == 1 and "is not overwritten" in err


def test_5_incomplete_writes_nothing(judge):
    e1_ledger(judge.project, "chkrec", 3681001)
    rc, out, err, path = judge.run()
    assert rc == 0 and out.splitlines()[0] == "verdict INCOMPLETE" and "nothing is written" in out
    assert not path.exists() and not judge.values.exists()
    e1_ledger(judge.project, "chkdref", 3681002, status="running", final_val_loss_text=None)
    rc, out, _, _ = judge.run()
    assert "verdict INCOMPLETE" in out and "chkdref state running" in out
    no_values(out, err, values=("3.28411",))


def test_5_diverged(judge):
    e1_ledger(judge.project, "chkrec", 3681001)
    e1_ledger(judge.project, "chkdref", 3681002, status="failed", diverged=True, final_val_loss_text=None)
    rc, out, err, path = judge.run()
    assert rc == 0 and out.splitlines()[0] == "verdict DIVERGED"
    data = json.loads(path.read_text())
    assert data["verdict"] == "DIVERGED" and data["tests"]["chkdref"]["state"] == "diverged"
    no_values(out, err, path.read_text(), values=("3.28411",))


def test_5_retries_and_the_smallest_job_id(judge):
    for job in (3681003, 3681004):  # two runs that did not end, then a counted one
        e1_ledger(judge.project, "chkrec", job, status="failed", final_val_loss_text=None)
    e1_ledger(judge.project, "chkrec", 3681007, value="3.28411")
    e1_ledger(judge.project, "chkdref", 3681009, value="3.30122")
    e1_ledger(judge.project, "chkdref", 3681008, value="3.30199")  # two counted: the smallest job id
    rc, out, _, _ = judge.run("status")
    assert rc == 0 and out.splitlines() == [
        "test=chkrec state=counted runs=3 valid=3 running=0 counted=yes diverged=no latest_valid_job=3681007",
        "test=chkdref state=counted runs=2 valid=2 running=0 counted=yes diverged=no latest_valid_job=3681009"]
    rc, out, _, path = judge.run()
    data = json.loads(path.read_text())
    assert data["tests"]["chkdref"]["run_id"].endswith("_j3681008")
    assert json.loads(judge.values.read_text())["tests"]["chkdref"]["deltaai"] == "3.30199"


def test_5_three_runs_without_a_counted_one_are_exhausted(judge):
    e1_ledger(judge.project, "chkrec", 3681001)
    e1_ledger(judge.project, "chkdref", 3681002, status="failed", final_val_loss_text=None)
    e1_ledger(judge.project, "chkdref", 3681003, invalid=True, invalid_reason="x")  # counts in the 3, never counted
    rc, out, _, _ = judge.run("status")
    assert "test=chkdref state=not_counted runs=2 valid=1" in out
    e1_ledger(judge.project, "chkdref", 3681004, run_check_ok=False)
    rc, out, _, _ = judge.run("status")
    assert "test=chkdref state=exhausted runs=3 valid=2 running=0 counted=no" in out
    rc, out, _, _ = judge.run()
    assert "verdict INCOMPLETE" in out


@pytest.mark.parametrize("field,value", [
    ("cluster", "delta-gh"), ("slurm_cluster_name", "anvil"), ("gpu_name", "NVIDIA H100 80GB HBM3"),
    ("pip_freeze_sha256", "0" * 64), ("manifest_sha256", "0" * 64), ("software", dict(VERSIONS, cudnn="92400")),
    ("software", dict(VERSIONS, nccl="2.30.8")), ("software", dict(VERSIONS, torch="2.14.0")), ("seed", 1),
    ("mu", 0.95), ("lr_mult", 2.0), ("record_matrix", False), ("save_steps", [1625]), ("setting", "dang"),
    ("code_sha256", {}), ("status", "failed"), ("run_check_ok", False), ("code_in_log_matches", None),
    ("matrix_rows", 3249), ("tree_changed", True), ("invalid", True),
])
def test_5_each_counted_condition(judge, field, value):
    rec = e1_ledger(judge.project, "chkrec", 3681001)
    assert D.counted_problems(rec, "chkrec", WANT) == []
    rec = e1_ledger(judge.project, "chkrec", 3681001, **{field: value})
    assert D.counted_problems(rec, "chkrec", WANT) != []
    rc, out, _, _ = judge.run("status")
    assert "test=chkrec" in out and "counted=no" in out


@pytest.mark.parametrize("change,err", [
    (lambda f: f.pop(1), "the four has no rec_muonh"),
    (lambda f: f[2].update(run_id=f[2]["run_id"].replace("22145736", "22145737")), "dref_muonh is not the usable run"),
    (lambda f: f[1].update(state="unusable"), "rec_muonh is not the usable run"),
    (lambda f: f[1].update(anvil="3.2811"), "the value of rec_muonh is not a 5-decimal text"),
])
def test_5_the_four(judge, change, err):
    e1_ledger(judge.project, "chkrec", 3681001)
    e1_ledger(judge.project, "chkdref", 3681002)
    four = json.loads(json.dumps(FOUR))
    change(four)
    judge.select.write_text(json.dumps(dict(four=four)))
    rc, out, e, path = judge.run()
    assert rc == 1 and err in e and not path.exists() and not judge.values.exists()
    no_values(out, e, values=("3.2811", "3.28411"))
