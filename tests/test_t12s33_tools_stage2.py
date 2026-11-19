"""Spec 14-6 sec. 22 (exp03 TODO12 stages 3-2 and 3-3): the second stage of scripts/track3_cmp_t12s33.py,
redact-log and plan-check. No output tells a K, a loss, a run's time or a run_id of 3-2 and 3-3, not even through the
number of its lines (sec. 22-1 4); plan-check names items only. CPU only, synthetic files, no Slurm, no network."""
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_t12s33_plan as TP  # noqa: E402
from test_t12s33_plan import frozen_files  # noqa: E402,F401  (the fixture)
import track3_cmp_ledger_t12s33 as LW  # noqa: E402
import track3_cmp_t12s33 as T  # noqa: E402
import track3_cmp_t12s33_plan as PL  # noqa: E402

JOB, JOB_R1 = "41000001", "41000002"
LOSSES = ("3.27313", "3.29871", "10.83000")
UUID = "0b1c2d3e-4f50-4617-8899-aabbccddeeff"
# The numbers redact-log keeps (sec. 22-1 2): after exit, exit code, returncode, signal, and a traceback's line
KEPT = re.compile(r"\b(?:exit code|exit|returncode|signal) \d+|\", line \d+")
SUMMARY = ("lossを含む行を除いた：", "2回目以後の同じ行を除いた：")


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t",
                           "-c", "core.hooksPath=/dev/null", *args], capture_output=True, text=True,
                          check=True).stdout.strip()


def records(plan, name, job, lines, commit="c" * 40):
    plan.mkdir(parents=True, exist_ok=True)
    body = [dict(kind="job_start", job_id=job, job_name=name, commit=commit)] + lines
    (plan / f"{name}_j{job}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in body))


def digits_left(text):
    """The digits of an output other than the kept ones (sec. 22-1 2) and the two lines it ends with."""
    body = [x for x in text.splitlines() if not x.startswith(SUMMARY)]
    return re.findall(r"\d", KEPT.sub("", "\n".join(body)))


# ----------------------------------------------------------------------------- redact-log

def copy_out_text(K, rid, saves):
    """A copy.out as a run of K steps leaves it: the copy's lines with K, the Track 3 log's name, a line per step and
    a val line per 125 steps (or at K), the saves, a traceback with two equal frames, the exit codes."""
    lines = ["== spec 14-6 sec. 4: one run of stage 3-3 ==", f"2026-11-18 02:51:13 EST start of {rid}",
             f"SWEEP_TRAIN_STEPS={K} T12_K={K} T12_SAVE_STEPS={','.join(map(str, saves))}",
             f"DRY_RUN: run: torchrun --train-steps {K} --save-steps {','.join(map(str, saves))} lr 3.2774 eps 1e-10",
             f"logs/{UUID}.txt", "Loss scale 65536 (a line with Loss in another case)",
             f"step:0/{K} val_loss:{LOSSES[2]} train_time:0.000s step_avg:nanms"]
    for s in range(1, K + 1):
        lines.append(f"step:{s}/{K} train_time:{0.137 * s:.3f}s step_avg:{137.0 + s % 7:.2f}ms")
        if s % 125 == 0 or s == K:
            lines.append(f"step:{s}/{K} val_loss:{LOSSES[s % 2]} train_time:{0.137 * s:.3f}s step_avg:137.00ms")
        if s in saves:
            lines.append(f"saved /anvil/projects/x-cis261753/checkpoints/{rid}/step{s:06d}.pt")
    lines += ["Traceback (most recent call last):",
              '  File "/home/x-ih/soap-cbs-t12s33/scripts/track3_cmp_w.py", line 415, in <module>',
              "    main()",
              '  File "/home/x-ih/soap-cbs-t12s33/scripts/track3_cmp_w.py", line 415, in <module>',
              "    main()",
              f"RuntimeError: CUDA error 700 at step {K} of {rid}",
              "torchrun exit 1 (stopped by the time limit: 0)",
              f"track3_cmp_run_check.py exit 1 (/anvil/projects/x-cis261753/runs/exp03/t12s33/{rid}/run_check.json)",
              "a child: returncode 2, exit code 3, signal 10", "torchrun exit 1 (stopped by the time limit: 0)"]
    return "\n".join(lines) + "\n"


class Run:
    """$PROJECT and $HOME with the record of job 41000001 (t12s33-w1) and its run 001's copy.out and Track 3 log."""

    def __init__(self, tmp, monkeypatch, K=3250, copy_text=None, log_names=(UUID,)):
        self.project, self.home = tmp / "project", tmp / "home"
        monkeypatch.setenv("PROJECT", str(self.project))
        monkeypatch.setenv("HOME", str(self.home))
        monkeypatch.setattr(T, "sacct_rows", lambda: {"41000009": ("t12s33-h2", "FAILED", "x", "0:01:00")})
        self.K = K
        self.rid = f"exp03-step6-muoncmp-s3_q95_muonw_B524288_K{K}_s1_j{JOB}"
        self.saves = PL.save_steps(K)
        records(self.project / "ledger" / "t12s33_plan", "t12s33-w1", JOB,
                [dict(kind="before", serial=1, point="muonw_95_524288", K=K, run_id=self.rid)])
        self.parent = self.project / "runs" / "exp03" / "t12s33" / f"t12s33-w1_j{JOB}_r001"
        self.parent.mkdir(parents=True)
        text = copy_text if copy_text is not None else copy_out_text(K, self.rid, self.saves)
        if copy_text is None and log_names != (UUID,):
            text = text.replace(f"logs/{UUID}.txt\n", "".join(f"logs/{u}.txt\n" for u in log_names))
        (self.parent / "copy.out").write_text(text)
        logs = self.parent / f"t12s33-w1_j{JOB}" / "run" / "logs"
        logs.mkdir(parents=True)
        (logs / f"{UUID}.txt").write_text(
            "import torch\n    loss = model(inputs, targets)\n    for i in range(len(inputs) // 8):\n"
            "    for i in range(len(inputs) // 8):\n" + "=" * 100 + "\n"
            + "".join(f"step:{s}/{K} val_loss:{LOSSES[0]} train_time:{s}.000s step_avg:1.00ms\n"
                      for s in range(0, K + 1, 125))
            + f"tuned_hparams: {{\"train_steps\": {K}, \"save_steps\": [{', '.join(map(str, self.saves))}]}}\n")
        out = self.home / "soap-cbs-t12s33" / "logs"
        out.mkdir(parents=True)
        (out / f"t12s33-w1-{JOB}.out").write_text(
            f"t12s33 job: the 27 files of revision 7 (7): unchanged since c3e6025\n"
            f"t12s33 driver: w1 resume_n 0 mode all started\nslurmstepd: error: *** JOB {JOB} ON a001 CANCELLED AT "
            f"2026-11-20T04:42:00 DUE TO TIME LIMIT ***\nt12s33 driver: ended time, runs 3, divergence no, stop no\n")
        (out / "t12s33-h2-41000009.out").write_text("t12s33 job: SLURM_JOB_NAME is not t12s33-h2; exit 2\n")


def redact(capsys, *args):
    rc = T.main(["redact-log", *args])
    cap = capsys.readouterr()
    return rc, cap.out, cap.err


def test_22_1_copy_out_shows_no_number_k_loss_or_run_id(tmp_path, monkeypatch, capsys):
    r = Run(tmp_path, monkeypatch)
    rc, out, err = redact(capsys, "--job", JOB, "--serial", "001")
    assert rc == 0, err
    assert digits_left(out) == [], out
    for v in (str(r.K), *map(str, r.saves), r.rid, *LOSSES, "3.2774", "1e-10", "02:51:13", "2026", "261753", "137"):
        assert v not in out, v
    lines = out.splitlines()
    assert lines[-2:] == ["lossを含む行を除いた：あり", "2回目以後の同じ行を除いた：あり"]
    assert not any("loss" in x.lower() for x in lines[:-2])  # the lines with loss (any case) are left out
    assert "SWEEP_TRAIN_STEPS=<n> T<n>_K=<n> T<n>_SAVE_STEPS=<n>,<n>,<n>,<n>,<n>,<n>,<n>,<n>" in lines
    assert "step:<n>/<n> train_time:<n>s step_avg:<n>ms" in lines
    assert "saved /anvil/projects/x-cis<n>/checkpoints/exp<n>-step<n>-muoncmp-s<n>_q<n>_muonw_B<n>_K<n>_s<n>_j<n>/" \
           "step<n>.pt" in lines
    # the kept numbers only: exit, exit code, returncode, signal, a traceback's line
    assert "torchrun exit 1 (stopped by the time limit: <n>)" in lines
    assert "a child: returncode 2, exit code 3, signal 10" in lines
    assert lines.count("torchrun exit 1 (stopped by the time limit: <n>)") == 1  # its repetition is left out


def test_22_1_4_the_output_does_not_depend_on_k(tmp_path, monkeypatch, capsys):
    outs = []
    for K in (50, 3250):
        r = Run(tmp_path / f"K{K}", monkeypatch, K=K)
        rc, out, err = redact(capsys, "--job", JOB, "--serial", "001")
        assert rc == 0, err
        assert out.count("\n") < 40 and str(K) not in out
        outs.append(out)
        del r
    assert outs[0] == outs[1]


def test_22_1_4_a_traceback_keeps_its_equal_lines(tmp_path, monkeypatch, capsys):
    Run(tmp_path, monkeypatch)
    rc, out, _ = redact(capsys, "--job", JOB, "--serial", "001")
    assert rc == 0
    lines = out.splitlines()
    frame = '  File "/home/x-ih/soap-cbs-t<n>s<n>/scripts/track<n>_cmp_w.py", line 415, in <module>'
    i = lines.index("Traceback (most recent call last):")
    assert lines[i:i + 6] == [lines[i], frame, "    main()", frame, "    main()",
                              "RuntimeError: CUDA error <n> at step <n> of exp<n>-step<n>-muoncmp-s<n>_q<n>_muonw_B<n>"
                              "_K<n>_s<n>_j<n>"]
    assert lines.count(frame) == 2 and lines.count("    main()") == 2


def test_22_1_4_a_traceback_with_a_prefix_and_lines_after_it(monkeypatch):
    text = ("[rank0]: Traceback (most recent call last):\n[rank0]:   x = 1\n[rank0]:   x = 1\n"
            "[rank0]: ValueError: bad 2\n[rank0]:   x = 1\nother\nother\n")
    out = T.redact(text)
    assert out[:-2] == ["[rank<n>]: Traceback (most recent call last):", "[rank<n>]:   x = <n>", "[rank<n>]:   x = <n>",
                        "[rank<n>]: ValueError: bad <n>", "other"]
    assert out[-2:] == ["lossを含む行を除いた：なし", "2回目以後の同じ行を除いた：あり"]
    assert T.redact("a\nb\n") == ["a", "b", "lossを含む行を除いた：なし", "2回目以後の同じ行を除いた：なし"]


def test_22_1_the_track3_log(tmp_path, monkeypatch, capsys):
    r = Run(tmp_path, monkeypatch)
    rc, out, err = redact(capsys, "--job", JOB, "--serial", "001", "--track3")
    assert rc == 0, err
    assert digits_left(out) == [] and str(r.K) not in out and not any(v in out for v in LOSSES)
    lines = out.splitlines()
    assert lines[0] == "import torch" and lines.count("    for i in range(len(inputs) // <n>):") == 1
    assert 'tuned_hparams: {"train_steps": <n>, "save_steps": [<n>, <n>, <n>, <n>, <n>, <n>, <n>, <n>]}' in lines
    assert lines[-2:] == ["lossを含む行を除いた：あり", "2回目以後の同じ行を除いた：あり"]


@pytest.mark.parametrize("names", [(), (UUID, "1b1c2d3e-4f50-4617-8899-aabbccddeeff")])
def test_22_1_the_track3_log_is_named_once_in_copy_out(tmp_path, monkeypatch, capsys, names):
    Run(tmp_path, monkeypatch, log_names=names)
    rc, out, err = redact(capsys, "--job", JOB, "--serial", "001", "--track3")
    assert rc == 1 and out == "" and "no Track 3 log, or more than one" in err


def test_22_1_the_outer_output(tmp_path, monkeypatch, capsys):
    Run(tmp_path, monkeypatch)
    rc, out, err = redact(capsys, "--outer", "--job", JOB)
    assert rc == 0, err
    assert digits_left(out) == [] and JOB not in out
    assert "t<n>s<n> driver: ended time, runs <n>, divergence no, stop no" in out.splitlines()
    rc, out, err = redact(capsys, "--outer", "--job", "41000009")  # not in the records: its name from sacct
    assert rc == 0, err
    assert out.splitlines()[0] == "t<n>s<n> job: SLURM_JOB_NAME is not t<n>s<n>-h<n>; exit 2"


def test_22_1_3_a_number_left_after_a_name_stops_everything(tmp_path, monkeypatch, capsys):
    r = Run(tmp_path, monkeypatch)
    monkeypatch.setattr(T, "redact_numbers", lambda line: re.sub(r"\d+\.\d+", "<n>", line))  # a broken rule 2
    rc, out, err = redact(capsys, "--job", JOB, "--serial", "001")
    assert rc == 1 and out == ""
    assert "a number is left after a name" in err and str(r.K) not in err and r.rid not in err
    for line in ("T12_K=3250", "T<n>_K=3250", "T<n>_SAVE_STEPS=407", "x_K3250", '"train_steps": 3250',
                 "--train-steps 3250", "step000407.pt", "SWEEP_SAVE_STEPS=407", "--save-steps 407",
                 "SWEEP_TRAIN_STEPS=50", "T12_SAVE_STEPS=7"):
        with pytest.raises(T.ToolError):
            T.redact(line + "\n")


def test_22_1_3_the_kept_numbers_do_not_stop_it():
    out = T.redact("train_steps exit 3\n--save-steps signal 10\n")
    assert out[:2] == ["train_steps exit 3", "--save-steps signal 10"]


def test_22_1_a_file_over_10_mb_is_read_from_its_last_10_mb(tmp_path, monkeypatch, capsys):
    filler = "".join(f"filler {i} {'x' * 90}\n" for i in range(110_000))  # about 11 MB
    text = "EARLY 1\n" + filler + "LATE 2\n"
    assert len(text.encode()) > T.REDACT_MAX
    Run(tmp_path, monkeypatch, copy_text=text)
    rc, out, err = redact(capsys, "--job", JOB, "--serial", "001")
    assert rc == 0, err
    lines = out.splitlines()
    assert "EARLY <n>" not in lines and lines[-3] == "LATE <n>"
    assert lines[0] == "filler <n> " + "x" * 90 and len(lines) == 4  # the cut first line is left out


@pytest.mark.parametrize("args,err", [(["--job", "41000003", "--serial", "001"], "not in the records"),
                                      (["--job", JOB, "--serial", "002"], "not in the records"),
                                      (["--job", JOB, "--serial", "1"], "three digits"),
                                      (["--outer", "--job", "41000007"], "neither the records nor sacct")])
def test_22_1_refusals_name_no_run_id_and_no_number(tmp_path, monkeypatch, capsys, args, err):
    r = Run(tmp_path, monkeypatch)
    rc, out, e = redact(capsys, *args)
    assert rc == 1 and out == "" and err in e
    assert r.rid not in e and not re.search(r"\d", e.replace("ERROR: ToolError: ", ""))


def test_22_1_no_copy_out(tmp_path, monkeypatch, capsys):
    r = Run(tmp_path, monkeypatch)
    (r.parent / "copy.out").unlink()
    rc, out, e = redact(capsys, "--job", JOB, "--serial", "001")
    assert rc == 1 and out == "" and "no copy.out" in e and not re.search(r"\d", e.replace("ToolError", ""))
    for args in (["--job", JOB, "--serial", "001", "--outer"], ["--job", JOB], ["--outer", "--job", JOB, "--track3"]):
        with pytest.raises(SystemExit):  # --outer goes with --job only, and --serial is needed without it
            T.main(["redact-log", *args])


def test_22_1_writes_no_file(tmp_path, monkeypatch, capsys):
    Run(tmp_path, monkeypatch)
    before = sorted(p for p in tmp_path.rglob("*"))
    for args in (["--job", JOB, "--serial", "001"], ["--job", JOB, "--serial", "001", "--track3"],
                 ["--outer", "--job", JOB]):
        assert redact(capsys, *args)[0] == 0
    assert sorted(p for p in tmp_path.rglob("*")) == before


# ----------------------------------------------------------------------------- plan-check

class Plan:
    """A git repository at the jobs' commit (the files of sec. 0: a synthetic select copy, lr table and s(b) table,
    the others a line each), and $PROJECT with the records of w1's jobs and 3-3 ledgers made by the real
    train_start_record through patched() (track3_cmp_ledger_t12s33), each with its run_check.json."""

    def __init__(self, tmp, monkeypatch):
        self.repo = tmp / "repo"
        sel = TP.select_bytes()
        files = {p: f"the frozen file {p}\n".encode() for p in LW.FROZEN}
        files[PL.SELECT_COPY] = sel
        files[PL.LR_TABLE] = (json.dumps(TP.lr_table_of(sel), indent=1) + "\n").encode()
        files[PL.SB_TABLE] = (json.dumps(TP.sb_table(), indent=1) + "\n").encode()
        for path, data in files.items():
            (self.repo / path).parent.mkdir(parents=True, exist_ok=True)
            (self.repo / path).write_bytes(data)
        git(self.repo, "init", "-q")
        git(self.repo, "add", "-A")
        git(self.repo, "commit", "-q", "-m", "the first submission")
        self.commit = git(self.repo, "rev-parse", "HEAD")
        monkeypatch.setattr(T, "REPO", self.repo)
        self.sha = {path: hashlib.sha256(data).hexdigest() for path, data in files.items()}
        self.m = {(e["method"], e["beta"], e["batch"]): e["m"] for e in json.loads(files[PL.LR_TABLE])["entries"]}
        self.select = json.loads(sel)
        self.project = tmp / "project"
        monkeypatch.setenv("PROJECT", str(self.project))
        self.plan = self.project / "ledger" / "t12s33_plan"
        self.led = self.project / "ledger" / "runs_t12s33"
        self.lines = {}
        self.ks = set()

    def add(self, job, serial, point, slot, purpose, K, seed, saves=None, lr=None, test=None, outcome="complete",
            resume_n=0, retry_of_job=None, label="w1", before=None, **over):
        pt = PL.point_of(point)
        name = f"t12s33-{label}" + (f"r{resume_n}" if resume_n else "")
        saves = tuple(PL.saves_of(pt, slot, K) if saves is None else saves)
        lr = self.m[tuple(pt)] if lr is None else lr
        test = test or pt.test
        check = (self.project / "runs" / "exp03" / "t12s33" / f"{name}_j{job}_r{serial:03d}" / f"{name}_j{job}"
                 / "run_check.json")
        rec = TP.make_rec(self.project, pt, K, seed, job=job, serial=serial, purpose=purpose, label=label,
                          resume_n=resume_n, test=test, lr=lr, saves=saves, retry_of_job=retry_of_job,
                          outcome=outcome, job_name=name, L=LOSSES[0],
                          env_over=dict(T12S33_LR_TABLE_COMMIT=self.commit,
                                        T12S33_LR_TABLE_SHA256=self.sha[PL.LR_TABLE],
                                        T12S33_SB_TABLE_SHA256=self.sha[PL.SB_TABLE]),
                          submit_commit=self.commit, commit=self.commit, code_sha256_t12s33=dict(self.sha),
                          run_check_path=str(check), **over)
        if rec is not None:
            check.write_text(json.dumps(dict(record_matrix=True, matrix_rows=K, matrix_meta_rows=K, train_steps=K,
                                             verdict="pass", reasons=[])))
        rid = T.CL.train_run_id(3, test, pt.method, pt.batch, K, seed, job)
        assert rec is None or rec["run_id"] == rid
        self.lines.setdefault((job, name), []).append(dict(
            kind="before", serial=serial, point=point, slot=slot, purpose=purpose, test=test, K=K, seed=seed,
            saves=list(saves), lr_mult=lr, retry_of_job=retry_of_job, run_id=rid, **(before or {})))
        self.ks.add(K)
        self.write()
        return rid

    def write(self):
        for (job, name), lines in self.lines.items():
            records(self.plan, name, job, lines, commit=self.commit)

    def ledger(self, rid, **change):
        path = self.led / f"{rid}.json"
        rec = json.loads(path.read_text())
        for k, v in change.items():
            if "." in k:
                a, b = k.split(".", 1)
                rec[a][b] = v
            else:
                rec[k] = v
        path.write_text(json.dumps(rec, indent=2))


def plan_check(capsys, label="w1"):
    rc = T.main(["plan-check", "--label", label])
    cap = capsys.readouterr()
    return rc, cap.out, cap.err


def no_values(out, p, *rids):
    assert not any(r in out for r in rids), out
    assert not any(str(K) in out for K in p.ks), out
    assert not re.search(r"[0-9a-f]{40}", out) and "/" not in out and not any(v in out for v in LOSSES), out


def test_22_2_runs_as_planned_are_ok_and_the_others_are_missing(tmp_path, monkeypatch, capsys, frozen_files):
    p = Plan(tmp_path, monkeypatch)
    k3 = PL.first_k(PL.Point("muonw", "95", 131072), p.select, PL.KMAX[131072])[0]
    rids = [p.add(JOB, 1, "muonw_95_524288", "F", "first", 3250, 1),
            p.add(JOB, 2, "muon1_95_524288", "F", "first", 3250, 1),
            p.add(JOB, 3, "muonw_95_524288", "S2", "s32", 3250, 2),
            p.add(JOB, 4, "muonw_95_524288", "K1", "krule", 4000, 11),
            p.add(JOB, 5, "muonw_95_131072", "F", "first", k3, 1),
            p.add(JOB, 6, "muonw_95_262144", "F", "first", 6500, 1),
            p.add(JOB, 7, "muon1_95_131072", "F", "first", 13000, 1, outcome="failed"),  # running: no end
            p.add(JOB, 8, "muon1_95_262144", "F", "first", 6500, 1, outcome=None),  # refused before training
            p.add(JOB_R1, 1, "muon1_95_131072", "F", "fail_retry", 13000, 1, resume_n=1, retry_of_job=JOB),
            p.add(JOB_R1, 2, "muon1_95_524288", "F", "div_retry", 3250, 11, resume_n=1),
            p.add(JOB_R1, 3, "muonw_95_524288", "S3", "s32", 3250, 11, resume_n=1)]
    before = {x: x.read_bytes() for x in p.led.iterdir()}
    rc, out, err = plan_check(capsys)
    assert rc == 0, err
    assert out.splitlines() == [f"(job {JOB}, serial 00{i}) ok" for i in range(1, 7)] + [
        f"(job {JOB}, serial 007) ledger missing", f"(job {JOB}, serial 008) ledger missing",
        f"(job {JOB_R1}, serial 001) ok", f"(job {JOB_R1}, serial 002) ok", f"(job {JOB_R1}, serial 003) ok",
        "runs 11: ok 9, mismatch 0, ledger missing 2"]
    no_values(out, p, *rids)
    assert {x: x.read_bytes() for x in p.led.iterdir()} == before  # read only
    rc, out, _ = plan_check(capsys, "h1")
    assert rc == 0 and out.splitlines() == ["no run of the label in the records",
                                           "runs 0: ok 0, mismatch 0, ledger missing 0"]


def _ledger(**change):
    return lambda p, rid: p.ledger(rid, **change)


def _run_check(**change):
    def f(p, rid):
        path = Path(json.loads((p.led / f"{rid}.json").read_text())["run_check_path"])
        if change:
            path.write_text(json.dumps({**json.loads(path.read_text()), **change}))
        else:
            path.unlink()
    return f


LEDGER_CHANGES = [
    ("job_id", _ledger(job_id="41000099")), ("job_name", _ledger(job_name="t12s33-w1r1")),
    ("cmp_method", _ledger(cmp_method="muon1")), ("mu", _ledger(mu=0.975)),
    ("batch_tokens", _ledger(batch_tokens=262144)), ("test", _ledger(test="q975")), ("seed", _ledger(seed=2)),
    ("train_steps", _ledger(train_steps=3275)), ("save_steps", _ledger(save_steps=[])),
    ("lr_mult", _ledger(lr_mult=2.0)), ("t12s33.kind", _ledger(**{"t12s33.kind": "check"})),
    ("t12s33.job_label", _ledger(**{"t12s33.job_label": "h1"})),
    ("t12s33.run_serial", _ledger(**{"t12s33.run_serial": "002"})),
    ("t12s33.point", _ledger(**{"t12s33.point": dict(method="muonw", beta="975", batch=524288)})),
    ("t12s33.purpose", _ledger(**{"t12s33.purpose": "krule"})),
    ("run_check.matrix_rows", _run_check(matrix_rows=3249)),
    ("run_check.matrix_meta_rows", _run_check(matrix_meta_rows=3249)), ("run_check", _run_check()),
    ("submit_commit", _ledger(submit_commit="e" * 40)),
    ("t12s33.lr_table_commit", _ledger(**{"t12s33.lr_table_commit": "e" * 40})),
    ("t12s33.lr_table_sha256", _ledger(**{"t12s33.lr_table_sha256": "0" * 64})),
    ("t12s33.sb_table_sha256", _ledger(**{"t12s33.sb_table_sha256": "0" * 64})),
    ("code_sha256_t12s33", _ledger(**{f"code_sha256_t12s33.{LW.FROZEN[0]}": "0" * 64})),
    ("software.cuda", _ledger(**{"software.cuda": "12.8"})),
    ("software.cudnn", _ledger(**{"software.cudnn": "92400"})),  # the type is compared too
    ("software.nccl", _ledger(**{"software.nccl": "2.27.3"})),
    ("software.python", _ledger(**{"software.python": "3.12.13"})),
    ("software.torch", _ledger(**{"software.torch": "2.14.0+cu129"})),
    ("software.triton", _ledger(**{"software.triton": "3.7.0"})),
    ("pip_freeze_sha256", _ledger(pip_freeze_sha256="0" * 64)),
]


@pytest.mark.parametrize("item,change", LEDGER_CHANGES, ids=[x[0] for x in LEDGER_CHANGES])
def test_22_2_one_item_of_the_ledger_differs(tmp_path, monkeypatch, capsys, frozen_files, item, change):
    p = Plan(tmp_path, monkeypatch)
    rid = p.add(JOB, 1, "muonw_95_524288", "F", "first", 3250, 1)
    other = p.add(JOB, 2, "muon1_95_524288", "F", "first", 3250, 1)
    change(p, rid)
    rc, out, err = plan_check(capsys)
    assert rc == 0, err
    assert out.splitlines() == [f"(job {JOB}, serial 001) mismatch: {item}", f"(job {JOB}, serial 002) ok",
                                "runs 2: ok 1, mismatch 1, ledger missing 0"]
    no_values(out, p, rid, other)


# The record's line before the run against the plan; the ledger made the same way, so that only the item differs
PLAN_CHANGES = [
    ("plan.test", dict(test="q975")),  # beta 0.95 with the test of beta 0.975
    ("plan.seed", dict(seed=5)),
    ("plan.K", dict(K=3275)),  # not 3,250, the base beta's first K at 1x
    ("plan.saves", dict(saves=())),
    ("plan.slot", dict(slot="K1", saves=())),
    ("plan.point", dict(point="muonh_95_524288")),  # a point of h1, not of w1
    ("lr_table.m", dict(lr="1.00")),  # the same number, not the table's text
]


@pytest.mark.parametrize("item,kw", PLAN_CHANGES, ids=[x[0] for x in PLAN_CHANGES])
def test_22_2_one_item_of_the_plan_differs(tmp_path, monkeypatch, capsys, frozen_files, item, kw):
    p = Plan(tmp_path, monkeypatch)
    args = dict(point="muonw_95_524288", slot="F", purpose="first", K=3250, seed=1)
    args.update({k: v for k, v in kw.items() if k in args})
    rid = p.add(JOB, 1, **args, **{k: v for k, v in kw.items() if k not in args})
    rc, out, err = plan_check(capsys)
    assert rc == 0, err
    assert out.splitlines() == [f"(job {JOB}, serial 001) mismatch: {item}",
                                "runs 1: ok 0, mismatch 1, ledger missing 0"]
    no_values(out, p, rid)


def test_22_2_retries_without_their_first_run_and_seeds_out_of_the_rule(tmp_path, monkeypatch, capsys,
                                                                       frozen_files):
    p = Plan(tmp_path, monkeypatch)
    rids = [p.add(JOB, 1, "muonw_95_524288", "F", "div_retry", 3250, 11),  # no earlier run of the slot
            p.add(JOB, 2, "muonw_95_524288", "K1", "krule", 4000, 3),  # the K rule takes 11-20
            p.add(JOB, 3, "muonw_95_524288", "S2", "s32", 3250, 3)]  # S2 takes 2 (or 11-20)
    rc, out, err = plan_check(capsys)
    assert rc == 0, err
    assert out.splitlines() == [f"(job {JOB}, serial 001) mismatch: plan.slot, plan.K",
                                f"(job {JOB}, serial 002) mismatch: plan.seed",
                                f"(job {JOB}, serial 003) mismatch: plan.seed",
                                "runs 3: ok 0, mismatch 3, ledger missing 0"]
    no_values(out, p, *rids)


def test_22_2_a_commit_this_clone_does_not_have(tmp_path, monkeypatch, capsys, frozen_files):
    p = Plan(tmp_path, monkeypatch)
    p.add(JOB, 1, "muonw_95_524288", "F", "first", 3250, 1)
    records(p.plan, "t12s33-w1", JOB, p.lines[(JOB, "t12s33-w1")], commit="e" * 40)
    rc, out, err = plan_check(capsys)
    assert rc == 1 and out == "" and "cannot be read with git show" in err and "e" * 40 not in err


# ----------------------------------------------------------------------------- fix 1: a traceback block repeated

def caught_copy_out(K):
    """A copy.out where the same traceback block (with two equal frames) is caught and printed at every eval, so that
    the number of blocks follows K, and another block at its end."""
    lines = ["== one run of stage 3-3 ==", f"T12_K={K}"]
    for s in range(1, K + 1):
        lines.append(f"step:{s}/{K} train_time:{0.137 * s:.3f}s step_avg:137.00ms")
        if s % 125 == 0 or s == K:
            lines += [f"step:{s}/{K} val_loss:{LOSSES[s % 2]} train_time:{0.137 * s:.3f}s",
                      "Traceback (most recent call last):",
                      '  File "/home/x-ih/soap-cbs-t12s33/scripts/track3_eval.py", line 88, in evaluate',
                      "    log(step)",
                      '  File "/home/x-ih/soap-cbs-t12s33/scripts/track3_eval.py", line 88, in evaluate',
                      "    log(step)",
                      f"KeyError: 'eval at step {s} of {K}'",
                      "caught; the run goes on"]
    lines += ["Traceback (most recent call last):",
              '  File "/home/x-ih/soap-cbs-t12s33/scripts/track3_cmp_w.py", line 415, in <module>',
              "    main()",
              f"RuntimeError: CUDA error 700 at step {K}"]
    return "\n".join(lines) + "\n"


def test_fix1_a_traceback_block_repeated_at_every_eval_does_not_tell_k(tmp_path, monkeypatch, capsys):
    outs = []
    for K in (50, 3250):
        Run(tmp_path / f"K{K}", monkeypatch, K=K, copy_text=caught_copy_out(K))
        rc, out, err = redact(capsys, "--job", JOB, "--serial", "001")
        assert rc == 0, err
        assert str(K) not in out and digits_left(out) == [] and not any(v in out for v in LOSSES)
        outs.append(out)
    assert outs[0] == outs[1]
    lines = outs[0].splitlines()
    frame = '  File "/home/x-ih/soap-cbs-t<n>s<n>/scripts/track<n>_eval.py", line 88, in evaluate'
    assert lines.count("Traceback (most recent call last):") == 2  # the caught block once, the last block once
    assert lines.count(frame) == 2 and lines.count("    log(step)") == 2  # the block's equal lines, kept
    assert lines.count("KeyError: 'eval at step <n> of <n>'") == 1 and lines.count("caught; the run goes on") == 1
    assert "RuntimeError: CUDA error <n> at step <n>" in lines
    assert lines[-2:] == ["lossを含む行を除いた：あり", "2回目以後の同じ行を除いた：あり"]


def test_fix1_two_other_blocks_both_show_and_a_repeated_block_is_left_out_whole():
    a = "Traceback (most recent call last):\n  x = 1\n  x = 1\nValueError: a 1\n"
    b = "Traceback (most recent call last):\n  x = 1\n  x = 1\nValueError: b 2\n"
    block_a = ["Traceback (most recent call last):", "  x = <n>", "  x = <n>", "ValueError: a <n>"]
    block_b = block_a[:3] + ["ValueError: b <n>"]
    assert T.redact(a + b + "after\n") == block_a + block_b + ["after", "lossを含む行を除いた：なし",
                                                               "2回目以後の同じ行を除いた：なし"]
    assert T.redact(a + b + a.replace("1", "7") + "after\n") == block_a + block_b + [
        "after", "lossを含む行を除いた：なし", "2回目以後の同じ行を除いた：あり"]  # the same once the numbers go
    # a block cut by the next Traceback line, and one the file ends in, are blocks too
    c = "Traceback (most recent call last):\n  y = 3\n"
    assert T.redact(c + c) == ["Traceback (most recent call last):", "  y = <n>", "lossを含む行を除いた：なし",
                               "2回目以後の同じ行を除いた：あり"]
