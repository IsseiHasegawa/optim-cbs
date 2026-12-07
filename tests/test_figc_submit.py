"""Spec 16-4 sec. 14 (exp03 TODO14, Figure C): the submission tool (scripts/track3_figc_submit.py) and its Anvil
wrapper (experiments/exp03_track3_baseline/todo14_anvil_submit.sh). CPU only, no GPU, no Slurm, nothing outside
tmp_path is written: squeue, sacct and sbatch are stand-ins on PATH that keep their queue in a JSON file; stage 3's
records, the ledgers, the s3_steps.jsonl rows and the shard headers are made here. The expected values are the
reference values (todo14_design/16-4_reference_values_2026-12-06.md) and hand computations written next to them, not
the tool's formulas (D12-2); every loss, plan hash, theta, ln_T_star and sigma_a in a closed file is a marker that
must not be shown."""
import builtins
import hashlib
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_e1_deltaai as TE  # noqa: E402  (rewrite of a block of expected values)
import test_figc_ledger as TF  # noqa: E402  (spec 16-3's tree with the Anvil job)
import track3_figc_common as F  # noqa: E402
import track3_figc_ledger as L  # noqa: E402
import track3_figc_submit as S  # noqa: E402

EXP = "experiments/exp03_track3_baseline"
WRAPPER_REL = f"{EXP}/todo14_anvil_submit.sh"
CANON_REL = f"{EXP}/results/todo9_s3_canon_sha256.txt"
TOOL_REL = "scripts/track3_figc_submit.py"
WRAPPER_BLOCK = ("# --- expected values (spec 16-4 sec. 12) ---", "# --- end of expected values ---")
T1 = 2_621_440_000  # R1 of the reference values: S_A 4,066 .. 20,000, A's limit_s 17,100
T_LOW, T_MID, T_HIGH = 1_703_936_000, 3_407_872_000, 5_439_488_000
NOW = "2026-12-07T12:00:00Z"
INPUTS_UTC, STAGE_UTC = "2026-12-07T00:00:00Z", "2026-12-07T01:00:00Z"
STAGE_LOCAL = "2026-12-06T20:00:00"  # 01:00 UTC in America/New_York (EST, UTC-5), the TZ of these tests
LEVELS = ("0929", "0975")
MAIN, ADDED, SHIFT = (211, 307, 419), (503, 607, 701), (809, 907, 1009)
SHARDS = [100_000_000] * 102 + [55_324_043]
# By hand for T1 on these shards: a shard counts 100,000,000 - 2,097,152 - 1 = 97,902,847 tokens, so T1 needs
# ceil(2,621,440,000 / 97,902,847) = 27 shards (26 hold 2,545,474,022); k_j = j floor((95 - 27) / 3) = 22, 44, 66
N_T1, K_T1 = 27, {809: 22, 907: 44, 1009: 66}
A_LIMIT_T1 = 17100
PLAN_SHA_MARK = "5eed" * 16
THETA, LN_MARK, SIGMA = 0.73205081, 21.987654321, 0.41421356
# revision 2: the counted runs' files hold the same theta string; the calibration run's file another; the other keys
# of the counted files differ (so do their SHA-256s)
THETA_TEXT, CAL_THETA = "0.73205081", "0.61803398"
OTHER_MARK = {2: "0.57721566", 3: "0.69314718"}
MARKS = ("3.14159265", "2.71828182", PLAN_SHA_MARK, "0.73205081", "21.987654321", "0.41421356", CAL_THETA,
         *OTHER_MARK.values())
REFUSED_STAGE2 = ("q", "x1", "big2", "big4")

FAKE_SLURM = r'''#!PYTHON
import json, os, sys
from pathlib import Path
name, args = Path(sys.argv[0]).name, sys.argv[1:]
path = Path(os.environ["FAKE_SLURM"])
st = json.loads(path.read_text())
st["log"].append([name] + args)
KEY = {"JobID": "job_id", "JobName%100": "name", "User": "user", "State": "state", "Elapsed": "elapsed",
       "AllocTRES": "tres", "Start": "start", "End": "end", "Comment%200": "comment", "ExitCode": "exit_code"}
code = 0
if name == "squeue":
    want = ["-h", "-u", os.environ.get("USER", ""), "-O", "JobID:20,Name:100,State:20,TimeLimit:20,tres-alloc:300"]
    if args != want:
        print("squeue stand-in: not the form of spec 16-4 3-5", file=sys.stderr)
        code = 1
    else:
        for j in st["queue"]:
            print(f"{j['job_id']:<20}{j['name']:<100}{j['state']:<20}{j['limit']:<20}"
                  f"{j.get('tres', 'billing=12,cpu=12,gres/gpu=1,mem=60G,node=1'):<300}")
elif name == "sacct":
    fmt = next(a for a in args if a.startswith("--format="))[len("--format="):].split(",")
    rows = st["sacct"]
    if "-j" in args:
        rows = [r for r in rows if r["job_id"] == args[args.index("-j") + 1]]
    for r in rows:
        print("|".join(str(r.get(KEY[f], "")) for f in fmt))
elif name == "sbatch":
    mode = st.get("sbatch_mode")
    jid = str(st["next_id"])
    opt = {a.split("=", 1)[0]: a.split("=", 1)[1] for a in args if a.startswith("--") and "=" in a}
    if mode in (None, "lost"):
        st["next_id"] += 1
        st["queue"].append(dict(job_id=jid, name=opt["--job-name"], state="PENDING", limit=opt["--time"]))
        st["sacct"].append(dict(job_id=jid, name=opt["--job-name"], user="u", state="PENDING", elapsed="00:00:00",
                                tres="", start="Unknown", end="Unknown", comment=opt["--comment"], exit_code="0:0"))
        st["calls"].append(dict(args=args, cwd=os.getcwd()))
    if mode is None:
        print(jid)
    else:
        print("sbatch: error: Batch job submission failed: the stand-in fails", file=sys.stderr)
        code = 1
path.write_text(json.dumps(st))
sys.exit(code)
'''.replace("PYTHON", sys.executable)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1) + "\n")


def jsonl(path):
    p = Path(path)
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


def write_shards(data, tokens):
    data.mkdir(parents=True, exist_ok=True)
    for k, n in enumerate(tokens, start=1):
        import struct
        (data / f"fineweb_train_{k:06d}.bin").write_bytes(struct.pack("<3i", 20240520, 1, n) + b"\0" * (1024 - 12))


def a_rows(S_A, T):
    """s3_steps.jsonl rows of an A that reads T in S_A steps: 131,072 first, then 2x, 4x, 8x and 16x (made up)."""
    U, rest = divmod(T, 131072)
    assert rest == 0 and U >= S_A
    E = U - S_A  # what the steps above 131,072 add, in units of 131,072: 1, 3, 7 or 15 a step
    for n16 in range(E // 15, -1, -1):
        for n8 in range((E - 15 * n16) // 7, -1, -1):
            n4, n2 = divmod(E - 15 * n16 - 7 * n8, 3)
            n1 = S_A - n2 - n4 - n8 - n16
            if n1 >= 1:
                rows, read = [], 0
                for s, x in enumerate([1] * n1 + [2] * n2 + [4] * n4 + [8] * n8 + [16] * n16):
                    rows.append(dict(step=s, read=read, B_sched=131072 * x, B_actual=131072 * x))
                    read += 131072 * x
                assert read == T and len(rows) == S_A
                return rows
    raise AssertionError(S_A)


def points_of(rows):
    """The replay points by hand: step 0 and every step whose batch is not the one before."""
    return ",".join(f"{r['read']}:{r['B_sched']}" for i, r in enumerate(rows)
                     if i == 0 or r["B_sched"] != rows[i - 1]["B_sched"])


@pytest.fixture(autouse=True)
def new_york(monkeypatch):
    monkeypatch.setenv("TZ", "America/New_York")
    time.tzset()
    yield
    monkeypatch.undo()
    time.tzset()


class World:
    """R, the ledgers, the shards and the Slurm stand-ins of one test; figc_inputs.json and figc_stage.json are
    written as the commands would (made here, not by inputs and stage, unless a test runs those)."""

    def __init__(self, tmp, monkeypatch, capsys, T=(T1, T1), stage="0", R=10 ** 9, B0="99999", plan2="0",
                 shards=SHARDS, inputs=True):
        self.tmp, self.mp, self.capsys = tmp, monkeypatch, capsys
        self.root = tmp / "figc"
        self.inp = self.root / "inputs"
        self.inp.mkdir(parents=True)
        self.ledger = tmp / "ledger"
        self.ledger.mkdir()
        self.data = tmp / "data"
        write_shards(self.data, shards)
        self.bin = tmp / "bin"
        self.bin.mkdir()
        for name in ("squeue", "sacct", "sbatch"):
            (self.bin / name).write_text(FAKE_SLURM)
            (self.bin / name).chmod(0o755)
        self.state = tmp / "slurm.json"
        self.state.write_text(json.dumps(dict(queue=[], sacct=[], next_id=7001, log=[], calls=[])))
        monkeypatch.setenv("PATH", f"{self.bin}:{os.environ['PATH']}")
        monkeypatch.setenv("FAKE_SLURM", str(self.state))
        monkeypatch.setenv("USER", "u")
        monkeypatch.setenv("FIGC_SUBMIT_WRAPPER_SHA256", sha256(REPO / WRAPPER_REL))
        self.tt = tmp / "tt"  # tempfile's folder: it must be empty after every command
        self.tt.mkdir()
        monkeypatch.setattr(S.tempfile, "tempdir", str(self.tt))
        self.T = dict(zip(LEVELS, T))
        self.plans = {lv: str(tmp / "s3" / f"plan_mu{lv}.json") for lv in LEVELS}
        if inputs:
            self.write_inputs()
        if stage is not None:
            self.write_stage(stage, R, B0, plan2)

    def write_inputs(self):
        levels = {lv: dict(tokens=self.T[lv], tokens_rule="identified", mult=("1000", "0707")[i],
                           plan_path=self.plans[lv], plan_key=F.ADAPT_PLAN_KEY, n_runs_compared=2)
                  for i, lv in enumerate(LEVELS)}
        write_json(self.inp / "figc_inputs.json", dict(schema="figc-inputs/1", made_utc=INPUTS_UTC, levels=levels))

    def write_stage(self, stage, R, B0, plan2="0"):
        write_json(self.inp / "figc_stage.json", dict(schema="figc-stage/1", made_utc=STAGE_UTC, stage=stage,
                                                      reservation_s=R, B0=B0, plan2_su=plan2))

    # -- the tool

    def run(self, cmd, *extra, stdin="", data=True):
        argv = [cmd, "--root", str(self.root), "--ledger-dir", str(self.ledger), "--now", NOW]
        if data and cmd in ("submit", "next", "stage", "plan-status", "settle", "remove"):
            argv += ["--data", str(self.data)]
        self.mp.setattr(sys, "stdin", io.StringIO(stdin) if isinstance(stdin, str) else stdin)
        code = S.main(argv + [str(x) for x in extra])
        out, err = self.capsys.readouterr()
        assert os.listdir(self.tt) == [], "a temporary folder was left"
        return code, out, err

    def run_argv(self, argv, stdin=""):
        self.mp.setattr(sys, "stdin", io.StringIO(stdin))
        code = S.main([str(x) for x in argv])
        out, err = self.capsys.readouterr()
        return code, out, err

    def ok(self, cmd, *extra, stdin=""):
        code, out, err = self.run(cmd, *extra, stdin=stdin)
        assert code == 0, out + err
        return out

    def submit(self, *extra, stdin="yes\n"):
        return self.ok("submit", *extra, stdin=stdin)

    def next_units(self):
        out = self.ok("next")
        return [x.split()[2] for x in out.splitlines() if re.match(r"next [0-9]+: ", x)], out

    # -- Slurm

    @property
    def slurm(self):
        return json.loads(self.state.read_text())

    def set_slurm(self, **kw):
        st = self.slurm
        st.update(kw)
        self.state.write_text(json.dumps(st))

    def queue_state(self, unit, state):
        st = self.slurm
        jid = self.row(unit)["job_id"]
        for j in st["queue"]:
            if j["job_id"] == jid:
                j["state"] = state
        self.state.write_text(json.dumps(st))

    def leave_queue(self, unit, state="COMPLETED", elapsed="01:00:00", tres="billing=12,cpu=12,gres/gpu=1",
                    exit_code="0:0", start="2026-12-07T02:00:00"):
        st = self.slurm
        jid = self.row(unit)["job_id"]
        st["queue"] = [j for j in st["queue"] if j["job_id"] != jid]
        for r in st["sacct"]:
            if r["job_id"] == jid:
                r.update(state=state, elapsed=elapsed, tres=tres, exit_code=exit_code, start=start)
        self.state.write_text(json.dumps(st))

    # -- the records

    @property
    def rows(self):
        return jsonl(self.inp / "figc_submissions.jsonl")

    def row(self, unit):
        got = [r for r in self.rows if r["kind"] in ("submitted", "recovered") and r["unit"] == unit]
        assert len(got) == 1, unit
        return got[0]

    def job(self, unit):
        return json.loads((self.root / "jobs" / f"{unit}.json").read_text())

    def run_id(self, unit):
        j = self.job(unit)
        return L.names(j["run"], j["rerun"], self.row(unit)["job_id"])["run_id"]

    def finish(self, unit, status="complete", S_A=None, rows=None, leave=True, **over):
        """The ledger of the unit's attempt as spec 16-3's run-finish leaves it, with its job dir; the closed files
        hold markers."""
        j, r = self.job(unit), self.row(unit)
        run = j["run"]
        jd = self.tmp / "runs" / f"{r['job_name']}_j{r['job_id']}"
        sweep = jd / "run" / "sweep"
        sweep.mkdir(parents=True, exist_ok=True)
        for name, body in (("summary.json", {"final_val_loss": 3.14159265, "train_steps": S_A}),
                           ("metrics.jsonl", {"val_loss": 3.14159265, "train_loss": 2.71828182}),
                           ("s3_alg1.jsonl", {"loss": 2.71828182}), ("console.txt", "val_loss:3.14159265")):
            (sweep / name).write_text(json.dumps(body) + "\n")
        (jd / "figc_closed.json").write_text(json.dumps(dict(plan_sha256=PLAN_SHA_MARK, final_val_loss=3.14159265)))
        if run["cond"] == "adapt" and S_A is not None:
            (sweep / "s3_steps.jsonl").write_text("".join(json.dumps(x) + "\n" for x in
                                                          (rows if rows is not None else a_rows(S_A, run["tokens"]))))
        rec = dict(run_id=self.run_id(unit), experiment="exp03", todo="todo14", stage="step8", cond=run["cond"],
                   level=run["level"], mult=run["mult"], seed=run["seed"], start_shard=run["start_shard"],
                   tokens=run["tokens"], steps=run["steps"], unit=unit, job_name=r["job_name"], job_id=r["job_id"],
                   rerun=j["rerun"], retry_of=j["retry_of"], retry_reason=j["retry_reason"], job_dir=str(jd),
                   status=status, phase="production", failure_reason=None, failure_class=None, invalid=False,
                   steps_done=(S_A if run["cond"] == "adapt" else run["steps"]) if status == "complete" else None)
        rec.update(over)
        write_json(self.ledger / f"{rec['run_id']}.json", rec)
        if leave:
            self.leave_queue(unit, state="COMPLETED" if status == "complete" else "FAILED")
        return rec

    def mark(self, unit, **over):
        path = self.ledger / f"{self.run_id(unit)}.json"
        rec = json.loads(path.read_text())
        rec.update(over)
        write_json(path, rec)


@pytest.fixture
def world(tmp_path, monkeypatch, capsys):
    def make(**kw):
        return World(tmp_path, monkeypatch, capsys, **kw)
    return make


def a_units(levels=LEVELS, seeds=MAIN):
    return [f"adapt-mu{lv}-s{s}" + (f"-k{K_T1[s]}" if s in SHIFT else "") for lv in levels for s in seeds]


ALL_A = a_units(seeds=MAIN) + a_units(seeds=ADDED) + a_units(seeds=SHIFT)


def all_a_world(world, stage="0", **kw):
    w = world(stage=stage, **kw)
    w.submit()
    return w


# ----------------------------------------------------------------------------- 1. inputs (sec. 4)

# stage 3's adapt_up runs a level as on Anvil (spec 16-4 sec. 1, revision 2): (plan_version, a calibration run?)
LAYOUT = ((1, True), (2, False), (3, False))


def plan_file(w, lv, v):
    return str(w.tmp / "s3" / f"plan_mu{lv}_v{v}.json")


def stage3(w, states=None, plan_key=F.ADAPT_PLAN_KEY, layout=LAYOUT, edit=None, value=None):
    """Stage 3's records: s3_out_summary.json (markers in every other field), the canonical record with its SHA-256,
    the adapt_up runs of layout a level (run i is job 900 + i), each with the plan file of its version and its
    s3_plan_ref.json, and a simple run that is not read. A calibration run's file holds CAL_THETA, the others
    THETA_TEXT (value(lv, v) replaces it). w.plans[lv] becomes A's file (the counted runs' highest version)."""
    states = states or {"0929": ("identified", math.log(2_000_000_000)), "0975": ("identified", math.log(T1))}
    configs = {f"adapt_up_mu{lv}": dict(state=s, ln_T_star=ln, sigma_a=SIGMA, theta_hat=THETA)
               for lv, (s, ln) in states.items()}
    configs["simple_mu0929"] = dict(state="identified", ln_T_star=LN_MARK, final_val_loss=3.14159265)
    write_json(w.inp / "s3_out_summary.json", dict(configs=configs, final_val_loss=3.14159265, ln_T_star=LN_MARK))
    canon = w.tmp / "canon.txt"
    canon.write_text("".join(f"{'ab' * 32}  {x}\n" for x in ("out/plan.json", "out/table.csv", "out/fig.pdf")) +
                     f"{sha256(w.inp / 's3_out_summary.json')}  out/summary.json\n")
    cal_versions = {v for v, cal in layout if cal}
    for lv in LEVELS:
        for v in sorted({v for v, _ in layout}):
            theta = CAL_THETA if v in cal_versions else THETA_TEXT
            write_json(plan_file(w, lv, v), {plan_key: value(lv, v) if value else theta, "ln_T_star": LN_MARK,
                                             "sigma_a": SIGMA, "loss": 3.14159265,
                                             "other": OTHER_MARK.get(v, "0.91596559")})
        counted = [v for v, cal in layout if not cal]
        if counted:
            w.plans[lv] = plan_file(w, lv, max(counted))
        for i, (v, cal) in enumerate(layout):
            out = w.tmp / "s3" / f"out_{lv}_{i}"
            rec = dict(run_id=f"exp03-step5-muonh-s3_adapt_up_mu{lv}_T{T1}_j{900 + i}", experiment="exp03",
                       todo="todo9", stage="s3", role_name="adapt_up", level=lv, lr_mult={"0929": "1000",
                                                                                          "0975": "0707"}[lv],
                       plan_path=plan_file(w, lv, v), plan_key=plan_key, plan_version=v,
                       calibration_run=dict(path=str(w.tmp / "s3" / "recheck_open.json"), sha256="cd" * 32)
                       if cal else None, sweep_out=str(out), invalid=False, final_val_loss=3.14159265)
            ref = dict(plan_path=plan_file(w, lv, v), plan_key=plan_key, plan_sha256=sha256(plan_file(w, lv, v)))
            if edit:
                edit(lv, i, rec, ref)
            write_json(w.ledger / f"{rec['run_id']}.json", rec)
            write_json(out / "s3_plan_ref.json", ref)
            write_json(out / "summary.json", dict(final_val_loss=3.14159265, theta=THETA))
    simple = dict(run_id=f"exp03-step5-muonh-s3_simple_mu0929_T{T1}_j950", experiment="exp03", todo="todo9",
                  stage="s3", role_name="simple", level="0929", lr_mult="1000", plan_path="/elsewhere/plan.json",
                  plan_key="t0", sweep_out=str(w.tmp / "s3" / "simple"), invalid=False)
    write_json(w.ledger / f"{simple['run_id']}.json", simple)
    return canon


def run_ids(lv, idx):
    return [f"exp03-step5-muonh-s3_adapt_up_mu{lv}_T{T1}_j{900 + i}" for i in idx]


def test_1_inputs_writes_after_yes_only_and_once(world):
    w = world(inputs=False, stage=None)
    canon = stage3(w)
    out_file = w.inp / "figc_inputs.json"
    for answer in ("no\n", "", "Yes\n", "y\n"):
        code, out, err = w.run("inputs", "--canon", canon, stdin=answer)
        assert code == 1 and not out_file.exists(), answer
    out = w.ok("inputs", "--canon", canon, stdin="  yes \n")
    d = json.loads(out_file.read_text())
    # by hand: exp(ln 2e9) / 13,107,200 = 152.587... -> 153 x 13,107,200 = 2,005,401,600; T1 is 200 x 13,107,200
    assert d["levels"]["0929"] == dict(tokens=2_005_401_600, tokens_rule="identified", mult="1000",
                                       plan_path=plan_file(w, "0929", 3), plan_key="theta_muonh_up", plan_version=3,
                                       n_runs_compared=2, n_calibration_runs_excluded=1, n_plan_files=2)
    assert d["levels"]["0975"]["tokens"] == T1 and d["levels"]["0975"]["mult"] == "0707"
    assert d["schema"] == "figc-inputs/1" and d["made_utc"] == NOW
    assert d["s3_out_summary_sha256"] == sha256(w.inp / "s3_out_summary.json")
    assert d["canon_sha256"] == sha256(canon) and d["tool_sha256"] == sha256(REPO / TOOL_REL)
    assert re.fullmatch(r"[0-9a-f]{40}", d["tool_commit"])
    assert d["runs_compared"] == run_ids("0929", (1, 2)) + run_ids("0975", (1, 2))
    assert d["calibration_runs_excluded"] == run_ids("0929", (0,)) + run_ids("0975", (0,))
    text = out_file.read_text() + out
    for m in MARKS + tuple(sha256(plan_file(w, lv, v)) for lv in LEVELS for v in (1, 2, 3)):
        assert m not in text, m
    assert "same, 0 differ" in out
    before = out_file.read_bytes()
    code, out, err = w.run("inputs", "--canon", canon, stdin="yes\n")
    assert code == 2 and out_file.read_bytes() == before


@pytest.mark.parametrize("state, ln, T, rule", [
    ("identified", math.log(2_000_000_000), 2_005_401_600, "identified"),
    ("identified", math.log(T1), T1, "identified"),  # exactly 200 x 13,107,200: the -1e-9 keeps it there
    ("identified", math.log(6_000_000_000), T_HIGH, "cap"),
    ("next", math.log(2_000_000_000), T_LOW, "default"),
    ("identified", None, T_LOW, "default"),
    ("not_identified", None, T_LOW, "default")])
def test_1_inputs_T_by_hand(world, state, ln, T, rule):
    w = world(inputs=False, stage=None)
    canon = stage3(w, states={"0929": (state, ln), "0975": ("identified", math.log(T1))})
    w.ok("inputs", "--canon", canon, stdin="yes\n")
    lv = json.loads((w.inp / "figc_inputs.json").read_text())["levels"]["0929"]
    assert (lv["tokens"], lv["tokens_rule"]) == (T, rule)


def test_1_inputs_refuses_another_summary(world):
    w = world(inputs=False, stage=None)
    canon = stage3(w)
    s = w.inp / "s3_out_summary.json"
    s.write_text(s.read_text() + " ")
    code, out, err = w.run("inputs", "--canon", canon, stdin="yes\n")
    assert code == 2 and "is not the record's" in err and not (w.inp / "figc_inputs.json").exists()
    canon.write_text(canon.read_text() + f"{sha256(s)}  out/summary.json\n")  # two lines of out/summary.json
    code, out, err = w.run("inputs", "--canon", canon, stdin="yes\n")
    assert code == 2 and "2 lines" in err


def _set(field, value, lv="0929", i=1, where="rec"):
    def f(level, k, rec, ref):
        if (level, k) == (lv, i):
            (rec if where == "rec" else ref)[field] = value
    return f


@pytest.mark.parametrize("edit, why", [
    (_set("lr_mult", "0707"), "the counted adapt_up runs differ in plan_key or lr_mult"),
    (_set("plan_path", "other/plan.json"), "a plan_path that is not an absolute path"),
    (_set("plan_path", "/other/plan.json"), "a plan file of a counted run cannot be read as JSON"),
    (_set("plan_key", "other"), "the counted adapt_up runs differ in plan_key or lr_mult"),
    (_set("plan_sha256", "ab" * 32, where="ref"), "is not the one its s3_plan_ref.json records"),
    (_set("plan_path", "/other/plan.json", where="ref"), "is not the one its s3_plan_ref.json records"),
    (_set("plan_key", "other", where="ref"), "is not the one its s3_plan_ref.json records")])
def test_1_inputs_stops_on_a_plan_that_differs(world, edit, why):
    w = world(inputs=False, stage=None)
    canon = stage3(w, edit=edit)
    code, out, err = w.run("inputs", "--canon", canon, stdin="yes\n")
    assert code == 1 and why in err and not (w.inp / "figc_inputs.json").exists()
    for m in MARKS:
        assert m not in out + err


def test_1_inputs_mult_and_key_and_no_runs(world):
    w = world(inputs=False, stage=None)
    canon = stage3(w, edit=lambda lv, i, rec, ref: rec.update(lr_mult="1000"))  # 0975 must be 0707
    code, out, err = w.run("inputs", "--canon", canon, stdin="yes\n")
    assert code == 1 and "lr_mult is not" in err
    for p in w.ledger.glob("*adapt_up_mu0975*"):
        rec = json.loads(p.read_text())
        rec.update(invalid=True, lr_mult="0707")
        write_json(p, rec)
    code, out, err = w.run("inputs", "--canon", canon, stdin="yes\n")
    assert code == 1 and "no adapt_up run of stage 3 at level 0975" in err


def test_1_inputs_ignores_an_invalid_run(world):
    w = world(inputs=False, stage=None)
    canon = stage3(w, layout=LAYOUT + ((4, False),),
                   edit=lambda lv, i, rec, ref: rec.update(invalid=True, plan_path="/x") if i == 3 else None)
    out = w.ok("inputs", "--canon", canon, stdin="yes\n")
    e = json.loads((w.inp / "figc_inputs.json").read_text())["levels"]["0929"]
    assert (e["n_runs_compared"], e["plan_version"], e["plan_path"]) == (2, 3, plan_file(w, "0929", 3))
    assert "adapt_up runs 3, calibration runs left out 1, runs counted 2; " in out


# ----- revision 2 (sec. 14 item 1 (a) to (h); (i) is in the report)

def r2_text(w, out, err=""):
    """Nothing of the closed values in what inputs shows or writes."""
    p = w.inp / "figc_inputs.json"
    text = out + err + (p.read_text() if p.exists() else "")
    for m in MARKS + tuple(sha256(f) for f in (w.tmp / "s3").glob("plan_mu*.json")):
        assert m not in text, m


def test_1_r2_a_calibration_run_left_out(world):
    w = world(inputs=False, stage=None)
    canon = stage3(w)
    # the two counted files differ (other keys), so do their SHA-256s; the value's string is the same
    assert sha256(plan_file(w, "0929", 2)) != sha256(plan_file(w, "0929", 3))
    out = w.ok("inputs", "--canon", canon, stdin="yes\n")
    for lv in LEVELS:
        assert (f"level {lv}: adapt_up runs 3, calibration runs left out 1, runs counted 2; the plan file and "
                f"s3_plan_ref.json of the counted runs: 2 same, 0 differ; plan files opened 2; plan values same; "
                f"A's version 3") in out
        assert re.search(rf"level {lv}: T [0-9]+ \(identified\) mult [0-9]{{4}} plan_path "
                         rf"{re.escape(plan_file(w, lv, 3))} plan_key theta_muonh_up A's version 3 runs counted 2 "
                         rf"calibration runs left out 1: pass", out)
    d = json.loads((w.inp / "figc_inputs.json").read_text())
    for lv in LEVELS:
        e = d["levels"][lv]
        assert (e["plan_path"], e["plan_key"], e["plan_version"], e["n_runs_compared"],
                e["n_calibration_runs_excluded"], e["n_plan_files"]) == (plan_file(w, lv, 3), "theta_muonh_up", 3, 2,
                                                                         1, 2)
    assert d["runs_compared"] == run_ids("0929", (1, 2)) + run_ids("0975", (1, 2))
    assert d["calibration_runs_excluded"] == sorted(run_ids("0929", (0,)) + run_ids("0975", (0,)))
    assert "j900" not in out
    r2_text(w, out)


def test_1_r2_a_two_runs_of_As_version_on_one_file(world):
    w = world(inputs=False, stage=None)
    canon = stage3(w, layout=((1, True), (2, False), (3, False), (3, False)))
    out = w.ok("inputs", "--canon", canon, stdin="yes\n")
    e = json.loads((w.inp / "figc_inputs.json").read_text())["levels"]["0975"]
    assert (e["plan_path"], e["plan_version"], e["n_runs_compared"], e["n_plan_files"]) == (
        plan_file(w, "0975", 3), 3, 3, 2)
    assert "runs counted 3; the plan file and s3_plan_ref.json of the counted runs: 3 same, 0 differ" in out
    r2_text(w, out)


@pytest.mark.parametrize("values", [("0.5", "0.50"), (THETA_TEXT, CAL_THETA), (THETA_TEXT, THETA_TEXT + " ")])
def test_1_r2_b_values_that_differ_stop(world, values):
    w = world(inputs=False, stage=None)
    canon = stage3(w, value=lambda lv, v: dict(zip((2, 3), values)).get(v, CAL_THETA) if lv == "0975" else
                   (CAL_THETA if v == 1 else THETA_TEXT))
    code, out, err = w.run("inputs", "--canon", canon, stdin="yes\n")
    assert code == 1 and "level 0975: the counted runs' theta_muonh_up values differ" in err
    assert "level 0929" not in err and "plan values same" in out and "plan values differ" in out
    assert not (w.inp / "figc_inputs.json").exists()
    for v in values:
        assert repr(v) not in out + err and f'"{v}"' not in out + err
    assert "j901" not in out + err and "j902" not in out + err
    r2_text(w, out, err)


def test_1_r2_c_a_file_that_changed_after_its_run_stops(world):
    w = world(inputs=False, stage=None)
    canon = stage3(w)
    p = Path(plan_file(w, "0929", 2))  # the same value, another byte: no longer the file the run used
    p.write_text(p.read_text() + " ")
    code, out, err = w.run("inputs", "--canon", canon, stdin="yes\n")
    assert code == 1 and "level 0929: a counted run's plan file is not the one its s3_plan_ref.json records" in err
    assert "runs counted 2; the plan file and s3_plan_ref.json of the counted runs: 1 same, 1 differ" in out
    assert not (w.inp / "figc_inputs.json").exists()
    r2_text(w, out, err)


@pytest.mark.parametrize("layout, edit, why", [
    ((((1, True), (2, True))), None, "level 0929: every adapt_up run is a calibration run; no run is counted"),
    (((3, True), (2, False), (3, False)), None, "a calibration run's plan_version is not an integer below A's "
     "version 3"),
    (((4, True), (2, False), (3, False)), None, "a calibration run's plan_version is not an integer below A's "
     "version 3"),
    (LAYOUT, _set("plan_version", "1", i=0), "a calibration run's plan_version is not an integer below A's "
     "version 3"),
    (((1, True), (2, False), (3, False), (3, False)),
     _set("plan_path", "/elsewhere/s3_plan_v3.json", i=3), "the counted runs of plan version 3 differ in plan_path"),
    (LAYOUT, _set("plan_version", "3", i=2), "a counted adapt_up run has a plan_version that is not an integer"),
    (LAYOUT, _set("plan_version", 3.0, i=2), "a counted adapt_up run has a plan_version that is not an integer"),
    (LAYOUT, _set("plan_version", True, i=1), "a counted adapt_up run has a plan_version that is not an integer"),
    (LAYOUT, _set("plan_version", None, i=1), "a counted adapt_up run has a plan_version that is not an integer"),
    (LAYOUT, _set("calibration_run", "yes", i=0), "a calibration_run that is neither null nor a dict with path and "
     "sha256"),
    (LAYOUT, _set("calibration_run", {"path": "/x"}, i=0), "a calibration_run that is neither null nor a dict"),
    (LAYOUT, _set("calibration_run", {"path": 1, "sha256": "cd" * 32}, i=0), "neither null nor a dict"),
    (LAYOUT, _set("calibration_run", {}, i=0), "neither null nor a dict")])
def test_1_r2_d_to_g_stop(world, layout, edit, why):
    w = world(inputs=False, stage=None)
    canon = stage3(w, layout=layout, edit=edit)
    code, out, err = w.run("inputs", "--canon", canon, stdin="yes\n")
    assert code == 1 and why in err, err
    assert not (w.inp / "figc_inputs.json").exists()
    r2_text(w, out, err)


@pytest.mark.parametrize("theta", [0.73205081, 1, None, ["0.73205081"]])
def test_1_r2_g_a_value_that_is_not_a_string_stops(world, theta):
    w = world(inputs=False, stage=None)
    canon = stage3(w, value=lambda lv, v: theta if (lv, v) == ("0929", 3) else (CAL_THETA if v == 1 else THETA_TEXT))
    code, out, err = w.run("inputs", "--canon", canon, stdin="yes\n")
    assert code == 1 and "level 0929: the value of theta_muonh_up in a plan file of a counted run is not a string" \
        in err
    assert not (w.inp / "figc_inputs.json").exists()


def test_1_r2_h_the_calibration_runs_files_are_not_opened(world, guard):
    w = world(inputs=False, stage=None)
    canon = stage3(w)
    for lv in LEVELS:  # were they opened, they could not be read
        os.chmod(plan_file(w, lv, 1), 0)
        os.chmod(w.tmp / "s3" / f"out_{lv}_0" / "s3_plan_ref.json", 0)
    guard.opened.clear()  # what the test itself wrote and read above
    w.ok("inputs", "--canon", canon, stdin="yes\n")
    opened = set(guard.opened)
    for lv in LEVELS:
        assert Path(plan_file(w, lv, 1)).resolve() not in opened
        assert (w.tmp / "s3" / f"out_{lv}_0" / "s3_plan_ref.json").resolve() not in opened
        for v, i in ((2, 1), (3, 2)):
            assert Path(plan_file(w, lv, v)).resolve() in opened
            assert (w.tmp / "s3" / f"out_{lv}_{i}" / "s3_plan_ref.json").resolve() in opened
    # each counted file once
    assert sum(p == Path(plan_file(w, "0929", 3)).resolve() for p in guard.opened) == 1


# ----------------------------------------------------------------------------- 2. stage (sec. 5)

R1 = [354.00, 274.50, 249.00, 195.00, 181.50, 151.50, 105.00, 79.50, 54.00, 28.50]
R2 = [428.25, 324.75, 291.75, 221.25, 207.75, 177.75, 136.50, 103.50, 70.50, 37.50]
RERUN_R1 = [9.25] * 6 + [4.75] * 4
RERUN_R2 = [9.25] * 6 + [9.00] * 4
STAGE_NAMES = ["0", "1", "2", "3", "4-1", "4-2", "4-3", "4-4", "4-5", "4-6"]


def mybalance(w, balance, line=None):
    p = w.inp / "mybalance_20261207T010000Z.txt"
    p.write_text("Allocated\nAccount  Type  SU Limit  SU Usage  SU Usage  Balance\n"
                 + (line if line is not None else f"cis261753-ai AI 1000.0 10.0 2.5 {balance}\n"))
    return p


def run_stage(w, balance, stdin="yes\n", line=None):
    return w.run("stage", "--mybalance-file", mybalance(w, balance, line), "--balance", balance, stdin=stdin)


@pytest.mark.parametrize("T, totals, reruns", [
    ((T1, T1), R1, RERUN_R1), ((T_LOW, T_HIGH), R2, RERUN_R2),
    ((T_LOW, T_LOW), [285.0, 228.0, 210.0, 171.0], [9.25] * 4),
    ((T_MID, T_MID), [415.5, 316.5, 285.0, 217.5], [9.25] * 4),
    ((T_HIGH, T_HIGH), [571.5, 421.5, 373.5, 271.5], [9.25] * 4)])
def test_2_stage_reference_tables(world, T, totals, reruns):
    w = world(T=T, stage=None)
    code, out, err = run_stage(w, "99999")
    assert code == 0, err
    d = json.loads((w.inp / "figc_stage.json").read_text())
    got = [(t["plan_s"] / 3600, t["rerun_s"] / 3600) for t in d["terms"]][:len(totals)]
    assert got == list(zip(totals, reruns))
    assert d["stage"] == "0" and d["reservation_s"] == round((totals[0] + reruns[0]) * 3600)


@pytest.mark.parametrize("T, X, stage", [
    ((T1, T1), "383.25", "0"), ((T1, T1), "383.00", "1"),  # 354.00 + 9.25 + 20
    ((T_LOW, T_HIGH), "250.50", "3"), ((T_LOW, T_HIGH), "250.25", "4-1"),  # 221.25 + 9.25 + 20
    ((T1, T1), "53.25", "4-6"), ((T1, T1), "53.00", "a_first")])  # 28.50 + 4.75 + 20
def test_2_stage_boundaries(world, T, X, stage):
    w = world(T=T, stage=None)
    code, out, err = run_stage(w, X)
    assert code == 0, err
    d = json.loads((w.inp / "figc_stage.json").read_text())
    assert d["stage"] == stage and d["B0"] == X and d["balance"] == X
    if stage == "a_first":
        assert d["units"] == a_units() and d["reservation_s"] == round((28.50 + 4.75) * 3600)


def test_2_stage_file(world):
    w = world(stage=None)
    w.set_slurm(queue=[dict(job_id="555", name="other-job", state="RUNNING", limit="1:00:00",
                            tres="cpu=4,gres/gpu=2")],
                sacct=[dict(job_id="554", name="other-old", user="v", state="COMPLETED", elapsed="02:00:00",
                            tres="gres/gpu=1", start="s", end="e")])
    code, out, err = run_stage(w, "99999", stdin="no\n")
    assert code == 1 and not (w.inp / "figc_stage.json").exists()
    code, out, err = run_stage(w, "99999")
    assert code == 0
    d = json.loads((w.inp / "figc_stage.json").read_text())
    assert d["schema"] == "figc-stage/1" and d["made_utc"] == NOW and d["stage"] == "0"
    assert len(d["units"]) == 78 and d["units"][:6] == a_units()
    shift = [u for u in d["units"] if "-k" in u]
    assert sorted(shift) == sorted(f"{c}-mu{lv}-s{s}-k{K_T1[s]}" for c in ("adapt", "bbar", "replay")
                                   for lv in LEVELS for s in SHIFT)
    assert d["worst_limit_s"]["adapt-mu0929-s211"] == A_LIMIT_T1
    assert d["running_s"] == 2 * 3600 and d["used_s"] == 0 and d["sacct_users"] == ["v"]
    assert d["mybalance_sha256"] == sha256(w.inp / "mybalance_20261207T010000Z.txt")
    assert d["inputs_sha256"] == sha256(w.inp / "figc_inputs.json") and d["plan2_su"] == "0"
    # the running job's 2 GPU hours are counted: 354.00 + 9.25 + 2.00 + 20 = 385.25
    assert d["terms"][0]["total_su"] == "385.250000"
    assert f"sacct -S {STAGE_LOCAL}" not in out and "sacct -S 2026-12-06T19:00:00" in out  # from inputs' made_utc
    code, out, err = run_stage(w, "99999")
    assert code == 2  # once only


@pytest.mark.parametrize("line, ok", [
    ("cis261753-ai AI 1000.0 10.0 2.5 99999\n", True),
    ("cis261753-ai AI 1000.0 10.0 99999\n", False),
    ("cis261753-ai GPU 1000.0 10.0 2.5 99999\n", False),
    ("cis261753-ai AI 1000.0 n/a 2.5 99999\n", False),
    ("cis261753-ai AI 1000.0 10.0 2.5 99999\ncis261753-ai AI 1.0 1.0 1.0 99999\n", False),
    ("other-ai AI 1000.0 10.0 2.5 99999\n", False),
    ("cis261753-ai AI 1000.0 10.0 2.5 99998\n", False)])  # not --balance
def test_2_stage_mybalance(world, line, ok):
    w = world(stage=None)
    code, out, err = run_stage(w, "99999", line=line)
    assert code == (0 if ok else 2) and (w.inp / "figc_stage.json").exists() == ok


@pytest.mark.parametrize("where", ["queue", "sacct"])
def test_2_stage_refuses_after_a_figure_c_job(world, where):
    w = world(stage=None)
    job = dict(job_id="9", name="exp03-todo14-adapt-mu0929-s211", state="RUNNING", limit="4:45:00", user="u",
               elapsed="00:10:00", tres="gres/gpu=1", start="s", end="e")
    w.set_slurm(**{where: [job]})
    code, out, err = run_stage(w, "99999")
    assert code == 2 and "Figure C jobs exist already" in err and not (w.inp / "figc_stage.json").exists()


# ----------------------------------------------------------------------------- 3. the budget (sec. 9)

def test_3_check_1_stops_at_R_and_removes_nothing(world):
    w = world(R=A_LIMIT_T1 + 1)
    code, out, err = w.run("submit", stdin="yes\n")
    assert code == 1
    kinds = [r["kind"] for r in w.rows]
    assert kinds == ["listed", "submitted", "stopped"]
    stop = w.rows[-1]
    assert stop["reason"] == "budget_r" and stop["unit"] == "adapt-mu0929-s307"
    assert stop["not_submitted"] == ALL_A[1:] and stop["detail"]["ok"] is False
    assert [p.name for p in (w.root / "jobs").iterdir()] == ["adapt-mu0929-s211.json"]
    assert not (w.inp / "figc_removed.jsonl").exists() and not (w.inp / "figc_not_run.jsonl").exists()


def test_3_check_2_stops_and_remove_takes_blocks_in_order(world):
    w = world(B0="300")
    code, out, err = w.run("submit", stdin="yes\n")
    assert code == 1 and w.rows[-1]["reason"] == "budget_b0" and not (w.root / "jobs").exists()
    # R1: stage 0 + rerun + 20 = 383.25 > 300; without the shift set 303.75 > 300; without the added replay too
    # 278.25 <= 300
    assert "= 383.25 <= B0 300: FAIL" in out
    code, out, err = w.run("remove", stdin="no\n")
    assert code == 1 and not (w.inp / "figc_removed.jsonl").exists()
    w.ok("remove", stdin="yes\n")
    removed = jsonl(w.inp / "figc_removed.jsonl")
    assert [r["block"] for r in removed] == ["shift", "added_replay"]
    assert [r["check2"]["total_su"] for r in removed] == ["383.250000", "303.750000"]
    assert sorted(map(tuple, removed[0]["keys"])) == sorted(
        (c, lv, s, K_T1[s]) for c in ("adapt", "bbar", "replay") for lv in LEVELS for s in SHIFT)
    assert sorted(map(tuple, removed[1]["keys"])) == sorted(("replay", lv, s, 0) for lv in LEVELS for s in ADDED)
    not_run = jsonl(w.inp / "figc_not_run.jsonl")
    assert len(not_run) == 24 and {r["reason"] for r in not_run} == {"removed_budget"}
    out = w.submit()
    assert [r["unit"] for r in w.rows if r["kind"] == "submitted"] == ALL_A[:12]
    assert "= 278.25 <= B0 300: pass" in out


def test_3_remove_keeps_what_was_submitted(world):
    w = all_a_world(world)
    w.finish("adapt-mu0929-s211", S_A=6000)
    code, out, err = w.run("submit", "--limit", "1", stdin="no\n")
    total = float(re.search(r"check 2 \(B0\): .* = ([0-9.]+) <= B0", out)[1])
    w.write_stage("0", 10 ** 9, f"{total - 0.01:.2f}")
    w.ok("remove", stdin="yes\n")
    removed = jsonl(w.inp / "figc_removed.jsonl")
    assert removed[0]["block"] == "shift"
    assert sorted(map(tuple, removed[0]["keys"])) == sorted(
        (c, lv, s, K_T1[s]) for c in ("bbar", "replay") for lv in LEVELS for s in SHIFT)  # A of the shift went


def test_3_used_counts_every_job_once(world):
    w = world()
    w.set_slurm(queue=[dict(job_id="600", name="mine", state="RUNNING", limit="3:00:00", tres="gres/gpu=1")],
                sacct=[dict(job_id="599", name="older", user="v", state="COMPLETED", elapsed="02:00:00",
                            tres="cpu=8,gres/gpu=2", start="s", end="e"),
                       dict(job_id="600", name="mine", user="u", state="RUNNING", elapsed="01:00:00",
                            tres="gres/gpu=1", start="s", end="e"),
                       dict(job_id="601", name="never", user="u", state="CANCELLED", elapsed="00:00:00", tres="",
                            start="None", end="e")])
    code, out, err = w.run("submit", "--limit", "1", stdin="no\n")
    assert code == 1
    # used 2 h x 2 GPUs (600 is in squeue: its 3:00:00 limit counts, not its elapsed; 601 has no GPU)
    assert "check 2 (B0): used 4.00 + running/pending 3.00 + this 4.75 + " in out
    assert "check 1 (R): used 0.00 + running/pending 0.00 + this 4.75 = 4.75" in out
    assert ["sacct", "-X", "-P", "-n", "-a", "-A", "cis261753-ai", "-S", STAGE_LOCAL,
            "--format=JobID,JobName%100,User,State,Elapsed,AllocTRES,Start,End"] in w.slurm["log"]
    st = w.slurm
    st["sacct"][0]["tres"] = "cpu=8,mem=10G"  # no gres/gpu= and not empty: not read as 0
    w.state.write_text(json.dumps(st))
    code, out, err = w.run("submit", "--limit", "1", stdin="no\n")
    assert code == 2 and "no gres/gpu=" in err


def keep_only(w, keep, stage_keys):
    """not_run rows (removed_budget) for every planned key but keep, written as remove would."""
    rows = [dict(schema="figc-not-run/1", made_utc=NOW, cond=k[0], level=k[1], seed=k[2], shift=k[3],
                 unit=S.unit_of(k), reason="removed_budget", evidence={}) for k in stage_keys if k not in keep]
    (w.inp / "figc_not_run.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def stage3_keys():
    return [(c, lv, s, 0) for lv in LEVELS for s in MAIN for c in ("adapt", "q", "x1", "big", "bbar", "ramp", "replay")]


def test_3_complete_A_counts_its_S_A_and_big_its_result(world):
    # reference times at T 1,703,936,000: q (S_A 4,450) 1:30, big4 (4,450) 9:00
    w = world(T=(T_LOW, T_LOW), stage="3")
    keep = {("adapt", "0929", s, 0) for s in MAIN} | {("bbar", "0929", 211, 0), ("big", "0929", 211, 0),
                                                       ("q", "0929", 211, 0), ("big", "0929", 307, 0)}
    keep_only(w, keep, stage3_keys())
    w.submit()
    for s in MAIN:
        w.finish(f"adapt-mu0929-s{s}", S_A=4450)
    w.ok("settle", stdin="yes\n")
    assert json.loads((w.inp / "figc_big_mu0929.json").read_text())["result"] == "big4"
    code, out, err = w.run("submit", "--limit", "1", stdin="no\n")
    assert "job 1: bbar-mu0929-s211 " in out
    # not submitted: big4 s211 9.00 + q s211 1.50 + big4 s307 9.00
    assert re.search(r"check 2 \(B0\): .* \+ not submitted 19\.50 \+ ", out)


# ----------------------------------------------------------------------------- 4. next (sec. 7)

def test_4_N1(world):
    w = world(stage="1")
    units, out = w.next_units()
    assert units == ["adapt-mu0929-s211", "adapt-mu0929-s307", "adapt-mu0929-s419", "adapt-mu0975-s211",
                     "adapt-mu0975-s307", "adapt-mu0975-s419", "adapt-mu0929-s503", "adapt-mu0929-s607",
                     "adapt-mu0929-s701", "adapt-mu0975-s503", "adapt-mu0975-s607", "adapt-mu0975-s701"]
    assert "settle:" not in out and "next: 12 jobs may go" in out


N2 = ["bbar-mu0929-s211", "bbar-mu0929-s307", "bbar-mu0929-s419", "bbar-mu0929-s503", "bbar-mu0975-s211",
      "replay-mu0929-s211", "replay-mu0929-s307", "replay-mu0929-s419", "replay-mu0929-s503", "replay-mu0975-s211",
      "ramp-mu0929-s211", "ramp-mu0929-s307", "ramp-mu0929-s419", "ramp-mu0975-s211",
      "big2-mu0929-s211", "big2-mu0929-s307", "big2-mu0929-s419", "x1-mu0929-s211", "x1-mu0929-s307",
      "x1-mu0929-s419", "q-mu0929-s211", "q-mu0929-s307", "q-mu0929-s419", "q-mu0975-s211"]


def n2_world(world):
    w = all_a_world(world)
    assert [r["unit"] for r in w.rows if r["kind"] == "submitted"] == ALL_A
    for u, S_A in (("adapt-mu0929-s211", 6000), ("adapt-mu0929-s307", 4400), ("adapt-mu0929-s419", 4450)):
        w.finish(u, S_A=S_A)
    w.ok("settle", stdin="yes\n")
    for u, S_A in (("adapt-mu0929-s503", 7000), ("adapt-mu0975-s211", 19000)):
        w.finish(u, S_A=S_A)
    for u in ALL_A:
        if u not in ("adapt-mu0929-s211", "adapt-mu0929-s307", "adapt-mu0929-s419", "adapt-mu0929-s503",
                     "adapt-mu0975-s211"):
            w.queue_state(u, "RUNNING")
    return w


def test_4_N2(world):
    w = n2_world(world)
    big = json.loads((w.inp / "figc_big_mu0929.json").read_text())
    assert (big["result"], big["M2"]) == ("big2", 6000)
    units, out = w.next_units()
    assert units == N2
    settle = [x for x in out.splitlines() if x.startswith("settle:")]
    assert len(settle) == 1 and settle[0].startswith("settle: not_run x1-mu0975-s211 reason x1_over_kmax ")
    assert "S_A 19000" in settle[0]
    assert "wait: big-mu0975-s211 waiting_big" in out and "wait: bbar-mu0929-s607 waiting_a" in out
    assert "wait: adapt-mu0975-s307 running" in out
    w.ok("settle", stdin="yes\n")
    nr = jsonl(w.inp / "figc_not_run.jsonl")
    assert [(r["unit"], r["reason"], r["evidence"]) for r in nr] == [
        ("x1-mu0975-s211", "x1_over_kmax", dict(a_run_id=w.run_id("adapt-mu0975-s211"), S_A=19000))]
    units, out = w.next_units()
    assert units == N2 and "settle:" not in out


@pytest.mark.parametrize("S_A, listed", [(18050, True), (18051, False)])
def test_4_x1_at_K_max(world, S_A, listed):
    w = world(stage="3")
    w.submit()
    w.finish("adapt-mu0929-s211", S_A=S_A)
    units, out = w.next_units()
    assert ("x1-mu0929-s211" in units) == listed
    assert ("settle: not_run x1-mu0929-s211 reason x1_over_kmax" in out) == (not listed)


@pytest.mark.parametrize("S, result", [((4450, 4400, 4066), "big4"), ((4451, 4400, 4066), "big2"),
                                       ((9025, 4400, 4066), "big2"), ((9026, 4400, 4066), "none")])
def test_4_big_at_its_bounds(world, S, result):
    w = world(stage="3")
    w.submit()
    for s, S_A in zip(MAIN, S):
        w.finish(f"adapt-mu0929-s{s}", S_A=S_A)
    units, out = w.next_units()
    assert not any(u.startswith("big") for u in units)
    assert f"settle: figc_big_mu0929.json result {result} M2 {max(S)} " in out
    w.ok("settle", stdin="yes\n")
    d = json.loads((w.inp / "figc_big_mu0929.json").read_text())
    assert d["result"] == result and d["M2"] == max(S) and d["schema"] == "figc-big/1"
    assert d["seeds"]["211"] == dict(state="complete", run_id=w.run_id("adapt-mu0929-s211"), S_A=S[0])
    units, out = w.next_units()
    bigs = [u for u in units if u.startswith("big")]
    nr = [r for r in jsonl(w.inp / "figc_not_run.jsonl") if r["cond"] == "big"]
    if result == "none":
        assert bigs == [] and [(r["unit"], r["reason"]) for r in nr] == [
            (f"big-mu0929-s{s}", "big_none") for s in MAIN]
        assert {r["evidence"]["big_file_sha256"] for r in nr} == {sha256(w.inp / "figc_big_mu0929.json")}
    else:
        assert bigs == [f"{result}-mu0929-s{s}" for s in MAIN] and nr == []


def diverge(w, unit, release=None, note="the loss grew", fix=None):
    w.finish(unit, status="diverged", S_A=None)
    if release:
        extra = ["--fix-commit", fix] if fix else []
        code, out, err = w.run("release", "--run-id", w.run_id(unit), "--finding", release, "--note", note, *extra,
                               stdin="yes\n", data=False)
        assert code == 0, err


def fail_infra(w, unit, reason="lost"):
    w.finish(unit, status="failed", failure_reason=reason, failure_class="infrastructure")


def test_4_big_with_no_complete_A_and_seeds_of_a_settled_A(world):
    w = world(stage="3")
    w.submit()
    diverge(w, "adapt-mu0929-s211")
    units, out = w.next_units()
    # an A that diverged holds adapt (both levels) until it is released; its partners wait
    assert units == [] and "hold: adapt by " in out and "wait: adapt-mu0929-s211 diverged_unreleased" in out
    assert "wait: q-mu0929-s211 waiting_a" in out
    code, out, err = w.run("release", "--run-id", w.run_id("adapt-mu0929-s211"), "--finding", "genuine_divergence",
                           "--note", "the loss grew", stdin="yes\n", data=False)
    assert code == 0
    for s in (307, 419):
        diverge(w, f"adapt-mu0929-s{s}", release="genuine_divergence")
    units, out = w.next_units()
    assert "settle: figc_big_mu0929.json result none M2 None " in out
    w.ok("settle", stdin="yes\n")
    nr = jsonl(w.inp / "figc_not_run.jsonl")
    assert {r["reason"] for r in nr} == {"a_diverged"} and len(nr) == 18  # 6 partners x 3 seeds
    holds = {r["run_id"]: r["made_utc"] for r in jsonl(w.inp / "figc_holds.jsonl")}
    r = next(x for x in nr if x["unit"] == "q-mu0929-s211")
    assert r["evidence"] == dict(a_run_id=w.run_id("adapt-mu0929-s211"),
                                 release_made_utc=holds[w.run_id("adapt-mu0929-s211")])
    d = json.loads((w.inp / "figc_big_mu0929.json").read_text())
    assert d["result"] == "none" and d["M2"] is None and d["seeds"]["307"]["state"] == "diverged"


def test_4_a_failed_twice(world):
    w = world(stage="3")
    w.submit()
    fail_infra(w, "adapt-mu0975-s419")
    units, out = w.next_units()
    assert units == ["adapt-mu0975-s419-r1"] and "rerun 1 retry_reason infrastructure" in out
    w.submit()
    assert w.job("adapt-mu0975-s419-r1")["retry_of"] == w.run_id("adapt-mu0975-s419")
    fail_infra(w, "adapt-mu0975-s419-r1")
    units, out = w.next_units()
    assert units == []
    w.ok("settle", stdin="yes\n")
    nr = jsonl(w.inp / "figc_not_run.jsonl")
    assert {r["reason"] for r in nr} == {"a_failed_twice"} and len(nr) == 6
    assert nr[0]["evidence"]["run_ids"] == [w.run_id("adapt-mu0975-s419"), w.run_id("adapt-mu0975-s419-r1")]
    out = w.ok("plan-status")
    assert re.search(r"run adapt-mu0975-s419 class failed_final ", out)


def test_4_listed_once_and_not_after_removal(world):
    w = world(stage="3")
    w.submit("--limit", "2")
    units, out = w.next_units()
    assert units == a_units()[2:]
    keep_only(w, set(stage3_keys()) - {("adapt", "0975", 419, 0)}, stage3_keys())
    units, out = w.next_units()
    assert units == a_units()[2:5]


# ----------------------------------------------------------------------------- 5. the job files (sec. 8)

def test_5_job_files_of_every_cond(world):
    w = all_a_world(world)
    for s, S_A in zip(MAIN, (9000, 4400, 6000)):
        w.finish(f"adapt-mu0929-s{s}", S_A=S_A)  # M2 9,000: big2
    for s, S_A in zip(MAIN, (4066, 4400, 4450)):
        w.finish(f"adapt-mu0975-s{s}", S_A=S_A)  # M2 4,450: big4
    w.finish("adapt-mu0929-s809-k22", S_A=8000)
    w.ok("settle", stdin="yes\n")
    out = w.submit()
    head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    inputs_sha, stage_sha = sha256(w.inp / "figc_inputs.json"), sha256(w.inp / "figc_stage.json")
    rows = {r["unit"]: r for r in w.rows if r["kind"] == "submitted"}
    for unit, r in rows.items():
        j = w.job(unit)
        assert L.main(["job-check", "--job-file", str(w.root / "jobs" / f"{unit}.json"), "--sha256",
                       r["job_file_sha256"], "--commit", head, "--job-name", r["job_name"], "--limit-s",
                       str(j["time"]["limit_s"])]) == 0
        sub = j["submission"]
        assert (sub["commit"], sub["inputs_sha256"], sub["stage_sha256"]) == (head, inputs_sha, stage_sha)
        assert sub["submit_tool_sha256"] == sha256(REPO / TOOL_REL) and sub["budget"]["check2"]["ok"] is True
        assert r["job_file_sha256"] == sha256(w.root / "jobs" / f"{unit}.json")
        assert r["time_limit"] == f"{j['time']['limit_s'] // 3600}:{j['time']['limit_s'] % 3600 // 60:02d}:00"
    w.capsys.readouterr()
    jobs = {u: w.job(u) for u in rows}
    steps = {s: w.tmp / "runs" / f"exp03-todo14-adapt-mu0929-s{s}_j{w.row(f'adapt-mu0929-s{s}')['job_id']}" /
             "run" / "sweep" / "s3_steps.jsonl" for s in MAIN}
    base = dict(schema="figc-run/1", purpose="production", run_id=None, level="0929", mult="1000", tokens=T1,
                run_dir=None, check=None)
    for cond, batch in (("q", 131072), ("x1", 524288), ("big2", 1048576)):
        j = jobs[f"{cond}-mu0929-s211"]
        assert j["run"] == dict(base, cond=cond, seed=211, steps=9000, batch_tokens=batch, plan_path=None,
                                plan_key=None, replay_points=None, start_shard=0)
    assert jobs["big4-mu0975-s211"]["run"]["batch_tokens"] == 2097152 and jobs["big4-mu0975-s211"]["run"]["mult"] \
        == "0707"
    sub = jobs["big2-mu0929-s307"]["submission"]
    assert (sub["big_result"], sub["big_m2"], sub["big_file_sha256"]) == ("big2", 9000,
                                                                          sha256(w.inp / "figc_big_mu0929.json"))
    sub = jobs["q-mu0929-s211"]["submission"]
    assert (sub["a_run_id"], sub["S_A"], sub["a_s3_steps_sha256"]) == (w.run_id("adapt-mu0929-s211"), 9000,
                                                                        sha256(steps[211]))
    # ramp: t0 of the reference values (T 2,621,440,000, S_A 9,000 -> "0.272451", c* 9,000)
    ramp = jobs["ramp-mu0929-s211"]
    plan = w.root / "plans" / "ramp_mu0929_s211.json"
    assert json.loads(plan.read_text()) == {"t0": "0.272451"}
    assert ramp["run"] == dict(base, cond="ramp", seed=211, steps=9000, batch_tokens=None, plan_path=str(plan),
                               plan_key="t0", replay_points=None, start_shard=0)
    assert (ramp["submission"]["t0"], ramp["submission"]["c_star"], ramp["submission"]["c_star_minus_S_A"]) == \
        ("0.272451", 9000, 0)
    assert "t0 0.272451" in out
    # bbar and replay: b-bar_int = T / S_A rounded by hand (2,621,440,000 / 9,000 = 291,271.1)
    rows211 = [json.loads(x) for x in steps[211].read_text().splitlines()]
    bb, rp = jobs["bbar-mu0929-s211"], jobs["replay-mu0929-s211"]
    assert bb["run"] == dict(base, cond="bbar", seed=211, steps=9000, batch_tokens=None, plan_path=None,
                             plan_key=None, replay_points=None, start_shard=0)
    assert rp["run"]["replay_points"] == points_of(rows211) and rp["run"]["start_shard"] == 0
    v = F.bbar_values(T1, 9000)
    for j in (bb, rp):
        assert j["submission"]["bbar_int"] == 291271
        assert {k: j["submission"][k] for k in ("b_lo", "b_hi", "n_hi")} == {k: v[k] for k in ("b_lo", "b_hi", "n_hi")}
    # the shift set: k by hand, the A's start shard and the partners'
    a = jobs.get("bbar-mu0929-s809-k22")
    assert a["run"]["start_shard"] == 22 and (a["submission"]["shift_j"], a["submission"]["n_T"],
                                              a["submission"]["k"]) == (1, N_T1, 22)
    assert jobs["replay-mu0929-s809-k22"]["run"]["start_shard"] == 22
    first = json.loads((w.root / "jobs" / "adapt-mu0975-s1009-k66.json").read_text())
    assert first["run"]["start_shard"] == 66 and first["run"]["plan_path"] == w.plans["0975"]
    assert first["run"]["plan_key"] == "theta_muonh_up" and first["submission"]["k"] == 66
    for path in list((w.root / "jobs").iterdir()) + list((w.root / "plans").iterdir()):
        for m in MARKS:
            assert m not in path.read_text()


@pytest.mark.parametrize("problem, why", [
    ("two_complete", "2 complete attempts"), ("rows", "has 5999 rows"), ("tokens", "its tokens are not T")])
def test_5_S_A_source_mismatch_stops(world, problem, why):
    w = world(stage="3")
    w.submit()
    if problem == "two_complete":
        w.finish("adapt-mu0929-s211", S_A=6000, invalid=True)
        w.submit("--fix-note", "the setting was fixed")
        w.finish("adapt-mu0929-s211-r1", S_A=6000)
        w.mark("adapt-mu0929-s211", invalid=False)
    elif problem == "rows":
        w.finish("adapt-mu0929-s211", S_A=6000, rows=a_rows(6000, T1)[:-1])
    else:
        w.finish("adapt-mu0929-s211", S_A=6000, tokens=T_LOW)
    code, out, err = w.run("submit", stdin="yes\n")
    assert code == 1 and why in err
    assert [r["kind"] for r in w.rows if r["kind"] == "listed"] == ["listed"] * (2 if problem == "two_complete"
                                                                                 else 1)


def test_5_replay_check_stops(world):
    w = world(stage="3")
    keep_only(w, {("adapt", "0929", 211, 0), ("replay", "0929", 211, 0)}, stage3_keys())
    w.submit()
    rows = a_rows(6000, T1)
    rows[-1]["B_sched"] = 131072 * 32  # not a batch of the copy
    w.finish("adapt-mu0929-s211", S_A=6000, rows=rows)
    code, out, err = w.run("submit", stdin="yes\n")
    assert code == 1 and "the replay points of" in err


def test_5_start_shard_check(world):
    w = world(stage="0", shards=SHARDS[:60])  # n_T is still 27 but shard 66 is past the last one
    code, out, err = w.run("submit", stdin="yes\n")
    assert code == 1 and "start shard 44" in err and w.rows == []  # 44 + 27 shards: past the 60 here


# ----------------------------------------------------------------------------- 6. t0 (sec. 8-3)

@pytest.mark.parametrize("S_A, t0, c", [(9000, "0.272451", 9000), (13690, "0.516001", 13701),
                                        (10028, "0.323901", 9965), (3800, "0.000000", 3890)])
def test_6_t0_reference(S_A, t0, c):
    assert S.solve_t0(T1, S_A) == (t0, c)


def test_6_t0_ends():
    assert S.simple_steps(0, T1) == 3890 and S.simple_steps(999_999, T1) == 20000


def c_all(T):
    """c(m) of every m = 0 .. 999,999 by whole stretches (not step by step): between two doublings the batch is fixed,
    so the steps to the next tau or to T are one ceiling division (numpy, here only)."""
    import numpy as np
    m = np.arange(10 ** 6, dtype=np.int64)
    taus = np.stack([-((-(m + 192_000 * i) * T) // 10 ** 6) for i in range(4)])  # ceil((m / 1e6 + 0.192 i) T)
    read = np.zeros_like(m)
    B = np.full_like(m, 131072)
    n = np.zeros_like(m)
    i = np.zeros_like(m)
    stopped = np.zeros(m.shape, dtype=bool)
    idx = np.arange(m.size)
    while (read < T).any():
        live = read < T
        for _ in range(4):
            tau = taus[np.minimum(i, 3), idx]
            met = live & (i < 4) & (read >= tau)
            dbl = met & ~stopped & (10 * (T - read) >= T)
            B = np.where(dbl, B * 2, B)
            stopped |= met & ~dbl
            i = i + met
        target = np.minimum(np.where(i < 4, taus[np.minimum(i, 3), idx], T), T)
        k = np.maximum(1, -((read - target) // B))
        end = read + k * B >= T
        n = np.where(live, n + np.where(end, -((read - T) // B), k), n)
        read = np.where(live, np.where(end, T, read + k * B), read)
    return n


def test_6_t0_against_every_m():
    import numpy as np
    T = 131072 * 977 + 12345  # the reference values' second made-up T
    c = c_all(T)
    assert (np.diff(c) >= 0).all()
    for m in (0, 1, 5000, 272451, 999_999):
        assert S.simple_steps(m, T) == c[m]
    values = np.unique(c)
    for S_A in range(int(values[0]) - 3, int(values[-1]) + 4):
        j = int(np.searchsorted(values, S_A))
        near = [int(values[x]) for x in (j - 1, j) if 0 <= x < values.size]
        c_star = min(near, key=lambda v: (abs(v - S_A), v))
        m = int(np.searchsorted(c, c_star))
        assert S.solve_t0(T, S_A) == (f"{m // 10 ** 6}.{m % 10 ** 6:06d}", c_star), S_A


def test_6_the_checks_of_the_chosen_m(monkeypatch):
    # a c(m) that is not non-decreasing (5 at even m, 3 at odd m): the m found does not give c*
    monkeypatch.setattr(S, "simple_steps", lambda m, T: 5 if m % 2 == 0 else 3)
    with pytest.raises(S.Stop):
        S.solve_t0(T1, 4)


def test_6_plan_file_new_only_and_kept_for_a_rerun(world):
    w = world(stage="3")
    keep_only(w, {("adapt", "0929", 211, 0), ("ramp", "0929", 211, 0)}, stage3_keys())
    w.submit()
    w.finish("adapt-mu0929-s211", S_A=9000)
    plan = w.root / "plans" / "ramp_mu0929_s211.json"
    plan.parent.mkdir(parents=True)
    plan.write_text('{"t0": "0.5"}\n')
    code, out, err = w.run("submit", stdin="yes\n")
    assert code == 1 and w.rows[-1]["reason"] == "job_check" and "exists and holds" in w.rows[-1]["detail"]
    assert plan.read_text() == '{"t0": "0.5"}\n' and not (w.root / "jobs" / "ramp-mu0929-s211.json").exists()
    plan.unlink()
    w.submit()
    assert json.loads(plan.read_text()) == {"t0": "0.272451"} and plan.read_text() == PLAN_TEXT
    before = plan.read_bytes()
    fail_infra(w, "ramp-mu0929-s211")
    w.submit()
    r1 = w.job("ramp-mu0929-s211-r1")
    assert r1["run"] == w.job("ramp-mu0929-s211")["run"] and r1["submission"]["t0"] == "0.272451"
    assert plan.read_bytes() == before
    fail_infra(w, "ramp-mu0929-s211-r1")
    units, _ = w.next_units()
    assert units == []
    w.mark("ramp-mu0929-s211-r1", failure_class="our_setting")  # a rerun again: the plan file must still be t0
    plan.write_text('{"t0": "0.5"}\n')
    code, out, err = w.run("submit", "--fix-note", "fixed", stdin="yes\n")
    assert code == 1 and "does not hold t0 0.272451" in err


# ----------------------------------------------------------------------------- 7. the state (sec. 6)

def test_7_big_file_once_and_not_run_twice_stops(world):
    w = world(stage="3")
    w.submit()
    for s, S_A in zip(MAIN, (19000, 10000, 9500)):
        w.finish(f"adapt-mu0929-s{s}", S_A=S_A)
    w.ok("settle", stdin="yes\n")
    big = (w.inp / "figc_big_mu0929.json").read_bytes()
    nr = jsonl(w.inp / "figc_not_run.jsonl")
    assert [(r["unit"], r["reason"]) for r in nr] == [(f"big-mu0929-s{s}", "big_none") for s in MAIN] + [
        ("x1-mu0929-s211", "x1_over_kmax")]
    out = w.ok("settle", stdin="yes\n")
    assert "settle: nothing to decide" in out and (w.inp / "figc_big_mu0929.json").read_bytes() == big
    with open(w.inp / "figc_not_run.jsonl", "a") as f:
        f.write(json.dumps(nr[-1]) + "\n")
    code, out, err = w.run("next")
    assert code == 1 and "two rows of x1-mu0929-s211" in err


def test_7_partner_failed_twice(world):
    w = world(stage="3")
    keep_only(w, {("adapt", "0975", 419, 0), ("q", "0975", 419, 0), ("x1", "0975", 419, 0)}, stage3_keys())
    w.submit()
    w.finish("adapt-mu0975-s419", S_A=5000)
    w.submit()
    fail_infra(w, "q-mu0975-s419")
    w.submit()
    fail_infra(w, "q-mu0975-s419-r1")
    w.ok("settle", stdin="yes\n")
    nr = jsonl(w.inp / "figc_not_run.jsonl")[-1]
    assert (nr["unit"], nr["reason"], nr["evidence"]) == ("q-mu0975-s419", "partner_failed_twice", dict(
        run_ids=[w.run_id("q-mu0975-s419"), w.run_id("q-mu0975-s419-r1")]))


def test_7_plan_status(world):
    w = world(stage="4-6")
    out = w.ok("plan-status")
    assert out.rstrip().splitlines()[-1] == "NOT DONE: 6"
    w.submit()
    for u in a_units()[:5]:
        w.finish(u, S_A=6000)
    w.queue_state(a_units()[5], "RUNNING")
    out = w.ok("plan-status")
    assert out.rstrip().splitlines()[-1] == "NOT DONE: 1"
    assert "ALL PLANNED RUNS ARE DONE" not in out
    line = next(x for x in out.splitlines() if x.startswith("run adapt-mu0929-s211 "))
    assert line == (f"run adapt-mu0929-s211 class finished reason - run_id {w.run_id('adapt-mu0929-s211')} job "
                    f"{w.row('adapt-mu0929-s211')['job_id']} state complete S_A 6000")
    assert f"run {a_units()[5]} class waiting reason running " in out
    assert "summary finished 5 not_run 0 failed_final 0 waiting 1" in out
    diverge(w, a_units()[5], release="genuine_divergence")
    out = w.ok("plan-status")
    assert out.rstrip().splitlines()[-1] == "ALL PLANNED RUNS ARE DONE"


# ----------------------------------------------------------------------------- 8. reruns and holds (sec. 10)

def three_a(world):
    w = world(stage="4-6")
    w.submit()
    return w


@pytest.mark.parametrize("make, reason", [
    (lambda w, u: fail_infra(w, u), "infrastructure"),
    (lambda w, u: w.finish(u, status="failed", failure_reason="job_error", failure_class="our_setting"),
     "our_setting"),
    (lambda w, u: w.finish(u, status="stopped_cap", failure_reason="time_left", failure_class="infrastructure"),
     "infrastructure"),
    (lambda w, u: w.finish(u, S_A=6000, invalid=True), "our_setting"),
    (lambda w, u: (diverge(w, u, release="implementation_error", fix="ab" * 20), w.mark(u, invalid=True)),
     "our_setting"),
    (lambda w, u: (w.leave_queue(u, state="CANCELLED by 1", tres="", elapsed="00:00:00", start="None"),
                   w.run("record-cancel", "--job-id", w.row(u)["job_id"], stdin="yes\n", data=False)),
     "our_setting"),
    (lambda w, u: (w.leave_queue(u, state="FAILED", exit_code="1:0"),
                   w.run("record-noledger", "--job-id", w.row(u)["job_id"], "--failure-class", "infrastructure",
                         "--note", "the node failed", stdin="yes\n", data=False)), "infrastructure")])
def test_8_rerun_candidates(world, make, reason):
    w = three_a(world)
    u = "adapt-mu0929-s307"
    make(w, u)
    units, out = w.next_units()
    assert units == [f"{u}-r1"]
    assert f"next 1: {u}-r1 cond adapt mu 0929 seed 307 shift 0 rerun 1 retry_reason {reason}" in out
    extra = ["--fix-note", "the setting was fixed"] if reason == "our_setting" else []
    out = w.submit(*extra)
    j = w.job(f"{u}-r1")
    assert (j["rerun"], j["retry_of"], j["retry_reason"]) == (1, w.run_id(u), reason)
    if reason == "our_setting":
        assert j["submission"]["fix_note"] == "the setting was fixed"
        assert j["submission"]["fix_commit"] == j["submission"]["commit"]
        assert "note: the attempt before ran the same commit" in out
    else:
        assert "fix_note" not in j["submission"]
    assert w.row(f"{u}-r1")["retry_reason"] == reason


@pytest.mark.parametrize("make, reason", [
    (lambda w, u: w.finish(u, S_A=6000), None),
    (lambda w, u: w.finish(u, status="diverged"), "diverged_unreleased"),
    (lambda w, u: w.finish(u, status="failed", failure_reason="job_error"), "needs_mark"),
    (lambda w, u: w.finish(u, status="stopped_cap", failure_reason="time_left"), "needs_mark"),
    (lambda w, u: w.leave_queue(u, state="FAILED"), "no_ledger"),
    (lambda w, u: w.finish(u, status="running", leave=False), "queued")])
def test_8_no_rerun_without_a_mark(world, make, reason):
    w = three_a(world)
    u = "adapt-mu0929-s307"
    make(w, u)
    units, out = w.next_units()
    assert units == []
    if reason:
        assert f"wait: {u} {reason}" in out


def test_8_our_setting_needs_a_fix_note(world):
    w = three_a(world)
    w.finish("adapt-mu0929-s307", S_A=6000, invalid=True)
    code, out, err = w.run("submit", stdin="yes\n")
    assert code == 2 and "--fix-note" in err and len(w.rows) == 7  # listed and 6 submitted


def test_8_infrastructure_twice_is_final(world):
    w = three_a(world)
    u = "adapt-mu0929-s307"
    w.finish(u, status="failed", failure_reason="job_error", failure_class="our_setting")
    w.submit("--fix-note", "x")
    fail_infra(w, f"{u}-r1")
    w.submit()
    assert w.job(f"{u}-r2")["retry_reason"] == "infrastructure"  # our_setting is not counted
    fail_infra(w, f"{u}-r2")
    units, out = w.next_units()
    assert units == []
    out = w.ok("plan-status")
    assert re.search(rf"run {u} class failed_final ", out)


def rewrite_job(w, unit, change, new_unit=None):
    """Change a job file (and the path and SHA-256 in its row would differ: the rows are rewritten here, as a broken
    record a test needs)."""
    path = w.root / "jobs" / f"{unit}.json"
    d = json.loads(path.read_text())
    change(d)
    new = w.root / "jobs" / f"{new_unit or unit}.json"
    path.unlink()
    new.write_text(json.dumps(d, indent=1) + "\n")
    rows = w.rows
    for r in rows:
        if r.get("unit") == unit and r["kind"] in ("submitted", "recovered"):
            r.update(unit=new_unit or unit, job_file=str(new), job_file_sha256=sha256(new))
    (w.inp / "figc_submissions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


@pytest.mark.parametrize("broken", ["retry_of", "gap", "same"])
def test_8_a_broken_chain_is_refused(world, broken):
    w = three_a(world)
    u = "adapt-mu0929-s307"
    fail_infra(w, u)
    w.submit()
    if broken == "retry_of":
        rewrite_job(w, f"{u}-r1", lambda d: d.update(retry_of="exp03-step8-figc_x_j1"))
    elif broken == "gap":
        rewrite_job(w, f"{u}-r1", lambda d: d.update(rerun=2, unit=f"{u}-r2"), new_unit=f"{u}-r2")
    else:
        rewrite_job(w, f"{u}-r1", lambda d: d.update(rerun=0))
    code, out, err = w.run("next")
    assert code == 2


def test_8_run_that_differs_stops(world):
    w = three_a(world)
    u = "adapt-mu0929-s307"
    fail_infra(w, u)
    rewrite_job(w, u, lambda d: d["run"].update(mult="0707"))
    code, out, err = w.run("submit", stdin="yes\n")
    assert code == 1 and "differs from the attempt before in mult" in err


@pytest.mark.parametrize("reason", ["diverged", "short_check_mismatch", "mismatch", "steps_differ",
                                    "record_mismatch"])
def test_8_a_hold_stops_its_cond_only(world, reason):
    w = world(stage="3")
    keep = {("adapt", lv, s, 0) for lv in LEVELS for s in MAIN} | {(c, lv, 211, 0) for c in ("q", "x1")
                                                                  for lv in LEVELS}
    keep_only(w, keep, stage3_keys())
    w.submit()
    w.finish("adapt-mu0929-s211", S_A=6000)
    w.finish("adapt-mu0975-s211", S_A=6000)
    w.submit("--limit", "1")  # x1 0929
    if reason == "diverged":
        w.finish("x1-mu0929-s211", status="diverged")
    else:
        w.finish("x1-mu0929-s211", status="failed", failure_reason=reason, failure_class="infrastructure")
    units, out = w.next_units()
    assert units == ["q-mu0929-s211", "q-mu0975-s211"]  # x1 of 0975 and x1's rerun wait
    assert f"hold: x1 by {w.run_id('x1-mu0929-s211')} ({reason})" in out
    assert "wait: x1-mu0975-s211 hold" in out
    if reason == "diverged":
        finding, extra = "implementation_error", ["--fix-commit", "ab" * 20]
    else:
        finding, extra = "infrastructure", []
    code, out, err = w.run("release", "--run-id", w.run_id("x1-mu0929-s211"), "--finding", finding, "--note",
                           "found", *extra, stdin="yes\n", data=False)
    assert code == 0, err
    units, out = w.next_units()
    assert "x1-mu0975-s211" in units
    # a released divergence needs run-mark --invalid before a rerun
    assert ("x1-mu0929-s211-r1" in units) == (reason != "diverged")


@pytest.mark.parametrize("status, reason, cls, finding, fix, ok", [
    ("diverged", None, None, "genuine_divergence", None, True),
    ("diverged", None, None, "implementation_error", "ab" * 20, True),
    ("diverged", None, None, "implementation_error", None, False),
    ("diverged", None, None, "infrastructure", None, False),
    ("failed", "mismatch", "infrastructure", "infrastructure", None, True),
    ("failed", "mismatch", None, "infrastructure", None, False),
    ("failed", "steps_differ", None, "implementation_error", "ab" * 20, True),
    ("failed", "mismatch", None, "genuine_divergence", None, False),
    ("failed", "mismatch", None, "implementation_error", "AB" * 20, False),
    ("failed", "lost", "infrastructure", "infrastructure", None, False)])  # holds nothing
def test_8_release_pairs(world, status, reason, cls, finding, fix, ok):
    w = three_a(world)
    u = "adapt-mu0929-s211"
    w.finish(u, status=status, failure_reason=reason, failure_class=cls)
    argv = ["release", "--run-id", w.run_id(u), "--finding", finding, "--note", "what was found"]
    argv += ["--fix-commit", fix] if fix else []
    code, out, err = w.run(*argv, stdin="yes\n", data=False)
    holds = jsonl(w.inp / "figc_holds.jsonl")
    assert code == (0 if ok else 2) and len(holds) == (1 if ok else 0)
    if ok:
        assert holds[0] == dict(schema="figc-hold/1", made_utc=NOW, run_id=w.run_id(u), cond="adapt",
                                reason=status if status == "diverged" else reason, finding=finding,
                                note="what was found", fix_commit=fix)
        code, out, err = w.run(*argv, stdin="yes\n", data=False)
        assert code == 2 and len(jsonl(w.inp / "figc_holds.jsonl")) == 1
    code, out, err = w.run(*argv, stdin="no\n", data=False)
    assert len(jsonl(w.inp / "figc_holds.jsonl")) == (1 if ok else 0)


# ----------------------------------------------------------------------------- 9. the records and the answer (sec. 11)

def test_9_listed_whatever_the_answer_and_limit(world):
    w = world(stage="1")
    for answer in ("no\n", "", " yess\n"):
        code, out, err = w.run("submit", "--limit", "4", stdin=answer)
        assert code == 1 and not (w.root / "jobs").exists()
    assert [(r["kind"], r["answer"]) for r in w.rows] == [("listed", "no")] * 3
    w.submit("--limit", "4", stdin=" yes \n")
    listed = w.rows[3]
    assert listed["units"] == a_units(seeds=MAIN)[:4]
    assert listed["limited"] == [dict(unit=u, reason="limit") for u in (a_units(seeds=MAIN) + a_units(seeds=ADDED))[4:]]
    assert {r["reason"] for r in listed["not_listed"]} == {"waiting_a"} and len(listed["not_listed"]) == 60 - 12
    sub = [r for r in w.rows if r["kind"] == "submitted"]
    assert [r["unit"] for r in sub] == a_units(seeds=MAIN)[:4]
    r = sub[0]
    assert r["schema"] == "figc-submission/1" and r["list_id"] == listed["list_id"] and r["time_utc"] == NOW
    assert r["time_est"] == "2026-12-07T07:00:00-05:00" and r["sbatch_args"][-1] == S.JOB_SCRIPT
    assert r["sbatch_args"][:4] == ["--parsable", "--job-name=exp03-todo14-adapt-mu0929-s211", "--time=4:45:00",
                                    f"--comment={r['head']} figc adapt-mu0929-s211"]
    assert r["sbatch_args"][4] == (f"--export=ALL,FIGC_JOB_FILE={r['job_file']},FIGC_JOB_SHA256="
                                   f"{r['job_file_sha256']},SUBMIT_COMMIT={r['head']}")
    call = w.slurm["calls"][0]
    assert call["args"] == r["sbatch_args"] and Path(call["cwd"]).resolve() == REPO.resolve()


def test_9_changed_after_the_answer(world):
    w = world(stage="1")

    class Answer(io.StringIO):
        def readline(self, *a):
            row = dict(schema="figc-not-run/1", made_utc=NOW, cond="adapt", level="0975", seed=701, shift=0,
                       unit="adapt-mu0975-s701", reason="removed_budget", evidence={})
            (w.inp / "figc_not_run.jsonl").write_text(json.dumps(row) + "\n")
            return "yes\n"
    code, out, err = w.run("submit", stdin=Answer())
    assert code == 1 and [r["kind"] for r in w.rows] == ["listed", "stopped"]
    assert w.rows[1]["reason"] == "changed" and w.slurm["calls"] == [] and not (w.root / "jobs").exists()


def test_9_job_check_and_sbatch_failures_leave_the_job_file(world, monkeypatch):
    w = world(stage="4-6")
    real = L.main
    monkeypatch.setattr(S.L, "main", lambda argv: 1 if argv[0] == "job-check" else real(argv))
    code, out, err = w.run("submit", stdin="yes\n")
    assert code == 1 and w.rows[-1]["reason"] == "job_check" and w.slurm["calls"] == []
    monkeypatch.setattr(S.L, "main", real)
    assert (w.root / "jobs" / "adapt-mu0929-s211.json").exists()
    code, out, err = w.run("submit", stdin="yes\n")
    assert code == 2 and "record-orphan" in err
    w.set_slurm(queue=[dict(job_id="88", name="exp03-todo14-adapt-mu0929-s211", state="PENDING", limit="4:45:00")])
    code, out, err = w.run("record-orphan", "--unit", "adapt-mu0929-s211", stdin="yes\n", data=False)
    assert code == 2  # a job of that name is in Slurm
    w.set_slurm(queue=[])
    code, out, err = w.run("record-orphan", "--unit", "adapt-mu0929-s211", stdin="yes\n", data=False)
    assert code == 0
    moved = w.root / "jobs_unused" / "adapt-mu0929-s211_20261207T120000Z.json"
    assert moved.exists() and not (w.root / "jobs" / "adapt-mu0929-s211.json").exists()
    assert w.rows[-1]["kind"] == "orphan" and w.rows[-1]["job_file_sha256"] == sha256(moved)
    w.set_slurm(sbatch_mode="fail")
    code, out, err = w.run("submit", stdin="yes\n")
    stop = w.rows[-1]
    assert code == 1 and stop["reason"] == "sbatch_failed" and stop["detail"]["exit"] == 1
    assert "the stand-in fails" in stop["detail"]["stderr"][-1] and stop["not_submitted"] == a_units()


def test_9_record_recover(world):
    w = world(stage="4-6")
    w.set_slurm(sbatch_mode="lost")  # sbatch took the job, but its answer was lost
    code, out, err = w.run("submit", stdin="yes\n")
    assert code == 1 and w.rows[-1]["reason"] == "sbatch_failed"
    code, out, err = w.run("next")
    assert code == 2  # the job file has no row
    w.set_slurm(sbatch_mode=None)
    code, out, err = w.run("submit", stdin="yes\n")
    assert code == 2 and "record-recover" in err
    code, out, err = w.run("record-recover", "--job-id", "7001", stdin="yes\n", data=False)
    assert code == 0, err
    r = w.rows[-1]
    path = w.root / "jobs" / "adapt-mu0929-s211.json"
    assert (r["kind"], r["unit"], r["job_id"], r["job_file"], r["job_file_sha256"], r["budget"]) == (
        "recovered", "adapt-mu0929-s211", "7001", str(path), sha256(path), None)
    assert ["sacct", "-X", "-P", "-n", "-j", "7001", "--format=JobID,JobName%100,Comment%200,State"] in w.slurm["log"]
    out = w.ok("plan-status")
    assert "run adapt-mu0929-s211 class waiting reason queued " in out
    code, out, err = w.run("record-recover", "--job-id", "7001", stdin="yes\n", data=False)
    assert code == 2


def test_9_record_recover_needs_its_job_file_and_comment(world):
    w = world(stage="4-6")
    w.set_slurm(queue=[dict(job_id="90", name="exp03-todo14-adapt-mu0929-s211", state="PENDING", limit="4:45:00")],
                sacct=[dict(job_id="90", name="exp03-todo14-adapt-mu0929-s211", user="u", state="PENDING",
                            elapsed="00:00:00", tres="", start="Unknown", end="Unknown",
                            comment=f"{'a' * 40} figc adapt-mu0929-s211")])
    code, out, err = w.run("record-recover", "--job-id", "90", stdin="yes\n", data=False)
    assert code == 2 and "is not there" in err
    st = w.slurm
    st["sacct"][0]["comment"] = "something else"
    w.state.write_text(json.dumps(st))
    code, out, err = w.run("record-recover", "--job-id", "90", stdin="yes\n", data=False)
    assert code == 2 and "Comment" in err and w.rows == []


def test_9_a_slurm_job_without_a_row_is_refused(world):
    w = world(stage="4-6")
    w.set_slurm(sacct=[dict(job_id="91", name="exp03-todo14-q-mu0929-s211", user="u", state="COMPLETED",
                            elapsed="01:00:00", tres="gres/gpu=1", start="s", end="e")])
    code, out, err = w.run("submit", stdin="yes\n")
    assert code == 2 and "91" in err and w.rows == []


def test_9_record_cancel_and_noledger(world):
    w = three_a(world)
    u, jid = "adapt-mu0929-s307", w.row("adapt-mu0929-s307")["job_id"]
    code, out, err = w.run("record-cancel", "--job-id", jid, stdin="yes\n", data=False)
    assert code == 2  # still in squeue
    w.leave_queue(u, state="CANCELLED by 1", tres="", elapsed="00:00:00", start="None")
    code, out, err = w.run("record-cancel", "--job-id", jid, stdin="no\n", data=False)
    assert code == 1 and w.rows[-1]["kind"] == "submitted"
    w.ok("record-cancel", "--job-id", jid, stdin="yes\n")
    r = w.rows[-1]
    assert (r["kind"], r["job_id"], r["unit"], r["state"], r["start"]) == ("cancelled", jid, u, "CANCELLED by 1",
                                                                           "None")
    u2, jid2 = "adapt-mu0929-s419", w.row("adapt-mu0929-s419")["job_id"]
    w.leave_queue(u2, state="FAILED", exit_code="1:0")
    w.ok("record-noledger", "--job-id", jid2, "--failure-class", "our_setting", "--note", "a bad path",
         stdin="yes\n")
    assert w.slurm["log"][-1] == ["sacct", "-X", "-P", "-n", "-j", jid2, "--format=JobID,JobName%100,State,ExitCode"]
    r = w.rows[-1]
    assert (r["kind"], r["unit"], r["state"], r["exit_code"], r["failure_class"], r["note"]) == (
        "no_ledger", u2, "FAILED", "1:0", "our_setting", "a bad path")
    u3, jid3 = "adapt-mu0975-s211", w.row("adapt-mu0975-s211")["job_id"]
    w.finish(u3, status="failed", failure_reason="job_error")
    code, out, err = w.run("record-noledger", "--job-id", jid3, "--failure-class", "infrastructure", "--note", "x",
                           stdin="yes\n", data=False)
    assert code == 2 and "has a ledger" in err


def test_9_submit_runs_only_from_the_wrapper(world, monkeypatch):
    w = world(stage="4-6")
    for value in (None, "0" * 64):
        if value is None:
            monkeypatch.delenv("FIGC_SUBMIT_WRAPPER_SHA256")
        else:
            monkeypatch.setenv("FIGC_SUBMIT_WRAPPER_SHA256", value)
        for extra in ((), ("--dry-run",)):
            code, out, err = w.run("submit", *extra, stdin="yes\n")
            assert code == 2 and "runs only from" in err and w.rows == [] and w.slurm["log"] == []


# the plan file of ramp-mu0929-s211 (S_A 9,000 at T1: reference t0 0.272451) as the tool writes it (indent 1)
PLAN_TEXT = '{\n "t0": "0.272451"\n}\n'


def ramp_world(world):
    w = world(stage="3")
    keep_only(w, {("adapt", "0929", 211, 0), ("ramp", "0929", 211, 0)}, stage3_keys())
    w.submit()
    w.finish("adapt-mu0929-s211", S_A=9000)
    return w, w.root / "plans" / "ramp_mu0929_s211.json"


def same_file(path, before):
    after = path.stat()
    return path.read_text() == PLAN_TEXT and (after.st_ino, after.st_mtime_ns) == (before.st_ino, before.st_mtime_ns)


def test_9_ramp_plan_file_there_and_the_same_is_used(world):
    w, plan = ramp_world(world)
    plan.parent.mkdir(parents=True)
    plan.write_text(PLAN_TEXT)
    before = plan.stat()
    out = w.submit()
    assert f"ramp-mu0929-s211: {plan} exists and holds t0 0.272451; used as it is, not written again" in out
    path = w.root / "jobs" / "ramp-mu0929-s211.json"
    r, job = w.rows[-1], w.job("ramp-mu0929-s211")
    assert (r["kind"], r["unit"], r["job_name"], r["rerun"], r["retry_of"], r["retry_reason"]) == (
        "submitted", "ramp-mu0929-s211", "exp03-todo14-ramp-mu0929-s211", 0, None, None)
    assert r["job_file"] == str(path) and r["job_file_sha256"] == sha256(path) and r["job_id"] == "7002"
    assert (job["run"]["plan_path"], job["run"]["plan_key"], job["submission"]["t0"]) == (str(plan), "t0", "0.272451")
    assert same_file(plan, before)


@pytest.mark.parametrize("text", ['{"t0": "0.5"}\n', '{\n "t0": "0.272450"\n}\n',
                                  '{"t0": "0.272451"}\n'])  # the last: the same t0 in other bytes
def test_9_ramp_plan_file_there_and_different_stops(world, text):
    w, plan = ramp_world(world)
    plan.parent.mkdir(parents=True)
    plan.write_text(text)
    code, out, err = w.run("submit", stdin="yes\n")
    stop = w.rows[-1]
    assert code == 1 and (stop["kind"], stop["unit"], stop["reason"]) == ("stopped", "ramp-mu0929-s211", "job_check")
    assert stop["detail"] == f"{plan} exists and holds {text!r}, not {PLAN_TEXT!r} (the t0 solved now)"
    assert stop["not_submitted"] == ["ramp-mu0929-s211"] and plan.read_text() == text
    assert not (w.root / "jobs" / "ramp-mu0929-s211.json").exists() and w.slurm["calls"][-1]["args"][1] == \
        "--job-name=exp03-todo14-adapt-mu0929-s211"


@pytest.mark.parametrize("failure", ["job_check", "sbatch_failed"])
def test_9_ramp_goes_on_after_a_failure_and_record_orphan(world, monkeypatch, failure):
    w, plan = ramp_world(world)
    real = L.main
    if failure == "job_check":
        monkeypatch.setattr(S.L, "main", lambda argv: 1 if argv[0] == "job-check" else real(argv))
    else:
        w.set_slurm(sbatch_mode="fail")
    code, out, err = w.run("submit", stdin="yes\n")
    assert code == 1 and (w.rows[-1]["kind"], w.rows[-1]["reason"]) == ("stopped", failure)
    assert plan.read_text() == PLAN_TEXT and (w.root / "jobs" / "ramp-mu0929-s211.json").exists()
    before = plan.stat()
    monkeypatch.setattr(S.L, "main", real)
    w.set_slurm(sbatch_mode=None)
    code, out, err = w.run("submit", stdin="yes\n")
    assert code == 2 and "record-orphan" in err
    w.ok("record-orphan", "--unit", "ramp-mu0929-s211", stdin="yes\n")
    out = w.submit()
    assert "used as it is, not written again" in out
    r = w.rows[-1]
    assert (r["kind"], r["unit"], r["rerun"], r["job_id"]) == ("submitted", "ramp-mu0929-s211", 0, "7002")
    assert r["job_file_sha256"] == sha256(w.root / "jobs" / "ramp-mu0929-s211.json") and same_file(plan, before)


def test_9_dry_run_compares_a_plan_file_there(world, monkeypatch, tmp_path):
    w, plan = ramp_world(world)
    stub = tmp_path / "job_stub.sh"  # the job script's DRY_RUN is test 10's; here only what comes before it
    stub.write_text("exit 0\n")
    monkeypatch.setattr(S, "JOB_SCRIPT", str(stub))
    plan.parent.mkdir(parents=True)
    plan.write_text(PLAN_TEXT)
    before, rows = plan.stat(), w.rows
    out = w.ok("submit", "--dry-run")
    assert f"DRY_RUN: ramp-mu0929-s211: {plan} exists and holds t0 0.272451; submit would use it as it is" in out
    assert "DRY_RUN: the job script exited 0" in out and same_file(plan, before)
    plan.write_text('{"t0": "0.5"}\n')
    code, out, err = w.run("submit", "--dry-run")
    assert code == 1 and f"DRY_RUN: ramp-mu0929-s211: {plan} exists and holds " in out
    assert "submit would stop here" in out and "the job script" not in out
    assert plan.read_text() == '{"t0": "0.5"}\n' and w.rows == rows
    assert sorted(os.listdir(w.root / "jobs")) == ["adapt-mu0929-s211.json"]
    assert sorted(os.listdir(w.root / "plans")) == ["ramp_mu0929_s211.json"]


# ----------------------------------------------------------------------------- 10. the wrapper (sec. 12)

class SubmitTree(TF.JobTree):
    """Spec 16-3's tree with the Anvil job, this wrapper and the canonical record; the wrapper's block rewritten for
    this $PROJECT; this test's Slurm stand-ins; Figure C's inputs and stage made here (R1, stage 4-6)."""

    def __init__(self, tmp, **want):
        super().__init__(tmp, TF.make_run("adapt"))
        self.job_path.unlink()
        self.job_path.parent.rmdir()
        for rel in (WRAPPER_REL, CANON_REL):
            (self.repo / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(REPO / rel, self.repo / rel)
        values = dict(ANVIL_PROJECT=str(self.project))
        values.update(want)
        TE.Tree.rewrite(self, WRAPPER_REL, WRAPPER_BLOCK, values)
        for name in ("squeue", "sacct", "sbatch"):
            (self.bin / name).write_text(FAKE_SLURM)
            (self.bin / name).chmod(0o755)
        self.commit("figc submit")
        subprocess.run(["git", "-C", str(self.repo), "update-ref", "refs/remotes/origin/main", "HEAD"], check=True)
        self.state = tmp / "slurm.json"
        self.state.write_text(json.dumps(dict(queue=[], sacct=[], next_id=7001, log=[], calls=[])))
        self.root = self.project / "runs" / "exp03" / "figc"
        inputs = dict(schema="figc-inputs/1", made_utc=INPUTS_UTC, levels={
            lv: dict(tokens=T1, tokens_rule="identified", mult=m, plan_path=TF.PLAN, plan_key=F.ADAPT_PLAN_KEY,
                     n_runs_compared=2) for lv, m in zip(LEVELS, ("1000", "0707"))})
        write_json(self.root / "inputs" / "figc_inputs.json", inputs)
        write_json(self.root / "inputs" / "figc_stage.json", dict(
            schema="figc-stage/1", made_utc=STAGE_UTC, stage="4-6", reservation_s=10 ** 9, B0="99999", plan2_su="0"))

    def wrap(self, *args, dry=False, stdin="", cwd=None, **kw):
        """The wrapper as the user runs it on a login node: no SLURM_* and none of the names it refuses, unless kw
        sets them (None removes a name)."""
        drop = ("SLURM", "DRY_RUN", "FAKE_", "CONDA_", "PIP_", "MUONH_", "FIGC_", "SWEEP_", "PROBE_", "CMP_", "S3_",
                "DCHECK_", "CUBLAS_", "TORCHDYNAMO_", "TORCH_COMPILE_", "TORCHINDUCTOR_", "TRITON_", "WANDB_",
                "SUBMIT_COMMIT", "PYTHONPATH", "VIRTUAL_ENV")
        env = {k: v for k, v in os.environ.items() if not k.startswith(drop)}
        env.update(PROJECT=str(self.project), USER="u", HOME=str(self.home), PATH=f"{self.bin}:{os.environ['PATH']}",
                   FAKE_SLURM=str(self.state), FAKE_SCONTROL="ClusterName             = anvil",
                   TMPDIR=str(self.tmpdir), TZ="America/New_York")
        if dry:
            env["DRY_RUN"] = "1"
        env.update(kw)
        env = {k: v for k, v in env.items() if v is not None}
        return subprocess.run(["/bin/bash", str(self.repo / WRAPPER_REL), *args], input=stdin, capture_output=True,
                              text=True, env=env, cwd=cwd or self.repo, timeout=300)

    @property
    def slurm(self):
        return json.loads(self.state.read_text())

    def untouched(self):
        assert self.slurm["log"] == [] and sorted(os.listdir(self.root / "inputs")) == ["figc_inputs.json",
                                                                                         "figc_stage.json"]
        assert not (self.root / "jobs").exists() and os.listdir(self.tmpdir) == []


def test_10_the_wrapper_runs_the_tool(tmp_path):
    t = SubmitTree(tmp_path)
    res = t.wrap("next")
    assert res.returncode == 0, res.stderr
    assert res.stdout.splitlines()[0].startswith("figc submit wrapper: cluster anvil, tree $HOME/soap-cbs-figc clean")
    assert "next 1: adapt-mu0929-s211 " in res.stdout and "next: 6 jobs may go" in res.stdout
    assert ["squeue", "-h", "-u", "u", "-O", "JobID:20,Name:100,State:20,TimeLimit:20,tres-alloc:300"] in t.slurm["log"]


def test_10_dry_run(tmp_path):
    t = SubmitTree(tmp_path)
    t.state.write_text(json.dumps(dict(queue=[], next_id=7001, log=[], calls=[], sacct=[dict(
        job_id="5", name="old", user="v", state="COMPLETED", elapsed="00:10:00", tres="gres/gpu=1", start="s",
        end="e")])))
    res = t.wrap("submit", dry=True)
    assert res.returncode == 0, res.stdout + res.stderr
    out = res.stdout
    print(out)  # the DRY_RUN display (pytest -s)
    lines = out.splitlines()
    assert "DRY_RUN: sacct users seen: v" in lines
    i = lines.index(next(x for x in lines if x.startswith("DRY_RUN: the job script's DRY_RUN with ")))
    assert lines[i + 1].startswith("environment: PATH=")
    assert "DRY_RUN: nothing was run" in lines and "DRY_RUN: the job script exited 0" in lines
    cmds = [x for x in lines if x.startswith("DRY_RUN: sbatch ")]
    assert len(cmds) == 6 and "--job-name=exp03-todo14-adapt-mu0929-s211 --time=4:45:00" in cmds[0]
    assert "--export=ALL,FIGC_JOB_FILE=" in cmds[0] and cmds[0].endswith(JOB_REL_SH)
    assert lines[-1].startswith("DRY_RUN: the job files above are in a temporary folder")
    assert t.slurm["calls"] == [] and not (t.root / "jobs").exists() and not (t.root / "plans").exists()
    assert sorted(os.listdir(t.root / "inputs")) == ["figc_inputs.json", "figc_stage.json"]
    assert os.listdir(t.tmpdir) == []


JOB_REL_SH = "experiments/exp03_track3_baseline/todo14_anvil_run.sbatch"


@pytest.mark.parametrize("cmd", ["next", "stage", "inputs", "plan-status", "record-cancel"])
def test_10_dry_run_with_another_command_is_refused(tmp_path, cmd):
    t = SubmitTree(tmp_path)
    res = t.wrap(cmd, dry=True)
    assert res.returncode == 2 and "DRY_RUN goes with submit only" in res.stderr
    t.untouched()


@pytest.mark.parametrize("case, err", [
    ("cluster", "ClusterName is 'bridges2'"), ("cwd", "not the root of"), ("dirty", "not clean"),
    ("origin", "not in origin/main"), ("project", "PROJECT is"), ("python", "is not there"),
    ("logs", "the folder logs of the job's output"), ("unknown", "unknown command")])
def test_10_refusals(tmp_path, case, err):
    t = SubmitTree(tmp_path)
    kw, cwd, cmd = {}, None, "next"
    if case == "cluster":
        kw["FAKE_SCONTROL"] = "ClusterName             = bridges2"
    elif case == "cwd":
        cwd = t.repo / "scripts"
    elif case == "dirty":
        (t.repo / "stray.txt").write_text("x")
    elif case == "origin":
        (t.repo / "new.txt").write_text("x")
        t.commit("not merged")
    elif case == "project":
        kw["PROJECT"] = str(tmp_path / "elsewhere")
    elif case == "python":
        (t.project / "envs" / "soap" / "bin" / "python").unlink()
    elif case == "logs":
        shutil.rmtree(t.repo / "logs")
    else:
        cmd = "launch"
    res = t.wrap(cmd, cwd=cwd, **kw)
    assert res.returncode == 2 and err in res.stderr, res.stderr
    assert "figc submit wrapper: cluster" not in res.stdout
    t.untouched()


@pytest.mark.parametrize("name", ["SWEEP_OUT", "MUONH_S3_MODE", "PROBE_X", "CMP_Y", "S3_Z", "DCHECK_SET",
                                  "FIGC_JOB_FILE", "FIGC_SUBMIT_WRAPPER_SHA256", "CUBLAS_WORKSPACE_CONFIG",
                                  "TORCHINDUCTOR_CACHE_DIR", "TORCHDYNAMO_X", "TORCH_COMPILE_DEBUG",
                                  "TRITON_CACHE_DIR", "PYTHONPATH", "SUBMIT_COMMIT", "WANDB_MODE"])
def test_10_refused_variables(tmp_path, name):
    t = SubmitTree(tmp_path)
    res = t.wrap("next", **{name: "1"})
    assert res.returncode == 2 and f"this shell has {name}" in res.stderr
    t.untouched()


def test_10_the_wrappers_block():
    lines = (REPO / WRAPPER_REL).read_text().splitlines()
    i, j = lines.index(WRAPPER_BLOCK[0]), lines.index(WRAPPER_BLOCK[1])
    assert lines[i + 2:j] == ["ANVIL_PROJECT=/anvil/projects/x-cis261753", "WANT_CLUSTER=anvil",
                              "WANT_TREE=soap-cbs-figc"]
    assert subprocess.run(["/bin/bash", "-n", str(REPO / WRAPPER_REL)]).returncode == 0
    assert "#SBATCH --output=logs/%x-%j.out" in (REPO / JOB_REL_SH).read_text().splitlines()


def full_argv(w, cmd):
    argv = [cmd, "--root", w.root, "--ledger-dir", w.ledger, "--now", NOW]
    return argv + (["--data", w.data] if cmd in ("submit", "next", "stage", "plan-status", "settle", "remove") else [])


# a required name abbreviated is missing to argparse; an optional one is not known
@pytest.mark.parametrize("cmd, name, short, why", [
    ("next", "--root", "--ro", "the following arguments are required: --root"),
    ("next", "--ledger-dir", "--ledger", "the following arguments are required: --ledger-dir"),
    ("plan-status", "--data", "--da", "the following arguments are required: --data"),
    ("next", "--now", "--no", f"unrecognized arguments: --no {NOW}")])
def test_10_the_tool_refuses_abbreviations(world, cmd, name, short, why):
    w = world(stage="4-6")
    full = full_argv(w, cmd)
    assert w.run_argv(full)[0] == 0
    n = len(w.slurm["log"])
    code, out, err = w.run_argv([short if a == name else a for a in full])
    assert code == 2 and why in err and out == ""
    assert w.rows == [] and len(w.slurm["log"]) == n


@pytest.mark.parametrize("extra", [("--lim", "1"), ("--dry",), ("--fix", "x")])
def test_10_the_tool_refuses_abbreviations_of_submit(world, monkeypatch, tmp_path, extra):
    w = world(stage="4-6")
    stub = tmp_path / "job_stub.sh"  # were --dry read as --dry-run, the job script's DRY_RUN would run
    stub.write_text("exit 0\n")
    monkeypatch.setattr(S, "JOB_SCRIPT", str(stub))
    code, out, err = w.run_argv(full_argv(w, "submit") + list(extra), stdin="yes\n")
    assert code == 2 and f"unrecognized arguments: {' '.join(extra)}" in err
    assert w.rows == [] and w.slurm["log"] == []


@pytest.mark.parametrize("cmd, extra", [
    ("next", ("--root", "{root}")), ("next", ("--root={root}",)), ("next", ("--root", "{other}")),
    ("plan-status", ("--ledger-dir", "{ledger}")), ("next", ("--data", "{data}")),
    ("submit", ("--data", "{data}")), ("submit", ("--ledger-dir={ledger}",)), ("record-orphan", ("--root", "{root}"))])
def test_10_the_tool_refuses_a_path_given_twice(world, cmd, extra):
    w = world(stage="4-6")
    values = dict(root=w.root, other=w.tmp / "other", ledger=w.ledger, data=w.data)
    extra = [x.format(**values) for x in extra] + (["--unit", "adapt-mu0929-s211"] if cmd == "record-orphan" else [])
    code, out, err = w.run(cmd, *extra, stdin="yes\n")
    name = extra[0].split("=")[0]
    assert code == 2 and f"argument {name}: given twice" in err and out == ""
    assert w.rows == [] and w.slurm["log"] == []


def test_10_the_tool_refuses_canon_given_twice(world):
    w = world(inputs=False, stage=None, T=(T1, T1))
    canon = stage3(w, states={"0929": ("identified", math.log(T1)), "0975": ("identified", math.log(T1))})
    for extra in (("--canon", canon), (f"--canon={canon}",)):
        code, out, err = w.run("inputs", "--canon", canon, *extra, stdin="yes\n", data=False)
        assert code == 2 and "argument --canon: given twice" in err and out == ""
        assert not (w.inp / "figc_inputs.json").exists()
    w.ok("inputs", "--canon", canon, stdin="yes\n")  # once is enough
    assert (w.inp / "figc_inputs.json").exists()


@pytest.mark.parametrize("cmd, args, bad", [
    ("next", ("--now", NOW), "--now"), ("plan-status", (f"--now={NOW}",), f"--now={NOW}"),
    ("submit", ("--dry-run",), "--dry-run"), ("submit", ("--dry-run=1",), "--dry-run=1"),
    ("submit", ("--limit", "1", "--now", NOW), "--now"), ("record-cancel", ("--job-id", "1", "--now=x"), "--now=x")])
def test_10_the_wrapper_refuses_now_and_dry_run(tmp_path, cmd, args, bad):
    t = SubmitTree(tmp_path)
    res = t.wrap(cmd, *args, stdin="yes\n")
    assert res.returncode == 2, res.stdout + res.stderr
    assert res.stderr == (f"figc submit wrapper: ERROR: the argument {bad} is not given by hand (--now is for the "
                          "tests; --dry-run comes from DRY_RUN=1); nothing is run\n")
    assert res.stdout == ""
    t.untouched()


# ----------------------------------------------------------------------------- 11. what stays closed

class Guard:
    def __init__(self, root):
        self.root, self.opened = Path(root).resolve(), []

    def note(self, file):
        if isinstance(file, (str, bytes, os.PathLike)):
            p = Path(os.fsdecode(file)).resolve()
            if self.root in p.parents:
                self.opened.append(p)


@pytest.fixture
def guard(monkeypatch, tmp_path):
    g = Guard(tmp_path)

    def wrap(orig):
        def f(file, *a, **k):
            g.note(file)
            return orig(file, *a, **k)
        return f

    monkeypatch.setattr(builtins, "open", wrap(builtins.open))
    monkeypatch.setattr(io, "open", wrap(io.open))
    monkeypatch.setattr(os, "open", wrap(os.open))
    for name in ("read_text", "read_bytes"):
        orig = getattr(Path, name)

        def p(self, *a, _orig=orig, **k):
            g.note(self)
            return _orig(self, *a, **k)
        monkeypatch.setattr(Path, name, p)
    return g


def test_11_closed_values_and_files(world, guard):
    w = world(inputs=False, stage=None, T=(T1, T1))
    canon = stage3(w, states={"0929": ("identified", math.log(T1)), "0975": ("identified", math.log(T1))})
    plan_shas = {sha256(plan_file(w, lv, v)) for lv in LEVELS for v in (1, 2, 3)}
    texts = []

    def step(cmd, *extra, stdin="yes\n", data=True, allowed_extra=()):
        guard.opened.clear()
        code, out, err = w.run(cmd, *extra, stdin=stdin, data=data)
        assert code in (0, 1), err
        texts.append(out + err)
        for p in guard.opened:
            rel = p.relative_to(w.tmp.resolve())
            # tt: the temporary folders (job-check's run file, the symlink to the shards), emptied by every command
            ok = (rel.parts[0] in ("ledger", "data", "figc", "tt") or rel == Path("canon.txt") or
                  (rel.parts[0] == "runs" and rel.name == "s3_steps.jsonl") or p in allowed_extra)
            assert ok, (cmd, rel)
            assert rel.parts[0] != "ledger" or not rel.parts[1:2] == ("figc_closed",)
    # the counted runs' (runs 1 and 2 of LAYOUT), not the calibration run's (run 0)
    stage3_files = {Path(plan_file(w, lv, v)).resolve() for lv in LEVELS for v in (2, 3)} | {
        (w.tmp / "s3" / f"out_{lv}_{i}" / "s3_plan_ref.json").resolve() for lv in LEVELS for i in (1, 2)}
    step("inputs", "--canon", canon, data=False, allowed_extra=stage3_files)
    assert stage3_files <= set(guard.opened)  # inputs alone opens them
    w.write_stage("3", 10 ** 9, "99999")
    step("submit")
    for s, S_A in zip(MAIN, (9000, 4400, 6000)):
        w.finish(f"adapt-mu0929-s{s}", S_A=S_A)
    step("settle")
    step("next", stdin="")
    step("submit")
    w.finish("ramp-mu0929-s211", status="diverged")
    step("plan-status", stdin="")
    step("release", "--run-id", w.run_id("ramp-mu0929-s211"), "--finding", "genuine_divergence", "--note", "x",
         data=False)
    step("next", stdin="")
    written = [p for p in w.root.rglob("*") if p.is_file() and p.name != "s3_out_summary.json"]
    texts += [p.read_text() for p in written]
    for text in texts:
        for m in MARKS + tuple(plan_shas):
            assert m not in text, m


# ----------------------------------------------------------------------------- 12. imports

def test_12_no_torch_and_no_wandb():
    for rel in (TOOL_REL, WRAPPER_REL):
        assert re.search(r"\bwandb\b", (REPO / rel).read_text(), re.IGNORECASE) is None, rel
    code = ("import json, sys; sys.path.insert(0, sys.argv[1]); import track3_figc_submit; "
            "print(json.dumps(sorted(m for m in ('torch', 'track3_sweep_common', 'wandb', 'numpy') "
            "if m in sys.modules)))")
    res = subprocess.run([sys.executable, "-c", code, str(REPO / "scripts")], capture_output=True, text=True,
                         check=True)
    assert json.loads(res.stdout) == []
