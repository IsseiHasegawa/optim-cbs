"""Spec 16-5 sec. 12 (exp03 TODO14, Figure C): scripts/track3_figc_open.py (verify, open, open-fix, wandb) and its
Anvil wrapper experiments/exp03_track3_baseline/todo14_anvil_open.sh. CPU only: no GPU, no Slurm, no network, nothing
written outside tmp_path. Figure C's records (job files, submission rows, ledgers, run dirs, closed records, shards,
plan files, R/inputs) are made here for stage 0's 78 runs. Every loss and every initial-weights hash, plan hash and
stage 3 value is made up; the losses hold the markers 3.14159265 (a final loss) and 2.71828182 (an eval row before the
end) and must not be shown by verify or by a refused command. The expected judgements are the reference values
(todo14_design/16-5_reference_values_2026-12-07.json), computed apart from the tool (D11-2)."""
import builtins
import datetime
import hashlib
import io
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import types
from fractions import Fraction
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
import track3_figc_common as F  # noqa: E402
import track3_figc_ledger as L  # noqa: E402
import track3_figc_open as O  # noqa: E402
import track3_figc_submit as SUB  # noqa: E402
import track3_muonh_hparams as HP  # noqa: E402
import track3_muonh_s3 as S3  # noqa: E402
import track3_muonh_s3_describe as D  # noqa: E402

EXP = "experiments/exp03_track3_baseline"
WRAPPER_REL = f"{EXP}/todo14_anvil_open.sh"
WRAPPER_BLOCK = ("# --- expected values (spec 16-5 sec. 2-3) ---", "# --- end of expected values ---")
REF = json.loads((REPO / O.REF_REL).read_text())
LEVELS = ("0929", "0975")
MAIN, ADDED, SHIFT = (211, 307, 419), (503, 607, 701), (809, 907, 1009)
SHARDS = [100_000_000] * 102 + [55_324_043]
T_S = 131072 * 24  # the small worlds: S_A of 15 .. 22 steps
MULT = {"0929": "1000", "0975": "0707"}
SA_S = {"0929": {211: 20, 307: 18, 419: 22, 503: 19, 607: 21, 701: 20, 809: 20, 907: 19, 1009: 21},
        "0975": {211: 16, 307: 17, 419: 15, 503: 16, 607: 18, 701: 17, 809: 16, 907: 17, 1009: 15}}
NOW = "2026-12-08T20:00:00Z"
FINAL_MARK, EVAL_MARK, TRAIN_MARK = 3.14159265, 2.71828182, 1.41421356
MARKS = ("3.1415926", "2.7182818", "1.4142135")
LN_MARK = {"kstar": 9.87654321, "steps": 8.76543219, "T": 21.987654321}
RAMP_T0 = {"0929": "0.2", "0975": "0.25"}
INFRA = dict(failure_reason="lost", failure_class="infrastructure")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1) + "\n")


def write_rows(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("".join(json.dumps(r) + "\n" for r in rows))


def append_row(path, row):
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")


def jsonl(path):
    p = Path(path)
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


def init_hash(seed):
    return hashlib.sha256(f"made-up initial weights of seed {seed}".encode()).hexdigest()


def a_units(S_A, T):
    """The batches of an A in units of 131,072 (made up): S_A powers of two that sum to T / 131,072, growing; T's
    binary parts, the largest halved until there are S_A."""
    U, rest = divmod(T, 131072)
    assert rest == 0 and S_A <= U and bin(U).count("1") <= S_A
    units = [1 << i for i in range(U.bit_length()) if U >> i & 1]
    while len(units) < S_A:
        units.sort()
        top = units.pop()
        units += [top // 2, top // 2]
    units.sort()
    assert sum(units) == U and len(units) == S_A
    return units


def rows_of(batches):
    rows, read = [], 0
    for s, b in enumerate(batches):
        rows.append(dict(step=s, read=read, B_sched=max(b, S3.B_MIN), B_actual=b, eta=1.0, betas=[0.9, 0.95],
                         clock_s=0.25 * (s + 1)))
        read += b
    return rows


def ramp_batches(t0, T):
    """By hand from todo14.md's simple rule: B from 131,072; before each step every tau met (read >= tau) doubles it
    while 10 (T - read) >= T, else no doubling any more; B_actual = min(B, T - read)."""
    taus = [math.ceil((Fraction(t0) + i * Fraction(192, 1000)) * T) for i in range(4)]
    B, met, stopped, read, out = 131072, 0, False, 0, []
    while read < T:
        while met < len(taus) and read >= taus[met]:
            if not stopped and 10 * (T - read) >= T:
                B *= 2
            else:
                stopped = True
            met += 1
        b = min(B, T - read)
        out.append(b)
        read += b
    return out


FAKE_SLURM = r'''#!PYTHON
import json, os, sys
from pathlib import Path
name, args = Path(sys.argv[0]).name, sys.argv[1:]
path = Path(os.environ["FAKE_SLURM"])
st = json.loads(path.read_text())
with open(str(path) + ".log", "a") as f:
    f.write(json.dumps([name] + args) + "\n")
if name == "squeue":
    for j in st["queue"]:
        print(f"{j['job_id']:<20}{j['name']:<100}{j['state']:<20}{'4:00:00':<20}{'billing=12,gres/gpu=1':<300}")
elif name == "sacct":
    if st.get("sacct_fail"):
        print("sacct: error: the stand-in fails", file=sys.stderr)
        sys.exit(1)
    want = ["-X", "-n", "-P", "-j"]
    if args[:4] != want or args[5:] != ["-o", "JobID,ElapsedRaw,NodeList,Start,End"]:
        print("sacct stand-in: not the form of spec 16-5 4-1's 7", file=sys.stderr)
        sys.exit(1)
    for j in args[4].split(","):
        r = st["sacct"].get(j)
        if r is not None:
            print("|".join([j] + [str(x) for x in r]))
elif name == "scontrol":
    print(os.environ.get("FAKE_SCONTROL", "ClusterName             = anvil"))
'''.replace("PYTHON", sys.executable)


class R:
    def __init__(self, code, out=""):
        self.returncode, self.stdout, self.stderr = code, out, ""


class FakeGit:
    """The tool's git calls (its clone, HEAD's notebook/ and git diff) in the in-process tests."""

    def __init__(self):
        self.head = "a1" * 20
        self.clean, self.in_origin = True, True
        self.notebook = {"notebook/2026-12-08.md": "# 2026-12-08\n"}
        self.diff = "scripts/track3_figc_open.py\n"
        self.calls = []

    def __call__(self, *args):
        a = list(args)
        self.calls.append(a)
        if a == ["rev-parse", "HEAD"]:
            return R(0, self.head + "\n")
        if a == ["status", "--porcelain"]:
            return R(0, "" if self.clean else " M scripts/x.py\n")
        if a[:2] == ["merge-base", "--is-ancestor"]:
            return R(0 if self.in_origin else 1)
        if a[:2] == ["ls-tree", "-r"]:
            return R(0, "".join(n + "\n" for n in sorted(self.notebook)))
        if a[0] == "show":
            return R(0, self.notebook[a[1][len("HEAD:"):]])
        if a[:2] == ["diff", "--name-only"]:
            return R(0, self.diff)
        raise AssertionError(a)


class World:
    """R, the ledgers, the closed records, the shards and the Slurm stand-ins of stage 0's 78 runs.
    fate: {"cond|level|seed": complete | diverged | ("not_run", reason) | infra_twice | running | waiting};
    extra: {"cond|level|seed": [attempts before the last: failed, failed_short, stopped_cap, invalid, cancelled,
    no_ledger]}; Lf: {"cond|level|seed": final loss}; big: {level: (result, M2)}; sigma: s3_out_summary.json's sigma_a
    and s3_out_judge.json's sigma.partial; nf: {"cond|level|seed": nonfinite_step} of the diverged runs."""

    def __init__(self, tmp, mp, capsys, T=(T_S, T_S), S_A=None, fate=None, extra=None, Lf=None, big=None,
                 sigma_a=0.0016, partial=None, nf=None, base=None, eval_every=4, git=None, s3_summary=None):
        self.tmp, self.mp, self.capsys = tmp, mp, capsys
        base = base or tmp
        self.root = base / "runs" / "exp03" / "figc"
        self.inp = self.root / "inputs"
        self.inp.mkdir(parents=True)
        self.ledger = base / "ledger" / "runs"
        self.ledger.mkdir(parents=True)
        self.closed = base / "ledger" / "figc_closed"
        self.closed.mkdir(parents=True)
        self.data = base / "data" / "track3" / "fineweb10B"
        self.data.mkdir(parents=True)
        for k, n in enumerate(SHARDS, start=1):
            (self.data / f"fineweb_train_{k:06d}.bin").write_bytes(struct.pack("<3i", 20240520, 1, n) +
                                                                   b"\0" * (1024 - 12))
        self.runs = self.root
        self.T = dict(zip(LEVELS, T))
        self.S_A = S_A or SA_S
        self.fate, self.extra = dict(fate or {}), dict(extra or {})
        self.Lf, self.nf = dict(Lf or {}), dict(nf or {})
        self.big = big or {"0929": ("big2", 9001), "0975": ("big4", 4401)}
        self.eval_every = eval_every
        self.bin = tmp / "bin"
        self.bin.mkdir(exist_ok=True)
        for name in ("squeue", "sacct", "scontrol"):
            (self.bin / name).write_text(FAKE_SLURM)
            (self.bin / name).chmod(0o755)
        self.slurm_path = tmp / "slurm.json"
        self.slurm_state = dict(queue=[], sacct={})
        self.plans = {lv: base / "s3" / f"plan_mu{lv}.json" for lv in LEVELS}
        for lv in LEVELS:
            write_json(self.plans[lv], {F.ADAPT_PLAN_KEY: f"0.7320508{LEVELS.index(lv)}"})
        levels = {lv: dict(tokens=self.T[lv], tokens_rule="identified", mult=MULT[lv], plan_path=str(self.plans[lv]),
                           plan_key=F.ADAPT_PLAN_KEY, n_runs_compared=2) for lv in LEVELS}
        write_json(self.inp / "figc_inputs.json", dict(schema="figc-inputs/1", made_utc="2026-12-07T00:00:00Z",
                                                       levels=levels))
        write_json(self.inp / "figc_stage.json", dict(schema="figc-stage/1", made_utc="2026-12-07T01:00:00Z",
                                                      stage="0", reservation_s=10 ** 9, B0="99999", plan2_su="0"))
        for lv in LEVELS:
            res, m2 = self.big[lv]
            write_json(self.inp / f"figc_big_mu{lv}.json", dict(schema="figc-big/1", level=lv, seeds=list(MAIN),
                                                                M2=m2, result=res, made_utc="2026-12-07T05:00:00Z"))
        self.s3_summary = s3_summary or dict(
            schema="s3-summary/1", sigma_a=sigma_a, sigma_hat=0.0012,
            fixed={f"fixed_mu{lv}_B{b}": dict(state="identified", **{"class": "curve"},
                                               ln_kstar=LN_MARK["kstar"] - i - (j * 0.5))
                   for i, lv in enumerate(LEVELS) for j, b in enumerate((131072, 524288, 2097152))},
            configs={f"adapt_up_mu{lv}": dict(state="identified", ln_T_star=LN_MARK["T"] - i,
                                               ln_steps_star=LN_MARK["steps"] - i) for i, lv in enumerate(LEVELS)})
        write_json(self.inp / "s3_out_summary.json", self.s3_summary)
        write_json(self.inp / "s3_out_judge.json", dict(schema="s3-judge/1", sigma=dict(pairs=[], missing=[],
                                                                                        partial=partial)))
        self.canon = tmp / "canon_sha256.txt"
        self.write_canon()
        self.ks = SUB.shift_ks(json.loads((self.inp / "figc_inputs.json").read_text()), self.data)
        self.keys = sorted(SUB.stage_plan("0", self.ks), key=SUB.order_of)
        self.jid = 30001
        self.att, self.jobs = {}, {}  # name -> [run_id], [job file]
        self.final = {}  # name -> dict(run_id, job_dir, ledger path, cond)
        self.git = git or FakeGit()
        for key in self.keys:
            self.build(key)
        self.write_slurm()
        mp.setenv("PATH", f"{self.bin}:{os.environ['PATH']}")
        mp.setenv("FAKE_SLURM", str(self.slurm_path))
        mp.setenv("USER", "u")
        mp.setenv("LOGNAME", "u")
        mp.setenv("PROJECT", str(base))
        mp.setenv(O.WRAPPER_ENV, sha256(REPO / WRAPPER_REL))
        for name in ("DRY_RUN", "WANDB_MODE", "WANDB_DISABLED"):
            mp.delenv(name, raising=False)
        mp.setattr(O, "git", self.git)
        mp.setattr(O, "INPUTS_SHA256", sha256(self.inp / "figc_inputs.json"))
        mp.setattr(O, "STAGE_SHA256", sha256(self.inp / "figc_stage.json"))
        mp.setattr(O, "CANON_REL", str(self.canon))

    # -- building

    def write_canon(self):
        self.canon.write_text(f"{'0' * 64}  out/other.json\n"
                              f"{sha256(self.inp / 's3_out_summary.json')}  out/summary.json\n"
                              f"{sha256(self.inp / 's3_out_judge.json')}  out/judge.json\n")

    def write_slurm(self):
        self.slurm_path.write_text(json.dumps(self.slurm_state))

    @staticmethod
    def name(key):
        return f"{key[0]}|{key[1]}|{key[2]}"

    def key(self, name):
        cond, lv, seed = name.split("|")
        seed = int(seed)
        return cond, lv, seed, self.ks[lv][seed]["k"] if seed in SHIFT else 0

    def a_rows(self, lv, seed):
        return rows_of([131072 * u for u in a_units(self.S_A[lv][seed], self.T[lv])])

    def build(self, key):
        nm = self.name(key)
        cond, lv, seed, k = key
        fate = self.fate.get(nm)
        if fate is None:
            fate = ("not_run", "big_none") if cond == "big" and self.big[lv][0] == "none" else "complete"
        if isinstance(fate, tuple):
            row = dict(schema="figc-not-run/1", made_utc="2026-12-07T06:00:00Z", cond=cond, level=lv, seed=seed,
                       shift=k, unit=SUB.unit_of(key), reason=fate[1], evidence={})
            append_row(self.inp / "figc_not_run.jsonl", row)
            return
        kinds = list(self.extra.get(nm, []))
        if fate == "infra_twice":
            kinds += ["infra", "infra"]
        elif fate in ("running", "waiting"):
            kinds.append(fate)
        else:
            kinds.append(fate)
        prev = None
        for rerun, kind in enumerate(kinds):
            prev = self.attempt(key, rerun, kind, prev)

    def run_dict(self, key):
        cond, lv, seed, k = key
        T = self.T[lv]
        real = self.big[lv][0] if cond == "big" else cond
        S_A = self.S_A[lv][seed]
        run = dict(schema=F.RUN_SCHEMA, purpose="production", run_id=None, cond=real, level=lv, mult=MULT[lv],
                   seed=seed, tokens=T, steps=None if cond == "adapt" else S_A, batch_tokens=F.STAGE2_BATCH.get(real),
                   plan_path=None, plan_key=None, replay_points=None, start_shard=k, run_dir=None, check=None)
        if cond == "adapt":
            run.update(plan_path=str(self.plans[lv]), plan_key=F.ADAPT_PLAN_KEY)
        if cond == "ramp":
            run.update(plan_path=str(self.root / "plans" / f"ramp_mu{lv}_s{seed}.json"), plan_key="t0")
        return run

    def submission(self, key, run):
        cond, lv, seed, k = key
        T = self.T[lv]
        sub = dict(commit="c" * 40, inputs_sha256=sha256(self.inp / "figc_inputs.json"))
        if k:
            info = self.ks[lv][seed]
            sub.update(shift_j=info["j"], n_T=info["n_T"], k=k)
        if cond == "adapt":
            return sub
        a = self.final[self.name(("adapt",) + key[1:])]
        S_A = self.S_A[lv][seed]
        sub.update(a_run_id=a["run_id"], a_s3_steps_sha256=sha256(Path(a["job_dir"]) / "run" / "sweep" /
                                                                  "s3_steps.jsonl"), S_A=S_A)
        if cond in ("bbar", "replay"):
            v = F.bbar_values(T, S_A)
            sub.update(b_lo=v["b_lo"], b_hi=v["b_hi"], n_hi=v["n_hi"], bbar_int=v["bbar_int"])
        if cond == "ramp":
            c = len(ramp_batches(RAMP_T0[lv], T))
            sub.update(t0=RAMP_T0[lv], c_star=c, c_star_minus_S_A=c - S_A)
            write_json(run["plan_path"], {"t0": RAMP_T0[lv]})
        if cond == "big":
            p = self.inp / f"figc_big_mu{lv}.json"
            sub.update(big_file_sha256=sha256(p), big_result=self.big[lv][0], big_m2=self.big[lv][1])
        return sub

    def attempt(self, key, rerun, kind, prev):
        cond, lv, seed, k = key
        nm = self.name(key)
        run = self.run_dict(key)
        jid = str(self.jid)
        self.jid += 1
        names = L.names(run, rerun, jid)
        job = dict(schema=L.JOB_SCHEMA, unit=names["unit"], rerun=rerun, retry_of=prev,
                   retry_reason=None if prev is None else "infrastructure", run=run, short_check=dict(steps=4),
                   time=dict(limit_s=3600), submission=self.submission(key, run))
        path = self.root / "jobs" / f"{names['unit']}.json"
        write_json(path, job)
        self.jobs.setdefault(nm, []).append(path)
        row = dict(schema="figc-submission/1", kind="submitted", time_utc="2026-12-07T07:00:00Z", unit=names["unit"],
                   job_name=names["job_name"], job_id=jid, job_file=str(path), rerun=rerun, retry_of=prev)
        append_row(self.inp / "figc_submissions.jsonl", row)
        rid = names["run_id"]
        self.att.setdefault(nm, []).append(rid)
        jd = self.root / f"{names['job_name']}_j{jid}"
        (jd / "run").mkdir(parents=True)
        self.slurm_state["sacct"][jid] = [3600 + int(jid) % 7, f"a{int(jid) % 3:03d}",
                                          "2026-12-07T08:00:00", "2026-12-07T09:00:00"]
        if kind in ("cancelled", "no_ledger"):
            extra = dict(failure_class="our_setting") if kind == "no_ledger" else {}
            append_row(self.inp / "figc_submissions.jsonl", dict(schema="figc-submission/1", kind=kind, job_id=jid,
                                                                 time_utc="2026-12-07T07:30:00Z", **extra))
            return rid
        if kind == "waiting":
            return rid
        rec = dict(run_id=rid, experiment="exp03", todo="todo14", stage="step8", role=L.role_of(run),
                   cond=run["cond"], level=lv, mult=run["mult"], seed=seed,
                   seed_role="main" if seed in MAIN else "added" if seed in ADDED else "shift", start_shard=k,
                   tokens=run["tokens"], steps=run["steps"], batch_tokens=run["batch_tokens"],
                   bbar=job["submission"].get("bbar_int"), unit=names["unit"], job_name=names["job_name"],
                   job_id=jid, rerun=rerun, retry_of=prev, job_dir=str(jd), time="2026-12-07T08:00:00Z",
                   host="a001.anvil.rcac.purdue.edu", gpu_model="NVIDIA H100 80GB HBM3", gpu_driver="575.57.08",
                   gpu_memory_total="81559 MiB", software={"torch": "2.14.0+cu130", "python": "3.12.14"},
                   code_sha256={"track3_figc_launch.py": "d" * 64}, status="running", phase="short_check",
                   failure_reason=None, failure_class=None, invalid=False, init_weights_sha256=None, steps_done=None,
                   tokens_read=None, copy_open=None, nonfinite_step=None, steps_minus_target=None,
                   production_seconds=None, closed_written=False, wandb_status="deferred")
        if kind in ("infra", "failed_short"):
            rec.update(status="failed", **(INFRA if kind == "infra" else dict(failure_reason="short_check_failed",
                                                                                failure_class="our_setting")))
        elif kind in ("failed", "stopped_cap"):
            rec.update(status=kind, phase="production", init_weights_sha256=init_hash(seed),
                       failure_reason="copy_exit" if kind == "failed" else "cap",
                       failure_class="our_setting" if kind == "failed" else "infrastructure_cap", steps_done=3,
                       tokens_read=3 * 131072)
            self.write_partial(jd, cond, lv, seed)
        elif kind == "invalid":
            rec.update(status="complete", phase="production", invalid=True, invalid_reason="made up",
                       init_weights_sha256="9" * 64)
        else:
            self.final[nm] = dict(run_id=rid, job_dir=str(jd), cond=cond)
            self.finish(key, run, job, rec, jd, kind)
        write_json(self.ledger / f"{rid}.json", rec)
        return rid

    def write_partial(self, jd, cond, lv, seed):
        """A production that stopped after 3 steps: its first rows only."""
        sweep = jd / "run" / "sweep"
        if cond in F.STAGE3_CONDS:
            write_rows(sweep / "s3_steps.jsonl", rows_of([131072] * 3))
        write_rows(sweep / "metrics.jsonl", [dict(kind="eval", step=0, tokens=0, val_loss=EVAL_MARK,
                                                  train_time_s=0.0)])

    def finish(self, key, run, job, rec, jd, kind):
        cond, lv, seed, k = key
        nm = self.name(key)
        T, S_A = self.T[lv], self.S_A[lv][seed]
        rd = jd / "run"
        sweep = rd / "sweep"
        nf = self.nf.get(nm, max(2, S_A // 2)) if kind == "diverged" else None
        final = self.Lf.get(nm, FINAL_MARK + (self.jid % 97) * 1e-9)
        if cond in F.STAGE3_CONDS:
            if cond in ("adapt", "replay"):
                batches = [r["B_actual"] for r in self.a_rows(lv, seed)]
            elif cond == "bbar":
                batches = F.bbar_batches(F.bbar(T, S_A))
            else:
                batches = ramp_batches(RAMP_T0[lv], T)
            rows = rows_of(batches)
            steps = len(rows)
            if nf is not None:
                rows = rows[:nf + 1]
            write_rows(sweep / "s3_steps.jsonl", rows)
            reads = [r["read"] for r in rows_of(batches)] + [T]
            tok = lambda s: reads[s]  # noqa: E731
        else:
            steps = S_A
            tok = lambda s: s * run["batch_tokens"]  # noqa: E731
        ev_steps = sorted(set(range(0, steps, self.eval_every)) | {steps})
        if nf is not None:
            ev_steps = [s for s in ev_steps if s < nf] + [nf]
        evals = []
        for s in ev_steps:
            v = final if s == steps else (float("nan") if s == nf else self.eval_loss(nm, s, steps, final))
            evals.append(dict(kind="eval", step=s, tokens=tok(min(s, steps)), val_loss=v, train_time_s=0.25 * s))
        write_rows(sweep / "metrics.jsonl", [dict(kind="train", step=1, train_loss=TRAIN_MARK)] + evals)
        write_json(rd / "figc_evals.json", {"eval_steps": ev_steps, "n": len(ev_steps)})
        write_json(sweep / "summary.json", dict(final_val_loss=final, finished=kind == "complete"))
        launch = dict(schema=F.LAUNCH_SCHEMA, run=run, start_shard=k, n_T=(self.ks[lv][seed]["n_T"] + 1) if k else None,
                      plan=None if run["plan_path"] is None else dict(plan_path=run["plan_path"],
                                                                      plan_key=run["plan_key"]),
                      init_weights_sha256=init_hash(seed), status="complete" if kind == "complete" else "nonfinite",
                      nonfinite_step=nf)
        write_json(rd / "figc_launch.json", launch)
        if cond in ("bbar", "replay"):
            b = F.bbar(T, S_A)
            cfs = [S3.ROW_1X.aux_cooldown_frac] * 3 + [S3.ROW_1X.matrix_cooldown_frac]
            lr = []
            for s in range(S_A if nf is None else nf + 1):
                lrs, betas = F.lr_betas(s, T, S_A, MULT[lv], cfs)
                lr.append(dict(step=s, read_bbar=F.bbar_read(b, s), lr=lrs, betas=list(betas)))
            write_rows(rd / "figc_lr.jsonl", lr)
        if cond in ("adapt", "ramp"):
            (rd / "figc_closed.json").write_text(json.dumps(dict(schema=F.CLOSED_SCHEMA,
                                                                 plan_sha256=sha256(run["plan_path"]))) + "\n")
        if cond == "adapt":
            write_rows(sweep / "cbs_events.jsonl", [dict(kind="start", step=0)])
        rec.update(status=kind, phase="production", init_weights_sha256=init_hash(seed), closed_written=True,
                   nonfinite_step=nf, production_seconds=0.25 * steps + 30.0)
        if kind == "complete":
            done = S_A if cond in ("adapt", "bbar", "replay") or cond in F.STAGE2_BATCH or cond == "big" else steps
            rec.update(steps_done=done, tokens_read=T if cond in F.STAGE3_CONDS else done * run["batch_tokens"])
            if cond == "ramp":
                rec.update(steps_done=steps, steps_minus_target=steps - S_A)
        elif cond in F.STAGE3_CONDS:
            rec.update(steps_done=nf)
        if cond == "adapt":
            rec["copy_open"] = dict(s3_summary=dict(n_probes=0, probe_seconds_median=None))
        if kind == "diverged":
            append_row(self.inp / "figc_holds.jsonl", dict(schema="figc-hold/1", made_utc="2026-12-07T10:00:00Z",
                                                           run_id=rec["run_id"], cond=run["cond"], reason="diverged",
                                                           finding="genuine_divergence", note="made up",
                                                           fix_commit=None))
        files = L.closed_files(jd)
        write_json(self.closed / f"{rec['run_id']}.json", dict(schema=L.CLOSED_RECORD_SCHEMA, run_id=rec["run_id"],
                                                               final_val_loss=final if kind == "complete" else None,
                                                               files=files))

    def eval_loss(self, nm, s, steps, final):
        return EVAL_MARK

    # -- the tool

    def run(self, cmd, *extra, dry=False):
        argv = [cmd, "--root", str(self.root), "--ledger-dir", str(self.ledger)]
        if cmd != "wandb":
            argv += ["--data", str(self.data)]
        if cmd in ("open", "open-fix"):
            argv += ["--closed-dir", str(self.closed)]
        argv += ["--now", NOW] + [str(x) for x in extra]
        if dry:
            self.mp.setenv("DRY_RUN", "1")
        else:
            self.mp.delenv("DRY_RUN", raising=False)
        code = O.main(argv)
        out, err = self.capsys.readouterr()
        return code, out, err

    def ok(self, cmd, *extra):
        code, out, err = self.run(cmd, *extra)
        assert code == 0, out + err
        return out

    def ledger_of(self, nm, i=-1):
        return self.ledger / f"{self.att[nm][i]}.json"

    def edit_ledger(self, nm, i=-1, **kw):
        p = self.ledger_of(nm, i)
        rec = json.loads(p.read_text())
        rec.update(kw)
        write_json(p, rec)

    def edit_job(self, nm, where, **kw):
        p = self.jobs[nm][-1]
        d = json.loads(p.read_text())
        d[where].update(kw)
        write_json(p, d)

    def run_dir(self, nm):
        return Path(self.final[nm]["job_dir"]) / "run"

    def bundle(self, folder="open"):
        return json.loads((self.root / folder / "figc_bundle.json").read_text())

    def closed_paths(self):
        """3-7's files that verify never opens, and the closed records."""
        out = set(str(p) for p in self.closed.glob("*.json"))
        for jd in self.root.glob("exp03-todo14-*"):
            for p in jd.rglob("*"):
                if p.is_file() and not L.is_open(p.relative_to(jd)) and p.name != "figc_closed.json":
                    out.add(str(p))
        return out


@pytest.fixture
def world(tmp_path, monkeypatch, capsys):
    def make(**kw):
        return World(tmp_path, monkeypatch, capsys, **kw)
    return make


class Guard:
    def __init__(self):
        self.opened = []
        self.events = []

    def note(self, f):
        try:
            p = os.fspath(f)
        except TypeError:
            return
        if isinstance(p, bytes):
            p = p.decode()
        self.opened.append(os.path.abspath(p))
        self.events.append(("open", os.path.abspath(p)))


@pytest.fixture
def guard(monkeypatch):
    g = Guard()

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
    link = os.link

    def lk(src, dst, *a, **k):
        g.events.append(("link", os.path.abspath(os.fspath(dst))))
        return link(src, dst, *a, **k)
    monkeypatch.setattr(os, "link", lk)
    return g


def no_marks(*texts, extra=()):
    for t in texts:
        for m in MARKS + tuple(extra):
            assert m not in t, m


def secrets(w):
    """The initial-weights hashes and the plan files' SHA-256 (never shown by verify, the gates or DRY_RUN)."""
    return tuple(init_hash(s) for s in MAIN + ADDED + SHIFT) + tuple(sha256(p) for p in w.plans.values()) + \
        tuple(sha256(p) for p in (w.root / "plans").glob("*.json"))


def tree_state(root):
    return sorted((str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in Path(root).rglob("*"))


# ============================================================================ 4: the judgement

def ref_world(name):
    return O.reference_world(REF, name)


@pytest.mark.parametrize("name", sorted(REF["worlds"]))
def test_4_judge_on_the_reference_worlds(name):
    n, bad = O.compare(O.judgement_part(O.judge(ref_world(name))), REF["results"][name])
    assert bad == [] and n > 400


def test_4_self_check_counts():
    worlds, fields = O.self_check()
    assert worlds == 7 and fields == sum(O.compare(O.judgement_part(O.judge(ref_world(n))), REF["results"][n])[0]
                                         for n in REF["worlds"])


def boundary_world(dmap, sx=0.0016):
    """judge's world where only the comparisons of dmap have pairs: {(Y, level): [d(s)]} with X = A, L_A = 0."""
    Lv, st = {}, {}
    for lv in LEVELS:
        for s in MAIN + ADDED + SHIFT:
            for c in ("adapt", "q", "x1", "big", "bbar", "ramp", "replay"):
                st[f"{c}|{lv}|{s}"] = "missing:removed_budget"
    for (Y, lv, seeds), ds in dmap.items():
        for s, d in zip(seeds, ds):
            Lv[f"adapt|{lv}|{s}"], st[f"adapt|{lv}|{s}"] = 0.0, "complete"
            Lv[f"{Y}|{lv}|{s}"], st[f"{Y}|{lv}|{s}"] = d, "complete"
    return dict(T={lv: T_S for lv in LEVELS}, S_A={lv: {str(s): 20 for s in MAIN + ADDED + SHIFT} for lv in LEVELS},
                L=Lv, status=st, sigma_a=sx, partial_sigma_hat=None,
                big={lv: dict(M2=None, big_batch=None) for lv in LEVELS})


def test_4_boundaries_of_the_reference_values():
    b, h = REF["boundary"], float.fromhex
    W, Fl, Lv, Od = b["word"], b["flag"], b["level"], b["order"]
    words = []
    for key in ("d_eq_hex", "d_neg_hex", "d_inside_hex"):
        r = O.judge(boundary_world({("q", "0929", MAIN): [h(x) for x in W[key]]}))["comps"]["1|0929"]
        assert r["thr"] == h(W["thr_hex"])
        words.append(r["word"])
    assert words == ["AのlossはConstant 1/4×より低い", "AのlossはConstant 1/4×より高い", "区別できない"]
    assert [w_.endswith(e) for w_, e in zip(words, W["expect"])] == [True] * 3
    flags = [O.judge(boundary_world({("q", "0929", MAIN): [-h(Fl[k]), 0.0, h(Fl[k])]}))["comps"]["1|0929"]["flag"]
             for k in ("a_eq_hex", "a_up_hex")]
    assert flags == [False, True] == Fl["expect"]
    lv = [O.judge(boundary_world({("q", "0929", MAIN): [h(x) for x in Lv[k]], ("q", "0975", MAIN): Lv["d2"]})
                  )["level_summ"]["1"]["word"] for k in ("d1_eq_hex", "d1_up_hex")]
    assert lv == ["違いは検出されなかった", "水準で効果が違った"] == Lv["expect"]
    od = [O.judge(boundary_world({("bbar", "0929", MAIN + ADDED): [h(x) for x in Od[k]],
                                  ("bbar", "0929", SHIFT): Od["dshift"]}))["order"]["4|0929"]["word"]
          for k in ("dmain_eq_hex", "dmain_up_hex")]
    assert od == ["違いは検出されなかった", "データの順で効果が違った"] == Od["expect"]


# ============================================================================ 5: the edges no reference world has

def edge_world(**kw):
    w = json.loads(json.dumps(ref_world("S-A")))
    w.update(kw)
    return w


def test_5_no_counted_A_at_a_level():
    w = edge_world()
    for s in MAIN + ADDED:
        w["status"][f"adapt|0975|{s}"] = "diverged"
    r = O.judge(w)
    x = r["levels"]["0975"]
    assert (x["L_A"], x["S_bar"], x["n_M"], x["mean_bbar_first3"], x["x1_side"]) == (None, None, 0, None, None)
    assert r["comps"]["4|0975"]["kind"] == "missing" and r["comps"]["1|0975"]["side"] == "less"
    assert "Aがseed 211（水準0975）で発散した" in r["answer"]


def test_5_first_three_A_missing():
    w = edge_world()
    for s in MAIN:
        w["status"][f"adapt|0929|{s}"] = "missing:a_failed_twice"
    r = O.judge(w)
    x = r["levels"]["0929"]
    assert x["mean_bbar_first3"] is None and x["x1_side"] is None and x["L_A_first3"] is None and x["n_M"] == 3
    c1, c2, c3 = (r["comps"][f"{n}|0929"] for n in (1, 2, 3))
    assert c1["side"] == "less" and c1["side_note"] is None and c1["opposite"] is None and c1["n"] == 0
    assert c2["side"] is None and c2["opposite"] is None and c3["side"] == "more"


def test_5_both_sides_diverged_on_one_seed():
    w = edge_world()
    w["status"]["ramp|0929|211"] = "diverged"
    w["status"]["bbar|0929|211"] = "diverged"
    r = O.judge(w)["comps"]["6|0929"]
    assert r["kind"] == "diverged" and r["word"] == "単純な増加が発散（1組）、Constant b̄が発散（1組）"
    assert r["seeds"] == [307, 419] and r["descriptive_word"] is not None and r["step"] is None


def test_5_divergence_before_a_missing_run_on_one_seed():
    w = edge_world()
    w["status"]["bbar|0929|307"] = "diverged"
    w["status"]["replay|0929|307"] = "missing:infra_twice"
    pairs, kdiv, div, miss = O.seed_classes("replay", "bbar", "0929", MAIN + ADDED, w["status"])
    assert div == [(307, ["bbar"])] and miss == [] and kdiv == {"bbar": 1}
    w["status"]["adapt|0929|211"] = "diverged"
    w["status"]["bbar|0929|211"] = "diverged"
    pairs, kdiv, div, miss = O.seed_classes("adapt", "bbar", "0929", MAIN + ADDED, w["status"])
    assert miss == [211] and div == [(307, ["bbar"])]


def test_5_partial_null_sigma():
    r = O.judge(edge_world(sigma_a=None, partial_sigma_hat=None))
    assert r["sigma_A"] == 0.0013 and r["sigma_source"] == "none"
    r = O.judge(edge_world(sigma_a=None, partial_sigma_hat=0.0009))
    assert r["sigma_A"] == 0.0013 and r["sigma_source"] == "partial"
    r = O.judge(edge_world(sigma_a=None, partial_sigma_hat=0.0021))
    assert r["sigma_A"] == 0.0021


def test_5_order_tested_when_the_words_are_the_same():
    d = [0.02] * 6
    w = boundary_world({("bbar", "0929", MAIN + ADDED): d, ("bbar", "0929", SHIFT): [0.0101, 0.0102, 0.0103]})
    r = O.judge(w)
    a, b = r["comps"]["4|0929"], r["comps"]["9|0929"]
    assert a["word"] == b["word"] == "AのlossはConstant b̄より低い"
    o = r["order"]["4|0929"]
    assert o["word"] == "データの順で効果が違った" and o["diff"] is not None and o["thr"] is not None
    # the summary of the two levels skips the test when the words are the same
    w = boundary_world({("q", "0929", MAIN): [0.02] * 3, ("q", "0975", MAIN): [0.01] * 3})
    s = O.judge(w)["level_summ"]["1"]
    assert s["word"] == "AのlossはConstant 1/4×より低い" and s["diff"] is None and s["both"] is None


@pytest.mark.parametrize("S_A, ref, note", [(13, 10, None), (13, 9, "調整した長さより30%以上長い"), (10, 13, None),
                                            (10, 14, "30%以上短い")])
def test_5_ref_steps_note_bounds(world, S_A, ref, note):
    """S8 in integers: 10 S_A > 13 ref_steps (longer), 13 S_A < 10 ref_steps (shorter); equal on either bound, no note.
    ref_steps stands in here; the tool's own is HP.hparams(F.setting_s2(level, mult), B).ref_steps."""
    w = world(S_A=small_sa("0929", 211, S_A))
    w.mp.setattr(O, "ref_steps", lambda lv, mult, B: ref)
    w.ok("open")
    row = next(r for r in w.bundle()["tables"]["T3"] if (r["cond"], r["level"], r["seed"]) == ("x1", "0929", 211))
    assert row["note"] == note and row["ratio"] == S_A / ref


@pytest.mark.parametrize("S_A, same", [(24, True), (6, True), (12, False), (20, False)])
def test_5_bbar_same_as_a_grid_batch(world, S_A, same):
    """E8: T == B S_A for a grid B (131,072, 524,288, 1,048,576, 2,097,152); T is 24 x 131,072 here."""
    w = world(S_A=small_sa("0929", 211, S_A))
    w.ok("open")
    row = next(r for r in w.bundle()["tables"]["T3"] if (r["cond"], r["level"], r["seed"]) == ("bbar", "0929", 211))
    assert (row["note"] == "gridのbatchと同じ") is same


def changed_world(S_A=None, status=None):
    """S-A's world with some S_A (level -> {seed: S_A}) and statuses changed; a fresh copy each time."""
    w = json.loads(json.dumps(ref_world("S-A")))
    for lv, x in (S_A or {}).items():
        w["S_A"][lv].update({str(s): v for s, v in x.items()})
    w["status"].update(status or {})
    return w


def test_5_answer_one_main_order_first():
    """5-6 (1), R1-S6: the A diverged in the main data order (both levels) first, then those of the shifted order."""
    r = O.judge(changed_world(status={"adapt|0975|211": "diverged", "adapt|0929|809": "diverged"}))
    assert r["answer"][:2] == ["Aがseed 211（水準0975）で発散した", "Aがseed 809（水準0929、別のデータの順）で発散した"]


@pytest.mark.parametrize("S_A, note, opposite", [(25000, "平均が事前登録の側と反対", 3), (20000, "平均がB_Cと等しい", 0)])
def test_5_q_side_is_fixed_whatever_the_mean(S_A, note, opposite):
    """R1-S7: 1/4×'s side is "less" even when the mean b-bar of the first three A is below 131,072 or equal to it
    (T 0929 / 20,000 = 131,072); the note says so and the opposite side is counted on "less"."""
    r = O.judge(changed_world(S_A={"0929": {s: S_A + i for i, s in enumerate(MAIN)} if S_A != 20000 else
                                   {s: S_A for s in MAIN}}))["comps"]["1|0929"]
    assert (r["side"], r["side_note"], r["opposite"]) == ("less", note, opposite)


def test_5_opposite_side_counted_on_the_pairs():
    """R1-S8: the opposite side of 1× is counted over the comparison's pairs; seed 211's b-bar is on the opposite
    side, but its 1× run is missing, so it is not counted."""
    w = changed_world(S_A={"0929": {211: 6000, 307: 2500, 419: 2000}},
                      status={"x1|0929|211": "missing:removed_budget"})
    lv = O.judge(w)["levels"]["0929"]
    r = O.judge(w)["comps"]["2|0929"]
    assert lv["x1_side"] == "less" and lv["mean_bbar_first3"] > O.X1_BATCH
    assert r["seeds"] == [307, 419] and r["opposite"] == 0
    w["status"]["x1|0929|211"] = "complete"
    assert O.judge(w)["comps"]["2|0929"]["opposite"] == 1


# ============================================================================ 6: the factors

def chi2_sf(df, x):
    """The upper tail of chi2 with df = 1 .. 5 by its closed forms (erfc and exp)."""
    h = x / 2
    if df % 2 == 0:
        return math.exp(-h) * math.fsum(h ** i / math.factorial(i) for i in range(df // 2))
    acc, t = 0.0, 1.0
    for i in range((df - 1) // 2):
        acc += t
        t *= x / (2 * i + 3)
    return math.erfc(math.sqrt(h)) + math.sqrt(2 * x / math.pi) * math.exp(-h) * acc


def test_6_factors_by_bisection():
    for n in range(2, 7):
        lo, hi = 0.0, 100.0
        while True:  # until lo and hi are neighbouring floats; lo keeps the tail above 0.01
            mid = (lo + hi) / 2
            if mid in (lo, hi):
                break
            if chi2_sf(n - 1, mid) > 0.01:
                lo = mid
            else:
                hi = mid
        assert math.sqrt(lo / (n - 1)) == O.FACT[n]
    assert O.FACT == {int(k): v for k, v in REF["common"]["flag_factors"].items()}


# ============================================================================ 1: verify

def test_1_verify_passes_and_prints_no_closed_value(world, guard):
    w = world()
    closed = w.closed_paths()
    guard.opened.clear()
    code, out, err = w.run("verify")
    assert code == 0, out + err
    assert "verify: attempts invalid 0, counted 78, diverged 0" in out and "verify: PASS" in out
    for v in ("V1", "V2", "V3", "V4", "V5"):
        assert f"verify {v}: pass " in out and f"verify {v}: pass 0 " not in out
    assert "verify V0: pass 78 fail 0" in out
    no_marks(out, err, extra=secrets(w))
    assert not set(guard.opened) & closed
    assert not (w.root / "open").exists()


def verify_fails(w, check, nm=None):
    code, out, err = w.run("verify")
    assert code == 1, out + err
    lines = [x for x in out.splitlines() if x.startswith(f"verify FAIL {check} ")]
    assert lines, out
    if nm is not None:
        assert any(w.final[nm]["run_id"] in x for x in lines), lines
    no_marks(out, err, extra=secrets(w))
    return out


def edit_rows(path, f):
    rows = jsonl(path)
    f(rows)
    write_rows(path, rows)


def test_1_v1_initial_weights(world):
    w = world()
    w.edit_ledger("bbar|0929|307", init_weights_sha256=init_hash(211))
    verify_fails(w, "V1", "bbar|0929|307")
    w.edit_ledger("bbar|0929|307", init_weights_sha256=None)
    verify_fails(w, "V1", "bbar|0929|307")


def test_1_v2_bbar_batch(world):
    w = world()
    p = w.run_dir("bbar|0929|211") / "sweep" / "s3_steps.jsonl"

    def f(rows):
        rows[3]["B_actual"] += 65536
        rows[4]["B_actual"] -= 65536
        rows[4]["read"] += 65536
    edit_rows(p, f)
    verify_fails(w, "V2", "bbar|0929|211")


def test_1_v2_replay_shift(world):
    w = world()
    p = w.run_dir("replay|0975|307") / "sweep" / "s3_steps.jsonl"

    def f(rows):  # two batches swapped: the reads follow on, the column differs from A's
        a, b = rows[-1]["B_actual"], rows[0]["B_actual"]
        rows[0]["B_actual"], rows[-1]["B_actual"] = a, b
        read = 0
        for r in rows:
            r["read"] = read
            read += r["B_actual"]
    edit_rows(p, f)
    verify_fails(w, "V2", "replay|0975|307")


def test_1_v2_ramp_order(world):
    w = world()
    p = w.run_dir("ramp|0929|419") / "sweep" / "s3_steps.jsonl"

    def f(rows):
        i = next(i for i in range(1, len(rows)) if rows[i]["B_actual"] != rows[i - 1]["B_actual"])
        rows[i - 1]["B_actual"], rows[i]["B_actual"] = rows[i]["B_actual"], rows[i - 1]["B_actual"]
        read = 0
        for r in rows:
            r["read"] = read
            read += r["B_actual"]
    edit_rows(p, f)
    verify_fails(w, "V2", "ramp|0929|419")


def test_1_v2_shift_k(world):
    w = world()
    p = w.run_dir("bbar|0975|907") / "figc_launch.json"
    d = json.loads(p.read_text())
    d["start_shard"] += 1
    write_json(p, d)
    verify_fails(w, "V2", "bbar|0975|907")


def test_1_v2_shift_n_T(world):
    w = world()
    w.edit_job("adapt|0929|1009", "submission", n_T=w.ks["0929"][1009]["n_T"] + 1)
    verify_fails(w, "V2", "adapt|0929|1009")


def test_1_v5_big_file_sha(world):
    w = world()
    w.edit_job("big|0929|307", "submission", big_file_sha256="f" * 64)
    verify_fails(w, "V5", "big|0929|307")


def test_1_v4_plan_file(world):
    w = world()
    w.plans["0929"].write_text(json.dumps({F.ADAPT_PLAN_KEY: "0.11111111"}) + "\n")
    out = verify_fails(w, "V4", "adapt|0929|211")
    assert sum(1 for x in out.splitlines() if x.startswith("verify FAIL V4 ")) == 9  # 0929's nine A


def test_1_v4_ramp_plan_file(world):
    w = world()
    p = w.root / "plans" / "ramp_mu0975_s307.json"
    p.write_text(json.dumps({"t0": RAMP_T0["0975"]}, indent=2) + "\n")  # same t0, other bytes
    verify_fails(w, "V4", "ramp|0975|307")


def test_1_v3_read_bbar(world):
    w = world()
    p = w.run_dir("bbar|0929|503") / "figc_lr.jsonl"
    edit_rows(p, lambda rows: rows[5].update(read_bbar=rows[5]["read_bbar"] + 65536))
    verify_fails(w, "V3", "bbar|0929|503")


@pytest.mark.parametrize("rel, ok", [(1e-13, True), (1e-10, False)])
def test_1_v3_lr_tolerance(world, rel, ok):
    w = world()
    for nm in ("bbar|0975|211", "replay|0975|211"):
        p = w.run_dir(nm) / "figc_lr.jsonl"
        edit_rows(p, lambda rows: rows[2]["lr"].update(matrix=rows[2]["lr"]["matrix"] * (1 + rel)))
    code, out, err = w.run("verify")
    assert code == (0 if ok else 1), out
    if not ok:
        assert "verify FAIL V3" in out


@pytest.mark.parametrize("field", ["a_run_id", "a_s3_steps_sha256"])
def test_1_v5_partner_job_file(world, field):
    w = world()
    w.edit_job("q|0929|419", "submission", **{field: "x" + w.final["adapt|0929|419"]["run_id"]
                                              if field == "a_run_id" else "e" * 64})
    verify_fails(w, "V5", "q|0929|419")


def test_1_attempts_that_do_not_stop_the_gate(world):
    """M1, M2, M2-1, M2-2: failed, stopped_cap, invalid, invalid running, cancelled and no_ledger attempts, and a
    replay whose bbar is missing."""
    w = world(extra={"adapt|0929|211": ["failed", "stopped_cap"], "q|0975|307": ["invalid"],
                     "bbar|0929|419": ["cancelled"], "x1|0929|211": ["no_ledger", "failed_short"]},
              fate={"bbar|0975|607": ("not_run", "partner_failed_twice")})
    p = w.ledger_of("q|0975|307", 0)
    rec = json.loads(p.read_text())
    rec.update(status="running", invalid=True)
    write_json(p, rec)
    code, out, err = w.run("verify")
    assert code == 0, out
    assert "verify: attempts invalid 1, counted 77, diverged 0, running 0, partial 3, nothing 2, waiting 0" in out
    assert "verify: skipped 0" in out and "not checked because the partner is missing 1" in out
    code, out, err = w.run("open", dry=True)
    assert code == 0, out + err
    assert all("pass" in x for x in out.splitlines() if x.startswith("DRY_RUN gate"))


@pytest.mark.parametrize("where, kind", [("fate", "running"), ("fate", "waiting"), ("extra", "running"),
                                         ("extra", "waiting")])
def test_1_skipped_attempts_stop_the_gate(world, where, kind):
    """A running attempt that is not invalid, or one with neither ledger nor row: skipped. As the last attempt its run
    is also waiting (gate 2); before a complete attempt only verify's gate stops."""
    w = world(fate={"ramp|0929|307": kind}) if where == "fate" else world(extra={"ramp|0929|307": [kind]})
    code, out, err = w.run("verify")
    assert code == 0 and "verify: skipped 1 " in out
    assert f"runs waiting {1 if where == 'fate' else 0};" in out
    code, out, err = w.run("open", dry=True)
    assert code == 2 and "DRY_RUN gate 3 verify: FAIL: verify: 0 checks failed, 1 attempts skipped" in out
    g2 = next(x for x in out.splitlines() if x.startswith("DRY_RUN gate 2 "))
    assert g2.endswith(": pass") is (where == "extra")


def test_1_v0_an_attempt_that_fits_no_row(world):
    w = world(extra={"x1|0975|419": ["failed"]})
    w.edit_ledger("x1|0975|419", 0, status="complete", failure_reason=None, failure_class=None)
    code, out, err = w.run("verify")
    assert code == 1 and "verify FAIL V0 " + w.att["x1|0975|419"][0] in out and "mismatch 1" in out


def test_1_shift_n_T_k_differs_from_n_T_0(world):
    w = world()
    for s in SHIFT:  # the launch records hold n_T(k) = n_T(0) + 1 here (made up): not compared
        assert json.loads((w.run_dir(f"adapt|0929|{s}") / "figc_launch.json").read_text())["n_T"] != \
            w.ks["0929"][s]["n_T"]
    code, out, err = w.run("verify")
    assert code == 0, out


def test_1_diverged_runs(world):
    """C7: the rows before nonfinite_step of a diverged A, bbar and replay; replay's LRs against a diverged bbar's
    rows before its nonfinite_step; a diverged q or x1 has no V2."""
    fate = {"bbar|0929|211": "diverged", "adapt|0975|307": "diverged", "x1|0929|419": "diverged",
            "q|0975|211": "diverged", "replay|0929|503": "diverged"}
    fate.update({f"{c}|0975|307": ("not_run", "a_diverged") for c in ("q", "x1", "big", "bbar", "ramp", "replay")})
    w = world(fate=fate, nf={"bbar|0929|211": 7, "adapt|0975|307": 5, "replay|0929|503": 9})
    code, out, err = w.run("verify")
    assert code == 0, out
    assert "counted 67, diverged 5" in out and "verify V2: pass 70 fail 0" in out
    # the rows from nonfinite_step on are not checked: a wrong row there passes
    edit_rows(w.run_dir("bbar|0929|211") / "figc_lr.jsonl", lambda rows: rows[7].update(read_bbar=1))
    edit_rows(w.run_dir("adapt|0975|307") / "sweep" / "s3_steps.jsonl", lambda rows: rows[5].update(B_actual=1))
    assert w.run("verify")[0] == 0
    # the row before it is: replay of seed 211 against bbar's rows 0 .. 6
    edit_rows(w.run_dir("replay|0929|211") / "figc_lr.jsonl",
              lambda rows: rows[6].update(lr=dict(rows[6]["lr"], embed=rows[6]["lr"]["embed"] * 1.001)))
    verify_fails(w, "V3", "replay|0929|211")


def test_1_errors_show_no_value(world):
    w = world()
    (w.run_dir("adapt|0929|307") / "sweep" / "s3_steps.jsonl").write_text('{"step": 0, "read": 3.14159265\n')
    (w.run_dir("bbar|0975|211") / "figc_launch.json").unlink()
    code, out, err = w.run("verify")
    assert code == 1
    assert "s3_steps.jsonl: is not JSON lines" in out and "figc_launch.json: cannot be read" in out
    no_marks(out, err, extra=secrets(w))
    assert not (w.root / "open").exists()


def test_1_verify_writes_nothing(world):
    w = world()
    before = [tree_state(p) for p in (w.root, w.ledger, w.closed)]
    w.ok("verify")
    assert [tree_state(p) for p in (w.root, w.ledger, w.closed)] == before


# ============================================================================ 2: the gates of open

def gate_refused(w, guard, why, record_there=False):
    closed = w.closed_paths()
    guard.opened.clear()
    code, out, err = w.run("open")
    assert code == 2, out + err
    assert why in err, err
    assert not set(guard.opened) & closed
    assert (w.root / "open" / "figc_open.json").exists() is record_there
    no_marks(out, err, extra=secrets(w))
    return err


def test_2_all_gates_pass_and_open_writes(world, guard):
    w = world()
    closed = w.closed_paths()
    guard.opened.clear()
    guard.events.clear()
    code, out, err = w.run("open")
    assert code == 0, out + err
    od = w.root / "open"
    assert sorted(os.listdir(od)) == ["figc_bundle.json", "figc_open.json", "tables.md"]
    assert (od / "figc_open.json").stat().st_mode & 0o777 == 0o600
    assert (od / "figc_bundle.json").stat().st_mode & 0o777 == 0o644
    assert (od / "tables.md").stat().st_mode & 0o777 == 0o644
    line = next(x for x in out.splitlines() if x.startswith("Figure Cの値を開いた："))
    assert line == f"Figure Cの値を開いた：2026-12-08 15:00:00 EST、u、todo14.md `c5dcb189…`（`25169e6`）、道具 {w.git.head}"
    # 4-2 before the closed values; tables.md before the bundle
    ev = guard.events
    i_open = ev.index(("link", str(od / "figc_open.json")))
    first_closed = min(i for i, e in enumerate(ev) if e[0] == "open" and e[1] in closed)
    assert i_open < first_closed
    assert ev.index(("link", str(od / "tables.md"))) < ev.index(("link", str(od / "figc_bundle.json")))
    rec = json.loads((od / "figc_open.json").read_text())
    assert rec["schema"] == "figc-open/1" and rec["todo14_sha256"] == O.TODO14_SHA256 and rec["todo14_commit"] == \
        "25169e6" and rec["tool_commit"] == w.git.head and rec["self_check"]["worlds"] == 7
    assert rec["opened_est"] == "2026-12-08 15:00:00 EST" and rec["opened_utc"] == NOW and rec["user"] == "u"
    assert len(rec["runs"]["counted"]) == 78 and rec["runs"]["diverged"] == [] and rec["runs"]["missing"] == []
    assert sorted(rec["deciding"]) == ["figc_big_mu0929.json", "figc_big_mu0975.json"]
    assert rec["verify"]["failed"] == {v: 0 for v in O.CHECKS}
    for text in ((od / "figc_open.json").read_text(), (od / "tables.md").read_text(),
                 (od / "figc_bundle.json").read_text()):
        for s in secrets(w):
            assert s not in text
    assert "3.1415926" not in (od / "figc_open.json").read_text()


@pytest.mark.parametrize("case", ["not_done", "squeue", "verify", "skipped", "inputs", "stage_sha", "todo14",
                                  "no_judge", "partial_shape", "stage", "open_dir", "wrapper", "dirty", "origin",
                                  "sacct", "canon"])
def test_2_gates_refuse(world, guard, case):
    w = world(fate={"q|0929|211": "waiting"} if case == "not_done" else None,
              extra={"x1|0929|211": ["running"]} if case == "skipped" else None)
    why = {"not_done": "planned runs are waiting", "squeue": "Figure C jobs are in squeue",
           "verify": "1 checks failed", "skipped": "1 attempts skipped", "inputs": "figc_inputs.json is not the",
           "stage_sha": "figc_stage.json is not the", "todo14": "is not the pre-registration",
           "no_judge": "s3_out_judge.json is not there", "partial_shape": "sigma.partial is neither",
           "stage": "not \"0\"", "open_dir": "R/open/ exists without figc_open.json",
           "wrapper": "runs only from", "dirty": "not clean", "origin": "not in origin/main",
           "sacct": "sacct exited", "canon": "is not the canonical"}[case]
    if case == "squeue":
        w.slurm_state["queue"].append(dict(job_id="40001", name="exp03-todo14-q-mu0929-s211-r1", state="PENDING"))
        w.write_slurm()
    elif case == "verify":
        w.edit_job("big|0929|307", "submission", big_file_sha256="f" * 64)
    elif case == "inputs":
        w.mp.setattr(O, "INPUTS_SHA256", "0" * 64)
    elif case == "stage_sha":
        w.mp.setattr(O, "STAGE_SHA256", "0" * 64)
    elif case == "todo14":
        w.mp.setattr(O, "TODO14_SHA256", "0" * 64)
    elif case == "no_judge":
        (w.inp / "s3_out_judge.json").unlink()
    elif case == "partial_shape":
        w.s3_summary["sigma_a"] = None
        write_json(w.inp / "s3_out_summary.json", w.s3_summary)
        write_json(w.inp / "s3_out_judge.json", dict(sigma=dict(partial=dict(n=2, sigma_hat="0.001"))))
        w.write_canon()
    elif case == "stage":
        d = json.loads((w.inp / "figc_stage.json").read_text())
        d["stage"] = "1"
        write_json(w.inp / "figc_stage.json", d)
        w.mp.setattr(O, "STAGE_SHA256", sha256(w.inp / "figc_stage.json"))
        # 16-4's State refuses the shifted runs' job files outside stage 1's plan first; with stage 0's plan read,
        # the gate of 4-1's 4 refuses the stage itself
        plan = SUB.stage_plan
        w.mp.setattr(SUB, "stage_plan", lambda stage, ks: plan("0", ks))
    elif case == "open_dir":
        (w.root / "open").mkdir()
    elif case == "wrapper":
        w.mp.setenv(O.WRAPPER_ENV, "0" * 64)
    elif case == "dirty":
        w.git.clean = False
    elif case == "origin":
        w.git.in_origin = False
    elif case == "sacct":
        w.slurm_state["sacct_fail"] = True
        w.write_slurm()
    elif case == "canon":
        write_json(w.inp / "s3_out_summary.json", dict(w.s3_summary, extra=1))
    gate_refused(w, guard, why)
    if case == "open_dir":
        assert os.listdir(w.root / "open") == []


def test_2_g6_refuses_r_open(world, guard):
    w = world()
    w.ok("open")
    gate_refused(w, guard, "figc_bundle.json exists", record_there=True)


def test_2_self_check_reference_json_changed(world, guard, tmp_path):
    w = world()
    ref = json.loads((REPO / O.REF_REL).read_text())
    ref["results"]["S-A"]["sigma_A"] = 0.0017
    p = tmp_path / "ref.json"
    p.write_text(json.dumps(ref))
    w.mp.setattr(O, "REF_REL", str(p))
    gate_refused(w, guard, "its SHA-256 is not the one of spec 16-5 2-6")


def test_2_self_check_judge_wrong(world, guard):
    w = world()
    judge = O.judge

    def wrong(world_):
        r = judge(world_)
        r["comps"]["4|0929"]["word"] = "区別できない" if r["comps"]["4|0929"]["word"] != "区別できない" else "x"
        return r
    w.mp.setattr(O, "judge", wrong)
    gate_refused(w, guard, "self-check: judge differs from the reference values")


@pytest.mark.parametrize("sigma_a, partial, want", [(0.0016, None, (0.0016, "sigma_a")),
                                                    (None, dict(n=2, sigma_hat=0.0021, sigma_hat_steps=0.002),
                                                     (0.0021, "partial")),
                                                    (None, dict(n=2, sigma_hat=0.0004, sigma_hat_steps=0.002),
                                                     (0.0013, "partial")),
                                                    (None, None, (0.0013, "none"))])
def test_2_sigma_sources(world, sigma_a, partial, want):
    w = world(sigma_a=sigma_a, partial=partial)
    w.ok("open")
    b = w.bundle()
    assert (b["sigma_A"], b["sigma_source"]) == want
    assert b["tables"]["T2"]["sigma_source"] == want[1]


@pytest.mark.parametrize("sigma_a", [0.0016, None])
def test_2_judge_file_parsed_only_when_sigma_a_is_null(world, monkeypatch, sigma_a):
    w = world(sigma_a=sigma_a)
    seen = []
    loads = json.loads

    def watch(s, *a, **k):
        d = loads(s, *a, **k)
        if isinstance(d, dict) and d.get("schema") == "s3-judge/1":
            seen.append(1)
        return d
    monkeypatch.setattr(O.json, "loads", watch)
    w.ok("open")
    assert bool(seen) is (sigma_a is None)


def test_2_dry_run(world, guard):
    w = world(extra={"adapt|0929|211": ["failed"]})
    closed = w.closed_paths()
    before = tree_state(w.root)
    guard.opened.clear()
    code, out, err = w.run("open", dry=True)
    assert code == 0, out + err
    gates = [x for x in out.splitlines() if x.startswith("DRY_RUN gate")]
    assert len(gates) == 8 and all(x.endswith(": pass") for x in gates)
    assert "DRY_RUN: runs to read: counted 78, diverged 0, missing 0" in out
    paths = [p for f in w.final.values() for p in Path(f["job_dir"]).rglob("*")
             if p.is_file() and not L.is_open(p.relative_to(f["job_dir"]))]
    assert f"DRY_RUN: closed files {len(paths)}, {sum(p.stat().st_size for p in paths)} bytes in all" in out
    assert tree_state(w.root) == before and not set(guard.opened) & closed
    no_marks(out, err, extra=secrets(w))
    # a gate that fails: every gate is still reported, exit 2
    w.mp.setattr(O, "INPUTS_SHA256", "0" * 64)
    code, out, err = w.run("open", dry=True)
    assert code == 2 and "DRY_RUN gate 4 the fixed values: FAIL: figc_inputs.json is not the one" in out
    assert "DRY_RUN gate 7 sacct: pass" in out and tree_state(w.root) == before


@pytest.mark.parametrize("cmd", ["verify", "open-fix", "wandb"])
def test_2_dry_run_only_with_open(world, cmd):
    w = world()
    extra = ("--reason", "x") if cmd == "open-fix" else ()
    code, out, err = w.run(cmd, *extra, dry=True)
    assert code == 2 and f"DRY_RUN goes with open only, not with {cmd}" in err


def test_2_a_stopped_write_leaves_no_file_by_its_name(world, monkeypatch):
    w = world()
    fsync = os.fsync
    calls = []

    def stop(fd):
        calls.append(fd)
        if len(calls) == 3:  # figc_open.json's file and folder, then tables.md's file
            raise KeyboardInterrupt
        return fsync(fd)
    monkeypatch.setattr(os, "fsync", stop)
    with pytest.raises(KeyboardInterrupt):
        w.run("open")
    names = sorted(os.listdir(w.root / "open"))
    assert "tables.md" not in names and "figc_bundle.json" not in names and "figc_open.json" in names
    assert any(n.startswith(".tables.md.") and n.endswith(".tmp") for n in names)


@pytest.mark.parametrize("case", ["sha", "final", "eval_steps"])
def test_2_closed_record_checks(world, case):
    w = world()
    nm = "ramp|0975|419"
    rd = w.run_dir(nm)
    if case == "sha":
        p = rd / "sweep" / "summary.json"
        p.write_text(p.read_text() + " ")
        why = "2: a file's SHA-256"
    elif case == "final":
        p = w.closed / f"{w.final[nm]['run_id']}.json"
        d = json.loads(p.read_text())
        d["final_val_loss"] += 1e-9
        write_json(p, d)
        why = "4: final_val_loss is not the last eval row's"
    else:
        p = rd / "figc_evals.json"
        d = json.loads(p.read_text())
        d["eval_steps"] = d["eval_steps"][:-1]
        write_json(p, d)
        why = "3: the eval steps"
    code, out, err = w.run("open")
    assert code == 1 and why in err and w.final[nm]["run_id"] in err
    assert sorted(os.listdir(w.root / "open")) == ["figc_open.json"]


# ============================================================================ 3: once, resume and open-fix

def stopped_open(w):
    """An open that stopped at 4-3 (one closed file changed), then the file put back."""
    p = w.run_dir("q|0929|211") / "sweep" / "summary.json"
    text = p.read_text()
    p.write_text(text + " ")
    code, out, err = w.run("open")
    assert code == 1
    p.write_text(text)


def test_3_resume_same_commit(world):
    w = world()
    stopped_open(w)
    before = (w.root / "open" / "figc_open.json").read_bytes()
    out = w.ok("open")
    assert "continuing the open of 2026-12-08 15:00:00 EST" in out
    assert (w.root / "open" / "figc_open.json").read_bytes() == before
    assert (w.root / "open" / "figc_bundle.json").exists()


def test_3_resume_other_commit_refused(world):
    w = world()
    stopped_open(w)
    w.git.head = "b2" * 20
    code, out, err = w.run("open")
    assert code == 2 and "a fixed tool goes through open-fix" in err


def test_3_resume_moves_tables(world):
    w = world()
    stopped_open(w)
    (w.root / "open" / "tables.md").write_text("half\n")
    w.ok("open")
    assert (w.root / "open" / "tables.md.2026-12-08T200000Z").read_text() == "half\n"
    assert (w.root / "open" / "tables.md").read_text().startswith("# Figure C")


def test_3_bundle_there_or_open_without_record(world):
    w = world()
    w.ok("open")
    code, out, err = w.run("open")
    assert code == 2 and "figc_bundle.json exists" in err
    shutil.rmtree(w.root / "open")
    (w.root / "open").mkdir()
    code, out, err = w.run("open")
    assert code == 2 and "without figc_open.json" in err


def fix_line(w, n, reason, extra=""):
    w.git.notebook["notebook/2026-12-09.md"] = f"# 2026-12-09\n\n- `figc-open-fix {n}: {reason}`\n{extra}"


def test_3_open_fix(world):
    w = world()
    w.ok("open")
    originals = {p.name: p.read_bytes() for p in (w.root / "open").iterdir() if p.is_file()}
    w.git.head = "b2" * 20
    code, out, err = w.run("open-fix", "--reason", "the T3 note")
    assert code == 2 and "has 0 lines figc-open-fix 1" in err
    fix_line(w, 2, "the T3 note")
    code, out, err = w.run("open-fix", "--reason", "the T3 note")
    assert code == 2 and "has 0 lines figc-open-fix 1" in err
    fix_line(w, 1, "the T3 note")
    code, out, err = w.run("open-fix", "--reason", "another reason")
    assert code == 2 and "--reason is not the text" in err
    fix_line(w, 1, "the T3 note", extra="- figc-open-fix 1: the T3 note\n")
    code, out, err = w.run("open-fix", "--reason", "the T3 note")
    assert code == 2 and "has 2 lines" in err
    fix_line(w, 1, "the T3 note")
    out = w.ok("open-fix", "--reason", "the T3 note")
    f1 = w.root / "open" / "fix1"
    assert sorted(os.listdir(f1)) == ["figc_bundle.json", "figc_open_fix.json", "tables.md"]
    rec = json.loads((f1 / "figc_open_fix.json").read_text())
    assert rec["schema"] == "figc-open-fix/1" and rec["n"] == 1 and rec["previous_commit"] == "a1" * 20
    assert rec["tool_commit"] == "b2" * 20 and rec["changed_files"] == ["scripts/track3_figc_open.py"]
    assert rec["reason"] == "the T3 note" and rec["open_sha256"] == sha256(w.root / "open" / "figc_open.json")
    assert ["diff", "--name-only", f"{'a1' * 20}..{'b2' * 20}"] in w.git.calls
    assert (f1 / "figc_open_fix.json").stat().st_mode & 0o777 == 0o600
    w.git.head = "c3" * 20
    w.git.notebook["notebook/2026-12-10.md"] = "- figc-open-fix 2: a second fix\n"
    w.ok("open-fix", "--reason", "a second fix")
    rec2 = json.loads((w.root / "open" / "fix2" / "figc_open_fix.json").read_text())
    assert rec2["n"] == 2 and rec2["previous_commit"] == "b2" * 20 and rec2["tool_commit"] == "c3" * 20
    assert {p.name: p.read_bytes() for p in (w.root / "open").iterdir() if p.is_file()} == originals
    assert O.bundle_in_use(w.root) == w.root / "open" / "fix2" / "figc_bundle.json"
    # fix3 not finished: the bundle in use is not there, fix2's is not taken
    (w.root / "open" / "fix3").mkdir()
    assert O.bundle_in_use(w.root) is None


@pytest.mark.parametrize("change", ["invalid", "not_run"])
def test_3_changed_after_open(world, change):
    """4-7: run-mark --invalid on an attempt (its production started: the W&B list changes), or a row added to
    figc_not_run.jsonl (a run missing for another reason) after the values were opened."""
    w = world(extra={"adapt|0975|211": ["failed"]}, fate={"ramp|0929|211": "infra_twice"})
    stopped_open(w)
    if change == "invalid":
        w.edit_ledger("adapt|0975|211", 0, invalid=True, invalid_reason="run-mark --invalid")
    else:
        append_row(w.inp / "figc_not_run.jsonl", dict(schema="figc-not-run/1", made_utc="2026-12-08T21:00:00Z",
                                                      cond="ramp", level="0929", seed=211, shift=0,
                                                      unit="ramp-mu0929-s211", reason="removed_budget", evidence={}))
    code, out, err = w.run("open")
    assert code == 2 and "changed since the values were opened" in err
    assert sorted(os.listdir(w.root / "open")) == ["figc_open.json"]
    fix_line(w, 1, "x")
    code, out, err = w.run("open-fix", "--reason", "x")
    assert code == 2 and "changed since the values were opened" in err
    assert not (w.root / "open" / "fix1").exists()


# ============================================================================ 4: the judgement from files

class RefWorld(World):
    """A world of the reference values made into files (T, S_A, L and the classes of each run)."""

    def eval_loss(self, nm, s, steps, final):
        return final + 0.5 * (1 - s / steps) ** 2 + 0.01


def ref_files_world(tmp, mp, capsys, name):
    ref = REF["worlds"][name]
    rw = O.reference_world(REF, name)
    sa = {lv: {int(s): v for s, v in rw["S_A"][lv].items()} for lv in LEVELS}
    fate, Lf = {}, {}
    for k, v in ref["status"].items():
        if v == "complete":
            Lf[k] = ref["L"][k]
        elif v == "diverged":
            fate[k] = "diverged"
        elif v == "missing:infra_twice":
            fate[k] = "infra_twice"
        else:
            fate[k] = ("not_run", v.split(":", 1)[1])
    res = {None: "none", 2097152: "big4", 1048576: "big2"}
    big = {lv: (res[ref["big"][lv]["big_batch"]], ref["big"][lv]["M2"]) for lv in LEVELS}
    partial = None if ref["partial_sigma_hat"] is None else dict(n=2, sigma_hat=ref["partial_sigma_hat"],
                                                                 sigma_hat_steps=0.001)
    return RefWorld(tmp, mp, capsys, T=tuple(REF["common"]["T"][lv] for lv in LEVELS), S_A=sa, fate=fate, Lf=Lf,
                    big=big, sigma_a=ref["sigma_a"], partial=partial, eval_every=125,
                    nf={k: 40 for k, v in ref["status"].items() if v == "diverged"})


@pytest.mark.parametrize("name", sorted(REF["worlds"]))
def test_4_open_on_the_reference_worlds_from_files(tmp_path, monkeypatch, capsys, name):
    if name == "S-G":  # 0975's S_A of 500 gives b-bar above S3.B_MAX: S3.betas stands in above it, written and read
        betas = S3.betas
        monkeypatch.setattr(S3, "betas", lambda B: betas(min(B, S3.B_MAX)))
    w = ref_files_world(tmp_path, monkeypatch, capsys, name)
    code, out, err = w.run("open")
    assert code == 0, out[-3000:] + err
    b = w.bundle()
    n, bad = O.compare(O.judgement_part(b), REF["results"][name])
    assert bad == [] and n > 400
    rec = json.loads((w.root / "open" / "figc_open.json").read_text())
    st = REF["worlds"][name]["status"]
    assert len(rec["runs"]["counted"]) == sum(v == "complete" for v in st.values())
    assert len(rec["runs"]["diverged"]) == sum(v == "diverged" for v in st.values())
    assert sorted(m["reason"] for m in rec["runs"]["missing"]) == sorted(v.split(":", 1)[1] for v in st.values()
                                                                         if v.startswith("missing:"))


# ============================================================================ 7: the tables

def test_7_tables(world):
    w = world(extra={"adapt|0929|211": ["failed"]})
    rec = json.loads(w.ledger_of("adapt|0929|307").read_text())
    rec["finish_recovered"] = dict(commit="e" * 40, reason="job's finish step lost")
    write_json(w.ledger_of("adapt|0929|307"), rec)
    w.ok("open")
    b = w.bundle()
    t = b["tables"]
    assert [list(r)[:16] for r in t["T1"]["comps"]][0] == ["no", "label", "level", "n", "dbar", "thr", "word", "step",
                                                          "token", "side", "side_note", "opposite", "sd", "flag",
                                                          "notes", "descriptive_word"]
    assert len(t["T1"]["comps"]) == 22 and len(t["T1"]["level_summ"]) == 11 and len(t["T1"]["order"]) == 6
    assert [(r["no"], r["level"]) for r in t["T1"]["comps"]][:3] == [(1, "0929"), (1, "0975"), (2, "0929")]
    rec_rows = [r for r in t["T1"]["comps"] if r["recovered_seeds"]]
    assert {r["no"] for r in rec_rows} == {1, 2, 3, 4, 5, 8} and all(r["recovered_seeds"] == [307] for r in rec_rows
                                                                       if r["level"] == "0929")
    assert len(t["T2"]["seeds"]) == 12 and len(t["T2"]["levels"]) == 2
    assert [(r["cond"], r["level"], r["seed"], r["shift"]) for r in t["T3"]] == list(w.keys)
    r3 = {(r["cond"], r["level"], r["seed"]): r for r in t["T3"]}
    assert r3[("adapt", "0929", 307)]["recovered"] == "あり（spec 16-3 改め3）"
    assert b["runs"]["adapt-mu0929-s307"]["recovered"] is True and b["runs"]["adapt-mu0929-s211"]["recovered"] is False
    assert r3[("adapt", "0929", 211)]["n_probes"] == 0 and r3[("adapt", "0929", 211)]["probe_tokens"] == 0
    assert r3[("ramp", "0975", 211)]["steps_minus_target"] == len(ramp_batches(RAMP_T0["0975"], T_S)) - 16
    assert r3[("bbar", "0975", 307)]["batch"] == {k: v for k, v in F.bbar_values(T_S, 17).items()
                                                  if k in ("b_lo", "b_hi", "n_hi")}
    assert r3[("x1", "0929", 211)]["ratio"] == 20 / HP.hparams(F.setting_s2("0929", "1000"), 524288).ref_steps
    assert len(t["T4"]) == 6 and t["T4"][0]["n_T0"] == w.ks["0929"][809]["n_T"]
    assert t["T4"][0]["overlap"] == max(0, w.ks["0929"][809]["n_T"] - w.ks["0929"][809]["k"])
    # T5: the describe tool's run_time and run_time8 on the same input; counted runs only
    k8 = D.eight_consts()
    r5 = {(r["cond"], r["level"], r["seed"]): r for r in t["T5"]}
    for cond, role in (("adapt", "adapt_up"), ("ramp", "simple"), ("bbar", "simple"), ("replay", "simple")):
        nm = f"{cond}|0929|419"
        led = json.loads(w.ledger_of(nm).read_text())
        rows = jsonl(w.run_dir(nm) / "sweep" / "s3_steps.jsonl")
        x = dict(T=T_S, train_steps=led["steps_done"], rows=rows, problems=[], marks=[], files={},
                 n_probes_ledger=0 if cond == "adapt" else None, dn=None)
        t81 = D.run_time(role, x)
        t8 = D.run_time8(role, x, t81, k8)
        got = r5[(cond, "0929", 419)]
        assert (got["time_1gpu_s"], got["probe_part_s"], got["time_8gpu_lo_s"], got["time_8gpu_hi_s"]) == \
            (t81["T_run_s"], t81["probe_s"], t8["lo_s"], t8["hi_s"])
        assert got["clock_s"] == rows[-1]["clock_s"]
        assert got["gpu_seconds"] == w.slurm_state["sacct"][led["job_id"]][0]
    got = r5[("q", "0975", 211)]
    assert got["time_1gpu_s"] == 16 * D.t_of(131072)[0] and got["time_8gpu_lo_s"] == 16 * D.t8_of(131072, k8)[0]
    # T6: the exp of the made-up summary's values
    t6 = {r["level"]: r for r in t["T6"]["rows"]}
    assert t6["0929"]["fixed"][0]["K_star"] == math.exp(LN_MARK["kstar"])
    assert t6["0929"]["adapt_up"]["steps_star"] == math.exp(LN_MARK["steps"])
    assert t6["0975"]["adapt_up"]["T_star"] == math.exp(LN_MARK["T"] - 1)
    assert t6["0929"]["naganuma"] == math.exp(LN_MARK["steps"]) / math.exp(LN_MARK["kstar"])
    assert [f["batch"] for f in t6["0929"]["fixed"]] == [131072, 524288, 2097152]
    md = (w.root / "open" / "tables.md").read_text()
    heads = [x for x in md.splitlines() if x.startswith("## ")]
    assert heads == ["## T1 判定の表", "## T2 seedと水準の表", "## T3 runごとの表", "## T4 ずらしの組の表",
                     "## T5 時間の表（判定に使わない。決定6-3）", "## T6 段階3の値（1本、seedなし）", "## 注"]
    assert "| 比べ | 水準 | 組の数n' | d̄ | 閾値 | 語 | stepの観点 | tokenの観点 | 側 | 側の注 | 反対の側の組の数 | " \
           "d(s)の標本の標準偏差 | 揺れの印 | 発散と欠けの注 | 記述の語 | 記録を書き直したrunを含む組のseed |" in md
    assert "wandb_status: \"deferred\"" in md and "（spec 16-5 10節）" in md


def test_7_time_only_for_counted_runs(world):
    w = world(fate={"bbar|0929|211": "diverged", "x1|0975|211": ("not_run", "x1_over_kmax")},
              nf={"bbar|0929|211": 6})
    w.ok("open")
    r5 = {(r["cond"], r["level"], r["seed"]): r for r in w.bundle()["tables"]["T5"]}
    for k in (("bbar", "0929", 211), ("x1", "0975", 211)):
        assert all(r5[k][f] is None for f in ("time_1gpu_s", "time_8gpu_lo_s", "clock_s", "gpu_seconds"))
    assert r5[("x1", "0975", 211)]["class"] == "missing（x1_over_kmax）" and r5[("bbar", "0929", 211)]["class"] == \
        "diverged"
    assert r5[("bbar", "0975", 211)]["time_1gpu_s"] is not None


# ============================================================================ 8: W&B

class FakeWandb:
    def __init__(self, fail_at=None):
        self.received = {}  # id -> [rows]
        self.inits, self.finished = [], []
        self.fail_at = fail_at
        self.module = types.ModuleType("wandb")
        self.module.init = self.init

    def init(self, **kw):
        self.inits.append(kw)
        store = self

        class Summary(dict):
            pass

        class Run:
            def __init__(self):
                self.id = kw["id"]
                rows = store.received.setdefault(self.id, [])
                self.step = rows[-1][0] + 1 if rows else 0
                self.summary = Summary()
                self.url = f"https://wandb.test/{self.id}"

            def log(self, d, step):
                if store.fail_at is not None and store.fail_at == (self.id, step):
                    store.fail_at = None
                    raise ConnectionError("made up")
                assert step >= self.step
                store.received[self.id].append((step, d))
                self.step = step + 1

            def finish(self):
                store.finished.append((self.id, dict(self.summary)))
        return Run()


@pytest.fixture
def fake_wandb(monkeypatch):
    def make(**kw):
        f = FakeWandb(**kw)
        monkeypatch.setitem(sys.modules, "wandb", f.module)
        return f
    return make


def test_8_wandb(world, fake_wandb):
    w = world(extra={"adapt|0929|211": ["failed", "failed_short", "invalid"]},
              fate={"bbar|0975|503": "diverged"}, nf={"bbar|0975|503": 6})
    fw = fake_wandb()
    code, out, err = w.run("wandb")
    assert code == 2 and "the bundle in use is not there" in err
    w.ok("open")
    ledgers = {p.name: sha256(p) for p in w.ledger.glob("*.json")}
    for name in ("WANDB_MODE", "WANDB_DISABLED"):
        w.mp.setenv(name, "online")
        code, out, err = w.run("wandb")
        assert code == 2 and f"{name} is set" in err
        w.mp.delenv(name)
    out = w.ok("wandb", "--limit", "1")
    assert len(fw.inits) == 1
    out = w.ok("wandb")
    b = w.bundle()
    sent = [kw["id"] for kw in fw.inits]
    want = [e["run_id"] for e in b["wandb_runs"]]
    assert sent == want and len(want) == 78 + 1  # the counted, the diverged bbar, one partial production attempt
    assert w.att["adapt|0929|211"][0] in sent and w.att["adapt|0929|211"][1] not in sent
    assert w.att["adapt|0929|211"][2] not in sent
    for kw in fw.inits:
        assert kw["mode"] == "online" and kw["entity"] == "hasegawa01-allegheny-college" and \
            kw["project"] == "soap-cbs" and kw["group"] == "exp03-step8-figc" and kw["name"] == kw["id"]
        assert kw["resume"] == "allow" and kw["dir"] == str(w.tmp / "wandb")
        led = json.loads((w.ledger / f"{kw['id']}.json").read_text())
        assert kw["job_type"] == led["role"] and list(kw["config"]) == list(O.WANDB_CONFIG)
        text = json.dumps(kw["config"])
        assert init_hash(led["seed"]) not in text and all(s not in text for s in secrets(w))
    # history: one log a step, in step order; stage 3 merged, stage 2 evals only
    a = w.final["adapt|0975|307"]["run_id"]
    rows = fw.received[a]
    assert [s for s, _ in rows] == list(range(18))
    assert rows[0][1].keys() == {"B_actual", "read", "val_loss", "tokens", "train_time_s"}
    assert rows[1][1].keys() == {"B_actual", "read"} and rows[-1][1].keys() == {"val_loss", "tokens", "train_time_s"}
    q = w.final["q|0929|211"]["run_id"]
    assert [s for s, _ in fw.received[q]] == [0, 4, 8, 12, 16, 20] and \
        all(d.keys() == {"val_loss", "tokens", "train_time_s"} for _, d in fw.received[q])
    fin = dict(fw.finished)
    assert fin[q] == dict(final_val_loss=b["runs"]["q-mu0929-s211"]["final_val_loss"], status="complete",
                          steps_done=20, tokens_read=20 * 131072)
    part = w.att["adapt|0929|211"][0]
    assert fin[part] == dict(status="failed", failure_reason="copy_exit", steps_done=3, tokens_read=3 * 131072)
    sent_rows = jsonl(w.root / "open" / "wandb_sent.jsonl")
    assert [r["run_id"] for r in sent_rows] == want and all(r["status"] == "ok" and r["schema"] ==
                                                            "figc-wandb-sent/1" for r in sent_rows)
    assert {p.name: sha256(p) for p in w.ledger.glob("*.json")} == ledgers
    # sent once: nothing more
    n = len(fw.inits)
    w.ok("wandb")
    assert len(fw.inits) == n


def test_8_wandb_resend_after_a_failure(world, fake_wandb):
    w = world()
    w.ok("open")
    a = w.final["adapt|0929|307"]["run_id"]
    fw = fake_wandb(fail_at=(a, 9))
    code, out, err = w.run("wandb")
    assert code == 1 and f"wandb: {a} failed (ConnectionError)" in out
    rows = jsonl(w.root / "open" / "wandb_sent.jsonl")
    assert rows[-1]["run_id"] == a and rows[-1]["status"] == "failed" and rows[-1]["error"] == "ConnectionError"
    assert [s for s, _ in fw.received[a]] == list(range(9))
    w.ok("wandb")
    assert [s for s, _ in fw.received[a]] == list(range(SA_S["0929"][307] + 1))  # 9 .. S_A only the second time
    ok = jsonl(w.root / "open" / "wandb_sent.jsonl")
    assert [r for r in ok if r["run_id"] == a][-1]["first_step"] == 9


def test_8_wandb_uses_the_last_fix(world, fake_wandb):
    w = world()
    w.ok("open")
    w.git.head = "b2" * 20
    fix_line(w, 1, "x")
    w.ok("open-fix", "--reason", "x")
    (w.root / "open" / "fix2").mkdir()
    fake_wandb()
    code, out, err = w.run("wandb")
    assert code == 2 and "the bundle in use is not there" in err


# ============================================================================ 9: no torch; the wrapper

def test_9_no_torch_no_wandb_no_matplotlib():
    code = ("import sys; sys.path.insert(0, 'scripts'); import track3_figc_open as O; O.self_check(); "
            "print(sorted(m for m in ('torch', 'wandb', 'matplotlib') if m in sys.modules))")
    res = subprocess.run([sys.executable, "-B", "-c", code], cwd=REPO, capture_output=True, text=True)
    assert res.returncode == 0 and res.stdout.strip() == "[]", res.stderr


class Tree:
    """$HOME/soap-cbs-figctools as a git clone with this repository's scripts, the wrapper (its block rewritten for
    this $PROJECT), todo14.md, the reference values and the canonical record; $PROJECT with envs/soap/bin/python (a
    stand-in that runs this Python), the shards and Figure C's records of a small world."""

    def __init__(self, tmp, mp, capsys):
        self.tmp, self.home, self.project = tmp, tmp / "home", tmp / "project"
        self.repo = self.home / "soap-cbs-figctools"
        shutil.copytree(REPO / "scripts", self.repo / "scripts", ignore=shutil.ignore_patterns("__pycache__"))
        for rel in (WRAPPER_REL, O.TODO14_REL, O.REF_REL, O.CANON_REL):
            (self.repo / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(REPO / rel, self.repo / rel)
        lines = (self.repo / WRAPPER_REL).read_text().splitlines(keepends=True)
        i = lines.index(WRAPPER_BLOCK[0] + "\n")
        lines[i + 2] = f"ANVIL_PROJECT={self.project}\n"
        (self.repo / WRAPPER_REL).write_text("".join(lines))
        envbin = self.project / "envs" / "soap" / "bin"
        envbin.mkdir(parents=True)
        (envbin / "python").write_text(f"#!/bin/sh\nexec {sys.executable} \"$@\"\n")
        (envbin / "python").chmod(0o755)
        (self.repo / ".gitignore").write_text("__pycache__/\n")
        subprocess.run(["git", "init", "-q", str(self.repo)], check=True)
        self.commit("tools")
        subprocess.run(["git", "-C", str(self.repo), "update-ref", "refs/remotes/origin/main", "HEAD"], check=True)
        self.w = World(tmp, mp, capsys, base=self.project)

    def commit(self, msg):
        git = ["git", "-C", str(self.repo), "-c", "user.name=t", "-c", "user.email=t@t"]
        subprocess.run(git + ["add", "-A"], check=True)
        subprocess.run(git + ["commit", "-q", "-m", msg], check=True)

    def wrap(self, *args, dry=False, cwd=None, **kw):
        env = {k: v for k, v in os.environ.items() if not k.startswith(("DRY_RUN", "FIGC_", "WANDB_", "PYTHONPATH",
                                                                        "FAKE_"))}
        env.update(PROJECT=str(self.project), USER="u", HOME=str(self.home), PATH=f"{self.w.bin}:{os.environ['PATH']}",
                   FAKE_SLURM=str(self.w.slurm_path), FAKE_SCONTROL="ClusterName             = anvil",
                   TZ="America/New_York")
        if dry:
            env["DRY_RUN"] = "1"
        env.update(kw)
        env = {k: v for k, v in env.items() if v is not None}
        return subprocess.run(["/bin/bash", str(self.repo / WRAPPER_REL), *args], capture_output=True, text=True,
                              env=env, cwd=cwd or self.repo, timeout=300)


def test_9_the_wrapper_runs_verify(tmp_path, monkeypatch, capsys):
    t = Tree(tmp_path, monkeypatch, capsys)
    res = t.wrap("verify")
    assert res.returncode == 0, res.stdout + res.stderr
    assert res.stdout.splitlines()[0].startswith("figc open wrapper: cluster anvil, tree $HOME/soap-cbs-figctools "
                                                 "clean at HEAD")
    assert "verify: PASS" in res.stdout
    no_marks(res.stdout, res.stderr, extra=secrets(t.w))


def test_9_the_wrapper_dry_run(tmp_path, monkeypatch, capsys):
    t = Tree(tmp_path, monkeypatch, capsys)
    before = tree_state(t.w.root)
    res = t.wrap("open", dry=True)
    # the inputs' SHA-256 are not the constants of 2-6 here: gate 4 fails, every gate is reported, nothing written
    assert res.returncode == 2, res.stdout + res.stderr
    assert "DRY_RUN gate 4 the fixed values: FAIL: figc_inputs.json is not the one" in res.stdout
    assert "DRY_RUN gate 5 self-check: pass" in res.stdout and "DRY_RUN: nothing was written" in res.stdout
    assert tree_state(t.w.root) == before


@pytest.mark.parametrize("args, env, err", [
    (("verify",), dict(DRY_RUN="1"), "DRY_RUN goes with open only, not with verify"),
    (("open-fix", "--reason", "x"), dict(DRY_RUN="1"), "DRY_RUN goes with open only, not with open-fix"),
    (("wandb",), dict(DRY_RUN="1"), "DRY_RUN goes with open only, not with wandb"),
    (("open", "--now", "2026-12-08T20:00:00Z"), {}, "the argument --now is not given by hand"),
    (("verify", "--root", "/x"), {}, "the argument --root is not taken"),
    (("open-fix",), {}, "open-fix needs --reason TEXT"),
    (("wandb", "--limit", "0"), {}, "--limit needs a positive whole number"),
    (("verify", "--limit", "1"), {}, "--limit goes with wandb only"),
    (("wandb",), dict(WANDB_MODE="offline"), "this shell has WANDB_MODE"),
    (("wandb",), dict(WANDB_DISABLED="true"), "this shell has WANDB_DISABLED"),
    (("launch",), {}, "unknown command 'launch'"),
    (("verify",), dict(FAKE_SCONTROL="ClusterName             = bridges2"), "ClusterName is 'bridges2'"),
    (("verify",), dict(PROJECT="/elsewhere"), "PROJECT is '/elsewhere'")])
def test_9_wrapper_refusals(tmp_path, monkeypatch, capsys, args, env, err):
    t = Tree(tmp_path, monkeypatch, capsys)
    before = tree_state(t.w.root)
    res = t.wrap(*args, **env)
    assert res.returncode == 2 and err in res.stderr, res.stderr
    assert tree_state(t.w.root) == before


@pytest.mark.parametrize("case, err", [("dirty", "not clean"), ("origin", "not in origin/main"),
                                       ("cwd", "not the root of")])
def test_9_wrapper_clone_refusals(tmp_path, monkeypatch, capsys, case, err):
    t = Tree(tmp_path, monkeypatch, capsys)
    cwd = None
    if case == "dirty":
        (t.repo / "stray.txt").write_text("x")
    elif case == "origin":
        (t.repo / "new.txt").write_text("x")
        t.commit("not merged")
    else:
        cwd = t.repo / "scripts"
    res = t.wrap("verify", cwd=cwd)
    assert res.returncode == 2 and err in res.stderr


def test_9_tool_refuses_without_the_wrapper(tmp_path, monkeypatch, capsys):
    t = Tree(tmp_path, monkeypatch, capsys)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("FIGC_", "PYTHONPATH"))}
    env.update(PATH=f"{t.w.bin}:{os.environ['PATH']}", FAKE_SLURM=str(t.w.slurm_path), USER="u")
    res = subprocess.run([sys.executable, "-B", "scripts/track3_figc_open.py", "verify", "--root", str(t.w.root),
                          "--ledger-dir", str(t.w.ledger), "--data", str(t.w.data)], cwd=t.repo, capture_output=True,
                         text=True, env=env)
    assert res.returncode == 2 and "runs only from" in res.stderr


def test_9_the_wrappers_block():
    lines = (REPO / WRAPPER_REL).read_text().splitlines()
    i, j = lines.index(WRAPPER_BLOCK[0]), lines.index(WRAPPER_BLOCK[1])
    assert lines[i + 2:j] == ["ANVIL_PROJECT=/anvil/projects/x-cis261753", "WANT_CLUSTER=anvil",
                              "WANT_TREE=soap-cbs-figctools"]
    assert subprocess.run(["/bin/bash", "-n", str(REPO / WRAPPER_REL)]).returncode == 0



def small_sa(lv=None, seed=None, value=None):
    sa = {l: dict(x) for l, x in SA_S.items()}
    if lv is not None:
        sa[lv][seed] = value
    return sa


def test_1_v2_ramp_c_star(world):
    w = world()
    w.edit_job("ramp|0975|211", "submission", c_star=999)
    verify_fails(w, "V2", "ramp|0975|211")
