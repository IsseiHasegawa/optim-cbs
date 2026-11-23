#!/usr/bin/env python3
"""Made-up snapshot folders (spec 11-4d-2a appendix A.1, appendix B.1) for the comparison of
scripts/track3_muonh_s3_judge.py with the reference implementation (sec. 15, A.3). Review AI (観点3).

Every value here is made up (Track 3's scale: losses near 3.28, K and T of their order); no stage-2 or stage-3 value,
theta or estimate is read. Each case is <out>/<name>/ with
    input/ledger/<run_id>.json, input/check/<run_id>.s2_check.json, input/s3_submissions.jsonl,
    input/s3_inputs.json, input/inputs_files/<n>_<name>, manifest.json                       (A.1)
    fake_repo/experiments/exp03_track3_baseline/results/todo9_s2_plan_20261101T1354.json     (B.1: made up)
    fake_repo/experiments/exp03_track3_baseline/results/todo9_s3_base_batches.json           (B.1: the real bytes)
and <out>/index.json lists the cases, the SHA-256 of each fake stage-2 plan (run(..., s2_plan_sha256)) and the
expectations decided by hand from the design of each case (outcome, word, U' side, D null, main conclusion, ...).
Cases of kind "stop" are made to be refused (B.5): both tools must stop on them; they are not compared.

    python -B make_judge_cases.py --repo <repo root> --out <new folder>
        [--scripts <repo>/scripts] [--base-json <the 4-point JSON, default under --repo>]
"""
import argparse
import hashlib
import json
import math
import sys
from fractions import Fraction
from pathlib import Path

GROUP = "exp03-step5-muonh-s3"
ANVIL = "/anvil/projects/x-cis261753"
LEDGER_DIR = f"{ANVIL}/ledger/runs"
RUNS_DIR = f"{ANVIL}/runs/exp03"
S2_REL = "experiments/exp03_track3_baseline/results/todo9_s2_plan_20261101T1354.json"
BASE_REL = "experiments/exp03_track3_baseline/results/todo9_s3_base_batches.json"
BASE_SHA = "aa42a10fab0d7949e4792e90511ed78ab3ece7b266baac1ef71e418d47745e1a"
SNAPSHOT_UTC = "2026-12-01 06:10:00 UTC"
ADDED_UTC = "2026-11-20 14:00:00 UTC"
END = "2026-11-28T09:00:00-05:00"
AFTER = "2026-12-01T03:00:00-05:00"  # after t*
B1, T_FIRST, T_UNIT, T_MAX = 524288, 1_703_936_000, 13_107_200, 5_439_488_000
LEVELS, MAIN = ("0950", "0929", "0975"), ("0929", "0975")
MAIN_BATCHES = (131072, 262144, 524288, 1048576, 2097152)
BASE_BATCHES = (131072, 262144, 524288, 1048576)
TARGET = 3.28
KMAX = {131072: 69000, 262144: 34500, 524288: 17250, 1048576: 8625, 2097152: 4312}  # made up
# made-up K* of the fixed curves (inside the first ten's K pairs of the main levels)
KSTAR = {"0929": {131072: 12400.0, 262144: 6250.0, 524288: 3320.0, 1048576: 1800.0, 2097152: 1100.0},
         "0975": {131072: 12200.0, 262144: 6200.0, 524288: 3330.0, 1048576: 1850.0, 2097152: 1150.0},
         "0950": {131072: 12000.0, 262144: 6400.0, 524288: 3350.0, 1048576: 1850.0}}
BETA_B = {131072: -0.15, 262144: -0.145, 524288: -0.155, 1048576: -0.15, 2097152: -0.16}
# W0: (D, b-bar in 1x) of the nine configurations
W0 = {("adapt_up", "0929"): (-0.08, 0.80), ("adapt_up", "0975"): (-0.08, 0.85), ("adapt_up", "0950"): (-0.08, 0.80),
      ("adapt_s1", "0929"): (-0.08, 0.70), ("adapt_s1", "0975"): (0.0, 0.75), ("adapt_s1", "0950"): (0.08, 0.70),
      ("simple", "0929"): (0.08, 1.30), ("simple", "0975"): (-0.08, 0.60), ("simple", "0950"): (0.0, 1.20)}
W0_WORD = {"adapt_up_mu0929": "支持", "adapt_up_mu0975": "支持", "adapt_up_mu0950": "内側",
           "adapt_s1_mu0929": "支持", "adapt_s1_mu0975": "決まらない", "adapt_s1_mu0950": "否定",
           "simple_mu0929": "外側", "simple_mu0975": "内側", "simple_mu0950": "区間が0をまたぐ"}
REP = {"0929": (0.0009, 0.004), "0975": (-0.0006, -0.003), "0950": (0.0004, 0.002)}  # (dL, d ln steps) of the pairs
ENV_D = (0.0012, -0.0007, 0.0004, 0.0009, -0.0011, 0.0003, -0.0002, 0.0006, -0.0004, 0.0)  # L_A - L_B2, made up
OUT, NOT_DONE = "出た", "行えなかった"
SUPPORTED, NOT_SUPPORTED, NOT_IN_TIME = "RQ3（主）は支持された", "支持されなかった", "2026-12-05までに行えなかった"


def sha(b):
    return hashlib.sha256(b).hexdigest()


def round25(x):
    q = Fraction(x) / 25
    f = math.floor(q)
    return max(25, 25 * (f + (1 if q - f > Fraction(1, 2) else 0)))


def jdump(obj):
    return (json.dumps(obj, ensure_ascii=False, indent=1) + "\n").encode()


def curve_k(kstar, b1x):
    """K of the made-up curve at b (1x units): A + C/b between the K* nodes, the end pieces beyond the ends."""
    pts = sorted((b / B1, k) for b, k in kstar.items())
    i = 0
    while i < len(pts) - 2 and b1x > pts[i + 1][0]:
        i += 1
    (b1, k1), (b2, k2) = pts[i], pts[i + 1]
    a = (b2 * k2 - b1 * k1) / (b2 - b1)
    c = b1 * b2 * (k1 - k2) / (b2 - b1)
    return a + c / b1x


class Case:
    def __init__(self, name, desc, kind="compare"):
        self.name, self.desc, self.kind = name, desc, kind
        self.recs, self.subs = {}, []
        self.kmax = dict(KMAX)
        self.rechecks = {"muonh_up": dict(passed=True), "s1_d0": dict(passed=True)}
        self.env_shift = 0.0
        self.s2_extra, self.s2_drop = [], []
        self.input_added = {}
        self.no_offset = None
        self.after_write = []
        self.expect = dict(configs={k: dict(outcome=OUT, word=w) for k, w in W0_WORD.items()},
                           main_conclusion=SUPPORTED, env=dict(verdict="合", n_pairs=18), sigma="present",
                           fixed={}, D_null=[], u_prime={})
        self.jobs = {}
        self.next_job = 6_100_000

    # ------------------------------------------------------------------ runs
    def job(self, key):
        if key not in self.jobs:
            self.next_job += 7
            self.jobs[key] = self.next_job
        return self.jobs[key]

    def add(self, rec):
        if rec["run_id"] in self.recs:
            raise SystemExit(f"{self.name}: {rec['run_id']} twice")
        self.recs[rec["run_id"]] = rec
        return rec

    def fixed(self, level, b, k, loss, job, end=END, diverged=False, check_exit=0, verdict="pass", invalid=False,
              start=None):
        label = f"fixed_mu{level}_B{b}_K{k}"
        rid = f"{GROUP}_{label}_j{job}"
        full = float(loss)
        log = round(full, 5)
        if abs(full - log) > 4.9e-6:
            full = log + math.copysign(4.0e-6, full - log)
        run_dir = f"{RUNS_DIR}/exp03-todo9-s3-fixed-mu{level}-a_j{job}/{label}"
        rec = dict(run_id=rid, run_label=label, job_id=str(job), job_name=f"exp03-todo9-s3-fixed-mu{level}-a",
                   role="step5_muonh_s3_fixed", role_name="fixed", method="fixed", level=level,
                   config=f"fixed_mu{level}", experiment="exp03", todo="todo9", stage="s3", wandb_group=GROUP,
                   cluster="anvil", plan_version=None, plan_file_version=1, retry_of=None, calibration_run=None,
                   stage3_copy=False, tokens=None, batch_tokens=b, train_steps=k, setting="made-up",
                   status="failed" if diverged else "complete", status_detail="diverged" if diverged else "complete",
                   status_note="val_loss nan at step 900" if diverged else None, diverged=diverged,
                   start_time=start or "2026-11-27T21:00:00-05:00", end_time=end,
                   final_val_loss=None if diverged else log, final_val_loss_full=None if diverged else full,
                   check_exit=None if diverged else check_exit,
                   check_path=None if diverged else f"{run_dir}/s2_check.json",
                   blind_exit=None if diverged else 0, blind_path=None if diverged else f"{run_dir}/blind_check.json",
                   work_dir=run_dir, closed_sha256=None)
        if invalid:
            rec.update(invalid=True, invalid_reason="made-up: s2_check failed", invalidated_at=END)
        rec["_verdict"] = verdict
        return self.add(rec)

    def copy(self, role, level, t, steps, loss, job, plan_version=1, end=END, diverged=False, last_eval=None,
             start=None):
        label = f"{role}_mu{level}_T{t}"
        rid = f"{GROUP}_{label}_j{job}"
        summ = dict(finished=not diverged, last_eval_tokens=t if last_eval is None else last_eval, train_steps=steps,
                    final_val_loss=None if diverged else float(loss), tokens=t, val_loss_all_finite=not diverged)
        rec = dict(run_id=rid, run_label=label, job_id=str(job), job_name="exp03-todo9-s3-b07",
                   role=f"step5_muonh_s3_{role}", role_name=role, method=role, level=level,
                   config=f"{role}_mu{level}", experiment="exp03", todo="todo9", stage="s3", wandb_group=GROUP,
                   cluster="anvil", plan_version=plan_version if role in ("adapt_up", "adapt_s1", "rep_up") else None,
                   plan_file_version=plan_version, retry_of=None, calibration_run=None, stage3_copy=True, tokens=t,
                   batch_tokens=None, train_steps=None, status="failed" if diverged else "complete",
                   status_detail="diverged" if diverged else "complete",
                   status_note="a val loss is NaN or Inf" if diverged else None, diverged=diverged,
                   start_time=start or "2026-11-27T20:00:00-05:00", end_time=end,
                   final_val_loss=None if diverged else float(loss),
                   open_fields={"summary.json": summ, "hparams.json": dict(start_batch=131072)},
                   work_dir=f"{RUNS_DIR}/exp03-todo9-s3-b07_j{job}/{label}", closed_sha256=None)
        return self.add(rec)

    def drop(self, label):
        for rid in [r for r, rec in self.recs.items() if rec["run_label"] == label]:
            del self.recs[rid]

    def get(self, label):
        got = [rec for rec in self.recs.values() if rec["run_label"] == label]
        if len(got) != 1:
            raise SystemExit(f"{self.name}: {len(got)} runs of {label}")
        return got[0]

    # ------------------------------------------------------------------ the made-up world
    def fixed_level(self, level, kstar=None, skip=(), jobs=None):
        """The fixed runs of a level on the made-up curve: main levels the first ten (two jobs), base level two per
        batch (two jobs)."""
        ks = {**KSTAR[level], **(kstar or {})}
        if level in MAIN:
            ja, jb = jobs or (self.job(f"fixed-{level}-a"), self.job(f"fixed-{level}-b"))
            for n, (b, k) in enumerate(FIRST_TEN[level]):
                if (b, k) in skip:
                    continue
                self.fixed(level, b, k, TARGET + BETA_B[b] * (math.log(k) - math.log(ks[b])), ja if n < 5 else jb)
        else:
            ja, jb = jobs or (self.job("fixed-0950-1"), self.job("fixed-0950-2"))
            for b in BASE_BATCHES:
                for j, f in ((ja, -0.07), (jb, 0.09)):
                    k = base_k(b, f)
                    if (b, k) in skip:
                        continue
                    self.fixed(level, b, k, TARGET + BETA_B[b] * (math.log(k) - math.log(ks[b])), j)

    def config(self, role, level, d, bbar, kstar=None, beta=-0.15, gamma=0.03, plan_version=1, t2=None):
        """Two runs of a configuration around T* = K(b-bar) e^D b-bar 524,288 (D on the made-up curve)."""
        ks = {**KSTAR[level], **(kstar or {})}
        s_star = curve_k(ks, bbar) * math.exp(d)
        t_star = s_star * bbar * B1
        if t2 is None:
            t2 = (math.ceil(t_star * 1.06 / T_UNIT) if t_star > T_FIRST else math.floor(t_star * 0.94 / T_UNIT)) * T_UNIT
        for n, t in enumerate((T_FIRST, t2)):
            steps = round(t / (bbar * B1 * (t / t_star) ** gamma))
            self.copy(role, level, t, steps, TARGET + beta * (math.log(t) - math.log(t_star)),
                      self.job(f"{role}-{level}-{n}"), plan_version=plan_version)
        return t_star, s_star

    def reps(self, levels=LEVELS, plan_version=1):
        """The repeats (rep_up at T_FIRST) of the levels whose adapt_up has a finished run at T_FIRST."""
        for level in levels:
            got = [r for r in self.recs.values() if r["run_label"] == f"adapt_up_mu{level}_T{T_FIRST}" and
                   not r["diverged"] and r["plan_version"] == plan_version]
            if len(got) != 1:
                continue
            a = got[0]
            dl, ds = REP[level]
            st = a["open_fields"]["summary.json"]["train_steps"]
            self.copy("rep_up", level, T_FIRST, round(st * math.exp(ds)), a["final_val_loss"] + dl,
                      self.job(f"rep-{level}"), plan_version=plan_version)

    def world(self, skip_configs=(), skip_fixed=()):
        for level in LEVELS:
            if level not in skip_fixed:
                self.fixed_level(level)
        for (role, level), (d, bbar) in W0.items():
            if (role, level) not in skip_configs:
                self.config(role, level, d, bbar)
        return self

    def set_word(self, key, outcome, word=None, u_prime=None, d_null=False):
        self.expect["configs"][key] = dict(outcome=outcome, word=word)
        if u_prime is not None:
            self.expect["u_prime"][key] = u_prime
        if d_null:
            self.expect["D_null"].append(key)

    # ------------------------------------------------------------------ writing (A.1, B.1)
    def s2_plan(self):
        levels = []
        for level in LEVELS:
            pts, rows, jn = [], [], 3_000_000 + 1000 * LEVELS.index(level)
            first = FIRST_TEN.get(level) or tuple((b, base_k(b, -0.07)) for b in BASE_BATCHES) + ((2097152, 1000),)
            for n, (b, k) in enumerate(first):
                jn += 1
                lab = f"fixed_mu{level}_B{b}_K{k}"
                got = [r for r in self.recs.values() if r["run_label"] == lab and r["final_val_loss_full"] is not None]
                la = got[0]["final_val_loss_full"] if got else TARGET + BETA_B[b] * (
                    math.log(k) - math.log(dict(KSTAR[level]).get(b, 1000.0)))
                if (level, b, k) in self.s2_drop:
                    continue
                p = dict(run_id=f"exp03-step5-muonh-s2_mu{level}_B{b}_K{k}_j{jn}", K=k, batch_tokens=b,
                         L=la - ENV_D[n % len(ENV_D)] - self.env_shift, job=str(jn))
                pts.append(p)
                if (level, b, k) in self.s2_extra:
                    pts.append(dict(p, run_id=p["run_id"].replace(f"_j{jn}", f"_j{jn + 500}"), job=str(jn + 500)))
            for b in MAIN_BATCHES:
                kf = next((k for bb, k in first if bb == b), 1000)
                if level in MAIN:  # read_s2_plan: 3250 at 1x, then each row's runs by job = the first ten
                    runs = [dict(K=k, job=str(3_000_000 + 1000 * LEVELS.index(level) + 1 + n))
                            for n, (bb, k) in enumerate(FIRST_TEN[level]) if bb == b and not (b == B1 and k == 3250)]
                else:
                    runs = [dict(K=kf, job=str(3_000_000 + 1 + MAIN_BATCHES.index(b)))]
                rows.append(dict(batch_tokens=b, b=str(Fraction(b, B1)), setting=L.fixed_setting(level, b),
                                 mult=L.MULT_OF[level], k_first=kf, runs=runs, state="identified"))
            sel = next(p["run_id"] for p in pts if p["batch_tokens"] == B1 and p["K"] == 3250) \
                if level in MAIN else f"exp03-step5-muonh-s2_mu0950_B524288_K3250_j{jn + 1}"
            levels.append(dict(level=level, lr=dict(state="selected", selected=L.MULT_OF[level],
                                                    selected_run_id=sel), batches=rows, extras=[], points=pts))
        return dict(schema="made-up stage-2 plan for make_judge_cases.py", commit3=True,
                    constants=dict(target=TARGET, sigma=0.0013, k_max={str(b): k for b, k in self.kmax.items()}),
                    levels=levels, submit=[])

    def inputs_lines(self):
        """s3_inputs.json lines and their files (calib, the two rechecks, base_interval)."""
        files, lines = [], []

        def add(kind, name, content, **fields):
            orig = f"{RUNS_DIR}/inputs/{kind}_{len(lines)}/{name}"
            raw = content if isinstance(content, bytes) else jdump(content)
            files.append((orig, f"input/inputs_files/{len(lines)}_{name}", raw))
            line = dict(kind=kind, path=orig, sha256=sha(raw), **fields, added_time_est="2026-11-20 09:00:00 EST",
                        added_time_utc=self.input_added.get(len(lines), ADDED_UTC))
            lines.append(line)

        add("calib", "calib_open.json", dict(plan_path=f"{RUNS_DIR}/s3_plan_v1.json", note="made-up"),
            plan_path=f"{RUNS_DIR}/s3_plan_v1.json", version=1, time_est="2026-11-20 08:00:00 EST",
            time_utc="2026-11-20 13:00:00 UTC")
        version = 1
        for e, role in (("muonh_up", "adapt_up"), ("s1_d0", "adapt_s1")):
            r = self.rechecks[e]
            rid = r.get("run_id") or f"{GROUP}_{role}_mu0950_T{T_FIRST}_j6000001"
            got = dict(passed=r["passed"], estimator=e, run_id=rid, latest_version=version,
                       latest_plan_path=f"{RUNS_DIR}/s3_plan_v{version}.json")
            fields = dict(estimator=e, run_id=rid, passed=r["passed"], version=None, plan_path=None,
                          calibration_run=None, time_est="2026-11-22 08:00:00 EST", time_utc="2026-11-22 13:00:00 UTC")
            if r["passed"] is False:
                version += 1
                got["plan_path"] = f"{RUNS_DIR}/s3_plan_v{version}.json"
                fields.update(version=version, plan_path=got["plan_path"])
            add("recheck", "recheck_open.json", got, **fields)
        add("base_interval", "s3_base_batches.json", self.base_raw)
        return lines, files

    def write(self, out, base_raw):
        self.base_raw = base_raw
        root = out / self.name
        root.mkdir(parents=True)
        files = []  # (orig, rel, bytes)
        checks = {}
        for rid, rec0 in sorted(self.recs.items()):
            rec = {k: v for k, v in rec0.items() if not k.startswith("_")}
            if self.no_offset == rid:
                rec["end_time"] = rec["end_time"][:-6]
            if rec.get("check_path"):
                rel = f"input/check/{rid}.s2_check.json"
                raw = jdump(dict(verdict=rec0.get("_verdict", "pass"), run_id=rid, note="made-up"))
                files.append((rec["check_path"], rel, raw))
                checks[rec["check_path"]] = rel
            files.append((f"{LEDGER_DIR}/{rid}.json", f"input/ledger/{rid}.json", jdump(rec)))
        subs = self.submissions()
        files.append((f"{RUNS_DIR}/s3_submissions.jsonl", "input/s3_submissions.jsonl",
                      "".join(json.dumps(s, ensure_ascii=False) + "\n" for s in subs).encode()))
        lines, ifiles = self.inputs_lines()
        files.append((f"{RUNS_DIR}/s3_inputs.json", "input/s3_inputs.json",
                      "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lines).encode()))
        files += ifiles
        for _, rel, raw in files:
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(raw)
        manifest = dict(schema="track3_muonh_s3_judge snapshot v1", snapshot_time_utc=SNAPSHOT_UTC,
                        t_star="2026-11-30T23:59:59-05:00", tools_head="0" * 40, hostname="made-up-login",
                        files=[dict(orig=o, copy=rel, sha256=sha(raw)) for o, rel, raw in files],
                        check_path_map=checks, inputs_path_map={o: rel for o, rel, _ in ifiles})
        (root / "manifest.json").write_bytes(jdump(manifest))
        res = root / "fake_repo" / Path(S2_REL).parent
        res.mkdir(parents=True)
        plan_raw = jdump(self.s2_plan())
        (root / "fake_repo" / S2_REL).write_bytes(plan_raw)
        (root / "fake_repo" / BASE_REL).write_bytes(base_raw)
        for f in self.after_write:
            f(root)
        return sha(plan_raw)

    def submissions(self):
        by_job = {}
        for rec in self.recs.values():
            by_job.setdefault(int(rec["job_id"]), []).append(rec)
        out = []
        for j in sorted(by_job):
            runs = [dict(label=r["run_label"], role=r["role_name"], level=r["level"], plan_version=r["plan_version"],
                         priority=1, retry_of=None) for r in sorted(by_job[j], key=lambda r: r["run_id"])]
            out.append(dict(kind="submitted", time_est="2026-11-25 08:00:00 EST", time_utc="2026-11-25 13:00:00 UTC",
                            job_id=str(j), job_name="exp03-todo9-s3-b07", nn="07", job_file="made-up",
                            job_file_sha256="0" * 64, head="0" * 40, cap_h=12, priority=1,
                            labels=[r["label"] for r in runs], runs=runs, checks={}, plan_out="made-up"))
        return out + self.subs


def base_k(b, f):
    return round25(KSTAR["0950"][b] * math.exp(f))


# ============================================================================= the cases

CASES = []


def case(fn):
    CASES.append(fn)
    return fn


def std(name, desc, kind="compare", **world):
    c = Case(name, desc, kind)
    c.world(**world)
    c.reps()
    return c


@case
def w0_supported():
    return std("w0_supported", "all nine identified, every fixed batch identified: main both supported")


@case
def w0_jobs_999_1000():
    c = Case("w0_jobs_999_1000", "W0 with the fixed runs of 0929 in jobs 1000 (first five) and 999 (last five): "
             "G3 orders job ids as numbers (999 before 1000)")
    c.jobs.update({"fixed-0929-a": 1000, "fixed-0929-b": 999})
    c.world()
    c.reps()
    return c


@case
def mc_support_reject():
    c = std("mc_support_reject", "0975 adapt_up outside (D +0.08): main 支持 + 否定", skip_configs=[("adapt_up", "0975")])
    c.config("adapt_up", "0975", 0.08, 0.85)
    c.drop(f"rep_up_mu0975_T{T_FIRST}")
    c.reps(levels=("0975",))
    c.set_word("adapt_up_mu0975", OUT, "否定")
    c.expect["main_conclusion"] = NOT_SUPPORTED
    return c


@case
def mc_across_notdone():
    """0929 across 0 (D 0); 0975 adapt_up one run above at T_FIRST (next, (c)) and no fixed point below its bounds."""
    c = std("mc_across_notdone", "0929 adapt_up across 0, 0975 adapt_up (c) not done", skip_configs=[
        ("adapt_up", "0929"), ("adapt_up", "0975")])
    c.config("adapt_up", "0929", 0.0, 0.80)
    c.copy("adapt_up", "0975", T_FIRST, round(T_FIRST / (0.85 * B1)), 3.2862, c.job("au75"))
    c.drop(f"rep_up_mu0929_T{T_FIRST}")
    c.drop(f"rep_up_mu0975_T{T_FIRST}")
    c.reps(levels=("0929", "0975"))
    c.set_word("adapt_up_mu0929", OUT, "決まらない")
    c.set_word("adapt_up_mu0975", NOT_DONE)
    c.expect["main_conclusion"] = NOT_SUPPORTED
    return c


@case
def mc_support_notdone():
    c = std("mc_support_notdone", "0929 supported, 0975 adapt_up (c) not done", skip_configs=[("adapt_up", "0975")])
    c.copy("adapt_up", "0975", T_FIRST, round(T_FIRST / (0.85 * B1)), 3.2862, c.job("au75"))
    c.drop(f"rep_up_mu0975_T{T_FIRST}")
    c.reps(levels=("0975",))
    c.set_word("adapt_up_mu0975", NOT_DONE)
    c.expect["main_conclusion"] = NOT_IN_TIME
    return c


@case
def mc_both_notdone():
    c = std("mc_both_notdone", "both main adapt_up (c) not done (one run above each)",
            skip_configs=[("adapt_up", "0929"), ("adapt_up", "0975")])
    for lv, bb in (("0929", 0.80), ("0975", 0.85)):
        c.copy("adapt_up", lv, T_FIRST, round(T_FIRST / (bb * B1)), 3.2862, c.job(f"au{lv}"))
        c.drop(f"rep_up_mu{lv}_T{T_FIRST}")
    c.reps(levels=MAIN)
    c.set_word("adapt_up_mu0929", NOT_DONE)
    c.set_word("adapt_up_mu0975", NOT_DONE)
    c.expect["main_conclusion"] = NOT_IN_TIME
    return c


def small_bbar_above(c, role, level, loss=3.2862, bbar=0.30):
    """One run above 3.28 at T_FIRST with b-bar 0.3x (many steps): its (T, steps) bound beats a fixed point."""
    steps = round(T_FIRST / (bbar * B1))
    c.copy(role, level, T_FIRST, steps, loss, c.job(f"{role}{level}small"))
    return steps


@case
def mc_reject_bound_notdone():
    """0929 adapt_up: one run above at T_FIRST with b-bar 0.3x: (c), the bound rejects (1/2x: 1.638e9 tokens,
    6,250 steps, both below the bound e^-m); 0975 adapt_up (c) not done: main 'not supported'."""
    c = std("mc_reject_bound_notdone", "0929 adapt_up 否定 by the bound ((c)), 0975 adapt_up (c) not done",
            skip_configs=[("adapt_up", "0929"), ("adapt_up", "0975")])
    small_bbar_above(c, "adapt_up", "0929")
    c.copy("adapt_up", "0975", T_FIRST, round(T_FIRST / (0.85 * B1)), 3.2862, c.job("au75"))
    for lv in MAIN:
        c.drop(f"rep_up_mu{lv}_T{T_FIRST}")
    c.reps(levels=MAIN)
    c.set_word("adapt_up_mu0929", OUT, "否定")
    c.set_word("adapt_up_mu0975", NOT_DONE)
    c.expect["main_conclusion"] = NOT_SUPPORTED
    return c


# ----------------------------------------------------------------------------- configuration states, G4


@case
def cfg_no_points():
    c = std("cfg_no_points", "adapt_s1_mu0975 and simple_mu0950 have no run: (c) not done",
            skip_configs=[("adapt_s1", "0975"), ("simple", "0950")])
    c.set_word("adapt_s1_mu0975", NOT_DONE)
    c.set_word("simple_mu0950", NOT_DONE)
    return c


@case
def cfg_censored_above():
    """simple_mu0929: T_FIRST and T_MAX both above 3.28 (censored_above, (b)); bound T_MAX: 1x (1.74e9 tokens,
    3,320 steps) is below it -> 外側 (bound). adapt_s1_mu0950: censored_above, steps not increasing -> no bound ->
    data reason."""
    c = std("cfg_censored_above", "censored_above with the bound (探索 界の値で外側) and without (副 data)",
            skip_configs=[("simple", "0929"), ("adapt_s1", "0950")])
    c.copy("simple", "0929", T_FIRST, round(T_FIRST / (1.3 * B1)), 3.3104, c.job("s29a"))
    c.copy("simple", "0929", T_MAX, round(T_MAX / (1.35 * B1)), 3.2911, c.job("s29b"))
    c.copy("adapt_s1", "0950", T_FIRST, 6000, 3.3051, c.job("s50a"))
    c.copy("adapt_s1", "0950", T_MAX, 5800, 3.2902, c.job("s50b"))
    c.set_word("simple_mu0929", OUT, "界の値で外側")
    c.set_word("adapt_s1_mu0950", OUT, "決まらない（データの理由）")
    c.expect["states"] = {"simple_mu0929": "censored_above", "adapt_s1_mu0950": "censored_above"}
    return c


@case
def cfg_unfittable_low_then_high():
    """simple_mu0975: below 3.28 at the smaller T, above at the larger (unfittable, (b)); T_low is the smaller T, no
    run above with a smaller T: no bound -> データの理由（3.2の6）."""
    c = std("cfg_unfittable_low_then_high", "unfittable (b), no bound: 探索 data reason",
            skip_configs=[("simple", "0975")])
    c.copy("simple", "0975", T_FIRST, round(T_FIRST / (0.6 * B1)), 3.2751, c.job("s75a"))
    c.copy("simple", "0975", T_FIRST + 20 * T_UNIT, round((T_FIRST + 20 * T_UNIT) / (0.6 * B1)), 3.2839,
           c.job("s75b"))
    c.set_word("simple_mu0975", OUT, "データの理由（3.2の6）")
    c.expect["states"] = {"simple_mu0975": "unfittable"}
    return c


@case
def cfg_up_down_up():
    """adapt_s1_mu0929: above, below, above (L 3.2905, 3.2770, 3.2930 at increasing T): unfittable (b); T_low the
    second run, the bound the first (one run up to T_u; steps increase): b-bar 0.3x, 1/2x beaten -> 否定."""
    c = std("cfg_up_down_up", "上・下・上 (unfittable) with the bound: 副 否定", skip_configs=[("adapt_s1", "0929")])
    for n, (t, loss) in enumerate(((T_FIRST, 3.2905), (T_FIRST + 15 * T_UNIT, 3.2770),
                                   (T_FIRST + 30 * T_UNIT, 3.2930))):
        c.copy("adapt_s1", "0929", t, round(t / (0.30 * B1)), loss, c.job(f"s29{n}"))
    c.set_word("adapt_s1_mu0929", OUT, "否定")
    c.expect["states"] = {"adapt_s1_mu0929": "unfittable"}
    return c


@case
def cfg_all_above_rising():
    """simple_mu0929: two runs above, the loss rising with T (next, (c)); without the guard the bound (the larger
    T, b-bar 0.3x) would beat 1/2x; guard (1) drops it -> not done."""
    c = std("cfg_all_above_rising", "all above, loss rising: guard (1), (c) not done", skip_configs=[("simple", "0929")])
    for n, (t, loss) in enumerate(((T_FIRST, 3.2850), (T_FIRST + 20 * T_UNIT, 3.2900))):
        c.copy("simple", "0929", t, round(t / (0.30 * B1)), loss, c.job(f"r29{n}"))
    c.set_word("simple_mu0929", NOT_DONE)
    c.expect["states"] = {"simple_mu0929": "next"}
    return c


@case
def cfg_steps_not_increasing():
    """adapt_up_mu0950 (記述): two runs above, loss falling, steps falling with T (next, (c)): guard (2) -> not done."""
    c = std("cfg_steps_not_increasing", "steps not increasing: guard (2), (c) not done",
            skip_configs=[("adapt_up", "0950")])
    c.copy("adapt_up", "0950", T_FIRST, 10900, 3.2950, c.job("u50a"))
    c.copy("adapt_up", "0950", T_FIRST + 20 * T_UNIT, 10800, 3.2900, c.job("u50b"))
    c.drop(f"rep_up_mu0950_T{T_FIRST}")
    c.reps(levels=("0950",))
    c.set_word("adapt_up_mu0950", NOT_DONE)
    c.expect["states"] = {"adapt_up_mu0950": "next"}
    return c


@case
def cfg_below_only():
    """adapt_s1_mu0975: two runs at or below 3.28 (next, (c)): no run above, no bound -> not done."""
    c = std("cfg_below_only", "at or below only (next): no bound, (c) not done", skip_configs=[("adapt_s1", "0975")])
    c.copy("adapt_s1", "0975", T_FIRST, round(T_FIRST / (0.3 * B1)), 3.2760, c.job("b75a"))
    c.copy("adapt_s1", "0975", T_FIRST - 20 * T_UNIT, round((T_FIRST - 20 * T_UNIT) / (0.3 * B1)), 3.2790,
           c.job("b75b"))
    c.set_word("adapt_s1_mu0975", NOT_DONE)
    c.expect["states"] = {"adapt_s1_mu0975": "next"}
    return c


@case
def cfg_unidentified():
    """simple_mu0950: four runs straddling 3.28 with a flat slope (beta about -0.02): unidentified, (b); T_low the
    smallest T at or below -> runs above with smaller T: none -> data reason."""
    c = std("cfg_unidentified", "unidentified (b): 探索 data reason", skip_configs=[("simple", "0950")])
    for n, (m, loss) in enumerate(((0, 3.2799), (4, 3.2803), (8, 3.2796), (12, 3.2801))):
        t = T_FIRST + m * T_UNIT
        c.copy("simple", "0950", t, round(t / (1.2 * B1)), loss, c.job(f"u50{n}"))
    c.set_word("simple_mu0950", OUT, "データの理由（3.2の6）")
    c.expect["states"] = {"simple_mu0950": "unidentified"}
    return c


@case
def cfg_censored_below():
    """adapt_up_mu0950 (記述): five runs at or below 3.28 (censored_below, (b)): no bound -> データの理由（3.2の6）."""
    c = std("cfg_censored_below", "censored_below (b): 記述 data reason", skip_configs=[("adapt_up", "0950")])
    for n, m in enumerate((0, -10, -20, -40, -60)):
        t = T_FIRST + m * T_UNIT
        c.copy("adapt_up", "0950", t, round(t / (0.8 * B1)), 3.2790 - 0.0005 * n, c.job(f"c50{n}"))
    c.drop(f"rep_up_mu0950_T{T_FIRST}")
    c.reps(levels=("0950",))
    c.set_word("adapt_up_mu0950", OUT, "データの理由（3.2の6）")
    c.expect["states"] = {"adapt_up_mu0950": "censored_below"}
    return c


@case
def g4_m_inside():
    """simple_mu0975: one run above at T_FIRST, steps 12,000 (b-bar about 0.27x): (c). 1/2x of 0975 set to
    K* = T_FIRST e^(-m-1e-4) / 262,144: tokens just inside e^-m, steps far below -> 外側 (bound)."""
    k = T_FIRST * math.exp(-(1.96 * 0.0013 / 0.151338259857905) - 1e-4) / 262144
    c = Case("g4_m_inside", "the bound's e^-m: the fixed point 1e-4 inside -> 界の値で外側")
    for level in LEVELS:
        c.fixed_level(level, kstar={262144: k} if level == "0975" else None)
    for (role, level), (d, bbar) in W0.items():
        if (role, level) != ("simple", "0975"):
            c.config(role, level, d, bbar, kstar={262144: k} if level == "0975" else None)
    c.copy("simple", "0975", T_FIRST, 12000, 3.2850, c.job("m75"))
    c.reps()
    c.set_word("simple_mu0975", OUT, "界の値で外側")
    return c


@case
def g4_m_outside():
    k = T_FIRST * math.exp(-(1.96 * 0.0013 / 0.151338259857905) + 1e-4) / 262144
    c = Case("g4_m_outside", "the bound's e^-m: the fixed point 1e-4 outside (within m) -> (c) not done")
    for level in LEVELS:
        c.fixed_level(level, kstar={262144: k} if level == "0975" else None)
    for (role, level), (d, bbar) in W0.items():
        if (role, level) != ("simple", "0975"):
            c.config(role, level, d, bbar, kstar={262144: k} if level == "0975" else None)
    c.copy("simple", "0975", T_FIRST, 12000, 3.2850, c.job("m75"))
    c.reps()
    c.set_word("simple_mu0975", NOT_DONE)
    return c


# ----------------------------------------------------------------------------- fixed batches: classes, 3.2-3, (ii)


def fixed_next(c, level, b):
    """The batch's second first-ten run ends after t* (not counted): one point, state next (missing)."""
    ks = [k for bb, k in FIRST_TEN[level] if bb == b]
    rec = c.get(f"fixed_mu{level}_B{b}_K{ks[1]}")
    rec["end_time"] = AFTER
    return ks


@case
def fx_missing_interior():
    """0929 1x missing (K 3400 ended after t*; K 3250 above: next). b-bar of the three 0929 configurations (0.7x,
    0.8x, 1.3x) inside [1/2x, 2x]: Q between 1x's neighbours in (nearly) every draw, cause 1x missing -> not done; the
    point D null. Main: 0929 not done, 0975 supported -> not in time."""
    c = std("fx_missing_interior", "missing interior point (1x): U' small -> 行えなかった")
    fixed_next(c, "0929", B1)
    for k in ("adapt_up_mu0929", "adapt_s1_mu0929", "simple_mu0929"):
        c.set_word(k, NOT_DONE, u_prime="<=2.5%", d_null=True)
    c.expect["fixed"] = {"fixed_mu0929_B524288": dict(state="next", **{"class": "missing"})}
    c.expect["main_conclusion"] = NOT_IN_TIME
    c.expect["env"] = dict(verdict="合", n_pairs=17)
    return c


def unidentified_1x(c, level):
    """1x of the level: four runs (3250, 3300, 3350, 3400), losses straddling 3.28 with a flat slope: unidentified."""
    for rid in [r for r, rec in c.recs.items() if rec["run_label"].startswith(f"fixed_mu{level}_B{B1}_")]:
        del c.recs[rid]
    ja = c.job(f"fixed-{level}-a")
    for k, loss in ((3250, 3.28030), (3300, 3.27960), (3350, 3.28020), (3400, 3.27970)):
        c.fixed(level, B1, k, loss, ja)


@case
def fx_data_interior():
    """0929 1x unidentified (data). The 0929 configurations: 3.2-3 data in every draw -> U' > 2.5% -> 出た, the
    no-interval words. Main: 0929 決まらない, 0975 supported -> not supported."""
    c = std("fx_data_interior", "data point (1x unidentified) between the neighbours: U' large -> 出た")
    unidentified_1x(c, "0929")
    c.set_word("adapt_up_mu0929", OUT, "決まらない（未定が2.5%を超えた）", u_prime=">2.5%", d_null=True)
    c.set_word("adapt_s1_mu0929", OUT, "決まらない（未定が2.5%を超えた）", u_prime=">2.5%", d_null=True)
    c.set_word("simple_mu0929", OUT, "未定が2.5%を超えて区間なし", u_prime=">2.5%", d_null=True)
    c.expect["fixed"] = {"fixed_mu0929_B524288": dict(state="unidentified", **{"class": "data"})}
    c.expect["main_conclusion"] = NOT_SUPPORTED
    return c


@case
def fx_missing_and_data_same_gap():
    """0975: 1x missing (next) and 2x data (unidentified... here: unfittable by a rising loss): both between 1/2x and
    4x; b-bar 0.6x-0.85x inside -> causes {missing, data} -> data: U' > 2.5% -> 出た (no interval)."""
    c = std("fx_missing_and_data_same_gap", "missing 1x and data 2x in one gap: data side")
    fixed_next(c, "0975", B1)
    for k, loss in ((1625, 3.2780), (2125, 3.2850)):
        c.get(f"fixed_mu0975_B1048576_K{k}")["final_val_loss_full"] = loss
        c.get(f"fixed_mu0975_B1048576_K{k}")["final_val_loss"] = loss
    for k in ("adapt_up_mu0975", "adapt_s1_mu0975"):
        c.set_word(k, OUT, "決まらない（未定が2.5%を超えた）", u_prime=">2.5%", d_null=True)
    c.set_word("simple_mu0975", OUT, "未定が2.5%を超えて区間なし", u_prime=">2.5%", d_null=True)
    c.expect["fixed"] = {"fixed_mu0975_B524288": dict(state="next", **{"class": "missing"}),
                         "fixed_mu0975_B1048576": dict(state="unfittable", **{"class": "data"})}
    c.expect["main_conclusion"] = NOT_SUPPORTED
    c.expect["env"] = dict(verdict="合", n_pairs=17)
    return c


@case
def fx_adjacent_missing():
    """0929: 1x and 2x both missing (adjacent K*-less points, skipped together): neighbours 1/2x and 4x; all three
    0929 configurations inside -> missing only -> not done."""
    c = std("fx_adjacent_missing", "two adjacent missing points: U' small -> 行えなかった")
    fixed_next(c, "0929", B1)
    fixed_next(c, "0929", 1048576)
    for k in ("adapt_up_mu0929", "adapt_s1_mu0929", "simple_mu0929"):
        c.set_word(k, NOT_DONE, u_prime="<=2.5%", d_null=True)
    c.expect["main_conclusion"] = NOT_IN_TIME
    c.expect["env"] = dict(verdict="合", n_pairs=16)
    return c


@case
def fx_excluded_neighbour():
    """0975: 1x beaten by 2x (2x K* 1,650: 3,300 x 524,288 tokens and 1,650 steps, both below 1x's 3,330; not below
    1/2x's 3,100 tokens): 3.2-4 drops 1x at the point value (and in most draws); 1/2x missing. After the exclusion
    the neighbours of 1/2x are 1/4x and 2x. simple_mu0975 is moved to b-bar 1.5x (between 1x and 2x): Q there is
    inside [1/4x, 2x] only after the exclusion -> undetermined (missing) in the draws where 1x is dropped, the point
    D null -> not done. With the neighbours before the exclusion ([1/4x, 1x]) it would be determined (出た)."""
    c = Case("fx_excluded_neighbour", "3.2-3 neighbours after the exclusion (1x beaten by 2x), 1/2x missing")
    ks = {1048576: 1650.0}
    for level in LEVELS:
        c.fixed_level(level, kstar=ks if level == "0975" else None)
    fixed_next(c, "0975", 262144)
    for (role, level), (d, bbar) in W0.items():
        if level == "0975" and role == "simple":
            c.config(role, level, -0.08, 1.5, kstar=ks)
        else:
            c.config(role, level, d, bbar, kstar=ks if level == "0975" else None)
    c.reps()
    for k in ("adapt_up_mu0975", "adapt_s1_mu0975", "simple_mu0975"):
        c.set_word(k, NOT_DONE, u_prime="<=2.5%", d_null=True)
    c.expect["main_conclusion"] = NOT_IN_TIME
    c.expect["env"] = dict(verdict="合", n_pairs=17)
    return c


@case
def fx_end_missing_small():
    """Base level: 1/4x missing (its second run after t*); adapt_s1_mu0950 moved to b-bar 0.3x with D 0 on the full
    made-up curve: P is beyond the small end of the curve (1/2x-2x), no dominance -> (ii) small end, the nearest
    missing point beyond it 1/4x -> not done."""
    c = Case("fx_end_missing_small", "(ii) beyond the small end with 1/4x missing: 行えなかった")
    for level in LEVELS:
        c.fixed_level(level)
    rec = c.get(f"fixed_mu0950_B131072_K{base_k(131072, 0.09)}")
    rec["end_time"] = AFTER
    for (role, level), (d, bbar) in W0.items():
        if (role, level) == ("adapt_s1", "0950"):
            c.config(role, level, 0.0, 0.30)
        else:
            c.config(role, level, d, bbar)
    c.reps()
    c.set_word("adapt_s1_mu0950", NOT_DONE, u_prime="<=2.5%", d_null=True)
    c.expect["fixed"] = {"fixed_mu0950_B131072": dict(state="next", **{"class": "missing"})}
    return c


@case
def fx_end_missing_big():
    """0975: 4x missing; simple_mu0975 moved to b-bar 2.6x with D 0 on the full curve: beyond the big end (2x) ->
    (ii), the nearest missing beyond is 4x -> not done."""
    c = Case("fx_end_missing_big", "(ii) beyond the big end with 4x missing: 行えなかった")
    for level in LEVELS:
        c.fixed_level(level)
    fixed_next(c, "0975", 2097152)
    for (role, level), (d, bbar) in W0.items():
        c.config(role, level, *((0.0, 2.6) if (role, level) == ("simple", "0975") else (d, bbar)))
    c.reps()
    c.set_word("simple_mu0975", NOT_DONE, u_prime="<=2.5%", d_null=True)
    c.expect["env"] = dict(verdict="合", n_pairs=17)
    return c


@case
def fx_end_data_beyond():
    """0975: 4x censored_above (excluded: runs at 813, 1550 and K_max 4312 all above); simple_mu0975 at b-bar 2.6x
    beyond the big end: (ii) with no missing point beyond -> data: 出た 未定が2.5%を超えて区間なし."""
    c = Case("fx_end_data_beyond", "(ii) beyond the big end, 4x censored_above (excluded): data")
    for level in LEVELS:
        c.fixed_level(level, kstar={2097152: 5000.0} if level == "0975" else None)
    c.fixed("0975", 2097152, 4312, 3.2810, c.job("kmax75"))
    for (role, level), (d, bbar) in W0.items():  # designed on the default curve: P beyond 2x, fewer steps than 2x
        c.config(role, level, *((0.0, 2.6) if (role, level) == ("simple", "0975") else (d, bbar)))
    c.reps()
    c.set_word("simple_mu0975", OUT, "未定が2.5%を超えて区間なし", u_prime=">2.5%", d_null=True)
    c.expect["fixed"] = {"fixed_mu0975_B2097152": dict(state="censored_above", **{"class": "excluded"})}
    return c


@case
def fx_end_data_then_missing():
    """0975: 2x unfittable (data) and 4x missing; simple_mu0975 at b-bar 1.5x beyond the big end (1x): (ii) names the
    nearest *missing* point beyond the end (4x; 2x is data and not a missing point) -> missing only -> not done
    (the text of sec. 10 (ii) read literally)."""
    c = std("fx_end_data_then_missing", "(ii): data 2x then missing 4x beyond the big end (literal: 4x)",
            skip_configs=[("simple", "0975")])
    fixed_next(c, "0975", 2097152)
    for k, loss in ((1625, 3.2780), (2125, 3.2850)):
        c.get(f"fixed_mu0975_B1048576_K{k}")["final_val_loss_full"] = loss
        c.get(f"fixed_mu0975_B1048576_K{k}")["final_val_loss"] = loss
    c.config("simple", "0975", 0.0, 1.5)
    c.set_word("simple_mu0975", NOT_DONE, u_prime="<=2.5%", d_null=True)
    c.expect["env"] = dict(verdict="合", n_pairs=17)
    return c


@case
def fx_diverged_next():
    """0929 1x: K 3250 counted (above), K 3400 diverged by t*: next + diverged -> data (G8): the 0929 configurations
    出た with the no-interval words."""
    c = std("fx_diverged_next", "G8: a diverged run with state next -> data")
    rec = c.get("fixed_mu0929_B524288_K3400")
    c.drop("fixed_mu0929_B524288_K3400")
    c.fixed("0929", B1, 3400, 0.0, int(rec["job_id"]), diverged=True)
    for k in ("adapt_up_mu0929", "adapt_s1_mu0929"):
        c.set_word(k, OUT, "決まらない（未定が2.5%を超えた）", u_prime=">2.5%", d_null=True)
    c.set_word("simple_mu0929", OUT, "未定が2.5%を超えて区間なし", u_prime=">2.5%", d_null=True)
    c.expect["fixed"] = {"fixed_mu0929_B524288": dict(state="next", **{"class": "data"})}
    c.expect["main_conclusion"] = NOT_SUPPORTED
    c.expect["env"] = dict(verdict="合", n_pairs=17)
    return c


@case
def fx_diverged_after_tstar():
    """As fx_diverged_next, but the diverged run ended after t*: no mark, the batch is missing -> not done."""
    c = std("fx_diverged_after_tstar", "a run diverged after t*: missing (not data)")
    rec = c.get("fixed_mu0929_B524288_K3400")
    c.drop("fixed_mu0929_B524288_K3400")
    c.fixed("0929", B1, 3400, 0.0, int(rec["job_id"]), diverged=True, end=AFTER)
    for k in ("adapt_up_mu0929", "adapt_s1_mu0929", "simple_mu0929"):
        c.set_word(k, NOT_DONE, u_prime="<=2.5%", d_null=True)
    c.expect["fixed"] = {"fixed_mu0929_B524288": dict(state="next", **{"class": "missing"})}
    c.expect["main_conclusion"] = NOT_IN_TIME
    c.expect["env"] = dict(verdict="合", n_pairs=17)
    return c


@case
def fx_diverged_no_points():
    """0975 2x: both first-ten runs gone, one diverged run by t*: no points + diverged -> data; b-bar of the 0975
    configurations (0.6x-0.85x) is not between 2x's neighbours (1x, 4x) -> W0 words; only the class changes."""
    c = std("fx_diverged_no_points", "G8: no points + diverged -> data (no effect on b-bar < 1x)")
    for k in (1625, 2125):
        c.drop(f"fixed_mu0975_B1048576_K{k}")
    c.fixed("0975", 1048576, 1625, 0.0, c.job("div75"), diverged=True)
    c.expect["fixed"] = {"fixed_mu0975_B1048576": dict(state="no_points", **{"class": "data"})}
    c.expect["env"] = dict(verdict="合", n_pairs=16)
    return c


@case
def fx_diverged_identified():
    """0929 1/4x identified plus a third run (K 12500) diverged: still a curve point (G8) -> W0."""
    c = std("fx_diverged_identified", "G8: identified with a diverged run -> curve")
    c.fixed("0929", 131072, 12500, 0.0, c.job("div29"), diverged=True)
    c.expect["fixed"] = {"fixed_mu0929_B131072": dict(state="identified", **{"class": "curve"})}
    return c


@case
def fx_cannot_plan_4x():
    """0929 4x: K_max 1,712 (made up for this case); runs 813, 1550, 1700 all above 3.28: the K rule's next K is
    1,700 + 25 > K_max -> cannot_plan (data). b-bar of the 0929 configurations < 2x: W0 words."""
    c = Case("fx_cannot_plan_4x", "fixed cannot_plan (data) at 4x; no effect below 2x")
    c.kmax[2097152] = 1712
    for level in LEVELS:
        c.fixed_level(level, kstar={2097152: 2600.0} if level == "0929" else None)
    c.fixed("0929", 2097152, 1700, TARGET + BETA_B[2097152] * (math.log(1700) - math.log(2600.0)), c.job("cp"))
    for (role, level), (d, bbar) in W0.items():
        c.config(role, level, d, bbar, kstar={2097152: 2600.0} if level == "0929" else None)
    c.reps()
    c.expect["fixed"] = {"fixed_mu0929_B2097152": dict(state="cannot_plan", **{"class": "data"})}
    return c


@case
def fx_invalid_run():
    """0975 1/2x: a third run (K 6250) complete but its s2_check failed and it is marked invalid: not counted (the
    batch stays identified with its two runs) -> W0."""
    c = std("fx_invalid_run", "an invalid run is not counted")
    c.fixed("0975", 262144, 6250, 3.2800, c.job("inv"), check_exit=1, verdict="fail", invalid=True)
    return c


# ----------------------------------------------------------------------------- G9, F2, F1, partial U


def base_all(c, state):
    """Change the base level's fixed runs: state[b] in curve | missing | data."""
    for b in BASE_BATCHES:
        if state[b] == "curve":
            continue
        k1, k2 = base_k(b, -0.07), base_k(b, 0.09)
        if state[b] == "missing":
            c.get(f"fixed_mu0950_B{b}_K{k2}")["end_time"] = AFTER
        elif state[b] == "data":  # a rising loss: unfittable
            for k, loss in ((k1, 3.2770), (k2, 3.2860)):
                c.get(f"fixed_mu0950_B{b}_K{k}")["final_val_loss_full"] = loss
                c.get(f"fixed_mu0950_B{b}_K{k}")["final_val_loss"] = loss


@case
def g9_missing():
    """Base level: 1x curve, 1/2x missing, 1/4x and 2x data: 1 curve point + 1 missing = 2 -> G9 not done (the three
    base configurations)."""
    c = std("g9_missing", "G9: one curve point, one missing -> 行えなかった")
    base_all(c, {131072: "data", 262144: "missing", 524288: "curve", 1048576: "data"})
    for k in ("adapt_up_mu0950", "adapt_s1_mu0950", "simple_mu0950"):
        c.set_word(k, NOT_DONE, d_null=True)
    return c


@case
def g9_data():
    """Base level: 1x curve, the other three data: 1 + 0 < 2 -> G9 出た with the G9 words."""
    c = std("g9_data", "G9: one curve point, no missing -> 出た (G9 words)")
    base_all(c, {131072: "data", 262144: "data", 524288: "curve", 1048576: "data"})
    c.set_word("adapt_up_mu0950", OUT, "データの理由（曲線の点が2つ未満）", d_null=True)
    c.set_word("adapt_s1_mu0950", OUT, "決まらない（曲線の点が2つ未満）", d_null=True)
    c.set_word("simple_mu0950", OUT, "データの理由（曲線の点が2つ未満）", d_null=True)
    return c


@case
def g9_zero_curve():
    """Base level: no curve point, 1/4x and 1/2x missing, 1x and 2x data -> 0 + 2 -> not done."""
    c = std("g9_zero_curve", "G9: no curve point, two missing -> 行えなかった")
    base_all(c, {131072: "missing", 262144: "missing", 524288: "data", 1048576: "data"})
    for k in ("adapt_up_mu0950", "adapt_s1_mu0950", "simple_mu0950"):
        c.set_word(k, NOT_DONE, d_null=True)
    return c


@case
def f2_one_left():
    """0975: only 1/4x and 1/2x identified (1x, 2x, 4x unfittable: the loss rises with K); 1/2x (K* 6,000: 3,000 x
    524,288 tokens) beats 1/4x (K* 12,900: 3,225 x 524,288 tokens) -> one point after the exclusion (two before: no
    G9): F2 (data) at the point value and in every draw -> 出た, no interval."""
    c = Case("f2_one_left", "F2: one point left after the exclusion -> data")
    ks = {131072: 12900.0, 262144: 6000.0}
    for level in LEVELS:
        c.fixed_level(level, kstar=ks if level == "0975" else None)
    for b, (ka, kb) in ((B1, (3250, 3400)), (1048576, (1625, 2125)), (2097152, (813, 1625))):
        for k, loss in ((ka, 3.2770), (kb, 3.2860)):
            c.get(f"fixed_mu0975_B{b}_K{k}")["final_val_loss_full"] = loss
            c.get(f"fixed_mu0975_B{b}_K{k}")["final_val_loss"] = loss
    for (role, level), (d, bbar) in W0.items():
        c.config(role, level, d, bbar, kstar=ks if level == "0975" else None)
    c.reps()
    for k in ("adapt_up_mu0975", "adapt_s1_mu0975"):
        c.set_word(k, OUT, "決まらない（未定が2.5%を超えた）", u_prime=">2.5%", d_null=True)
    c.set_word("simple_mu0975", OUT, "未定が2.5%を超えて区間なし", u_prime=">2.5%", d_null=True)
    c.expect["main_conclusion"] = NOT_SUPPORTED
    return c


@case
def f1_point_on_curve():
    """adapt_s1_mu0975: P placed on the made-up 0975 curve (the point value lands between grid points) -> the point
    D is F1 (null); the draws give an interval across 0 -> 決まらない."""
    c = std("f1_point_on_curve", "F1: the point value on the curve between grid points -> D null",
            skip_configs=[("adapt_s1", "0975")])
    place_on_curve(c, "adapt_s1", "0975", 0.75)
    c.set_word("adapt_s1_mu0975", OUT, "決まらない", d_null=True)
    return c


def place_on_curve(c, role, level, bbar0):
    """Two runs whose fitted T* puts P = (ln T*, ln steps*) on the curve of the counted K* (to ~1e-15)."""
    import track3_sweep_plan as TP
    lvl_runs = [r for r in c.recs.values() if r["role_name"] == "fixed" and r["level"] == level]
    pts = []
    for b in (MAIN_BATCHES if level in MAIN else BASE_BATCHES):
        rs = [r for r in lvl_runs if r["batch_tokens"] == b]
        f = TP.Fit([r["train_steps"] for r in rs], [r["final_val_loss_full"] for r in rs])
        pts.append((b, (TARGET - f.alpha) / f.beta))
    t_star0 = curve_k(KSTAR[level], bbar0) * bbar0 * B1
    t1, t2 = T_FIRST, (math.ceil(t_star0 * 1.06 / T_UNIT) if t_star0 > T_FIRST else
                       math.floor(t_star0 * 0.94 / T_UNIT)) * T_UNIT
    s1, s2 = round(t1 / (bbar0 * B1)), round(t2 / (bbar0 * B1))

    def line(lt):
        x0, x1, y0, y1 = math.log(t1), math.log(t2), math.log(s1), math.log(s2)
        return y0 + (y1 - y0) * (lt - x0) / (x1 - x0)

    def gap(lt):  # ln steps of P minus ln K of the curve at P's b-bar
        ls = line(lt)
        b = math.exp(lt - ls)
        for (b1, l1), (b2, l2) in zip(pts, pts[1:]):
            if b1 <= b <= b2:
                k1, k2 = math.exp(l1), math.exp(l2)
                return ls - math.log((b2 * k2 - b1 * k1) / (b2 - b1) + b1 * b2 * (k1 - k2) / (b2 - b1) / b)
        raise SystemExit("b-bar outside the curve")

    lo, hi = math.log(t_star0) - 0.3, math.log(t_star0) + 0.3
    for _ in range(200):
        mid = (lo + hi) / 2
        if (gap(lo) < 0) == (gap(mid) < 0):
            lo = mid
        else:
            hi = mid
    lt = (lo + hi) / 2
    beta = -0.15
    for n, (t, s) in enumerate(((t1, s1), (t2, s2))):
        c.copy(role, level, t, s, TARGET + beta * (math.log(t) - lt), c.job(f"{role}{level}f1{n}"))


@case
def u_partial_missing():
    """0929: 1/2x missing (its neighbours 1/4x and 1x); adapt_s1_mu0929 moved to b-bar 1.003x (just above the 1x
    node): Q at or below the 1x node only in the draws where b-bar falls below 1x (steps noise, sd about 0.0022) ->
    a part of the draws undetermined, missing only: U > 2.5% and U' <= 2.5% -> not done."""
    c = std("u_partial_missing", "part of the draws undetermined by a missing point: 行えなかった",
            skip_configs=[("adapt_s1", "0929")])
    fixed_next(c, "0929", 262144)
    c.config("adapt_s1", "0929", -0.08, 1.003, gamma=0.0)
    for k in ("adapt_up_mu0929",):
        c.set_word(k, NOT_DONE, u_prime="<=2.5%", d_null=True)
    c.set_word("adapt_s1_mu0929", NOT_DONE, u_prime="<=2.5%")
    c.expect["main_conclusion"] = NOT_IN_TIME
    c.expect["env"] = dict(verdict="合", n_pairs=17)
    return c


@case
def u_small_missing():
    """As u_partial_missing with b-bar 1.012x (about 5.4 sd above the node): a few draws undetermined at most:
    U <= 2.5% -> 出た, supported."""
    c = std("u_small_missing", "a few draws undetermined by a missing point: U <= 2.5% -> 出た",
            skip_configs=[("adapt_s1", "0929")])
    fixed_next(c, "0929", 262144)
    c.config("adapt_s1", "0929", -0.08, 1.012, gamma=0.0)
    c.set_word("adapt_up_mu0929", NOT_DONE, u_prime="<=2.5%", d_null=True)
    c.expect["main_conclusion"] = NOT_IN_TIME
    c.expect["env"] = dict(verdict="合", n_pairs=17)
    return c


@case
def u_mixed_causes():
    """0929: 1/2x missing (gap [1/4x, 1x]) and 2x data (gap [1x, 4x]); adapt_s1_mu0929 at b-bar 1.0x: Q below the 1x
    node -> missing only, above -> data, at the node -> both (data): U' about half -> 出た (no interval)."""
    c = std("u_mixed_causes", "draws split between a missing and a data cause; both at the node",
            skip_configs=[("adapt_s1", "0929")])
    fixed_next(c, "0929", 262144)
    for k, loss in ((1625, 3.2780), (2050, 3.2850)):
        c.get(f"fixed_mu0929_B1048576_K{k}")["final_val_loss_full"] = loss
        c.get(f"fixed_mu0929_B1048576_K{k}")["final_val_loss"] = loss
    c.config("adapt_s1", "0929", -0.08, 1.0, gamma=0.0)
    c.set_word("adapt_up_mu0929", NOT_DONE, u_prime="<=2.5%", d_null=True)
    c.set_word("adapt_s1_mu0929", OUT, "決まらない（未定が2.5%を超えた）", u_prime=">2.5%", d_null=True)
    c.set_word("simple_mu0929", OUT, "未定が2.5%を超えて区間なし", u_prime=">2.5%", d_null=True)
    c.expect["main_conclusion"] = NOT_IN_TIME
    c.expect["env"] = dict(verdict="合", n_pairs=17)
    return c


# ----------------------------------------------------------------------------- sigma-hat


def sigma_none_words(c, keep=()):
    for k, w in W0_WORD.items():
        if k not in keep:
            c.set_word(k, NOT_DONE)
    c.expect["sigma"] = "none"
    c.expect["main_conclusion"] = NOT_IN_TIME


@case
def sig_missing_pair():
    c = std("sig_missing_pair", "rep_up_mu0950 ended after t*: no sigma-hat -> every (a) not done")
    c.get(f"rep_up_mu0950_T{T_FIRST}")["end_time"] = AFTER
    sigma_none_words(c)
    return c


@case
def sig_rep_diverged():
    c = std("sig_rep_diverged", "rep_up_mu0929 diverged by t*: no sigma-hat")
    rec = c.get(f"rep_up_mu0929_T{T_FIRST}")
    c.drop(f"rep_up_mu0929_T{T_FIRST}")
    c.copy("rep_up", "0929", T_FIRST, 4000, 0.0, int(rec["job_id"]), diverged=True)
    sigma_none_words(c)
    return c


@case
def sig_first_adapt_diverged():
    """adapt_up_mu0975: its only run (T_FIRST) diverged by t*: no points + diverged -> (b), no bound -> 決まらない
    （データの理由）; the pair of 0975 is missing -> no sigma-hat: the other (a) not done; main: 0929 not done, 0975
    出た 決まらない -> not supported."""
    c = std("sig_first_adapt_diverged", "the pair's adapt_up diverged: (b) data and no sigma-hat",
            skip_configs=[("adapt_up", "0975")])
    c.drop(f"rep_up_mu0975_T{T_FIRST}")
    c.copy("adapt_up", "0975", T_FIRST, 3800, 0.0, c.job("dv75"), diverged=True)
    c.copy("rep_up", "0975", T_FIRST, 3790, 3.2795, c.job("rp75"))
    sigma_none_words(c, keep=())
    c.set_word("adapt_up_mu0975", OUT, "決まらない（データの理由）")
    c.expect["main_conclusion"] = NOT_SUPPORTED
    c.expect["states"] = {"adapt_up_mu0975": "no_points"}
    return c


@case
def sig_large():
    """sigma-hat about 0.0024 (> 0.0013): sigma_a = sigma-hat; W0's words stay (margins 0.08)."""
    c = Case("sig_large", "large sigma-hat: sigma_a = sigma-hat")
    c.world()
    for level, (dl, ds) in (("0929", (0.004, 0.004)), ("0975", (-0.003, -0.003)), ("0950", (0.003, 0.002))):
        a = c.get(f"adapt_up_mu{level}_T{T_FIRST}")
        st = a["open_fields"]["summary.json"]["train_steps"]
        c.copy("rep_up", level, T_FIRST, round(st * math.exp(ds)), a["final_val_loss"] + dl, c.job(f"rep{level}"))
    return c


@case
def sig_none_g9():
    """No sigma-hat (rep_up_mu0975 after t*) and the base level's G9 data case: B.4 a: not done first."""
    c = std("sig_none_g9", "no sigma-hat + G9 data: 行えなかった first (B.4 a)")
    c.get(f"rep_up_mu0975_T{T_FIRST}")["end_time"] = AFTER
    base_all(c, {131072: "data", 262144: "data", 524288: "curve", 1048576: "data"})
    sigma_none_words(c)
    for k in ("adapt_up_mu0950", "adapt_s1_mu0950", "simple_mu0950"):
        c.expect["D_null"].append(k)
    return c


@case
def sig_none_bound_stays():
    """No sigma-hat (rep_up_mu0950 after t*); simple_mu0929 (c) with the bound rejecting: stays 界の値で外側."""
    c = std("sig_none_bound_stays", "no sigma-hat: the bound's result of (c) stays", skip_configs=[("simple", "0929")])
    c.get(f"rep_up_mu0950_T{T_FIRST}")["end_time"] = AFTER
    small_bbar_above(c, "simple", "0929")
    sigma_none_words(c, keep=("simple_mu0929",))
    c.set_word("simple_mu0929", OUT, "界の値で外側")
    return c


# ----------------------------------------------------------------------------- calibration, times, environment


@case
def calib_runs():
    """muonh_up's recheck failed (new version 2): adapt_up and rep_up runs on version 1 are calibration runs; each
    label has its version-2 run too (no duplicate). adapt_up_mu0929 has a diverged calibration run (B.4 b: no
    mark). s1_d0 passed. Same words as W0."""
    c = Case("calib_runs", "calibration runs are not counted, nor marked diverged")
    c.rechecks["muonh_up"] = dict(passed=False, run_id=None)
    for level in LEVELS:
        c.fixed_level(level)
    for (role, level), (d, bbar) in W0.items():
        if role == "adapt_up":
            t_star, _ = c.config(role, level, d, bbar, plan_version=2)
            c.copy(role, level, T_FIRST, 4100, 3.2700, c.job(f"cal{level}"), plan_version=1)
        else:
            c.config(role, level, d, bbar)
    c.copy("adapt_up", "0929", T_FIRST + 40 * T_UNIT, 4400, 0.0, c.job("caldiv"), plan_version=1, diverged=True)
    c.reps(plan_version=2)
    for level in LEVELS:
        c.copy("rep_up", level, T_FIRST, 4050, 3.2690, c.job(f"calrep{level}"), plan_version=1)
    return c


@case
def time_offsets():
    """end_time read with its offset: simple_mu0975's second run ends at t* exactly written in UTC (+00:00):
    counted; adapt_s1_mu0950's second run ends one second after t* written in +09:00: not counted (one run: next,
    above -> (c) not done)."""
    c = std("time_offsets", "end_time offsets: t* exactly counted, one second later not")
    s = [r for r in c.recs.values() if r["run_label"].startswith("simple_mu0975_") and r["tokens"] != T_FIRST][0]
    s["end_time"] = "2026-12-01T04:59:59+00:00"
    a = [r for r in c.recs.values() if r["run_label"].startswith("adapt_s1_mu0950_") and r["tokens"] != T_FIRST][0]
    a["end_time"] = "2026-12-01T14:00:00+09:00"
    f = c.get("fixed_mu0929_B131072_K13000")
    f["end_time"] = "2026-11-30T23:59:59-05:00"
    c.set_word("adapt_s1_mu0950", NOT_DONE)
    c.expect["states"] = {"adapt_s1_mu0950": "next", "simple_mu0975": "identified"}
    return c


@case
def time_running():
    """simple_mu0950's second run has no end_time (running at t*): one run (T_FIRST, above 3.28: its T* is about
    1.79e9) -> next (c); its bound (T_FIRST, about 2,700 steps) beats no base point -> not done."""
    c = std("time_running", "a run without end_time is not counted")
    s = [r for r in c.recs.values() if r["run_label"].startswith("simple_mu0950_") and r["tokens"] != T_FIRST][0]
    s.update(end_time=None, status="running")
    c.set_word("simple_mu0950", NOT_DONE)
    c.expect["states"] = {"simple_mu0950": "next"}
    return c


@case
def env_mismatch():
    c = std("env_mismatch", "Anvil - Bridges-2 mean 0.006: クラスタの不一致 (the judgment unchanged)")
    c.env_shift = 0.006
    c.expect["env"] = dict(verdict="クラスタの不一致", n_pairs=18)
    return c


@case
def env_one_pair():
    """Main levels' first-ten runs all after t* but one (0975 1/4x K 13000): 1 pair -> 判定できない; the main
    levels' fixed batches are next/missing or no points -> G9 for their configurations (curve 0 + missing >= 2)."""
    c = std("env_one_pair", "one pair: 判定できない")
    for r in c.recs.values():
        if r["role_name"] == "fixed" and r["level"] in MAIN and r["run_label"] != "fixed_mu0975_B131072_K13000":
            r["end_time"] = AFTER
    for k in W0_WORD:
        if not k.endswith("0950"):
            c.set_word(k, NOT_DONE, d_null=True)
    c.expect["main_conclusion"] = NOT_IN_TIME
    c.expect["env"] = dict(verdict="判定できない", n_pairs=1)
    return c


@case
def env_zero_pairs():
    c = std("env_zero_pairs", "no pair: 判定できない, mean null")
    for r in c.recs.values():
        if r["role_name"] == "fixed" and r["level"] in MAIN:
            r["end_time"] = AFTER
    for k in W0_WORD:
        if not k.endswith("0950"):
            c.set_word(k, NOT_DONE, d_null=True)
    c.expect["main_conclusion"] = NOT_IN_TIME
    c.expect["env"] = dict(verdict="判定できない", n_pairs=0)
    return c


# ----------------------------------------------------------------------------- stop cases (B.5, sec. 5, B.4 e)


def stop_case(name, desc, edit):
    c = std(name, desc, kind="stop")
    edit(c)
    c.expect = dict(stop=True)
    return c


@case
def stop_duplicate_label():
    def edit(c):
        r = c.get("fixed_mu0929_B262144_K6000")
        c.fixed("0929", 262144, 6000, r["final_val_loss_full"], c.job("dup"))
    return stop_case("stop_duplicate_label", "two counted runs of one label", edit)


@case
def stop_no_offset():
    def edit(c):
        c.no_offset = c.get("fixed_mu0975_B262144_K6500")["run_id"]
    return stop_case("stop_no_offset", "an end_time without its offset", edit)


@case
def stop_no_check_exit():
    def edit(c):
        c.get("fixed_mu0975_B524288_K3400")["check_exit"] = None
    return stop_case("stop_no_check_exit", "a complete fixed run by t* without check_exit (G12)", edit)


@case
def stop_odd_copy():
    def edit(c):
        r = [r for r in c.recs.values() if r["run_label"].startswith("simple_mu0975_")][0]
        r["open_fields"]["summary.json"]["last_eval_tokens"] = r["tokens"] - T_UNIT
    return stop_case("stop_odd_copy", "a complete run by t*, no point, not invalid (G12)", edit)


@case
def stop_inputs_after():
    def edit(c):
        c.input_added[3] = "2026-12-01 05:30:00 UTC"
    return stop_case("stop_inputs_after", "an s3_inputs.json line added after t* (G12)", edit)


@case
def stop_env_two_points():
    def edit(c):
        c.s2_extra.append(("0929", 1048576, 2050))
    return stop_case("stop_env_two_points", "stage 2's plan with two points at one (level, batch, K)", edit)


@case
def stop_env_no_point():
    def edit(c):
        c.s2_drop.append(("0975", 262144, 5925))
    return stop_case("stop_env_no_point", "stage 2's plan with no point at one (level, batch, K) (B.4 e)", edit)


@case
def stop_manifest_sha():
    def edit(c):
        def f(root):
            p = root / "input" / "s3_submissions.jsonl"
            p.write_bytes(p.read_bytes() + b"\n")
        c.after_write.append(f)
    return stop_case("stop_manifest_sha", "a copy whose SHA-256 is not the manifest's (B.5)", edit)


@case
def stop_check_path_unmapped():
    def edit(c):
        def f(root):
            m = json.loads((root / "manifest.json").read_text())
            k = sorted(m["check_path_map"])[0]
            del m["check_path_map"][k]
            (root / "manifest.json").write_bytes(jdump(m))
        c.after_write.append(f)
    return stop_case("stop_check_path_unmapped", "a check_path not in check_path_map (B.5)", edit)


@case
def stop_inputs_sha():
    def edit(c):
        def f(root):
            p = sorted((root / "input" / "inputs_files").glob("0_*"))[0]
            data = json.loads(p.read_text())
            data["note"] = "changed"
            p.write_bytes(jdump(data))
            m = json.loads((root / "manifest.json").read_text())
            for x in m["files"]:
                if x["copy"] == f"input/inputs_files/{p.name}":
                    x["sha256"] = sha(p.read_bytes())
            (root / "manifest.json").write_bytes(jdump(m))
        c.after_write.append(f)
    return stop_case("stop_inputs_sha", "an s3_inputs.json file whose SHA-256 is not its line's (B.5)", edit)


# ============================================================================= main


def main(argv=None):
    global L, P, FIRST_TEN
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--repo", required=True, help="the repo root (its scripts are imported, nothing is written)")
    ap.add_argument("--out", required=True, help="a new folder for the cases")
    ap.add_argument("--scripts", help="the repo's scripts folder (default <repo>/scripts)")
    ap.add_argument("--base-json", help="the 4-point JSON (default <repo>/" + BASE_REL + ")")
    ap.add_argument("--only", nargs="*", help="only these cases")
    args = ap.parse_args(argv)
    sys.path.insert(0, str(Path(args.scripts or Path(args.repo) / "scripts").resolve()))
    import track3_muonh_s3_ledger as L_  # noqa: E402
    import track3_muonh_s3_plan as P_  # noqa: E402
    L, P, FIRST_TEN = L_, P_, L_.FIRST_TEN
    base_raw = Path(args.base_json or Path(args.repo) / BASE_REL).read_bytes()
    if sha(base_raw) != BASE_SHA:
        raise SystemExit(f"the 4-point JSON is not {BASE_SHA[:8]}...")
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} exists; nothing is written")
    out.mkdir(parents=True)
    index = dict(generator_sha256=sha(Path(__file__).read_bytes()), cases=[])
    for fn in CASES:
        if args.only and fn.__name__ not in args.only:
            continue
        c = fn()
        if c.name != fn.__name__:
            raise SystemExit(f"{fn.__name__} made {c.name}")
        plan_sha = c.write(out, base_raw)
        index["cases"].append(dict(name=c.name, kind=c.kind, desc=c.desc, s2_plan_sha256=plan_sha, expect=c.expect))
    (out / "index.json").write_bytes(jdump(index))
    print(f"{len(index['cases'])} cases in {out}")
    return 0


L = P = None
FIRST_TEN = {}

if __name__ == "__main__":
    sys.exit(main())
