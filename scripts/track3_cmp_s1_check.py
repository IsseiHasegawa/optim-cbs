"""exp03 TODO12 stage 1: the analysis of the check job (spec 14-1 sec. 9 with revisions 1 to 3, todo/todo12.md tests
B0-B7, ctl, the record's values and the record's rows). CPU only: every save is read with map_location="cpu".

    python scripts/track3_cmp_s1_check.py b0 --out <job dir>/b0_shards.json
        (run where data/fineweb10B is) B0: the shard plan and the reserved-shard check of every condition of stage 3-1
        (both pairs, both methods, every batch of the table, K = 1, 2 and 4 x ref_steps), without a GPU
    python scripts/track3_cmp_s1_check.py check <job dir>
        ctl, B1-B7, the record's values, the record's rows, the values recorded only and the copy of B0, written to
        <job dir>/todo12_s1_check.json (never replaced); the comparisons of ctl, B4 and B5 are
        scripts/track3_probe_compare.py itself (run unchanged, outputs in <job dir>/analysis/). <job dir> is the job's
        $PROJECT/runs/exp03/exp03-todo12-s1-check_j<jobid> (CLAUDE.md sec. 6); the sub-runs' ledgers are read from
        $PROJECT/ledger/runs/ of the same $PROJECT
    python scripts/track3_cmp_s1_check.py thresholds
        prints the thresholds below and whether they are confirmed

The names of the saved matrices: track3_probe.py's saves hold no names. The matrices' names are hparams.json's
cmp.params (model.named_parameters() order) restricted to the 2D parameters of the blocks, then put in the order of
Muon's and MuonH's stable sort, sorted(params, key=lambda x: x.size(), reverse=True); the auxiliary AdamW's groups are
named in the order of the line that makes them (embed, head, the parameters with ndim < 2).

The verdicts: pass, fail, held (revision 2, R10: a bitwise verdict of a pair whose ctl does not agree; never counted
as a pass) and missing (an input is absent; for ctl, B4 and B5 also a run that did not reach PROBE_STOP or whose ledger
is not complete, R13). verdicts.stage1 is incomplete while a verdict is anything but pass or fail or a ctl does not
agree, else fail if a verdict is fail, else pass. recorded_only holds values that are not verdicts (revision 3, R22):
it is outside verdicts, so stage1 never counts it.

Exit 0: written (the verdicts are in the file, they do not set the exit code); 1: an input could not be read at all;
2: the output exists.
"""
import argparse
import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import track3_cmp_hparams as H  # noqa: E402
import track3_cmp_ledger as CL  # noqa: E402  (the table of the sub-runs, s1-env and the ledgers' names)
import track3_probe_compare as PC  # noqa: E402  (read only: same_value is used for B2-0, B2-1 and B3)

# ----------------------------------------------------------------------------- the thresholds (spec 14-1 sec. 9)
# todo12.md "確定した基準". The six constants below: 2026-11-03 00:32 EST ユーザー確認、spec 14-1 改定2. They are not
# changed after any result is seen; a change needs a revision of spec 14-1 and todo12.md first.
THRESHOLDS_CONFIRMED = True
B2W_MAX_ULP = 4  # max |W_1(muonw) - ref| in float32 ulps of max(|W_0|, |ref|), element by element (revision 1, R1)
B2H_NORM_MAX = 1e-5  # max | |W_1(muonh)| / |W_0| - 1 |
B2H_ANGLE_REL_MAX = 2e-2  # max | phi_real / phi_pred - 1 | (revision 2, R15; the candidate was 1e-2)
B7_LIMIT = 0.02  # r = (record seconds / rows) / (seconds per step without the record, steps 125-250) (R14)
RECORD_REL_MAX = 1e-9  # row 0 of the matrix record against the saves at s = 0 and 1, relative error (R16)

REPO = Path(__file__).resolve().parent.parent
COMPARE = REPO / "scripts" / "track3_probe_compare.py"
OUT_NAME, B0_NAME, ANALYSIS_DIR = "todo12_s1_check.json", "b0_shards.json", "analysis"
PASS, FAIL, HELD, MISSING, NO_LIMIT = "pass", "fail", "held", "missing", "no limit decided"
INCOMPLETE = "incomplete"  # verdicts.stage1 (R10)
PAIRS = {"w": ("muonw", "muon1"), "h": ("muonh", "muon2")}
CTL = {"w": ("det-muonw", "det2-muonw"), "h": ("det-muonh", "det2-muonh")}
B2_RUNS = {"w": ("det-muonw", "det-muon1"), "h": ("det-muonh", "det-muon2")}
B4_RUNS = {"w": ("det-muonw", "rst-muon1"), "h": ("det-muonh", "rst-muon2")}
B5_RUNS = {"w": ("det-muonw", "norec-muonw"), "h": ("det-muonh", "norec-muonh")}
B6_RUNS = ("short-muonw", "short-muon1", "short-muonh", "short-muon2")
B7_RUNS = {"w": ("short-muonw", "shortnorec-muonw"), "h": ("short-muonh", "shortnorec-muonh")}
B7_STEPS = (125, 250)
B6_STEPS = 250  # rows of the matrix record and the last eval of the short runs
B6_EVALS = (0, 125, 250)  # R9: the val loss goes down in this order
B6_ZERO_ROWS = (0, 1)  # R9: the rows where pair w's 24 "proj" matrices are still 0
RECORD_RUNS = ("det-muonw", "det-muon1", "det-muonh", "det-muon2")  # R16
# The record's rows: spec 14-1 revision 3, R21, 2026-11-03 02:10 EST, before any result. Every sub-run with the record
# but seed1-muonw (no rows; it serves B1 only): 12 sub-runs
RECORD_ROW_RUNS = tuple(s["name"] for s in CL.S1_SUBRUNS if s["record"] and s["name"] != "seed1-muonw")
NORM_DRIFT_RUNS = ("det-muonh", "det2-muonh", "rst-muon2", "short-muonh")  # R22, recorded only: those with Hyperball
B2_KEYS = {"w": {(1, 0, "weight_decay")}, "h": {(1, 0, "lr"), (1, 0, "initial_lr"), (1, 0, "hyperball")}}
ZERO_INIT = (".attn.proj.weight", ".mlp.proj.weight")  # pair w: "proj" weights start at 0 (#36 lines 281-282)
N_ZERO_INIT = 24
AUX_GROUPS = ("embed", "head", "scalars")  # the auxiliary AdamW's groups, in the order the copies make them
K_MULTS = (1, 2, 4)
TRAIN_PATTERN = "data/fineweb10B/fineweb_train_*.bin"


def thresholds():
    return dict(confirmed=THRESHOLDS_CONFIRMED, b2w_max_ulp=B2W_MAX_ULP, b2h_norm_max=B2H_NORM_MAX,
                b2h_angle_rel_max=B2H_ANGLE_REL_MAX, b7_limit=B7_LIMIT, record_rel_max=RECORD_REL_MAX,
                status="confirmed with the user (2026-11-03 00:32 EST, spec 14-1 revision 2)" if THRESHOLDS_CONFIRMED
                else "candidates of todo12.md, not yet confirmed: every verdict is provisional")


def is_number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def clean(v):
    """A copy of v that json.dumps(allow_nan=False) accepts: a non-finite float becomes its repr."""
    if isinstance(v, float) and not math.isfinite(v):
        return repr(v)
    if isinstance(v, dict):
        return {str(k): clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    return v


# ----------------------------------------------------------------------------- B0 (spec 14-1 sec. 8)

def b0(out):
    """Every condition of stage 3-1 through sweep.shard_plan and cmp.reserved, in the current directory."""
    import track3_cmp_common as cmp
    import track3_sweep_common as sweep
    rows = []
    for pair, table in (("w", H.TABLE_W), ("h", H.TABLE_H)):
        for (setting, batch), row in table.items():
            for method in PAIRS[pair]:
                for m in K_MULTS:
                    K = row.ref_steps * m
                    r = dict(pair=pair, method=method, setting=setting, batch_tokens=batch, train_steps=K,
                             k_mult=m, ok=False)
                    try:
                        plan = sweep.shard_plan(TRAIN_PATTERN, batch, K)
                        r.update(shards_used=plan["shards_used"], consumed_tokens=plan["consumed_tokens"])
                        res = cmp.reserved(plan)
                        r.update(first_reserved_index=res["first_index"], n_blocks=res["n_blocks"], ok=True)
                    except SystemExit as e:
                        r["error"] = str(e)
                    rows.append(r)
    result = dict(test="B0", cwd=str(Path.cwd()), conditions=len(rows), failed=sum(not r["ok"] for r in rows),
                  max_shards_used=max((r.get("shards_used") or 0) for r in rows), rows=rows,
                  verdict=PASS if all(r["ok"] for r in rows) else FAIL, made=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    with open(out, "x") as f:
        f.write(json.dumps(clean(result), indent=1, allow_nan=False) + "\n")
    return result


# ----------------------------------------------------------------------------- names (spec 14-1 sec. 9)

def matrix_order(params):
    """The names of Muon's (MuonH's) single group, in its order: the blocks' 2D parameters in model order, then the
    stable sort by size, largest first. params: [[name, shape, dtype]] in model.named_parameters() order."""
    mats = [(n, tuple(s)) for n, s, _ in params if n.startswith("blocks.") and len(s) == 2]
    return [n for n, _ in sorted(mats, key=lambda x: x[1], reverse=True)]  # sorted() is stable with reverse=True


def group_names(params):
    """[[names of each group] of AdamW, [names] of Muon/MuonH], as the copies make them."""
    small = [n for n, s, _ in params if len(s) < 2]
    return [[["embed.weight"], ["proj.weight"], small], [matrix_order(params)]]


def check_names(names, save, params):
    """Problems (empty if the names fit): the saved shapes against the shapes the names have."""
    shape = {n: list(s) for n, s, _ in params}
    problems = []
    for oi, (opt, ns) in enumerate(zip(save["optimizers"], names)):
        for gi, (g, gn) in enumerate(zip(opt["groups"], ns)):
            if len(gn) != len(g["shapes"]):
                problems.append(f"optimizer {oi} group {gi}: {len(g['shapes'])} parameters, {len(gn)} names")
            elif [shape[n] for n in gn] != [list(s) for s in g["shapes"]]:
                problems.append(f"optimizer {oi} group {gi}: the shapes differ from the names' shapes")
    return problems


# ----------------------------------------------------------------------------- inputs

def read_json(path):
    try:
        return json.loads(Path(path).read_text()), None
    except (OSError, ValueError) as e:
        return None, f"{path}: {type(e).__name__}: {e}"


def hparams(job, sub):
    return read_json(Path(job) / sub / "sweep" / "hparams.json")


def load_save(job, sub, s):
    path = Path(job) / sub / "probe" / f"s{s:06d}.pt"
    if not path.is_file():
        return None, f"{path} is missing"
    return torch.load(path, map_location="cpu", weights_only=True), None


def eval_rows(job, sub):
    """{step: (val_loss, train_time_s)} of <sub>/sweep/metrics.jsonl."""
    path = Path(job) / sub / "sweep" / "metrics.jsonl"
    out = {}
    try:
        for line in path.read_text().splitlines():
            if line.strip():
                try:
                    r = json.loads(line)
                except ValueError:
                    continue  # a line cut by the end of the process
                if r.get("kind") == "eval":
                    out[r["step"]] = (r["val_loss"], r["train_time_s"])
    except OSError as e:
        return None, f"{path}: {e}"
    return out, None


def geometry(job, sub):
    """(rows as a float64 tensor of shape (n, 145), meta) of <sub>/sweep/matrix_geometry.*, or (None, problem)."""
    d = Path(job) / sub / "sweep"
    meta, problem = read_json(d / "matrix_geometry.json")
    if problem:
        return None, problem
    data = (d / "matrix_geometry.f64").read_bytes()
    n = meta["values_per_row"]
    if len(data) != meta["rows"] * n * 8:
        return None, f"{d / 'matrix_geometry.f64'}: {len(data)} bytes, {meta['rows']} x {n} x 8 expected"
    rows = torch.frombuffer(bytearray(data), dtype=torch.float64).reshape(meta["rows"], n) if data else (
        torch.empty((0, n), dtype=torch.float64))
    return (rows, meta), None


def ledger_place(job):
    """(ledger dir, job id, problem): <job dir> is $PROJECT/runs/exp03/exp03-todo12-s1-check_j<jobid> (CLAUDE.md
    sec. 6, the job's WORK), so the ledgers are $PROJECT/ledger/runs/<run_id>.json."""
    job = Path(job).absolute()
    m = re.fullmatch(rf"{re.escape(CL.JOB_NAME1)}_j([0-9]+)", job.name)
    if not m or job.parent.name != "exp03" or job.parent.parent.name != "runs":
        return None, None, f"{job} is not $PROJECT/runs/exp03/{CL.JOB_NAME1}_j<jobid>: the ledgers cannot be found"
    return job.parents[2] / "ledger" / "runs", m[1], None


def run_finished(job, sub):
    """Problems, empty if <sub> ran to its PROBE_STOP (probe_meta.json, and a save at every PROBE_STEPS) and its ledger
    is complete (spec 14-1 revision 2, R13)."""
    plan = CL.S1_BY_NAME[sub]
    steps, stop = list(plan["probe_steps"]), max(plan["probe_steps"])
    probe = Path(job) / sub / "probe"
    problems = []
    meta, problem = read_json(probe / "probe_meta.json")
    if problem:
        problems.append(problem)
    elif not (meta.get("stop") == stop and meta.get("stopped_at") == stop and meta.get("saved") == steps):
        problems.append(f"{sub}: probe_meta.json has stop {meta.get('stop')!r}, stopped_at {meta.get('stopped_at')!r} "
                        f"and saved {meta.get('saved')!r}; the sub-run's PROBE_STOP is {stop}, PROBE_STEPS {steps}")
    absent = [s for s in steps if not (probe / f"s{s:06d}.pt").is_file()]
    if absent:
        problems.append(f"{sub}: no save at s = {', '.join(map(str, absent))}")
    ledger_dir, job_id, problem = ledger_place(job)
    if problem:
        problems.append(problem)
    else:
        rid = CL.s1_run_id(sub, job_id)
        rec, problem = read_json(ledger_dir / f"{rid}.json")
        if problem:
            problems.append(problem)
        elif not (rec.get("status") == "complete" and rec.get("sub_run") == sub and str(rec.get("job_id")) == job_id):
            problems.append(f"{sub}: the ledger {rid} has status {rec.get('status')!r}, sub_run {rec.get('sub_run')!r} "
                            f"and job_id {rec.get('job_id')!r} (complete, {sub} and {job_id} needed)")
    return problems


# ----------------------------------------------------------------------------- math of B2

def stable_angle(w0, w1):
    """phi between w0 and w1 by the formula of track3_cmp_common.MatrixRecorder, in float64 (nan if |w0| = 0)."""
    a, b = w0.double().reshape(-1), w1.double().reshape(-1)
    n2 = torch.dot(a, a)
    if n2 == 0:
        return math.nan
    dot = torch.dot(a, b)
    t = b - (dot / n2) * a
    return math.atan2(math.sqrt(float(torch.dot(t, t))), float(dot / n2.sqrt()))


def ulp32(x):
    """The float32 spacing at |x|, as float64."""
    ax = x.abs().float()
    return (torch.nextafter(ax, torch.full_like(ax, math.inf)) - ax).double()


def wd_ulps(w0, w1_muonw, w1_muon1, lr, wd):
    """(max |W_1(muonw) - ref| / ulp(max(|W_0|, |ref|)), the verdict's measure (spec 14-1 revision 1, R1); the same
    difference in ulps of ref, kept for reference only; W_0 and ref at the element of the verdict's maximum).
    ref = fl32(fl32(W_0 x fl32(1 - lr wd)) + (W_1(muon1) - W_0)) on the CPU in float32, in the order of Muon.step
    (p.mul_ then p.add_). Where W_0 and the step nearly cancel (|ref| much smaller than |W_0|), W_1(muon1) - W_0
    carries a float32 rounding of the size of ulp(W_0) into ref, so the count in ulps of ref grows there for a correct
    step as well; counted at the scale of max(|W_0|, |ref|) it does not."""
    c = torch.tensor(1 - lr * wd, dtype=torch.float32)
    ref = (w0.float() * c) + (w1_muon1.float() - w0.float())
    err = (w1_muonw.double() - ref.double()).abs()
    scale = err / ulp32(torch.maximum(w0.float().abs(), ref.abs()))
    k = int(scale.reshape(-1).argmax())
    of_ref = err / ulp32(ref)
    return float(scale.max()), float(of_ref.max()), dict(w0=float(w0.reshape(-1)[k]), ref=float(ref.reshape(-1)[k]))


def hyperball_errors(w0, w1_muonh, w1_muon2, lr_h):
    """(| |W_1(muonh)| / |W_0| - 1 |, | phi_real / phi_pred - 1 |, phi_real, phi_pred). phi_pred = atan2(lr s, 1 - lr c)
    with c = cos(W_0, d), d = W_0 - W_1(muon2) (the direction of muon2's step, U's), s = sqrt(1 - c^2) (the formula of
    Xiao et al.'s reconstructed_angle_muonh)."""
    a = w0.double().reshape(-1)
    nw0 = math.sqrt(float(torch.dot(a, a)))
    if nw0 == 0:
        return math.nan, math.nan, math.nan, math.nan
    h = w1_muonh.double().reshape(-1)
    norm_err = abs(math.sqrt(float(torch.dot(h, h))) / nw0 - 1)
    d = a - w1_muon2.double().reshape(-1)
    c = float(torch.dot(a, d)) / (nw0 * math.sqrt(float(torch.dot(d, d))))
    s = math.sqrt(max(0.0, 1 - c * c))
    pred = math.atan2(lr_h * s, 1 - lr_h * c)
    real = stable_angle(w0, w1_muonh)
    return norm_err, abs(real / pred - 1), real, pred


def maximum(values):
    """(max value, name) over {name: value}, nan counting as the largest."""
    if not values:
        return None, None
    name = max(values, key=lambda n: math.inf if math.isnan(values[n]) else values[n])
    return values[name], name


def rel_error(x, ref):
    """|x - ref| / |ref|; 0 if both are exactly 0; inf if only ref is 0 or either is not finite."""
    if not (math.isfinite(x) and math.isfinite(ref)):
        return math.inf
    if ref == 0:
        return 0.0 if x == 0 else math.inf
    return abs(x - ref) / abs(ref)


def is_zero(t):
    """t is a tensor whose every entry is exactly 0."""
    return isinstance(t, torch.Tensor) and bool((t == 0).all())


def exactly(saved, want):
    """A setting of a save equals the value resolve() gives: numbers by ==, bools only to bools, sequences entry by
    entry (the copies pass betas as a tuple)."""
    if isinstance(saved, (list, tuple)) and isinstance(want, (list, tuple)):
        return len(saved) == len(want) and all(exactly(x, y) for x, y in zip(saved, want))
    if isinstance(saved, bool) or isinstance(want, bool):
        return isinstance(saved, bool) and isinstance(want, bool) and saved == want
    return is_number(saved) and is_number(want) and saved == want


def resolved_settings(job, sub):
    """[[{key: value} of each group] of AdamW, of Muon/MuonH]: what track3_cmp_hparams.resolve gives for the CMP_* of
    <sub> (the values of track3_cmp_ledger.py s1-env), for the keys of spec 14-1 revision 2, R11. At s = 0 the lr is
    initial_lr: the schedule's factor at step 0 is 1.0 for every cooldown_frac of the table."""
    import track3_cmp_common as cmp
    env = CL.s1_env(sub, Path(job) / sub, "0", Path(job))
    pair = CL.PAIR_OF[env["CMP_METHOD"]]
    cfg = cmp.load_config(pair, {k: v for k, v in env.items() if k.startswith("CMP_")})
    hp, _ = H.resolve(pair, cfg, int(env["SWEEP_BATCH_TOKENS"]))
    aux = [dict(lr=x, initial_lr=x, betas=(hp.adam_beta1, hp.adam_beta2), eps=hp.adam_eps, weight_decay=hp.adam_wd)
           for x in (hp.adam_lr_embed, hp.adam_lr_head, hp.adam_lr_scalar)]
    matrices = dict(lr=hp.muon_lr, initial_lr=hp.muon_lr, mu=hp.muon_mu)
    if pair == "w":
        matrices.update(weight_decay=hp.muon_wd)
    else:
        matrices.update(hyperball=hp.hyperball, cooldown_frac=hp.matrix_cooldown_frac)
    return [aux, [matrices]]


def settings_against_resolve(save, want):
    """[one row per compared key]: the group settings of a save at s = 0 against resolved_settings."""
    rows = []
    for oi, groups in enumerate(want):
        for gi, keys in enumerate(groups):
            try:
                cfg = save["optimizers"][oi]["groups"][gi]["config"]
            except (IndexError, KeyError):
                cfg = {}
            for key, value in keys.items():
                rows.append(dict(optimizer=oi, group=gi, group_name=AUX_GROUPS[gi] if oi == 0 else "matrices", key=key,
                                 saved=repr(cfg[key]) if key in cfg else "absent", resolved=repr(value),
                                 equal=key in cfg and exactly(cfg[key], value)))
    return rows


# ----------------------------------------------------------------------------- the tests

def compare(job, a, b, name):
    """track3_probe_compare.py (unchanged) on <job>/<a> and <job>/<b>; its output is kept in <job>/analysis/. Only
    when both runs reached PROBE_STOP and their ledgers are complete; otherwise missing, not a mismatch (R13)."""
    problems = run_finished(job, a) + run_finished(job, b)
    if problems:
        return dict(runs=[a, b], verdict=MISSING, problems=problems)
    out_dir = Path(job) / ANALYSIS_DIR
    out_dir.mkdir(exist_ok=True)
    out = out_dir / f"compare_{name}.json"
    reused = out.exists()
    if not reused:
        code = subprocess.run([sys.executable, str(COMPARE), str(Path(job) / a), str(Path(job) / b), "--out",
                               str(out)], capture_output=True, text=True).returncode
        if code > 1 or not out.exists():
            return dict(runs=[a, b], verdict=MISSING, problem=f"track3_probe_compare.py exit {code}")
    r, problem = read_json(out)
    if problem:
        return dict(runs=[a, b], verdict=MISSING, problem=problem)
    return dict(runs=[a, b], file=str(out), reused=reused, verdict=r["verdict"], reasons=r["reasons"],
                differing_total=r["differing_total"], first_difference=r["first_difference"],
                steps=r["steps_a"], per_step=r["per_step"],
                config_s0_differing=len(r["config_s0_differences"] or []),
                val_loss_common_steps=r["val_loss"]["common_steps"],
                val_loss_differing_steps=r["val_loss"]["differing_steps"])


def ctl_first_difference(r):
    """(the first s at which the two ctl runs differ, None if no difference is found; whether they agree at s = 0 and
    1): the saves, the group settings at s = 0 and the val loss lines (the line of step k is made from the weights
    after k updates). Agreeing at s = 0 and 1 needs both saves compared without a difference and the val loss line of
    step 0 in both logs and the same (spec 14-1 revision 2, R10)."""
    if r["verdict"] not in (PASS, FAIL):
        return None, False
    per = {p["s"]: p["differing"] for p in r["per_step"]}
    found = [s for s, d in per.items() if d] + ([0] if r["config_s0_differing"] else []) + list(
        r["val_loss_differing_steps"])
    agree = (all(per.get(s) == 0 for s in (0, 1)) and not r["config_s0_differing"]
             and 0 in r["val_loss_common_steps"] and not any(s <= 1 for s in r["val_loss_differing_steps"]))
    return (min(found) if found else None), agree


def test_b1(job):
    """Spec 14-1 revision 2, R17: per pair the init_sha256 of every seed 0 sub-run (det and normal mode) is the same,
    and seed1-muonw's differs from det-muonw's. fail if a difference is found, else missing if a hash is absent."""
    sha, problems = {}, []
    for s in CL.S1_BY_NAME:
        hp, p = hparams(job, s)
        sha[s] = (hp or {}).get("cmp", {}).get("init_sha256")
        if p:
            problems.append(p)
    seed0 = {}
    for pair in PAIRS:
        subs = [s["name"] for s in CL.S1_SUBRUNS if CL.PAIR_OF[s["method"]] == pair and s["seed"] == 0]
        distinct = sorted({sha[s] for s in subs if sha[s]})
        seed0[pair] = dict(sub_runs=subs, absent=[s for s in subs if not sha[s]], distinct_hashes=distinct,
                           same=len(distinct) <= 1)
    differs = sha["seed1-muonw"] != sha["det-muonw"] if sha["seed1-muonw"] and sha["det-muonw"] else None
    if any(not g["same"] for g in seed0.values()) or differs is False:
        verdict = FAIL
    elif any(g["absent"] for g in seed0.values()) or differs is None:
        verdict = MISSING
    else:
        verdict = PASS
    return dict(init_sha256=sha, seed0=seed0, seed1_differs=differs, problems=problems, verdict=verdict)


def config_diffs(sa, sb):
    out = []
    for oi, (oa, ob) in enumerate(zip(sa["optimizers"], sb["optimizers"])):
        for gi, (ga, gb) in enumerate(zip(oa["groups"], ob["groups"])):
            ca, cb = ga["config"], gb["config"]
            for key in sorted(set(ca) | set(cb)):
                if key not in ca or key not in cb or not PC.same_value(ca[key], cb[key])[0]:
                    out.append((oi, gi, key, repr(ca.get(key)), repr(cb.get(key))))
    return out


def test_b2_b3(job, pair):
    """B2-0, B2-1, B2-w or B2-h, and B3 of one pair."""
    a, b = B2_RUNS[pair]
    hp, problem = hparams(job, a)
    if problem:
        return dict(runs=[a, b], verdict=MISSING, problem=problem), dict(runs=[a, b], verdict=MISSING)
    params = hp["cmp"]["params"]
    names = group_names(params)
    out = dict(runs=[a, b])
    sa0, pa = load_save(job, a, 0)
    sb0, pb = load_save(job, b, 0)
    if pa or pb:
        return dict(out, verdict=MISSING, problem=pa or pb), dict(runs=[a, b], verdict=MISSING)
    out["name_problems"] = check_names(names, sa0, params) + check_names(names, sb0, params)
    # B2-0: the group settings at s = 0, key by key in the pair, and each run's values against resolve() (R11)
    diffs = config_diffs(sa0, sb0)
    got = {(o, g, k) for o, g, k, _, _ in diffs}
    values, values_ok, compared = {}, True, []
    for run, save in ((a, sa0), (b, sb0)):
        try:
            rows = settings_against_resolve(save, resolved_settings(job, run))
        except (SystemExit, CL.LedgerError) as e:
            values[run] = dict(problem=f"the values of resolve() cannot be made: {e}")
            values_ok = False
            continue
        compared = [dict(optimizer=x["optimizer"], group=x["group"], group_name=x["group_name"], key=x["key"])
                    for x in rows]
        values[run] = dict(compared=len(rows), differing=[x for x in rows if not x["equal"]])
        values_ok = values_ok and not values[run]["differing"]
    out["b2_0"] = dict(differing=[dict(optimizer=o, group=g, key=k, a=x, b=y) for o, g, k, x, y in diffs],
                       expected=sorted([list(k) for k in B2_KEYS[pair]]), keys_differ_as_decided=got == B2_KEYS[pair],
                       values_against_resolve=values, keys_compared_with_resolve=compared,
                       values_equal_resolve=values_ok, verdict=PASS if got == B2_KEYS[pair] and values_ok else FAIL)
    ga0, gb0 = sa0["optimizers"][1]["groups"][0], sb0["optimizers"][1]["groups"][0]
    lr, wd = ga0["config"]["lr"], ga0["config"].get("weight_decay")  # the lr of update 0 (s = 0)
    lr_b = gb0["config"]["lr"]
    w0 = ga0["params"]
    w0_same = all(PC.same_value(x, y)[0] for x, y in zip(w0, gb0["params"]))
    out["w0_same_in_pair"] = w0_same
    del sb0, gb0
    sa1, pa = load_save(job, a, 1)
    sb1, pb = load_save(job, b, 1)
    if pa or pb:
        out["problem"] = pa or pb
        return dict(out, verdict=MISSING), dict(runs=[a, b], verdict=MISSING)
    ga1, gb1 = sa1["optimizers"][1]["groups"][0], sb1["optimizers"][1]["groups"][0]
    mnames = names[1][0]
    # B2-1: the momentum of every matrix after the first update
    mom_diff = [mnames[i] for i, (x, y) in enumerate(zip(ga1["state"], gb1["state"]))
                if not PC.same_value(x.get("momentum"), y.get("momentum"))[0]]
    out["b2_1"] = dict(matrices=len(mnames), differing=mom_diff, verdict=PASS if not mom_diff else FAIL)
    if pair == "w":
        ulps, of_ref, at, zero_diff, zero = {}, {}, {}, [], []
        for i, n in enumerate(mnames):
            if float(w0[i].double().square().sum()) == 0:
                zero.append(n)
                if not PC.same_value(ga1["params"][i], gb1["params"][i])[0]:
                    zero_diff.append(n)
            else:
                ulps[n], of_ref[n], at[n] = wd_ulps(w0[i], ga1["params"][i], gb1["params"][i], lr, wd)
        worst, where = maximum(ulps)
        zero_ok = len(zero) == N_ZERO_INIT and all(n.endswith(ZERO_INIT) for n in zero) and not zero_diff
        ulp_ok = worst is not None and worst <= B2W_MAX_ULP
        # R12: the step 0 gradients are 0 (the head starts at 0), so after it every momentum is exactly 0 and the 24
        # matrices that start at 0 are still exactly 0, in both runs
        momentum_nonzero = {run: [mnames[i] for i, st in enumerate(g1["state"]) if not is_zero(st.get("momentum"))]
                            for run, g1 in ((a, ga1), (b, gb1))}
        zero_w1_nonzero = {run: [n for n in zero if not is_zero(g1["params"][mnames.index(n)])]
                           for run, g1 in ((a, ga1), (b, gb1))}
        start_ok = (not any(momentum_nonzero.values()) and not any(zero_w1_nonzero.values())
                    and len(zero) == N_ZERO_INIT)
        ok = ulp_ok and zero_ok and start_ok
        out["b2_w"] = dict(lr=lr, weight_decay=wd, measure="ulps of max(|W_0|, |ref|) (spec 14-1 revision 1, R1)",
                           max_ulp=worst, max_matrix=where, threshold_ulp=B2W_MAX_ULP, at_max=at.get(where),
                           ulp_ok=ulp_ok, per_matrix_ulp=ulps, zero_norm_matrices=zero, zero_norm_differing=zero_diff,
                           zero_norm_ok=zero_ok, momentum_not_zero_at_s1=momentum_nonzero,
                           zero_norm_matrices_not_zero_at_s1=zero_w1_nonzero, start_ok=start_ok,
                           verdict=PASS if ok else FAIL,
                           reference_only=dict(
                               note="not the verdict: the same difference in ulps of ref (the measure before R1)",
                               max_ulp_ref_scale=maximum(of_ref)[0], max_matrix=maximum(of_ref)[1],
                               per_matrix=of_ref))
    else:
        lr_h = lr
        norm, angle, real, pred = {}, {}, {}, {}
        for i, n in enumerate(mnames):
            norm[n], angle[n], real[n], pred[n] = hyperball_errors(w0[i], ga1["params"][i], gb1["params"][i], lr_h)
        (nmax, nwhere), (amax, awhere) = maximum(norm), maximum(angle)
        ok = nmax <= B2H_NORM_MAX and amax <= B2H_ANGLE_REL_MAX
        out["b2_h"] = dict(lr_muonh=lr_h, lr_muon2=lr_b, norm_max=nmax, norm_max_matrix=nwhere,
                           angle_rel_max=amax, angle_rel_max_matrix=awhere, thresholds=dict(
                               norm=B2H_NORM_MAX, angle_rel=B2H_ANGLE_REL_MAX), per_matrix=dict(
                               norm=norm, angle_rel=angle, phi_real=real, phi_pred=pred),
                           verdict=PASS if ok else FAIL)
    # B3: the auxiliary AdamW after the first update, parameters and every state entry
    b3_diff = []
    for gi, (x, y) in enumerate(zip(sa1["optimizers"][0]["groups"], sb1["optimizers"][0]["groups"])):
        for pi, (px, py) in enumerate(zip(x["params"], y["params"])):
            if not PC.same_value(px, py)[0]:
                b3_diff.append(dict(group=gi, param=names[0][gi][pi], item="param"))
            for key in sorted(set(x["state"][pi]) | set(y["state"][pi])):
                if not PC.same_value(x["state"][pi].get(key), y["state"][pi].get(key))[0]:
                    b3_diff.append(dict(group=gi, param=names[0][gi][pi], item=f"state.{key}"))
    b3 = dict(runs=[a, b], tensors=sum(len(g["params"]) for g in sa1["optimizers"][0]["groups"]),
              differing=b3_diff, verdict=PASS if not b3_diff else FAIL)
    out["verdict"] = b2_verdict(out)
    return out, b3


def b2_verdict(b2, held=False):
    """The verdict of one pair's B2 from its parts: fail if the names do not fit or a part is fail, or W_0 differs in
    the pair (held instead when the pair's s <= 1 verdicts are held); else missing, else held, else pass."""
    parts = [b2[k]["verdict"] for k in ("b2_0", "b2_1", "b2_w", "b2_h") if k in b2]
    if b2["name_problems"] or FAIL in parts or (not b2["w0_same_in_pair"] and not held):
        return FAIL
    if MISSING in parts:
        return MISSING
    if HELD in parts or not b2["w0_same_in_pair"]:
        return HELD
    return PASS


def test_b6(job):
    """Spec 14-1 revision 2, R9: the only values left out of "finite" are pair w's angles of the 24 matrices that start
    at 0 (attn.proj, mlp.proj by name) in rows 0 and 1 where that row's norm is exactly 0, all 48 of them NaN; from
    row 2 on those 24 norms are above 0; the val loss goes down from step 0 to 125 to 250; 250 rows."""
    out = {}
    for sub in B6_RUNS:
        pair = "w" if sub.endswith(("muonw", "muon1")) else "h"
        evals, p1 = eval_rows(job, sub)
        geo, p2 = geometry(job, sub)
        if p1 or p2:
            out[sub] = dict(verdict=MISSING, problems=[p for p in (p1, p2) if p])
            continue
        rows, meta = geo
        n = (meta["values_per_row"] - 1) // 2
        names = meta["names"]
        zero_cols = [j for j, x in enumerate(names) if x.endswith(ZERO_INIT)] if pair == "w" else []
        finite = torch.isfinite(rows)
        excluded = []
        for r in B6_ZERO_ROWS:
            if pair == "w" and r < len(rows) and rows[r, 0] == r:
                for j in zero_cols:
                    if rows[r, 1 + j] == 0 and math.isnan(float(rows[r, 1 + n + j])):
                        finite[r, 1 + n + j] = True  # |W_t| = 0: the angle is NaN by definition; left out
                        excluded.append([r, names[j]])
        bad = (~finite).nonzero().tolist()
        vals = [v for _, (v, _) in sorted(evals.items())]
        all_finite = all(is_number(v) for v in vals)
        drops = (all(s in evals and is_number(evals[s][0]) for s in B6_EVALS)
                 and all(evals[x][0] > evals[y][0] for x, y in zip(B6_EVALS, B6_EVALS[1:])))
        excl_ok = pair == "h" or (len(zero_cols) == N_ZERO_INIT
                                  and len(excluded) == len(B6_ZERO_ROWS) * N_ZERO_INIT)
        later = rows[len(B6_ZERO_ROWS):, [1 + j for j in zero_cols]] > 0  # NaN is not above 0
        not_above_0 = sorted({names[zero_cols[j]] for j in (~later).nonzero()[:, 1].tolist()}) if zero_cols else []
        ok = all_finite and not bad and drops and len(rows) == B6_STEPS and excl_ok and not not_above_0
        out[sub] = dict(val_loss={str(s): v for s, (v, _) in sorted(evals.items())}, val_loss_all_finite=all_finite,
                        val_loss_drops_0_125_250=drops, matrix_rows=len(rows), nonfinite_entries=len(bad),
                        first_nonfinite=bad[:5], excluded_angles=excluded, excluded_ok=excl_ok,
                        zero_init_norm_not_above_0_from_row_2=not_above_0, verdict=PASS if ok else FAIL)
    vs = [r["verdict"] for r in out.values()]
    out["verdict"] = MISSING if MISSING in vs else (PASS if all(v == PASS for v in vs) else FAIL)
    return out


def test_b7(job):
    out = {}
    for pair, (on, off) in B7_RUNS.items():
        r = {}
        for sub in (on, off):
            evals, problem = eval_rows(job, sub)
            if problem or any(s not in evals for s in B7_STEPS):
                r[sub] = dict(problem=problem or f"no eval at steps {B7_STEPS}")
                continue
            a, b = B7_STEPS
            r[sub] = dict(train_time_s={str(s): evals[s][1] for s in B7_STEPS},
                          seconds_per_step=(evals[b][1] - evals[a][1]) / (b - a))
        geo, problem = geometry(job, on)
        if not problem:
            rows, meta = geo
            total = (meta.get("record_seconds") or {}).get("total")
            r["record_seconds"] = meta.get("record_seconds")
            r["record_seconds_per_step"] = total / len(rows) if total is not None and len(rows) else None
        else:
            r["record_problem"] = problem
        if "seconds_per_step" in r.get(on, {}) and "seconds_per_step" in r.get(off, {}):
            x, y = r[on]["seconds_per_step"], r[off]["seconds_per_step"]
            r.update(difference_s=x - y, ratio=x / y if y else None)
        r["recorded_only"] = "difference_s and ratio (the runs with and without the record) are not judged (R14)"
        # R14: r = (the record's own seconds / rows) / (seconds per step of the run without the record, steps 125-250)
        num, den = r.get("record_seconds_per_step"), r.get(off, {}).get("seconds_per_step")
        if not is_number(B7_LIMIT):
            r.update(r=None, verdict=NO_LIMIT)
        elif not (is_number(num) and is_number(den) and den > 0):
            r.update(r=None, verdict=MISSING, problem=f"r cannot be made: record seconds per row {num!r}, seconds "
                                                      f"per step without the record {den!r}")
        else:
            r.update(r=num / den, verdict=PASS if num / den <= B7_LIMIT else FAIL)
        out[pair] = r
    out["limit"] = B7_LIMIT
    return out


def record_values(job, sub):
    """Spec 14-1 revision 2, R16: row 0 of <sub>'s matrix record against |W_0| and phi(W_0, W_1) computed from its
    saves at s = 0 and 1 by the formula of sec. 4.4 in float64 on the CPU, as relative errors (0 where both are
    exactly 0). The record's names must be the blocks' matrices in model.named_parameters() order; the saves' matrices
    are named by matrix_order. Pair w's angles of row 0 are not compared (its update U is 0 there)."""
    pair = CL.PAIR_OF[CL.S1_BY_NAME[sub]["method"]]
    hp, p1 = hparams(job, sub)
    geo, p2 = geometry(job, sub)
    s0, p3 = load_save(job, sub, 0)
    s1, p4 = load_save(job, sub, 1)
    problems = [p for p in (p1, p2, p3, p4) if p]
    if not problems and not (len(geo[0]) and geo[0][0, 0] == 0):
        problems.append(f"{sub}: the matrix record has no row of step 0")
    if problems:
        return dict(verdict=MISSING, problems=problems)
    rows, meta = geo
    params = hp["cmp"]["params"]
    model_order = [n for n, s, _ in params if n.startswith("blocks.") and len(s) == 2]
    n = (meta["values_per_row"] - 1) // 2
    names_ok = meta.get("names") == model_order and n == len(model_order)
    name_problems = check_names(group_names(params), s0, params) + check_names(group_names(params), s1, params)
    if name_problems or not names_ok:
        return dict(verdict=FAIL, name_problems=name_problems, record_names_in_model_order=names_ok)
    at = {name: i for i, name in enumerate(matrix_order(params))}
    w0, w1 = s0["optimizers"][1]["groups"][0]["params"], s1["optimizers"][1]["groups"][0]["params"]
    norm, angle = {}, {}
    for j, name in enumerate(model_order):
        a = w0[at[name]].double().reshape(-1)
        norm[name] = rel_error(float(rows[0, 1 + j]), math.sqrt(float(torch.dot(a, a))))
        if pair == "h":
            angle[name] = rel_error(float(rows[0, 1 + n + j]), stable_angle(w0[at[name]], w1[at[name]]))
    (nmax, nwhere), (amax, awhere) = maximum(norm), maximum(angle)
    ok = nmax <= RECORD_REL_MAX and (pair == "w" or amax <= RECORD_REL_MAX)
    return dict(pair=pair, threshold_rel=RECORD_REL_MAX, record_names_in_model_order=names_ok, norm_rel_max=nmax,
                norm_rel_max_matrix=nwhere, angle_rel_max=amax, angle_rel_max_matrix=awhere,
                angles_compared=pair == "h", per_matrix=dict(norm_rel=norm, angle_rel=angle),
                verdict=PASS if ok else FAIL)


def record_rows(job, sub):
    """Spec 14-1 revision 3, R21: <sub>'s matrix record has exactly PROBE_STOP rows (the probe stops just before the
    update s = PROBE_STOP, so the updates 0 to PROBE_STOP - 1 are recorded) and its step column is exactly 0, 1, ...,
    PROBE_STOP - 1, so every flush wrote its rows in order, none twice and none left out. missing if a file of the
    record is absent, or the run did not reach PROBE_STOP or its ledger is not complete (as R13)."""
    stop = max(CL.S1_BY_NAME[sub]["probe_steps"])
    d = Path(job) / sub / "sweep"
    problems = run_finished(job, sub) + [f"{sub}: no {d / f}" for f in ("matrix_geometry.json", "matrix_geometry.f64")
                                         if not (d / f).is_file()]
    if problems:
        return dict(probe_stop=stop, verdict=MISSING, problems=problems)
    geo, problem = geometry(job, sub)
    if problem:  # both files are there but do not fit together: no correct flush writes that
        return dict(probe_stop=stop, rows=None, verdict=FAIL, problem=problem)
    steps = geo[0][:, 0]
    want = torch.arange(stop, dtype=torch.float64)
    common = min(len(steps), stop)
    differ = (steps[:common] != want[:common]).nonzero()  # a nan step differs too
    first = int(differ[0]) if len(differ) else (common if len(steps) != stop else None)
    out = dict(probe_stop=stop, rows=len(steps), rows_equal_probe_stop=len(steps) == stop, first_differing_row=first)
    if first is not None:
        out.update(step_at_first_differing_row=float(steps[first]) if first < len(steps) else None,
                   expected_at_first_differing_row=first if first < stop else None)
    return dict(out, verdict=PASS if first is None else FAIL)


def norm_drift(job, sub):
    """Spec 14-1 revision 3, R22, recorded only (never a verdict: its limit was not checked): from the record's norm
    columns, | |W_t| / |W_0| - 1 | over every row t >= 1 and every matrix (|W_0|: row 0 of the record, float64); the
    largest with its row, step and matrix, and the largest of the last row. A nan counts as the largest."""
    geo, problem = geometry(job, sub)
    if problem:
        return dict(problem=problem)
    rows, meta = geo
    if len(rows) < 2:
        return dict(rows=len(rows), problem=f"{sub}: the record has {len(rows)} rows, at least 2 are needed")
    n = (meta["values_per_row"] - 1) // 2
    names = meta["names"]
    norms = rows[:, 1:1 + n]
    dev = (norms[1:] / norms[0] - 1).abs()
    key = torch.where(torch.isnan(dev), torch.full_like(dev, math.inf), dev)
    r, j = divmod(int(key.argmax()), n)
    last = int(key[-1].argmax())
    return dict(rows=len(rows), max=float(dev[r, j]), max_row=r + 1, max_step=float(rows[r + 1, 0]),
                max_matrix=names[j], last_row=len(rows) - 1, last_step=float(rows[-1, 0]),
                last_row_max=float(dev[-1, last]), last_row_max_matrix=names[last],
                nonfinite_values=int((~torch.isfinite(dev)).sum()))


def held_if_ctl(result, hold):
    """todo12.md "合格しなかったとき" and spec 14-1 revision 2, R10: a bitwise verdict of a pair whose ctl does not
    agree is held (its own value kept as verdict_bitwise); a held verdict is never counted as a pass."""
    if hold and result.get("verdict") in (PASS, FAIL):
        result = dict(result, verdict_bitwise=result["verdict"], verdict=HELD)
    return result


def leaves(v, path=""):
    if isinstance(v, dict):
        for k, x in v.items():
            yield from leaves(x, f"{path}.{k}" if path else str(k))
    else:
        yield path, v


def stage1_verdict(verdicts, pair_b2, ctl):
    """R10: incomplete while a verdict is anything but pass or fail (held, missing, no limit) or a ctl does not agree;
    else fail if a verdict is fail; else pass."""
    every = list(leaves({k: v for k, v in verdicts.items() if k != "provisional"}))
    every += [(f"B2.{p}.pair", v) for p, v in pair_b2.items()]
    ctl_differs = [p for p in CTL if ctl[p]["verdict"] == FAIL]
    not_judged = [[k, v] for k, v in every if v not in (PASS, FAIL)]
    failed = [k for k, v in every if v == FAIL and not k.startswith("ctl.")]
    verdict = INCOMPLETE if not_judged or ctl_differs else (FAIL if failed else PASS)
    return dict(verdict=verdict, not_judged=not_judged, ctl_not_agreeing=ctl_differs, failed=failed,
                held=[k for k, v in not_judged if v == HELD], missing=[k for k, v in not_judged if v == MISSING])


def check(job):
    job = Path(job)
    out_path = job / OUT_NAME
    if out_path.exists():
        print(f"ERROR: {out_path} exists; it is not replaced", file=sys.stderr)
        return 2
    t = time.perf_counter()
    result = dict(analysis="exp03 TODO12 stage 1 check (spec 14-1 sec. 9)", job_dir=str(job),
                  thresholds=thresholds(), problems=[])
    b0_rec, problem = read_json(job / B0_NAME)
    result["B0"] = b0_rec if b0_rec is not None else dict(verdict=MISSING, problem=problem)
    result["ctl"] = {p: compare(job, a, b, f"ctl_{p}") for p, (a, b) in CTL.items()}
    # R10: a pair whose ctl does not agree has its bitwise verdicts held; those that use only s <= 1 (B2-0, B2-1, B3)
    # are judged as usual when ctl agrees at s = 0 and 1 and first differs later
    hold, hold_s01 = {}, {}
    for p in CTL:
        first, agree = ctl_first_difference(result["ctl"][p])
        hold[p] = result["ctl"][p]["verdict"] != PASS
        hold_s01[p] = hold[p] and not agree
        result["ctl"][p].update(first_differing_s=first, agree_at_s0_s1=agree, held=(
            [] if not hold[p] else ["B4", "B5"] if not hold_s01[p] else ["B2-0", "B2-1", "B3", "B4", "B5"]))
    result["B1"] = test_b1(job)
    result["B2"], result["B3"] = {}, {}
    for pair in PAIRS:
        try:
            b2, b3 = test_b2_b3(job, pair)
        except Exception as e:  # noqa: BLE001 - one pair that cannot be read leaves the others
            b2, b3 = dict(verdict=MISSING, problem=f"{type(e).__name__}: {e}"), dict(verdict=MISSING)
        for k in ("b2_0", "b2_1"):
            if k in b2:
                b2[k] = held_if_ctl(b2[k], hold_s01[pair])
        if "b2_1" in b2:
            b2["verdict"] = b2_verdict(b2, held=hold_s01[pair])
        result["B2"][pair] = b2
        result["B3"][pair] = held_if_ctl(b3, hold_s01[pair])
    result["B4"] = {p: held_if_ctl(compare(job, a, b, f"b4_{p}"), hold[p]) for p, (a, b) in B4_RUNS.items()}
    result["B5"] = {}
    for p, (a, b) in B5_RUNS.items():
        r = held_if_ctl(compare(job, a, b, f"b5_{p}"), hold[p])
        geo, problem = geometry(job, a)
        r["record_rows_of_recorded_run"] = None if problem else len(geo[0])
        result["B5"][p] = r
    result["B6"] = test_b6(job)
    result["B7"] = test_b7(job)
    result["record_values"] = {}
    for sub in RECORD_RUNS:
        try:
            result["record_values"][sub] = record_values(job, sub)
        except Exception as e:  # noqa: BLE001 - one run that cannot be read leaves the others
            result["record_values"][sub] = dict(verdict=MISSING, problem=f"{type(e).__name__}: {e}")
    result["record_rows"] = {}
    for sub in RECORD_ROW_RUNS:
        try:
            result["record_rows"][sub] = record_rows(job, sub)
        except Exception as e:  # noqa: BLE001 - one run that cannot be read leaves the others
            result["record_rows"][sub] = dict(verdict=MISSING, problem=f"{type(e).__name__}: {e}")
    # R22: outside verdicts, so stage1 never counts it, whatever it holds
    drift = {}
    for sub in NORM_DRIFT_RUNS:
        try:
            drift[sub] = norm_drift(job, sub)
        except Exception as e:  # noqa: BLE001 - a value recorded only never stops the analysis
            drift[sub] = dict(problem=f"{type(e).__name__}: {e}")
    result["recorded_only"] = dict(note="not verdicts, not counted in stage1 (spec 14-1 revision 3, R22)",
                                   hyperball_norm_drift=drift)
    result["verdicts"] = dict(
        B0=result["B0"].get("verdict"), ctl={p: result["ctl"][p]["verdict"] for p in CTL},
        B1=result["B1"]["verdict"],
        B2={p: {k: (result["B2"][p].get(k) or {}).get("verdict") for k in ("b2_0", "b2_1", "b2_w", "b2_h")
                if k in result["B2"][p]} or result["B2"][p].get("verdict") for p in PAIRS},
        B3={p: result["B3"][p]["verdict"] for p in PAIRS}, B4={p: result["B4"][p]["verdict"] for p in PAIRS},
        B5={p: result["B5"][p]["verdict"] for p in PAIRS}, B6=result["B6"]["verdict"],
        B7={p: result["B7"][p]["verdict"] for p in PAIRS},
        record_values={s: result["record_values"][s]["verdict"] for s in RECORD_RUNS},
        record_rows={s: result["record_rows"][s]["verdict"] for s in RECORD_ROW_RUNS},
        provisional=not THRESHOLDS_CONFIRMED)
    result["stage1"] = stage1_verdict(result["verdicts"], {p: result["B2"][p].get("verdict") for p in PAIRS},
                                      result["ctl"])
    result["verdicts"]["stage1"] = result["stage1"]["verdict"]
    result["seconds"] = time.perf_counter() - t
    with open(out_path, "x") as f:
        f.write(json.dumps(clean(result), indent=1, allow_nan=False) + "\n")
    print(f"wrote {out_path}: {json.dumps(clean(result['verdicts']))}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("b0")
    b.add_argument("--out", required=True)
    c = sub.add_parser("check")
    c.add_argument("job_dir")
    sub.add_parser("thresholds")
    args = ap.parse_args(argv)
    if args.cmd == "b0":
        if Path(args.out).exists():
            print(f"ERROR: {args.out} exists; it is not replaced", file=sys.stderr)
            return 2
        r = b0(args.out)
        print(f"B0 {r['verdict']}: {r['conditions']} conditions, {r['failed']} failed, at most {r['max_shards_used']} "
              f"shards used -> {args.out}")
        return 0
    if args.cmd == "check":
        return check(args.job_dir)
    print(json.dumps(thresholds(), sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
