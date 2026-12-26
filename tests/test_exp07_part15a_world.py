"""exp07 part 15a (the request of 2026-12-26, sec. 7.1): the made-up production records the part 15a tests share, and
tests of that builder. No file of another part is imported; every number here is made up (no value of stages 2 and 3
or of production).

The world: <root>/todo4/ with the groups of lines 1 to 3 (group.json, state.json with exp07_group.result_of's result),
each run's config.json, end.json, val.jsonl (and for the runs Figure B reads, ckpt_index.jsonl, mirror_log.jsonl and
small stand-in checkpoint files), decisions/ (rule 13 computed by todo4_rules.rule13 from the S the rows give, so the
re-check agrees), and <root>/todo3/decisions/target.json. Each line's Sbar follows a hyperbola S_min (1 + B_crit / B)
with seeds 1 and 2 a small factor apart; line 3 adds 1,048,576 by rule 13 and line 1 adds 32,768 (the defaults make
line 3's 1,048,576 group complete and line 1's 32,768 group miss S_2). Figure B's estimates are written as F16 writes
them, from small made-up materials of two matrices, with the composites of figb_estimate.composites.
"""
import importlib.util
import json
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp07_full_float32 import (exp07_full_float32_module, exp07_full_float32_test,  # noqa: E402,F401
                               exp07_process_state_module, exp07_process_state_test)

REPO = Path(__file__).resolve().parents[1]
EXP = REPO / "experiments" / "exp07_colab_abcd"
SLOW = pytest.mark.skipif(os.environ.get("EXP07_QUICK") == "1", reason="EXP07_QUICK=1 skips the slow tests")
INF = math.inf


def _load(name, alias):
    if alias in sys.modules:
        return sys.modules[alias]
    spec = importlib.util.spec_from_file_location(alias, EXP / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


T = _load("train_exp07", "exp07_train")
C = _load("exp07_common", "exp07_common")
FE = _load("figb_estimate", "exp07_figb_estimate")
I4 = _load("todo4_items", "exp07_todo4_items")
R4 = _load("todo4_rules", "exp07_todo4_rules")
I5 = _load("todo5_items", "exp07_todo5_items")
FA = _load("todo5_figa", "exp07_todo5_figa")
FB = _load("todo5_figb", "exp07_todo5_figb")
F16 = _load("todo5_estimate", "exp07_todo5_estimate")

L_STAR = 3.25  # made up
TAUS = (0.9, 0.999)
RADIUS = ("keep",)
VNAMES = T.version_names(TAUS, RADIUS)  # raw, ewa0.9:keep, ewa0.999:keep
EVERY = 32  # steps between two val rows
LINE_SPEC = {1: dict(S_min=1600.0, B_crit=60000.0), 2: dict(S_min=1500.0, B_crit=200000.0),
             3: dict(S_min=1300.0, B_crit=500000.0)}
# the selected version of each group (others raw): two upper-end candidates on line 3, one on line 2, a top tau on 1
SEL_VERSION = {(3, 524288): "ewa0.9:keep", (3, 1048576): "ewa0.9:keep", (2, 524288): "ewa0.9:keep",
               (1, 524288): "ewa0.999:keep"}
COMMON = {262144: 500, 65536: 1500}  # a common_step off the sqrt(2) grid
FAKE_SHAPES = (("blocks.0.attn.q.weight", (4, 4)), ("blocks.0.mlp.fc.weight", (8, 4)))
N_FAKE = 16


def lr_points():
    return [0.01 * 2 ** ((i - 4) / 2) for i in range(1, 9)]


def S_of_B(line, B):
    s = LINE_SPEC[line]
    return s["S_min"] * (1 + s["B_crit"] / B)


def seed_factor(line, batch):
    return 0.02 + 0.01 * ((line + batch // 32768) % 3)


def curve(S, s):
    """The made-up loss of a version whose S is S: linear in the step, so the crossing is S up to rounding."""
    return L_STAR + 0.4 if S == INF else L_STAR + (S - s) / S


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1) + "\n")


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("".join(json.dumps(r) + "\n" for r in rows))


def write_run(todo4, rid, *, line, batch, seed, S, last, stop_versions, status="complete", stop_reason="target",
              raw_fn=None, ckpts=False, common_step=None, warmup=0, max_steps=None, every=EVERY, extra=True):
    """A run's records. S: {version: S} (missing: +inf). raw_fn(step) replaces the raw loss (a divergence)."""
    d = Path(todo4) / rid
    polar, mu = I4.LINES[line]
    max_steps = max_steps or last
    write_json(d / "config.json", dict(run=dict(
        run_id=rid, polar=polar, mu=mu, batch_tokens=batch, seed=seed, max_steps=max_steps, common_step=common_step,
        target_loss=L_STAR, stop_versions=list(stop_versions), ewa_taus=list(TAUS), ewa_radius=list(RADIUS),
        warmup_steps=warmup)))
    write_json(d / "end.json", dict(status=status, steps=last, stop_reason=stop_reason))
    steps = list(range(0, last + 1, every))
    if steps[-1] != last:
        steps.append(last)
    rows = []
    for s in steps:
        kinds = ["initial", "fine"] if s == 0 else (["fine", "final"] if s == last else ["fine"])
        versions = {v: dict(loss=raw_fn(s) if (v == "raw" and raw_fn) else curve(S.get(v, INF), s)) for v in VNAMES}
        rows.append(dict(step=s, kinds=kinds, subset_m=4, versions=versions))
        if extra and s == every:  # another subset's row, which every reader must leave out
            rows.append(dict(step=s, kinds=["extra"], subset_m=8, versions={v: dict(loss=L_STAR - 0.5)
                                                                             for v in VNAMES}))
    write_jsonl(d / "val.jsonl", rows)
    if ckpts:
        cks = sorted({s for s in T.grid_steps(batch, max_steps, 4) if s <= last}
                     | ({common_step} if common_step and common_step <= last else set()) | {last})
        index, mirror = [], []
        for s in cks:
            rel = f"ckpt/{T.ckpt_name(s)}"
            (d / "ckpt").mkdir(exist_ok=True)
            (d / rel).write_bytes(f"stand-in checkpoint {rid} {s}\n".encode())
            sha = C.sha256_file(d / rel)
            index.append(dict(step=s, tokens=s * batch, file=rel, size=(d / rel).stat().st_size, sha256=sha))
            mirror.append(dict(file=rel, step=s, sha256=sha, result="ok"))
        write_jsonl(d / "ckpt_index.jsonl", index)
        write_jsonl(d / "mirror_log.jsonl", mirror)
    return rows


def run_id(line, batch, point, seed):
    return f"run_l{line}_b{batch}_p{point}_s{seed}"


def write_group(todo4, line, batch, *, S1, S2, sel_version="raw", points=(3, 4, 5), sel=4, state="done",
                s2_raw_fn=None, s2_status="complete", s2_last=None, ckpts=True, common_step=None):
    """A group with its LR points' seed-1 runs and the seed-2 run, and state.json's result as exp07_group.result_of
    writes it, with every S re-read by train_exp07.crossing_steps from the rows written."""
    gid = I4.group_id(line, batch)
    polar, mu = I4.LINES[line]
    lrs = lr_points()
    gdir = Path(todo4) / "groups" / gid
    write_json(gdir / "group.json", dict(group_id=gid, line=line, polar=polar, mu=mu, batch_tokens=batch,
                                         lr_points=lrs))
    pts, sel_row, seed2 = [], None, None
    for p in points:
        rid = run_id(line, batch, p, 1)
        sb = INF if state == "unreached" else S1 * (1 + 0.15 * (p - sel) ** 2)
        S = {v: (sb if v == sel_version else sb * 1.06) for v in VNAMES}
        last = 4000 if sb == INF else math.ceil(1.25 * sb)
        rows = write_run(todo4, rid, line=line, batch=batch, seed=1, S=S, last=last, stop_versions=VNAMES,
                         stop_reason="max_steps" if sb == INF else "target",
                         ckpts=ckpts and p == sel and state == "done", common_step=common_step)
        s, v = FA.best_S(rows, L_STAR, VNAMES)
        row = dict(point=p, lr_ref=lrs[p - 1], run_id=rid, status="complete", S=None if s == INF else s, version=v,
                   after_target_nonfinite=False)
        pts.append(row)
        if p == sel and state == "done":
            sel_row = dict(point=p, lr_ref=lrs[p - 1], version=v, S=row["S"], run_id=rid)
    if state == "done":
        rid = run_id(line, batch, sel, 2)
        S = {v: (S2 if v == sel_version else S2 * 1.06) for v in VNAMES}
        last = s2_last or (4000 if S2 == INF else math.ceil(1.25 * S2))
        rows = write_run(todo4, rid, line=line, batch=batch, seed=2, S=S, last=last, stop_versions=[sel_version],
                         status=s2_status, stop_reason="nonfinite" if s2_status == "nonfinite" else
                         ("max_steps" if S2 == INF else "target"), raw_fn=s2_raw_fn, ckpts=ckpts,
                         common_step=common_step)
        s = FA.S_of(rows, L_STAR, sel_version)
        seed2 = dict(point=sel, run_id=rid, status=s2_status, S=None if s == INF else s,
                     version=sel_version if s < INF else None, stop_reason="target" if s < INF else "max_steps",
                     steps=last, max_steps=last, common_step=common_step, common=None,
                     after_target_nonfinite=s2_status == "nonfinite" and s < INF)
    write_json(gdir / "state.json", dict(state=state, marks=[], result=dict(points=pts, selected=sel_row, seed2=seed2,
                                                                             aux=[], first_check=None)))
    return dict(group_id=gid, S1=None if sel_row is None else sel_row["S"], S2=None if seed2 is None else seed2["S"])


def diverging_raw(S2):
    """Raw loss that crosses the target at S2, keeps falling to 1.3 S2, then rises until the run ends non-finite."""
    top = 1.3 * S2

    def f(s):
        return curve(S2, s) if s <= top else curve(S2, top) + (s - top) / S2
    return f


def build_world(root, *, added_specs=None, base_overrides=None, target_value=L_STAR):
    """The world under root. added_specs: {(line, batch): dict of write_group's keywords} for the batches rule 13 adds
    (defaults below); base_overrides: {(line, batch): keywords} for the base groups."""
    root = Path(root)
    todo4 = root / "todo4"
    base_overrides = dict(base_overrides or {})
    groups = {}
    for line in (1, 2, 3):
        S = {}
        for batch in I4.BASE_BATCHES:
            e = seed_factor(line, batch)
            Sb = S_of_B(line, batch)
            kw = dict(S1=Sb * math.exp(e), S2=Sb * math.exp(-e), sel_version=SEL_VERSION.get((line, batch), "raw"),
                      common_step=COMMON.get(batch))
            if (line, batch) == (2, 262144):  # seed 2 diverges after the target (Figure B's s_d)
                kw.update(s2_raw_fn=diverging_raw(kw["S2"]), s2_status="nonfinite", s2_last=math.ceil(1.5 * kw["S2"]))
            if (line, batch) == (2, 65536):  # the selected point is the smallest LR run (an end of the grid)
                kw.update(points=(4, 5, 6))
            kw.update(base_overrides.get((line, batch), {}))
            g = write_group(todo4, line, batch, **kw)
            groups[(line, batch)] = g
            S[batch] = (g["S1"] if g["S1"] is not None else INF, g["S2"] if g["S2"] is not None else INF)
        r13 = R4.rule13(S)
        write_json(todo4 / "decisions" / f"rule13_l{line}.json", dict(value=r13))
        for batch in r13["added"]:
            spec = dict(added_specs or {}).get((line, batch))
            if spec is None:
                e = seed_factor(line, batch)
                Sb = S_of_B(line, batch)
                spec = dict(S1=Sb * math.exp(e), S2=Sb * math.exp(-e))
                if (line, batch) == (1, I4.ADD_LOW):  # seed 2 does not reach the target
                    spec["S2"] = INF
            spec = dict(spec)
            spec.setdefault("sel_version", SEL_VERSION.get((line, batch), "raw"))
            groups[(line, batch)] = write_group(todo4, line, batch, **spec)
    write_json(todo4 / "decisions" / "first_check.json", dict(value=dict(result="made up", passed=True)))
    write_json(todo4 / "decisions" / "stopping_check.json", dict(value=dict(
        per_batch=[dict(group_id=I4.group_id(3, b), same=True) for b in I4.BASE_BATCHES])))
    write_json(todo4 / "decisions" / "aux_rule.json", dict(value=dict(worked=False)))
    if (3, I4.ADD_HIGH) in groups:
        write_json(todo4 / "decisions" / "aux_rule_l3_b1048576.json", dict(value=dict(worked=False)))
    target = root / "todo3" / "decisions" / "target.json"
    write_json(target, dict(value=dict(L_star=target_value)))
    return SimpleNamespace(root=root, todo4=todo4, groups=groups, target=dict(
        path="todo3/decisions/target.json", sha256=C.sha256_file(target)))


def use_target(monkeypatch, world):
    """The made-up target.json's path and SHA-256 in place of production's (todo4_items is not changed)."""
    monkeypatch.setattr(I5, "TARGET_FILE", dict(world.target))


# ----------------------------------------------------------------------------- Figure B's made-up estimates

def fake_materials(polar, mu, step, batch, rid, *, seed, U_inf=False, L_inf=False, zero=False, rank_low=False):
    """Materials of figb_estimate's form for two small matrices (every key composites, P1/P2 and the line-1 table
    read), made-up numbers growing with the step."""
    rng = np.random.default_rng(seed)
    grow = math.sqrt(step / 100.0)
    mats = {}
    for name, (m, k) in FAKE_SHAPES:
        r = min(m, k)
        num = {}
        for P in (N_FAKE // 4, N_FAKE // 2, N_FAKE):
            num[str(P)] = dict(nu=0.0 if zero else float(rng.uniform(1.0, 2.0)) * grow,
                               chosen="row" if m <= k else "col", R_P=P,
                               row=dict(tr_sqrt=float(rng.uniform(1.0, 2.0)), eig=torch.rand(m, dtype=torch.float64)),
                               col=dict(tr_sqrt=float(rng.uniform(1.0, 2.0))), tr_row=float(rng.uniform(1.0, 2.0)))
        blocks = []
        for _ in range(FE.N_BLOCKS):
            blocks.append(dict(sigma=float(rng.uniform(1, 2)), F=float(rng.uniform(1, 2)),
                               rank=r - 1 if rank_low else r, a=float(rng.uniform(0.6, 0.9)),
                               b=float(rng.uniform(1.0, 1.2)), ell=float(rng.uniform(0.8, 1.2)),
                               s_min=float(rng.uniform(0.01, 0.1)), s_quantiles=[0.0, 0.0, 0.0],
                               n_below=int(rng.integers(0, 3))))
        mats[name] = dict(shape=[m, k], r=r, numerator=num, tr_Sigma=float(rng.uniform(1, 2)),
                          D0=-100.0 if U_inf else float(rng.uniform(5, 10)),
                          Di=-100.0 if L_inf else float(rng.uniform(2, 4)), W_fro=float(rng.uniform(1, 2)),
                          w_s1=float(rng.uniform(0.5, 1.0)), X=float(rng.uniform(0.05, 0.1)),
                          Y=float(rng.uniform(0.05, 0.1)), Z=float(rng.uniform(0.05, 0.1)),
                          sv_G=torch.sort(torch.rand(r, dtype=torch.float64), descending=True).values,
                          E=float(rng.uniform(1, 2)), G_fro2=float(rng.uniform(5, 6)),
                          GA_dot_GB=float(rng.uniform(1, 2)), blocks=blocks)
    cfg = dict(n=N_FAKE, b_mb=1, R=N_FAKE, seq_len=T.SEQ_LEN, b_B=batch // T.SEQ_LEN, n_blocks=FE.N_BLOCKS,
               P=[N_FAKE // 4, N_FAKE // 2, N_FAKE], batch_tokens=batch, step=step, K=step + 1, mu=mu, polar=polar,
               run_id=rid, quantiles=list(FE.QUANTILES), small_s=FE.SMALL_S, compiled=False,
               n_matrices=len(FAKE_SHAPES), names=[n for n, _ in FAKE_SHAPES], shapes=[list(s) for _, s in FAKE_SHAPES])
    return dict(format=FE.MATERIALS_FORMAT, run=cfg, matrices=mats)


def write_estimate(prefix, materials, point):
    """<prefix>.pt, .json and .sha256.json as F16 and figb_estimate._estimate write them."""
    prefix = Path(prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    comps = FE.composites(materials)
    pt, js = prefix.with_name(prefix.name + ".pt"), prefix.with_name(prefix.name + ".json")
    torch.save(materials, pt)
    js.write_text(C.json_text(FE.jsonable(dict(point=point, composites=comps))))
    write_json(prefix.with_name(prefix.name + ".sha256.json"), {pt.name: C.sha256_file(pt),
                                                                js.name: C.sha256_file(js)})
    return comps


def write_nonfinite(prefix, rid, step, ckpt_sha):
    prefix = Path(prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    nf = prefix.with_name(prefix.name + ".nonfinite.json")
    write_json(nf, dict(run_id=rid, step=step, ckpt=T.ckpt_name(step), ckpt_sha256=ckpt_sha,
                        nonfinite_params={"blocks.0.attn.q.weight": 1}))
    write_json(prefix.with_name(prefix.name + ".sha256.json"), {nf.name: C.sha256_file(nf)})


def write_estimates(world, est, runs, *, special=None, missing=()):
    """Every included checkpoint of runs (todo5_items rows) estimated under est. special: {(run_id, step): one of
    "U_inf", "L_inf", "zero", "nonfinite_weights"}; missing: (run_id, step) left without an estimate."""
    special = dict(special or {})
    out = {}
    for r in runs:
        rd = I5.run_dir(world.root, r["run_id"])
        cfg = json.loads((rd / "config.json").read_text())["run"]
        for c in I5.run_checkpoints(rd)["included"]:
            key = (r["run_id"], c["step"])
            if key in missing:
                continue
            prefix = Path(est) / r["run_id"] / f"step{c['step']:07d}"
            kind = special.get(key)
            if kind == "nonfinite_weights":
                write_nonfinite(prefix, r["run_id"], c["step"], c["sha256"])
                continue
            # a seed from the names alone (hash() changes with PYTHONHASHSEED), so two worlds have the same bytes
            seed = int(C.sha256_bytes(f"{r['run_id']} {c['step']}".encode())[:8], 16)
            mats = fake_materials(cfg["polar"], cfg["mu"], c["step"], cfg["batch_tokens"], r["run_id"], seed=seed,
                                  U_inf=kind == "U_inf", L_inf=kind == "L_inf", zero=kind == "zero",
                                  rank_low=cfg["polar"] == "svd" and c["step"] % 2 == 0)
            point = dict(run_id=r["run_id"], step=c["step"], tokens=c["tokens"], ckpt_sha256=c["sha256"],
                         K=c["step"] + 1, kappa_w=FE.kappa_w(cfg["mu"], c["step"] + 1),
                         val_raw=FE.val_losses(rd / "val.jsonl", c["step"]), role=r["role"], kinds=c["kinds"])
            out[key] = write_estimate(prefix, mats, point)
    return out


# ----------------------------------------------------------------------------- tests of the builder itself

def test_the_world_gives_rule_13_and_the_groups_it_says(tmp_path, monkeypatch):
    w = build_world(tmp_path / "w")
    groups = I5.read_groups(w.root)
    keys = [(g["line"], g["batch"]) for g in groups]
    assert keys == sorted(keys) and set(keys) == {(l, b) for l in (1, 2, 3) for b in I4.BASE_BATCHES} | {
        (3, I4.ADD_HIGH), (1, I4.ADD_LOW)}
    use_target(monkeypatch, w)
    L, _, _ = FA.read_target(w.root)
    assert L == L_STAR
    runs = FA.Runs(w.root, L)
    FA.reread(groups, runs, L)  # the records agree with the rows (the builder's S are crossing_steps')
    by = {(g["line"], g["batch"]): g for g in groups}
    assert by[(1, I4.ADD_LOW)]["result"]["seed2"]["S"] is None
    assert by[(2, 262144)]["result"]["seed2"]["after_target_nonfinite"] is True


def test_the_made_up_composites_round_trip_through_the_pt(tmp_path):
    mats = fake_materials("ns5", 0.95, 300, 262144, "R", seed=3)
    comps = write_estimate(tmp_path / "e" / "step0000300", mats, dict(run_id="R", step=300))
    back = torch.load(tmp_path / "e" / "step0000300.pt", map_location="cpu", weights_only=True)
    assert FE.jsonable(FE.composites(back)) == FE.jsonable(comps)
    js = json.loads((tmp_path / "e" / "step0000300.json").read_text())
    assert js["composites"] == json.loads(C.json_text(FE.jsonable(comps)))
