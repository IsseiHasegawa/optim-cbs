"""exp07 part 20b (the request of 2026-12-29): the made-up worlds the part 20b tests share. Every number here is made up
(no value of production, of stages 2 and 3 or of todo5). No other part's test file is imported: the made-up
measurement is copied from tests/test_exp07_part20a_planner.py and the made-up todo5 world from
tests/test_exp07_part20a_inputs.py (both as the request's sec. 5.1 allows), with the changes sec. 5.1 item 7 asks for.

The made-up measurement: L(W) = 3; Delta(eta_k, inf) = A - c (k - k0)^2; at a batch b of an arm with kappa, the
progress of candidate k is R(b / kappa) Delta(eta_k) (1 + noise), R(x) = x / (x + Bs) (version (i)), and alpha_h =
sqrt(x / (x + B1)) (1 + noise) (version (ii) and stage 2). The noise comes from a numpy generator seeded by the
piece's key, so a piece measured again gives the same payload. With world["real_bc"], a piece with constants gets 48
matrices x 8 made-up block constants (todo7_estimates.check_block_constants' form) in place of {"made_up": 1}.
"""
import hashlib
import io
import importlib.util
import json
import math
import struct
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
EXP = REPO / "experiments" / "exp07_colab_abcd"
INF = math.inf


def _load(name, alias):
    if alias in sys.modules:
        return sys.modules[alias]
    spec = importlib.util.spec_from_file_location(alias, EXP / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


C = _load("exp07_common", "exp07_common")
FE = _load("figb_estimate", "exp07_figb_estimate")
FP = _load("figb_probe", "exp07_figb_probe")
FB = _load("todo5_figb", "exp07_todo5_figb")
CP = _load("todo7_compute", "exp07_todo7_compute")
R = _load("todo7_rules", "exp07_todo7_rules")
RC = _load("todo7_records", "exp07_todo7_records")
TI = _load("todo7_inputs", "exp07_todo7_inputs")
StopAndAsk = RC.StopAndAsk

RUN_ID_FAKE = "exp07-todo4-FAKERUNIDD7-l3-b262144-s2"
RID_MARK = "FAKERUNIDD7"
LR_FAKE = 0.0123456789
LR_TEXT = "0.0123456789"
ENV = dict(code_sha256={"todo7_compute.py": "0" * 64, "made_up_measure.py": "1" * 64}, commit="c" * 40,
           gpu_name="NVIDIA A100-SXM4-40GB", torch="2.14.0", cuda="13.0")
ENV_20A = dict(ENV, gpu_name="Made-up GPU")  # part 20a's environment (the reference digest's world)
MEASURE_FILES = ["todo7_compute.py", "made_up_measure.py"]
TC = dict(g1=0.01, g16=0.02, g64=0.05, g256=0.14, first_shape=2.0, ns5=0.3, record=0.1, fwd_bf16=4.0, fwd_fp32=9.0,
          pop_grad=30.0)
BIG_CAP = 1e12
BASE_WORLD = dict(L0=3.0, A=0.05, c=0.01, k0=0.3, Bs=300.0, B1=500.0, alpha_inf=1.0, noise=0.1, round_eps={},
                  scale=1.0, k0_small=None, split_b=None, delta_inf=None, real_bc=False)
NAMES = [n for n, _ in FE.expected_muonh()]
SHAPES = dict(FE.expected_muonh())


# ----------------------------------------------------------------------------- the made-up measurement

def kappa_of(arm):
    return CP.KAPPA[arm] if arm else 1.0


def D_inf(w, k):
    if w["delta_inf"] is not None:
        return w["delta_inf"](k)
    return w["A"] - w["c"] * (k - w["k0"]) ** 2


def D_b(w, k, b):
    if w["split_b"] is None:
        return D_inf(w, k)
    k0 = w["k0_small"] if b < w["split_b"] else -w["k0_small"]
    return w["A"] - w["c"] * (k - k0) ** 2


def rng_of(act, h):
    arm_i = CP.ARMS.index(act["arm"]) if act["arm"] else 9
    return np.random.default_rng([11, act["q"], act["stage"] or 0, arm_i, act["b"] or 0, h,
                                  (act["grid_version"] or 0)])


def made_up_block_constants(seed, scale=1.0):
    """48 matrices x 8 blocks of made-up NS5 constants (a, b, ell, s_min, rank and a few extra fields)."""
    rng = np.random.default_rng(seed)
    out = {}
    for name in NAMES:
        m, n = SHAPES[name]
        rows = []
        for _ in range(8):
            rows.append(dict(a=float(rng.uniform(0.6, 0.9)), b=float(rng.uniform(0.9, 1.2)) * scale,
                             ell=float(rng.uniform(8.0, 15.0)), s_min=float(10 ** rng.uniform(-6, -3)),
                             rank=int(min(m, n) - rng.integers(0, 3)), F=float(rng.uniform(1, 2)),
                             n_below=int(rng.integers(0, 5))))
        out[name] = rows
    return out


def made_up_payload(act, w):
    kind, L0 = act["kind"], w["L0"]
    if kind == "base":
        return dict(loss_bf16=L0)
    if kind == "inf":
        return dict(loss_after_bf16=L0 - D_inf(w, act["k"]))
    if kind == "round":
        eps = w["round_eps"].get(act["k"], 0.001)
        return dict(loss_fp32=L0 + 0.001, loss_after_fp32=L0 + 0.001 - D_inf(w, act["k"]) * (1 + eps))
    if kind == "alpha_inf":
        return dict(alpha=w["alpha_inf"])
    if kind == "s1":
        return dict(recorded=True)
    x = act["b"] / kappa_of(act["arm"])
    out = {}
    if kind in ("s2", "s4ii"):
        out["alpha"] = {str(h): math.sqrt(x / (x + w["B1"])) * (1 + w["noise"] * rng_of(act, h).standard_normal())
                        for h in act["histories"]}
    elif kind in ("s3", "s4"):
        Rb = w["scale"] * x / (x + w["Bs"])
        out["loss_after"] = {}
        for h in act["histories"]:
            z = rng_of(act, h).standard_normal(len(act["candidates_k"]))
            out["loss_after"][str(h)] = [L0 - Rb * D_b(w, k, act["b"]) * (1 + w["noise"] * zz)
                                         for k, zz in zip(act["candidates_k"], z)]
    if act["with_constants"]:
        if w["real_bc"]:
            arm_i = CP.ARMS.index(act["arm"])
            out["block_constants"] = made_up_block_constants([13, act["q"], arm_i])
        else:
            out["block_constants"] = dict(made_up=1)
    return out


def ctx_of(q=1, trial=1, cap=BIG_CAP, measure=None, p1=None, p2=True, number_from=1, lr=LR_FAKE):
    return RC.make_point_ctx(q=q, trial=trial, lr=lr, measure=measure or dict(ok=True, why=None), env=ENV,
                             measurement_files=MEASURE_FILES, cap_s=cap, number_from_=number_from,
                             p1_decisions=p1, p2_by_input=p2)


class Run:
    def __init__(self, root, ctx, world=None, tc=TC, records=None, env=ENV):
        self.root, self.ctx, self.w, self.tc = Path(root), ctx, dict(BASE_WORLD, **(world or {})), tc
        self.env = env
        self.td = RC.trial_dir(root, ctx["point"], ctx["trial"])
        self.records = records or dict(pieces={}, decisions=[])
        self.actions = []
        self.per_piece = 10.0  # part 20a's clock; a larger one reaches todo7_rules.CAP_S

    def now(self):
        return dict(timecheck=self.tc, used_s=self.per_piece * len(self.records["pieces"]))

    def next(self):
        return RC.next_action(self.ctx, self.records, self.now())

    def do(self, act):
        if act["action"] == "piece":
            doc = RC.make_piece_doc(act, self.env, made_up_payload(act, self.w))
            sha = RC.write_piece(self.td, doc)
            back = json.loads((self.td / "pieces" / f"{doc['name']}.json").read_text())
            self.records["pieces"][doc["name"]] = dict(name=doc["name"], sha256=sha, doc=back)
        elif act["action"] == "decision":
            self.write_decision(act["decision"])

    def write_decision(self, doc):
        sha = RC.write_decision(self.td, doc)
        name = RC.decision_name(doc["number"], doc["kind"])
        back = json.loads((self.td / "decisions" / f"{name}.json").read_text())
        self.records["decisions"].append(dict(name=name, sha256=sha, doc=back))

    def drive(self, until=None, limit=4000):
        for _ in range(limit):
            act = self.next()
            self.actions.append(act)
            if until is not None and until(act, self):
                return act
            if act["action"] in ("end", "consult"):
                return act
            self.do(act)
        raise AssertionError("the plan did not end")

    def kinds(self):
        return [d["doc"]["kind"] for d in self.records["decisions"]]

    def decisions(self, kind):
        return [d["doc"] for d in self.records["decisions"] if d["doc"]["kind"] == kind]


def p1_refs(run):
    return [d for d in run.records["decisions"] if d["doc"]["kind"] in RC.P1_KINDS_FOR_P2]


def answer(run, choice, cap=None):
    run.write_decision(RC.consult_answer_doc(run.ctx, len(run.records["decisions"]) + 1, choice, cap))


# ----------------------------------------------------------------------------- the reference digest (sec. 5.1 item 1)

def records_digest(root):
    """SHA-256 over P1's and P2's records, in the order point, then pieces before decisions, then name: a piece's
    <name>.json bytes; a decision's document without rules_sha256, and without the sha256 of each element of
    inputs.p1_decisions (names and order kept), as json.dumps(sort_keys=True). The .sha256.json files are left out.
    Both SHA-256 values hold the SHA-256 of todo7_records.py: rules_sha256 directly, and P2's p1_decisions through the
    bytes of P1's decision files, which carry their own rules_sha256. So changing todo7_records.py always changes them;
    the P1 decisions themselves still enter the string as P1's records."""
    h = hashlib.sha256()
    for point in sorted(RC.POINT_NAMES.values()):
        pd = RC.point_dir(root, point)
        if not pd.is_dir():
            continue
        for td in sorted((p for p in pd.iterdir() if p.is_dir()), key=lambda p: p.name):
            for f in sorted((td / "pieces").glob("*.json")):
                if f.name.endswith(".sha256.json"):
                    continue
                h.update(f"{point}/{td.name}/pieces/{f.name}\n".encode())
                h.update(f.read_bytes())
            for f in sorted((td / "decisions").glob("*.json")):
                if f.name.endswith(".sha256.json"):
                    continue
                doc = json.loads(f.read_text())
                doc.pop("rules_sha256")
                for ref in doc["inputs"].get("p1_decisions") or []:
                    ref.pop("sha256")
                h.update(f"{point}/{td.name}/decisions/{f.name}\n".encode())
                h.update(json.dumps(doc, sort_keys=True).encode())
    return h.hexdigest()


def reference_world(root, env=ENV_20A):
    """Part 20a's `ref`: P1 and then P2 measured to the end with nothing stopped (cap 1e12, part 20a's world)."""
    p1 = Run(root, ctx_of(), env=env)
    assert p1.drive()["action"] == "end"
    p2 = Run(root, ctx_of(q=2, p1=p1_refs(p1)), env=env)
    assert p2.drive()["action"] == "end"
    return p1, p2


# ----------------------------------------------------------------------------- made-up materials (appendix A)

def made_up_matrix(rng, name, d0_scale=1.0):
    m, n = SHAPES[name]
    r = min(m, n)
    blocks = [dict(a=float(rng.uniform(0.6, 0.9)), b=float(rng.uniform(0.9, 1.2)), ell=float(rng.uniform(8, 15)),
                   s_min=float(10 ** rng.uniform(-6, -3)), rank=int(r - rng.integers(0, 3))) for _ in range(8)]
    num = {}
    for P in (8192, 4096, 2048):
        num[str(P)] = dict(nu=float(rng.uniform(0.5, 2.0)), row=dict(tr_sqrt=float(rng.uniform(1, 3))),
                           col=dict(tr_sqrt=float(rng.uniform(1, 3))))
    return dict(shape=[m, n], r=r, blocks=blocks, W_fro=float(rng.uniform(5, 20)),
                D0=float(rng.uniform(50, 100)) * d0_scale, Di=float(rng.uniform(20, 60)),
                X=float(rng.uniform(-1, 1)), Y=float(rng.uniform(-1, 1)), Z=float(rng.uniform(-1, 1)),
                w_s1=float(rng.uniform(1, 5)), E=float(rng.uniform(10, 50)), tr_Sigma=float(rng.uniform(1, 10)),
                G_fro2=float(rng.uniform(1, 10)), GA_dot_GB=float(rng.uniform(0.5, 5)), numerator=num)


def made_up_materials(seed=5, *, step=600, mu=0.95, d0_scale=1.0, run_id=RUN_ID_FAKE):
    rng = np.random.default_rng(seed)
    meta = dict(batch_tokens=262144, step=step, mu=mu, polar="ns5", run_id=run_id)
    run = FE.settings_of(meta, 8192, 64, 1024, 8)
    run.update(names=list(NAMES), n_matrices=len(NAMES), compiled=False)
    return dict(run=run, matrices={nm: made_up_matrix(rng, nm, d0_scale) for nm in NAMES})


def hand_estimate(mats, beta, K, polar="ns5", weight=None):
    """Appendix A's formula: kappa num^2 / den^2 (main version, U side), +inf when den <= 0; tokens."""
    def sgn(x):
        return 0.0 if x == 0 else math.copysign(1.0, x)
    if beta == 0:
        kap = 1.0
    else:
        w = [1 - beta * beta] + [(1 - beta) * beta ** (k + 1) for k in range(1, K)]
        s = sum(w)
        kap = sum((x / s) ** 2 for x in w)
    num = den = 0.0
    for name in NAMES:
        m = mats["matrices"][name]
        bl = m["blocks"]
        if polar == "svd":
            a, b, lmin, lmax = 1.0, 1.0, math.sqrt(m["r"]), math.sqrt(m["r"])
        else:
            a, b = min(x["a"] for x in bl), max(x["b"] for x in bl)
            lmin, lmax = min(x["ell"] for x in bl), max(x["ell"] for x in bl)
        Rl, nu = m["W_fro"], m["numerator"]["8192"]["nu"]
        t = (b / a) * (lmax / lmin)
        rad = 0.5 * (m["X"] * sgn(m["Y"]) + m["Y"] * sgn(m["X"])) * m["w_s1"]
        num += Rl * b * nu / lmin
        den += Rl * (a / lmax) * (m["D0"] - t * rad)
    v = INF if den <= 0 else kap * num * num / (den * den)
    v *= 1024
    return v * weight if weight is not None else v


# ----------------------------------------------------------------------------- the made-up todo5 world (sec. 5.1 item 7)
# Copied from tests/test_exp07_part20a_inputs.py's build with the changes item 7 asks for: P1's .pt copy is a torch.save
# of made-up materials, items.main_A_U is of point_values' form from composites, and the windows carry status, why
# and marks.

B = 262144
STEP1, STEP2 = 600, 150
FA_NAME, FB_NAME = "20261228T100000Z", "20261228T110000Z"
SUMMARY = "todo5_20261228T120000Z.json"
SHARD = "fineweb_val_000099_made_up.bin"
INPUTS_TIME = "20261229T000000Z"


def make_reserved(d):
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    tokens = FP.PROBE_N * FP.SEQ_LEN + 1
    path = d / SHARD
    with open(path, "wb") as f:
        f.write(struct.pack("<3i", FP.MAGIC, FP.VERSION, tokens) + b"\0" * (4 * FP.HEADER_INTS - 12))
        f.truncate(4 * FP.HEADER_INTS + 2 * tokens)
    rj = d / "reserved_files.json"
    rj.write_text(json.dumps(dict(reserved=[dict(name=SHARD, sha256=C.sha256_file(path))])))
    probe = d / "probe_seqs.json"
    probe.write_text(FP.record_text(FP.make_record(d, rj)))
    return dict(dir=d, json=rj, probe=probe, file_sha=C.sha256_file(path), probe_sha=C.sha256_file(probe))


def per_matrix():
    out = {}
    for i, n in enumerate(NAMES):
        out[n] = dict(nu1=1.0, a=0.5, b=0.25, rho=0.1, ell_max=3.0, ell_min=1.0, sv_G=[3.0, 4.0, 0.001],
                      D0=2.0 + i, Di=1.0, X=0.1, Y=0.2, Z=0.3, w_s1=0.4, W_fro=5.0, numerator={})
    return out


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))
    return C.sha256_file(path)


def save_ckpt(path, meta):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(params={}, meta=meta, momentum={}), path)
    return C.sha256_file(path)


def main_A_U_of(mats):
    return FB.point_values(FE.jsonable(FE.composites(mats)))["main_A_U"]


def build(tmp, res, *, p1_why=None, p2_why=None, p2_step=STEP2, materials=None, main_A_U=None, K_ck=None):
    root = Path(tmp) / "root"
    t5 = root / "todo5"
    rd = root / "todo4" / RUN_ID_FAKE
    write_json(rd / "config.json", dict(run=dict(batch_tokens=B, max_steps=1000, common_step=None)))
    write_json(rd / "end.json", dict(steps=1000))
    index, mirror, shas = [], [], {}
    for step in sorted({STEP1, STEP2, p2_step}):
        meta = dict(run_id=RUN_ID_FAKE, step=step, tokens=step * B, batch_tokens=B, seed=2, polar="ns5", mu=0.95,
                    matrix_lr=LR_FAKE, aux_lr=0.1, lr_mult=1.0, kappa=0.03, momentum_unit="made up")
        f = f"ckpt/step{step:07d}.pt"
        shas[step] = save_ckpt(rd / f, meta)
        index.append(dict(step=step, file=f, sha256=shas[step], tokens=step * B))
        mirror.append(dict(file=f, result="ok", sha256=shas[step]))
    (rd / "ckpt_index.jsonl").write_text("".join(json.dumps(r) + "\n" for r in index))
    (rd / "mirror_log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in mirror))
    fa = t5 / "figA" / FA_NAME
    outs = {}
    outs["figA_groups.json"] = write_json(fa / "out" / "figA_groups.json", dict(groups=[
        dict(line=3, batch=B, main=dict(E2=1.5e8, E2_reason=None))]))
    outs["figA_lines.json"] = write_json(fa / "out" / "figA_lines.json", dict(lines=[
        dict(line=line, targets=[dict(k=0, fits=dict(main=dict(B_crit=3e5 * line, interval=[1e5, dict(infinite=True)],
                                                               marks={})))]) for line in (2, 3)]))
    write_json(fa / "out" / "manifest.json", dict(outputs=outs, tool=dict(made="up A"), FOR_CD={}))
    write_json(fa / "run_record.json", dict(exit_code=0, comparison=dict(same=True)))
    fb = t5 / "figB" / FB_NAME
    ob = {}
    pts = dict(status="estimated", drawn=True, excluded_reasons=[], values=dict(
        main_A_U=dict(token=1.0, nonfinite=False, nonpositive=False), naganuma_U=dict(nonfinite=False), ceiling=1.0,
        main_A_L=1.0, B_U=1.0))
    ob["figB_points.json"] = write_json(fb / "out" / "figB_points.json", dict(runs=[
        dict(line=3, batch=b, seed=2, points=[pts]) for b in (65536, B)]))
    ob["figB_windows.json"] = write_json(fb / "out" / "figB_windows.json", dict(lines=[
        dict(line=line, T_a=1, main=dict(versions={
            v: dict(mean=1.0e5 * (line + j), status="computed", why=None, marks=[]) if not (line == 2 and j == 2)
            else dict(mean=None, status="undetermined", why="made up", marks=["made_up"])
            for j, v in enumerate(FB.WINDOW_VERSIONS)})) for line in (2, 3)], common={}))
    ob["figB_divergence.json"] = write_json(fb / "out" / "figB_divergence.json", dict(runs=[]))
    recs = {}
    mats = materials if materials is not None else made_up_materials(step=STEP1)
    for tag, step, why in (("P1", STEP1, p1_why), ("P2", p2_step, p2_why)):
        rec = dict(rule="made up", step=step, tokens=step * B, items=None, copies=None, source_sha256=None, why=why)
        if why is None:
            point = dict(run_id=RUN_ID_FAKE, step=step, ckpt_sha256=shas[step], probe_seqs_sha256=res["probe_sha"],
                         reserved_file=SHARD, reserved_file_sha256=res["file_sha"], params_sha256="ab" * 32)
            js_sha = write_json(fb / "out" / "P" / f"l3_{tag}.json", dict(point=point, composites={}))
            pt = fb / "out" / "P" / f"l3_{tag}.pt"
            if tag == "P1":
                buf = io.BytesIO()
                torch.save(mats, buf)
                pt.write_bytes(buf.getvalue())
                mau = FE.jsonable(main_A_U if main_A_U is not None else main_A_U_of(mats))
                kck = K_ck if K_ck is not None else step + 1
            else:
                pt.write_bytes(f"made up {tag}".encode())
                mau, kck = FE.jsonable(dict(token=1.0, bnd_tau0p9=10.0, nonfinite=False, infinite=False,
                                            nonpositive=0)), step + 1
            pt_sha = C.sha256_file(pt)
            ob[f"P/l3_{tag}.json"], ob[f"P/l3_{tag}.pt"] = js_sha, pt_sha
            rec.update(items=dict(main_A_U=mau, K_ck=kck, per_matrix=per_matrix()),
                       copies={f"P/l3_{tag}.pt": dict(source=f"{RUN_ID_FAKE}/step{step:07d}.pt", sha256=pt_sha),
                               f"P/l3_{tag}.json": dict(source=f"{RUN_ID_FAKE}/step{step:07d}.json", sha256=js_sha)},
                       source_sha256={"made": "up"})
        recs[tag] = rec
    ob["figB_P.json"] = write_json(fb / "out" / "figB_P.json", dict(lines=[
        dict(line=3, run_id=RUN_ID_FAKE, E=1.5e8, **recs),
        dict(line=2, run_id=RUN_ID_FAKE.replace("l3", "l2"), E=None,
             P1=dict(rule="r", step=None, tokens=None, items=None, copies=None, source_sha256=None, why="made up"),
             P2=dict(rule="r", step=None, tokens=None, items=None, copies=None, source_sha256=None, why="made up"))]))
    write_json(fb / "out" / "manifest.json", dict(outputs=ob, tool=dict(made="up B"),
                                                  FOR_CD=json.loads(json.dumps(FB.FOR_CD_ALL))))
    write_json(fb / "run_record.json", dict(exit_code=0, comparison=dict(same=True), scope="all"))
    write_json(t5 / "check" / SUMMARY, dict(all_passed=True, criteria={
        "6": dict(folder=FA_NAME), "7": dict(folder=FB_NAME),
        "8": dict(figA=dict(folder=FA_NAME), figB_all=dict(folder=FB_NAME))}))
    return root


def read(root, res):
    return TI.read_inputs(root, res["probe"], res["dir"], res["json"])


def write_inputs_json(root, inp, name=INPUTS_TIME):
    f = Path(root) / "todo7" / "inputs" / name / "inputs.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(C.json_text(FE.jsonable(TI.inputs_record(inp))))
    return f


def ctx_real(inp, q, trial=1, p1=None, cap=None, number_from=1, env=ENV):
    tag = "P1" if q == 1 else "P2"
    return RC.make_point_ctx(q=q, trial=trial, lr=LR_FAKE, measure=inp["measure"][tag], env=env,
                             measurement_files=MEASURE_FILES, cap_s=R.CAP_S if cap is None else cap,
                             number_from_=number_from, p1_decisions=p1,
                             p2_by_input=bool(inp["measure"]["P2"]["ok"]) if q == 1 else False)


def measure_world(root, inp, *, world=None, p2=True, tc=TC, per_piece=10.0, env2=ENV):
    """The made-up measurement of P1 and then P2, with the analysis' cap (todo7_rules.CAP_S) and block constants of
    3.1's form; per_piece is the clock (seconds per piece) and env2 P2's environment."""
    w = dict(real_bc=True, **(world or {}))
    p1 = Run(root, ctx_real(inp, 1), world=w, tc=tc)
    p1.per_piece = per_piece
    assert p1.drive()["action"] == "end"
    out = dict(P1=p1, P2=None)
    if p2:
        r2 = Run(root, ctx_real(inp, 2, p1=p1_refs(p1), env=env2), world=w, tc=tc, env=env2)
        r2.per_piece = per_piece
        assert r2.drive()["action"] == "end"
        out["P2"] = r2
    return out


def inherit_world(root, inp):
    """P1's a1 measured up to its grids decision, then a2 inheriting a1's records (inherit.json) and measured to the
    end; P2 after it."""
    w = dict(real_bc=True)
    point = RC.POINT_NAMES[1]
    pd = RC.point_dir(root, point)
    r1 = Run(root, ctx_real(inp, 1), world=w)
    act = r1.drive(until=lambda a, r: a["action"] == "decision" and a["decision"]["kind"] == "grids")
    d = act["decision"]["number"]
    old = RC.read_trial(pd / "a1")
    RC.write_inherit(pd / "a2", RC.inherit_doc(1, d, old["decisions"], old["pieces"]))
    recs = RC.load_records(pd, 2, ENV)
    r2 = Run(root, ctx_real(inp, 1, trial=2, number_from=RC.number_from(pd, 2)), world=w,
             records=dict(pieces=recs["pieces"], decisions=recs["decisions"]))
    assert r2.drive()["action"] == "end"
    p2 = Run(root, ctx_real(inp, 2, p1=p1_refs(r2)), world=w)
    assert p2.drive()["action"] == "end"
    return dict(P1a1=r1, P1=r2, P2=p2, inherited=recs["inherited"])


def rewrite(path, change):
    """A confirmed record's .json changed with its .sha256.json written again (the record stays confirmed)."""
    path = Path(path)
    doc = json.loads(path.read_text())
    change(doc)
    path.write_text(C.json_text(doc))
    sf = path.with_name(path.name[:-len(".json")] + ".sha256.json")
    shas = json.loads(sf.read_text())
    shas[path.name] = C.sha256_file(path)
    sf.write_text(C.json_text(shas))


def analyze_args(root, res, out):
    return ["analyze", "--root", str(root), "--probe-seqs", str(res["probe"]), "--reserved-dir", str(res["dir"]),
            "--reserved-json", str(res["json"]), "--out", str(out)]
