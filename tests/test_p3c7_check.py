"""Tests for spec 3-9 (specs/exp01/3-9_p3c7_gpu_check.md sec. 6, T4 and T5, with sec. 9 items 1-3 and Q4-Q7 and sec.
10 Q-A (c), S1 and N1):
p3c7_compare.py on synthetic checkpoints shaped as train.py's (model, nested optimizer state with SOAP's column-major Q
and an empty GG side, step, cursor, tokens_seen, Python, numpy, torch and CUDA RNG states, args), and p3c7_check.py on
synthetic copies of the jobs (manifest, absent.txt, sacct.txt, job log, ledgers, curves, gradient norms, and the
compare JSON written by p3c7_compare.py itself). CPU only; the code check and the "committed" check are replaced by
stand-ins (the real ones run git).
"""
import copy
import hashlib
import importlib.util
import json
import math
import random
import shlex
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
JOBS_DIR = REPO / "experiments" / "exp01_pilot"
METHODS = ("adamw", "soap", "muon", "klsoap")
COMMIT, ANALYSIS = "f" * 40, "a" * 40
J0, J1, J2 = "49700000", "49700001", "49700002"


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def C():
    return load_module(JOBS_DIR / "p3c7_compare.py", "p3c7_compare")


@pytest.fixture(scope="module")
def K():
    return load_module(JOBS_DIR / "p3c7_check.py", "p3c7_check")


@pytest.fixture(scope="module")
def R(K):
    return K.R


def synth(method, seed=0):
    """A checkpoint with the structure of train.py's save_checkpoint for the method (no args yet)."""
    g = torch.Generator().manual_seed(seed)

    def r(*shape):
        return torch.randn(*shape, generator=g)

    model = OrderedDict([("embed.weight", r(8, 4)), ("blocks.0.w1.weight", r(4, 4)), ("norm.weight", torch.ones(4))])
    if method in ("soap", "klsoap"):
        state = {0: dict(step=3, exp_avg=r(8, 4), exp_avg_sq=r(8, 4).abs(), GG=[[], r(4, 4)], Q=[[], r(4, 4).t()],
                         precondition_frequency=10, shampoo_beta=0.95),
                 1: dict(step=3, exp_avg=r(4, 4), exp_avg_sq=r(4, 4).abs(), GG=[r(4, 4), r(4, 4)],
                         Q=[r(4, 4).t(), r(4, 4).t()], precondition_frequency=10, shampoo_beta=0.95),
                 2: dict(step=3, exp_avg=r(4), exp_avg_sq=r(4).abs(), precondition_frequency=10, shampoo_beta=0.95)}
        if method == "klsoap":
            state[1]["eigen_sqrt_inv"] = [r(4), r(4)]
        groups = [dict(lr=1e-3, betas=(0.95, 0.95), shampoo_beta=-1, eps=1e-8, weight_decay=0.1,
                       precondition_frequency=10, max_precond_dim=10000, merge_dims=False, precondition_1d=False,
                       normalize_grads=False, correct_bias=True, params=[0, 1, 2])]
    elif method == "adamw":
        state = {i: dict(step=torch.tensor(3.0), exp_avg=r(*s), exp_avg_sq=r(*s).abs())
                 for i, s in enumerate(((8, 4), (4, 4), (4,)))}
        groups = [dict(lr=1e-3, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1, amsgrad=False, foreach=None,
                       params=[0, 1, 2])]
    else:
        state = {0: dict(momentum_buffer=r(4, 4)), 1: dict(step=3, exp_avg=r(8, 4), exp_avg_sq=r(8, 4).abs()),
                 2: dict(step=3, exp_avg=r(4), exp_avg_sq=r(4).abs())}
        groups = [dict(use_muon=True, lr=1e-3, weight_decay=0.01, momentum=0.95, params=[0]),
                  dict(use_muon=False, lr=1.5e-5, betas=(0.9, 0.95), weight_decay=0.01, eps=1e-10, params=[1, 2])]
    rng = dict(python=random.Random(seed).getstate(), numpy=np.random.RandomState(seed).get_state(),
               torch=torch.randint(0, 256, (32,), dtype=torch.uint8, generator=g),
               cuda=[torch.randint(0, 256, (16,), dtype=torch.uint8, generator=g)])
    return dict(model=model, optimizer=dict(state=state, param_groups=groups), step=408, cursor=26112,
                tokens_seen=26_738_688, rng=rng, args={})


def ulp(x):
    return torch.nextafter(x, torch.tensor(math.inf, dtype=x.dtype))


# ----------------------------------------------------------------------------- T4: p3c7_compare.py

def test_t4_equal(C):
    for m in METHODS:
        a = synth(m)
        s = C.compare_checkpoints(a, copy.deepcopy(a))
        assert s["equal"] and s["bit_identical"] and s["n_different"] == 0 and s["n_both_nan"] == 0
        assert s["items"] == C.independent_counts(a)
        assert s["items"]["rng"] == 2 and s["items"]["model"] == 3 and s["items"]["rng_recorded"] == 632


def test_t4_one_ulp_in_a_nested_optimizer_tensor(C):
    a = synth("soap")
    b = copy.deepcopy(a)
    q = b["optimizer"]["state"][1]["Q"][1]
    assert not q.is_contiguous()  # SOAP's Q is stored column-major
    old = q[2, 3].clone()
    q[2, 3] = ulp(old)
    s = C.compare_checkpoints(a, b)
    assert not s["equal"] and s["n_different"] == 1
    d = s["first_difference"]
    assert d["path"] == "optimizer.state.1.Q.1" and d["part"] == "optimizer" and d["n_elements"] == 1
    assert d["first_index"] == 2 * 4 + 3 and d["max_abs_diff"] == abs(float(ulp(old).double()) - float(old.double()))
    a["optimizer"]["state"][2]["exp_avg"][1] = 0.0  # one ulp of 0.0 (the smallest subnormal) is found too
    b = copy.deepcopy(a)
    b["optimizer"]["state"][2]["exp_avg"][1] = ulp(torch.tensor(0.0))
    d = C.compare_checkpoints(a, b)["first_difference"]
    assert d["path"] == "optimizer.state.2.exp_avg" and d["max_abs_diff"] == float(ulp(torch.tensor(0.0)))


@pytest.mark.parametrize("change, kind, path", [
    (lambda b: b["optimizer"]["state"][0].__setitem__("exp_avg", b["optimizer"]["state"][0]["exp_avg"].double()),
     "dtype", "optimizer.state.0.exp_avg"),
    (lambda b: b["model"].__setitem__("norm.weight", torch.ones(5)), "shape", "model.norm.weight"),
    (lambda b: b["optimizer"]["state"][2].pop("exp_avg_sq"), "keys", "optimizer.state.2"),
    (lambda b: b["optimizer"]["state"][0]["GG"].append(torch.zeros(1)), "length", "optimizer.state.0.GG"),
    (lambda b: b["optimizer"]["state"][0].__setitem__("step", 3.0), "type", "optimizer.state.0.step"),
    (lambda b: b.__setitem__("cursor", 26113), "value", "cursor"),
    (lambda b: b["optimizer"]["param_groups"][0].__setitem__("lr", 2e-3), "value", "optimizer.param_groups.0.lr"),
    (lambda b: b.pop("tokens_seen"), "keys", "")])
def test_t4_structure_differences(C, change, kind, path):
    a = synth("soap")
    b = copy.deepcopy(a)
    change(b)
    s = C.compare_checkpoints(a, b)
    assert not s["equal"] and s["first_difference"]["kind"] == kind and s["first_difference"]["path"] == path


def test_t4_nan_zero_and_infinity_rules(C):
    a = synth("adamw")
    t = a["model"]["blocks.0.w1.weight"]
    t[0, 0], t[0, 1], t[0, 2], t[0, 3] = math.nan, 0.0, math.inf, -math.inf
    b = copy.deepcopy(a)
    s = C.compare_checkpoints(a, b)
    assert s["equal"] and s["bit_identical"] and s["n_both_nan"] == 1
    b["model"]["blocks.0.w1.weight"][0, 1] = -0.0  # +0 / -0: equal values, other bits
    s = C.compare_checkpoints(a, b)
    assert s["equal"] and not s["bit_identical"] and s["n_bits_differ_value_equal"] == 1
    b = copy.deepcopy(a)
    b["model"]["blocks.0.w1.weight"][0, 0] = 1.0  # NaN against a number
    d = C.compare_checkpoints(a, b)["first_difference"]
    assert d["n_nan_mismatch"] == 1 and d["first_index"] == 0 and d["max_abs_diff"] is None
    b = copy.deepcopy(a)
    b["model"]["blocks.0.w1.weight"][0, 2] = -math.inf
    assert C.compare_checkpoints(a, b)["first_difference"]["max_abs_diff"] == math.inf
    # Review item 2: NaN at the same position and one ulp at another position of the same tensor: different.
    b = copy.deepcopy(a)
    w = b["model"]["blocks.0.w1.weight"]
    w[1, 1] = ulp(w[1, 1])
    s = C.compare_checkpoints(a, b)
    assert not s["equal"] and s["first_difference"]["n_elements"] == 1 and s["first_difference"]["first_index"] == 5
    assert s["n_both_nan"] == 1


def test_t4_non_tensor_float_bits(C):
    a = synth("adamw")
    a["optimizer"]["param_groups"][0]["eps"] = 0.0
    b = copy.deepcopy(a)
    b["optimizer"]["param_groups"][0]["eps"] = -0.0
    s = C.compare_checkpoints(a, b)
    assert s["equal"] and not s["bit_identical"] and s["n_bits_differ_value_equal"] == 1
    b["optimizer"]["param_groups"][0]["eps"] = math.nan
    a["optimizer"]["param_groups"][0]["eps"] = math.nan
    s = C.compare_checkpoints(a, b)
    assert s["equal"] and s["n_both_nan"] == 1


def test_t4_integer_tensors_and_rng(C):
    a = synth("muon")
    a["rng"]["torch"][3] = 255
    b = copy.deepcopy(a)
    b["rng"]["torch"][3] = 0  # 255 against 0: no uint8 subtraction
    d = C.compare_checkpoints(a, b)["first_difference"]
    assert d["path"] == "rng.torch" and d["part"] == "rng" and (d["a_value"], d["b_value"]) == ("255", "0")
    b = copy.deepcopy(a)
    b["rng"]["cuda"][0][0] ^= 1
    assert C.compare_checkpoints(a, b)["first_difference"]["path"] == "rng.cuda.0"
    b = copy.deepcopy(a)  # the Python and numpy states are recorded only
    b["rng"]["python"] = random.Random(99).getstate()
    b["rng"]["numpy"] = np.random.RandomState(99).get_state()
    s = C.compare_checkpoints(a, b)
    assert s["equal"] and not s["recorded"]["rng_python"]["equal"] and not s["recorded"]["rng_numpy"]["equal"]


@pytest.mark.parametrize("bad", [lambda b: b["model"].__setitem__("x", {1, 2}),
                                 lambda b: b["optimizer"]["state"][0].__setitem__("x", object()),
                                 lambda b: b["model"].__setitem__("x", torch.zeros(2, dtype=torch.complex64))])
def test_t4_unknown_types_give_no_verdict(C, bad):
    a = synth("soap")
    bad(a)
    with pytest.raises(C.CompareError, match="not covered"):
        C.compare_checkpoints(a, copy.deepcopy(a))


def test_t4_cuda_rng_required(C):
    a = synth("soap")
    del a["rng"]["cuda"]
    with pytest.raises(C.CompareError, match="without a CUDA RNG state"):
        C.compare_checkpoints(a, copy.deepcopy(a))
    assert C.compare_checkpoints(a, copy.deepcopy(a), require_cuda=False)["equal"]


@pytest.mark.parametrize("method, key", [("adamw", "optimizer.state.0.exp_avg_sq"),
                                         ("soap", "optimizer.state.0.Q.1"), ("muon", "optimizer.state.0.momentum_buffer"),
                                         ("klsoap", "optimizer.state.0.Q.1")])
def test_t4_self_test(C, method, key):
    a = synth(method)
    st = C.self_test(a, copy.deepcopy(a), method)
    assert st["passed"] and st["unchanged"]["counts_match"]
    assert [(c["part"], c["path"], c["found"], c["restored"]) for c in st["changes"]] == [
        ("model", "model.embed.weight", True, True), ("optimizer", key, True, True), ("rng", "rng.cuda.0", True, True)]


def test_t4_blind_comparison_fails_the_self_test(C, monkeypatch):
    monkeypatch.setattr(C, "tensor_diff", lambda x, y, stats: None)
    a = synth("soap")
    st = C.self_test(a, copy.deepcopy(a), "soap")
    assert not st["passed"] and not any(c["found"] for c in st["changes"])


class Project:
    """Synthetic final.pt files of jobs 1 and 2 under a fake $PROJECT, with the saved arguments of the run list."""

    def __init__(self, R, root):
        self.R, self.root = R, root

    def write(self, job, job_id, job1_id=None, mod=None, skip=()):
        R = self.R
        for r in R.runs_of(job):
            if (r["method"], r["tag"]) in skip:
                continue
            ck = synth(r["method"])
            ck["args"] = dict(R.saved_args(r, job_id, job1_id, str(self.root)), optimizer=r["method"])
            if mod and (r["method"], r["tag"]) in mod:
                mod[(r["method"], r["tag"])](ck)
            path = Path(R.ckpt_dir(str(self.root))) / R.run_id(r, job_id) / "final.pt"
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(ck, path)


def bump(path):
    """A change of one ulp in one element of a model tensor (a train.py checkpoint that differs)."""
    def f(ck):
        t = ck["model"][path]
        t.view(-1)[0] = ulp(t.view(-1)[0])
    return f


def test_t4_cli_job1(C, R, tmp_path, capsys):
    p = Project(R, tmp_path)
    p.write(1, J1, mod={("soap", "R2"): bump("embed.weight"),
                        ("klsoap", "R1"): lambda ck: ck["args"].__setitem__("save_every", 0)},
            skip={("muon", "R3")})
    out = tmp_path / "compare.json"
    assert C.main(["1", J1, "--project", str(tmp_path), "--out", str(out)]) == 0
    doc = json.loads(out.read_text())
    assert doc["valid"] and doc["errors"] == [] and doc["job"] == 1 and doc["job_id"] == J1 and doc["job1_id"] is None
    assert len(doc["commit"]) == 40 and "slurm_job_id" in doc
    states = {m: [q["state"] for q in doc["methods"][m]["pairs"]] for m in METHODS}
    assert states == dict(adamw=["equal"] * 4, soap=["equal", "different", "equal", "equal"],
                          muon=["equal", "equal", "missing", "missing"],
                          klsoap=["invalid_arguments", "equal", "invalid_arguments", "equal"])
    assert doc["methods"]["soap"]["pairs"][1]["comparison"]["first_difference"]["path"] == "model.embed.weight"
    assert "save_every (checkpoint 0, run list 25)" in doc["methods"]["klsoap"]["pairs"][0]["saved_args_mismatch"]["R1"][0]
    assert all(doc["methods"][m]["self_test"]["passed"] for m in METHODS)
    assert C.main(["1", J1, "--project", str(tmp_path), "--out", str(out)]) == 3  # never overwritten
    assert "never overwritten" in capsys.readouterr().err


def test_t4_cli_no_verdict(C, R, tmp_path, monkeypatch):
    p = Project(R, tmp_path)
    p.write(1, J1, mod={("adamw", "R2"): lambda ck: ck["model"].__setitem__("x", {1})})
    assert C.main(["1", J1, "--project", str(tmp_path), "--out", str(tmp_path / "a.json")]) == 3
    doc = json.loads((tmp_path / "a.json").read_text())
    assert not doc["valid"] and "adamw R2-R0" in doc["errors"][0] and "not covered" in doc["errors"][0]
    monkeypatch.setattr(C, "tensor_diff", lambda x, y, stats: None)
    p.write(1, J1)
    assert C.main(["1", J1, "--project", str(tmp_path), "--out", str(tmp_path / "b.json")]) == 3
    assert "self-test failed" in json.loads((tmp_path / "b.json").read_text())["errors"][0]


def test_t4_cli_r0_missing_and_job2(C, R, tmp_path):
    p = Project(R, tmp_path)
    p.write(1, J1, skip={("adamw", "R0")})
    p.write(2, J2, J1, mod={("muon", "R5"): bump("norm.weight")})
    assert C.main(["1", J1, "--project", str(tmp_path), "--out", str(tmp_path / "1.json")]) == 0
    doc = json.loads((tmp_path / "1.json").read_text())["methods"]["adamw"]
    assert doc["self_test"]["state"] == "not_run" and [q["state"] for q in doc["pairs"]] == [
        "missing", "missing", "equal", "missing"]
    assert C.main(["2", J2, J1, "--project", str(tmp_path), "--out", str(tmp_path / "2.json")]) == 0
    doc = json.loads((tmp_path / "2.json").read_text())
    assert [q["pair"] for q in doc["methods"]["soap"]["pairs"]] == ["R4-R1", "R4-R0", "R5-R0"]
    assert doc["methods"]["soap"]["pairs"][0]["run_ids"] == [R.run_id(R.find_run(2, "soap", "R4"), J2),
                                                              R.run_id(R.find_run(1, "soap", "R1"), J1)]
    assert [q["state"] for q in doc["methods"]["muon"]["pairs"]] == ["equal", "equal", "different"]
    assert doc["methods"]["adamw"]["self_test"]["state"] == "not_run"  # job 1's R0 is missing


@pytest.mark.parametrize("args", [["3", J1], ["2", J1], ["1", J1, J0], ["1", "x"]])
def test_t4_cli_arguments(C, tmp_path, args):
    assert C.main(args + ["--project", str(tmp_path)]) == 3


# ----------------------------------------------------------------------------- T5: p3c7_check.py

def loss(m, u):
    return 10.0 - u / 100 + METHODS.index(m) / 10


def norm(m, u):
    return 1.0 + u / 1000 + METHODS.index(m) / 10


# Synthetic timings (seconds): an evaluation on the 256-sequence subset, the full dev evaluation, a save, and the time
# of updates 2-20 beyond the measured speed; wall_time_s is built from them as train.py's ledger would give it.
POINT_S, FULL_S, SAVE_S, ONE_TIME_S = 0.3, 5.4, 1.0, 5.0


class Copy:
    """A synthetic copy of one job (as the Bridges-2 copy of sec. 9 Q5 would give it), with the compare JSON written
    by p3c7_compare.compare_job on synthetic checkpoints. throughput: {(method, tag): ledger throughput values};
    one_time: {(method, tag): seconds of updates 2-20 beyond the measured speed}."""

    def __init__(self, R, C, tmp, job, job_id, job1_id=None, state="COMPLETED", ck=None, skip_ck=(), led=None,
                 points=None, norms=None, absent=(), cmd=None, compare=None, tps=None, exits=None,
                 compare_exit="compare exit 0", throughput=None, one_time=None):
        self.R, self.job, self.job_id, self.job1_id = R, job, job_id, job1_id
        self.root = tmp / "in" / f"j{job_id}"
        self.files = {}
        runs = R.runs_of(job)
        lines = [f"job {job_id} on v001, commit {COMMIT}"]
        for r in runs:
            m, tag = r["method"], r["tag"]
            first, last = R.updates(tag)
            rid = R.run_id(r, job_id)
            argv = R.train_argv(r, job_id, job1_id, R.PROJECT)
            if cmd and (m, tag) in cmd:
                argv = cmd[(m, tag)](argv)
            code = (exits or {}).get((m, tag), 0)
            lines += ([f"cmd {r['n']} {tag} {shlex.join(argv)}"] if argv else []) + [f"run {r['n']} {tag} {m} exit {code}"]
            est, cap = R.est_cap(r)
            n_evals = len(R.eval_points(tag)) + (last not in R.EVAL_POINTS)
            tp = dict(steps_done=last, tokens_per_s=(tps or {}).get(m, R.TPS[m] / 7),
                      startup_s=511.0 if r["n"] == 1 else 25.0, import_s=117.0 if r["n"] == 1 else 1.2,
                      eval_time_total_s=n_evals * POINT_S + FULL_S,
                      checkpoint_time_total_s=(len(R.saves(tag)) + 1) * SAVE_S)
            tp.update((throughput or {}).get((m, tag), {}))
            tp.setdefault("wall_time_s", tp["startup_s"] + tp["eval_time_total_s"] + tp["checkpoint_time_total_s"]
                          + (last - first) * 65536 / tp["tokens_per_s"] + (one_time or {}).get((m, tag), ONE_TIME_S))
            ledger = dict(run_id=rid, experiment="exp01", role="pilot", method=m, wandb_group=R.GROUP,
                          global_sequences=64, seed=101, seed_role="development", horizon_ot=0.04, horizon_steps=408,
                          planned_tokens=last * 65536, estimated_gpu_hours=float(est), hard_gpu_hour_cap=float(cap),
                          clip_norm=19.785115694999902, clipping=True, diag_every=R.TAGS[tag][2],
                          parent_checkpoint=R.resume_path(r, job_id, job1_id, R.PROJECT), slurm_job_id=job_id,
                          grad_norms_first_step=first, protocol_revision=COMMIT, status="complete",
                          failure_reason=None, final_val_loss_full_fp32=loss(m, 999), actual_gpu_hours=0.1,
                          gpu_model="NVIDIA H100 80GB HBM3", host="v001", nonfinite_fields=[], throughput=tp)
            ledger.update((led or {}).get((m, tag), {}))
            pts = {u: loss(m, u) for u in R.eval_points(tag)}
            pts.update((points or {}).get((m, tag), {}))
            curve = [dict(kind="point", step=u, eval_seconds=POINT_S, **{"val/loss": v}) for u, v in sorted(pts.items())]
            if last not in R.EVAL_POINTS:
                curve.append(dict(kind="final_subset", step=last, eval_seconds=POINT_S, **{"val/loss": loss(m, last)}))
            curve.append(dict(kind="final_dev_full_fp32", step=last, eval_seconds=FULL_S,
                              **{"val/loss": ledger["final_val_loss_full_fp32"]}))
            gn = np.array([norm(m, u) for u in range(first, last + 1)], dtype=np.float32)
            if norms and (m, tag) in norms:
                gn = norms[(m, tag)](gn)
            self.files[f"ledger/{rid}.json"] = json.dumps(ledger).encode()
            self.files[f"ckpt/{rid}/eval_curve.jsonl"] = "".join(json.dumps(x) + "\n" for x in curve).encode()
            self.files[f"ckpt/{rid}/grad_norms.npy"] = gn
        if job:
            project = tmp / "project"
            p = Project(R, project)
            if job == 2 and not (Path(R.ckpt_dir(str(project))) / R.run_id(R.run_of(1, 1), job1_id)).exists():
                p.write(1, job1_id)
            p.write(job, job_id, job1_id, mod=ck, skip=skip_ck)
            res = C.compare_job(job, job_id, job1_id, str(project))
            doc = dict(commit=COMMIT, slurm_job_id=job_id, job=job, job_id=job_id, job1_id=job1_id, project=R.PROJECT,
                       **res)
            if compare:
                compare(doc)
            argv = R.compare_argv(job, job_id, job1_id, R.PROJECT)
            lines += [f"cmd compare {shlex.join(argv)}"] + ([compare_exit] if compare_exit else [])
            self.files[f"compare_{job_id}.json"] = json.dumps(doc).encode()
        self.files[f"slurm/exp01-P3C7-j{job}-{job_id}.out"] = ("\n".join(lines) + "\n").encode()
        self.files["sacct.txt"] = (f"JobID|JobName|State|ExitCode|Elapsed|NodeList\n"
                                   f"{job_id}|exp01-P3C7-j{job}|{state}|0:0|02:00:00|v001\n").encode()
        self.absent = set(absent)
        self.write()

    def write(self):
        manifest = []
        for rel, data in self.files.items():
            if rel in self.absent:
                continue
            path = self.root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(data, np.ndarray):
                np.save(path, data)
            else:
                path.write_bytes(data)
            manifest.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {rel}")
        (self.root / "MANIFEST.sha256").write_text("\n".join(manifest) + "\n")
        (self.root / "absent.txt").write_text("".join(f"{x}\n" for x in sorted(self.absent)))


@pytest.fixture
def stand_ins(K, monkeypatch):
    monkeypatch.setattr(K, "code_check", lambda repo, commits: {c: True for c in commits})
    monkeypatch.setattr(K, "committed", lambda repo, path: True)


def check(K, tmp, job, *ids):
    out = tmp / "out"
    try:
        code = K.main([str(job), *ids, "--commit", ANALYSIS, "--in-dir", str(tmp / "in"), "--repo", str(REPO),
                       "--out-dir", str(out)])
    except K.ScriptError as e:
        return 3, str(e), None
    except SystemExit as e:
        return e.code, None, None
    doc = json.loads((out / K.OUTPUT[job]).read_text())
    return code, doc["values"]["line"], doc


def states(doc):
    return {m: {n: c["state"] for n, c in doc["values"]["methods"][m]["criteria"].items()} for m in METHODS}


ALL_PASS = {m: dict(saves="pass", diagnostics="pass", resume="pass") for m in METHODS}


def test_t5_all_equal_pass(K, R, C, tmp_path, stand_ins):
    Copy(R, C, tmp_path, 1, J1)
    code, line, doc = check(K, tmp_path, 1, J1)
    assert code == 0 and line == "P3-C7 check: PASS" and states(doc) == ALL_PASS
    v = doc["values"]
    assert v["verdict"] == "PASS" and v["differences"] == [] and v["not_determined"] == []
    soap = v["methods"]["soap"]
    assert soap["recorded"]["R3-R0"]["state"] == "pass" and soap["self_test"] == dict(state="run", passed=True)
    assert soap["criteria"]["resume"]["evidence"]["points"]["shared"] == [388, 408]
    assert soap["criteria"]["resume"]["evidence"]["grad_norms"]["shared"] == [376, 408]
    assert soap["criteria"]["saves"]["evidence"]["points"]["shared"] == list(R.EVAL_POINTS)
    assert soap["rng_recorded"]["R3-R1"]["rng_python"]["equal"] is True
    assert v["job"]["cold_start"]["cold"] == ["1 adamw R0"] and v["limit"].startswith("job 1 has no repeat")
    assert v["runs"][0]["slowdown_vs_f14"] == pytest.approx(7.0)
    assert doc["inputs"][f"j{J1}"]["absent"] == [] and len(doc["inputs"][f"j{J1}"]["sha256"]) == 3 + 16 * 3
    code, _, _ = check(K, tmp_path, 1, J1)
    assert code == 3  # the output exists: never overwritten


def test_t5_r1_differs(K, R, C, tmp_path, stand_ins):
    """R1 differs from R0 (and R3, which continues R1, too): saves differ, resume passes (R3 = R1), R3 = R0 recorded
    as a difference."""
    Copy(R, C, tmp_path, 1, J1, ck={("muon", "R1"): bump("blocks.0.w1.weight"),
                                    ("muon", "R3"): bump("blocks.0.w1.weight")})
    code, line, doc = check(K, tmp_path, 1, J1)
    assert code == 1 and line.startswith("P3-C7 check: DIFFERENCE (a train.py finding")
    assert states(doc)["muon"] == dict(saves="difference", diagnostics="pass", resume="pass")
    muon = doc["values"]["methods"]["muon"]
    first = muon["criteria"]["saves"]["first_difference"]
    assert first["where"] == "checkpoint" and first["path"] == "model.blocks.0.w1.weight" and first["max_abs_diff"] > 0
    assert muon["recorded"]["R3-R0"]["state"] == "difference" and doc["values"]["differences"][0].startswith("muon saves")


@pytest.mark.parametrize("kw, where", [
    (dict(norms={("adamw", "R2"): lambda g: np.where(np.arange(len(g)) == 99, np.nextafter(g, 9), g)}), "grad_norms"),
    (dict(points={("adamw", "R2"): {184: 99.0}}), "points"),
    (dict(led={("adamw", "R2"): dict(final_val_loss_full_fp32=1.0)}), "final"),
    (dict(led={("adamw", "R2"): dict(final_val_loss_full_fp32=None)}), "final")])
def test_t5_json_values_differ(K, R, C, tmp_path, stand_ins, kw, where):
    Copy(R, C, tmp_path, 1, J1, **kw)
    code, _, doc = check(K, tmp_path, 1, J1)
    c = doc["values"]["methods"]["adamw"]["criteria"]["diagnostics"]
    assert code == 1 and c["state"] == "difference" and c["first_difference"]["where"] == where
    if where == "grad_norms":
        assert c["evidence"]["grad_norms"]["first_difference"]["update"] == 100


def test_t5_null_at_both_counts_as_equal(K, R, C, tmp_path, stand_ins):
    nan = {(m, t): dict(final_val_loss_full_fp32=None) for m in METHODS for t in ("R0", "R1", "R2", "R3")}
    Copy(R, C, tmp_path, 1, J1, led=nan, points={(m, t): {408: None} for m in METHODS for t in ("R0", "R1", "R2",
                                                                                               "R3")})
    code, line, doc = check(K, tmp_path, 1, J1)
    assert code == 0 and line == "P3-C7 check: PASS"
    ev = doc["values"]["methods"]["soap"]["criteria"]["resume"]["evidence"]
    assert ev["final"]["both_null"] and ev["points"]["n_both_null"] == 1


@pytest.mark.parametrize("kw, reason", [
    # A run that never wrote anything: its files are absent on Bridges-2.
    (dict(absent=("ledger/{rid}.json", "ckpt/{rid}/eval_curve.jsonl", "ckpt/{rid}/grad_norms.npy"),
          skip_ck={("soap", "R2")}), "absent on Bridges-2"),
    # Train.py writes final.pt also after a cap stop, a divergence or a SIGTERM in the final evaluation (review item 1).
    (dict(led={("soap", "R2"): dict(status="stopped_cap", failure_reason="hard GPU-hour cap reached",
                                    throughput=dict(steps_done=200))},
          ck={("soap", "R2"): lambda ck: ck.__setitem__("step", 200)},
          points={("soap", "R2"): {u: None for u in (204, 225)}}), "status stopped_cap"),
    (dict(led={("soap", "R2"): dict(status="diverged", failure_reason="non-finite loss at step 150",
                                    throughput=dict(steps_done=150))},
          ck={("soap", "R2"): lambda ck: ck.__setitem__("step", 150)}), "status diverged"),
    (dict(led={("soap", "R2"): dict(status="failed", final_val_loss_full_fp32=None,
                                    failure_reason="Terminated('SIGTERM (Slurm time limit or scancel)')")}),
     "status failed"),
    (dict(ck={("soap", "R2"): lambda ck: ck["args"].__setitem__("diag_every", 5)}), "saved arguments differ"),
    (dict(skip_ck={("soap", "R2")}), "final.pt missing")])
def test_t5_not_determined(K, R, C, tmp_path, stand_ins, kw, reason):
    """Run status first (review item 1): the pair is not determined whatever the comparison says."""
    rid = R.run_id(R.find_run(1, "soap", "R2"), J1)
    if "absent" in kw:
        kw["absent"] = tuple(x.format(rid=rid) for x in kw["absent"])
    Copy(R, C, tmp_path, 1, J1, **kw)
    code, line, doc = check(K, tmp_path, 1, J1)
    c = doc["values"]["methods"]["soap"]["criteria"]["diagnostics"]
    assert code == 1 and line.startswith("P3-C7 check: NOT DETERMINED") and c["state"] == "not determined"
    assert any(reason in x for x in c["not_determined"]), c["not_determined"]
    assert states(doc)["soap"]["saves"] == "pass" and doc["values"]["not_determined"] == ["soap diagnostics"]


def test_t5_failed_run_with_final_pt_at_408_is_not_determined(K, R, C, tmp_path, stand_ins):
    """The compare JSON says equal (final.pt at 408 exists), the ledger says failed: not determined."""
    Copy(R, C, tmp_path, 1, J1, led={("klsoap", "R3"): dict(status="failed", failure_reason="Terminated()")})
    code, _, doc = check(K, tmp_path, 1, J1)
    c = doc["values"]["methods"]["klsoap"]["criteria"]["resume"]
    assert code == 1 and c["state"] == "not determined" and c["evidence"]["checkpoint"]["equal"] is True


def test_t5_job_cut_by_slurm(K, R, C, tmp_path, stand_ins):
    Copy(R, C, tmp_path, 1, J1, state="TIMEOUT")
    code, line, doc = check(K, tmp_path, 1, J1)
    assert code == 1 and line.startswith("P3-C7 check: NOT DETERMINED")
    assert all(s == "not determined" for m in METHODS for s in states(doc)[m].values())
    assert doc["values"]["job"]["cut_by_slurm"] is True


def test_t5_compare_json_absent(K, R, C, tmp_path, stand_ins):
    Copy(R, C, tmp_path, 1, J1, absent=(f"compare_{J1}.json",))
    code, _, doc = check(K, tmp_path, 1, J1)
    assert code == 1 and all(s == "not determined" for m in METHODS for s in states(doc)[m].values())


def test_t5_determinism_error_recorded(K, R, C, tmp_path, stand_ins):
    msg = ("RuntimeError('index_add_cuda_ does not have a deterministic implementation, but you set "
           "torch.use_deterministic_algorithms(True)')")
    Copy(R, C, tmp_path, 1, J1, led={("adamw", "R0"): dict(status="failed", failure_reason=msg,
                                                           throughput=dict(steps_done=0))},
         skip_ck={("adamw", "R0")})
    code, _, doc = check(K, tmp_path, 1, J1)
    assert code == 1 and doc["values"]["determinism_errors"] == [
        f"{R.run_id(R.find_run(1, 'adamw', 'R0'), J1)}: failure_reason: {msg}"]


DETERMINISM = ("RuntimeError('scatter_add_cuda_kernel does not have a deterministic implementation, but you set "
               "torch.use_deterministic_algorithms(True)')")


@pytest.mark.parametrize("job, method, tag", [(0, "klsoap", "J0"), (1, "soap", "R2"), (2, "muon", "R5")])
def test_t5_determinism_error_in_final_eval_error(K, R, C, tmp_path, stand_ins, job, method, tag):
    """Sec. 10 Q-A (c): a determinism error raised in the final evaluation (the run stays complete) is a finding in
    jobs 0, 1 and 2."""
    led = {(method, tag): dict(final_eval_error=DETERMINISM, final_val_loss_full_fp32=None)}
    if job == 2:
        Copy(R, C, tmp_path, 1, J1)
        assert check(K, tmp_path, 1, J1)[0] == 0
        Copy(R, C, tmp_path, 2, J2, J1, led=led)
        code, _, doc = check(K, tmp_path, 2, J1, J2)
    else:
        job_id = (J0, J1)[job]
        Copy(R, C, tmp_path, job, job_id, led=led)
        code, _, doc = check(K, tmp_path, job, job_id)
    rid = R.run_id(R.find_run(job, method, tag), (J0, J1, J2)[job])
    assert code == 1 and doc["values"]["determinism_errors"] == [f"{rid}: final_eval_error: {DETERMINISM}"]


@pytest.mark.parametrize("damage, message", [
    ("delete", "is missing"), ("sha", "another SHA-256"), ("unlisted", "in neither"), ("extra", "not expected"),
    ("both", "in both"), ("no_absent", "absent.txt is missing")])
def test_t5_copy_errors(K, R, C, tmp_path, stand_ins, damage, message):
    c = Copy(R, C, tmp_path, 1, J1)
    rid = R.run_id(R.run_of(1, 5), J1)
    rel = f"ckpt/{rid}/eval_curve.jsonl"
    manifest = (c.root / "MANIFEST.sha256").read_text().splitlines()
    if damage == "delete":
        (c.root / rel).unlink()
    elif damage == "sha":
        (c.root / rel).write_text("{}\n")
    elif damage == "unlisted":
        (c.root / "MANIFEST.sha256").write_text("\n".join(x for x in manifest if not x.endswith(rel)) + "\n")
    elif damage == "extra":
        (c.root / "absent.txt").write_text("ckpt/x/final.pt\n")
    elif damage == "both":
        (c.root / "absent.txt").write_text(rel + "\n")
    else:
        (c.root / "absent.txt").unlink()
    code, err, _ = check(K, tmp_path, 1, J1)
    assert code == 3 and message in err


@pytest.mark.parametrize("kw, message", [
    (dict(cmd={("soap", "R1"): lambda a: [x if x != "0.00173205" else "0.002" for x in a]}), "differs from"),
    (dict(cmd={("soap", "R3"): lambda a: a[:-2]}), "differs from"),
    (dict(cmd={("soap", "R0"): lambda a: [x.replace("/ocean/projects/cis260285p/ihasegaw", "/other") for x in a]}),
     "differs from"),
    (dict(cmd={("soap", "R2"): lambda a: None}), "a ledger without a cmd line"),
    (dict(led={("muon", "R2"): dict(estimated_gpu_hours=0.5)}), "ledger settings differ"),
    (dict(led={("muon", "R2"): dict(protocol_revision="e" * 40)}), "ledger settings differ"),
    (dict(compare=lambda d: d["methods"]["soap"]["self_test"].__setitem__("passed", False)), "self-test failed"),
    (dict(compare=lambda d: d.__setitem__("project", "/other")), "not the comparison of this job"),
    (dict(compare=lambda d: d.__setitem__("valid", False)), "gave no verdict"),
    (dict(compare=lambda d: d.__setitem__("commit", "e" * 40)), "not the comparison of this job"),
    (dict(compare=lambda d: d.__setitem__("slurm_job_id", "49799999")), "not the comparison of this job"),
    (dict(compare_exit="compare exit 3"), "one 'compare exit 0' is expected"),
    (dict(compare_exit=None), "one 'compare exit 0' is expected"),
    (dict(led={("muon", "R2"): dict(throughput=dict(steps_done=407))}), "steps_done"),
    (dict(points={("muon", "R2"): {500: 1.0}}), "point evaluations at"),
    (dict(state="RUNNING"), "has not ended")])
def test_t5_no_verdict(K, R, C, tmp_path, stand_ins, kw, message):
    Copy(R, C, tmp_path, 1, J1, **kw)
    code, err, _ = check(K, tmp_path, 1, J1)
    assert code == 3 and message in err, err
    assert not (tmp_path / "out" / "p3c7_verdict.json").exists()


def test_t5_code_check(K, R, C, tmp_path, monkeypatch):
    monkeypatch.setattr(K, "code_check", lambda repo, commits: {c: False for c in commits})
    Copy(R, C, tmp_path, 1, J1)
    code, err, _ = check(K, tmp_path, 1, J1)
    assert code == 3 and "differ from f54abb7" in err


def test_t5_job0(K, R, C, tmp_path, stand_ins):
    Copy(R, C, tmp_path, 0, J0)
    code, line, doc = check(K, tmp_path, 0, J0)
    v = doc["values"]
    assert code == 0 and line.startswith("P3-C7 job 0: all four runs complete; every job-1 cap has a margin >= 1.1")
    assert v["speed"]["soap"]["slowdown_vs_f14"] == pytest.approx(7.0)
    proj = v["job1_projection"]
    assert len(proj["runs"]) == 16 and proj["below_margin"] == [] and proj["not_projected"] == []
    assert proj["time"] == "02:18:00" and proj["load_label"].startswith("【推測】")
    j0 = proj["job0_measured"]["muon"]
    assert j0["one_time_s"] == pytest.approx(ONE_TIME_S) and j0["point_s"] == POINT_S and j0["save_s"] == SAVE_S

    def step(m):
        return 65536 * 7 / R.TPS[m]

    # By hand (sec. 10 S1): startup + (updates - 1) x step + one-time + points + saves (+ 10 s load for R3).
    want = {1: (0.30, 511.1 + 407 * step("adamw") + ONE_TIME_S + 20 * POINT_S),  # cold: max(511.1, J0 511.0)
            2: (0.11, 25.0 + 407 * step("adamw") + ONE_TIME_S + 20 * POINT_S + 16 * SAVE_S),
            4: (0.03, 25.0 + 10.0 + 32 * step("adamw") + ONE_TIME_S + 2 * POINT_S + 1 * SAVE_S),
            9: (0.12, 25.0 + 407 * step("muon") + ONE_TIME_S + 20 * POINT_S)}
    for n, (cap, seconds) in want.items():
        p = proj["runs"][n - 1]
        assert p["cap_gpu_h"] == cap and p["projected_s"] == pytest.approx(seconds)
        assert p["margin"] == pytest.approx(cap * 3600 / seconds) and p["below"] is False
    (tmp_path / "out" / "p3c7_job0.json").unlink()
    Copy(R, C, tmp_path, 0, J0, tps={m: R.TPS[m] / 20 for m in METHODS})  # 20x slower than production
    code, line, doc = check(K, tmp_path, 0, J0)
    below = doc["values"]["job1_projection"]["below_margin"]
    assert code == 1 and "cap margin below 1.1" in line and any(x.startswith("2 adamw R1 (") for x in below)


@pytest.mark.parametrize("kw, run, others", [
    # A slow warm startup in job 0 (F14 warm 28.1 s): muon R0 and every later run of a method.
    (dict(throughput={("muon", "J0"): dict(startup_s=300.0)}), "9 muon R0", None),
    # One-time cost in soap's updates before --measure-skip: soap runs only.
    (dict(one_time={("soap", "J0"): 200.0}), "8 soap R3", "soap")])
def test_t5_job0_margin_from_measured_startup_or_one_time(K, R, C, tmp_path, stand_ins, kw, run, others):
    """Sec. 10 S1: the F14 constants fit, job 0's measured startup or one-time time does not."""
    r = R.run_of(1, int(run.split()[0]))
    assert float(R.est_cap(r)[1]) * 3600 / R.run_seconds(r) >= 1.1  # F14 with the measured speed: within the cap
    Copy(R, C, tmp_path, 0, J0, **kw)
    code, line, doc = check(K, tmp_path, 0, J0)
    below = doc["values"]["job1_projection"]["below_margin"]
    assert code == 1 and "cap margin below 1.1" in line and run in line and "(the user decides before job 1" in line
    assert any(x.startswith(run + " (") for x in below) and not any(x.startswith("1 adamw R0") for x in below)
    if others:
        assert all(x.split()[1] == others for x in below)
    p = doc["values"]["job1_projection"]["runs"][r["n"] - 1]
    assert p["margin"] < 1.1 and p["margin"] == pytest.approx(p["cap_gpu_h"] * 3600 / p["projected_s"])


def test_t5_job0_final_eval_error_exits_1(K, R, C, tmp_path, stand_ins):
    """Sec. 10 Q-A (c): a J0 run whose final evaluation failed stops before job 1 (the user decides)."""
    Copy(R, C, tmp_path, 0, J0, led={("klsoap", "J0"): dict(final_eval_error="OutOfMemoryError('CUDA out of memory')",
                                                            final_val_loss_full_fp32=None)})
    code, line, doc = check(K, tmp_path, 0, J0)
    rid = R.run_id(R.find_run(0, "klsoap", "J0"), J0)
    assert code == 1 and f"final evaluation failed: {rid}" in line and doc["values"]["job1_projection"][
        "below_margin"] == [] and doc["values"]["determinism_errors"] == []


def test_t5_job2(K, R, C, tmp_path, stand_ins, monkeypatch):
    Copy(R, C, tmp_path, 1, J1)
    assert check(K, tmp_path, 1, J1)[0] == 0
    Copy(R, C, tmp_path, 2, J2, J1, ck={("muon", "R5"): bump("norm.weight")})
    code, line, doc = check(K, tmp_path, 2, J1, J2)
    v = doc["values"]
    assert code == 1 and "muon R5-R0 difference" in line
    assert v["methods"]["muon"]["recorded"]["R4-R1"]["state"] == "pass"
    assert v["methods"]["muon"]["attribution"].startswith("R5-R0 difference: if R5 differs from R0")
    assert v["methods"]["soap"]["attribution"] is None and set(doc["inputs"]) == {f"j{J1}", f"j{J2}"}
    # Job 1 computed again must equal the committed verdict.
    (tmp_path / "out" / "p3c7_job2.json").unlink()
    path = tmp_path / "out" / "p3c7_verdict.json"
    d = json.loads(path.read_text())
    d["values"]["verdict"] = "NOT DETERMINED"
    path.write_text(json.dumps(d))
    code, err, _ = check(K, tmp_path, 2, J1, J2)
    assert code == 3 and "committed values differ" in err
    monkeypatch.setattr(K, "committed", lambda repo, p: False)
    code, err, _ = check(K, tmp_path, 2, J1, J2)
    assert code == 3 and "not committed" in err


def test_t5_job2_all_pass(K, R, C, tmp_path, stand_ins):
    Copy(R, C, tmp_path, 1, J1)
    assert check(K, tmp_path, 1, J1)[0] == 0
    Copy(R, C, tmp_path, 2, J2, J1)
    code, line, doc = check(K, tmp_path, 2, J1, J2)
    assert code == 0 and line == "P3-C7 job 2 (recorded only): R4 = R1, R4 = R0, R5 = R0 for all four methods"
    assert doc["values"]["job"]["cold_start"]["cold"] == ["1 adamw R4"]


@pytest.mark.parametrize("args", [["1", J1, J2], ["2", J1], ["0", "x"], ["1", J1, "--commit", "abc"]])
def test_t5_arguments(K, tmp_path, args):
    (tmp_path / "in").mkdir()
    with pytest.raises(SystemExit) as e:
        K.main(args + (["--commit", ANALYSIS] if "--commit" not in args else []) + ["--in-dir", str(tmp_path / "in"),
                                                                                    "--out-dir", str(tmp_path)])
    assert e.value.code == 3


def test_t5_cut_job_without_compare_exit_or_with_a_truncated_file(K, R, C, tmp_path, stand_ins):
    """Q9 (d): a job cut by Slurm leaves its comparisons not determined; its truncated files or a missing 'compare
    exit' line give no exit 3 (review of 4c56b3c)."""
    c = Copy(R, C, tmp_path, 1, J1, state="TIMEOUT", compare_exit=None,
             led={("klsoap", "R3"): dict(status="running", throughput=None)})
    rid = R.run_id(R.find_run(1, "klsoap", "R3"), J1)
    c.files[f"ckpt/{rid}/eval_curve.jsonl"] = b'{"kind": "point", "step": 388, "val/lo'
    c.files[f"ckpt/{rid}/grad_norms.npy"] = b"\x93NUMPY trunc"
    c.write()
    code, line, doc = check(K, tmp_path, 1, J1)
    assert code == 1 and line.startswith("P3-C7 check: NOT DETERMINED")
    reasons = doc["values"]["methods"]["klsoap"]["criteria"]["resume"]["not_determined"]
    assert any("eval_curve.jsonl not readable" in x for x in reasons)
    assert any("grad_norms.npy not readable" in x for x in reasons)


def test_t5_truncated_file_of_a_complete_run_is_no_verdict(K, R, C, tmp_path, stand_ins):
    c = Copy(R, C, tmp_path, 1, J1)
    rid = R.run_id(R.find_run(1, "klsoap", "R3"), J1)
    c.files[f"ckpt/{rid}/eval_curve.jsonl"] = b'{"kind": "point", "step": 388, "val/lo'
    c.write()
    code, err, _ = check(K, tmp_path, 1, J1)
    assert code == 3 and "not JSON lines" in err


FINAL_EVAL_ERROR = "RuntimeError('CUDA error: an illegal memory access was encountered')"
FAILED_FINAL = dict(final_eval_error=FINAL_EVAL_ERROR, final_val_loss_full_fp32=None)


def test_t5_final_eval_error_and_exit_code_recorded(K, R, C, tmp_path, stand_ins):
    """A failed final evaluation (status complete, null loss) measured no final loss: with all else equal the pair is
    not determined (sec. 10 Q-A (c); before sec. 10 this pair was a difference). A non-zero exit after the ledger write
    is recorded only (Q-B (a))."""
    Copy(R, C, tmp_path, 1, J1, led={("adamw", "R2"): FAILED_FINAL}, exits={("soap", "R1"): 1})
    code, line, doc = check(K, tmp_path, 1, J1)
    v = doc["values"]
    c = v["methods"]["adamw"]["criteria"]["diagnostics"]
    rid = R.run_id(R.find_run(1, "adamw", "R2"), J1)
    assert code == 1 and line.startswith("P3-C7 check: NOT DETERMINED") and c["state"] == "not determined"
    assert c["not_determined"] == [f"R2 ({rid}): the final evaluation failed, the final loss was not measured "
                                   f"(final_eval_error {FINAL_EVAL_ERROR})"]
    assert c["evidence"]["final"] == dict(run=None, reference=loss("adamw", 999), equal=None, compared=False,
                                          final_eval_error=dict(run=FINAL_EVAL_ERROR, reference=None))
    assert c["evidence"]["checkpoint"]["equal"] and v["not_determined"] == ["adamw diagnostics"]
    assert states(doc)["soap"] == dict(saves="pass", diagnostics="pass", resume="pass")
    row = next(x for x in v["runs"] if x["method"] == "soap" and x["tag"] == "R1")
    assert row["exit_note"].startswith("status complete, job-log exit lines [1]")


def test_t5_final_eval_failed_in_both_runs_is_not_determined(K, R, C, tmp_path, stand_ins):
    """Sec. 10 Q-A (c): null at both is not "equal" when both final evaluations failed (Q9 (e) applies to a null
    without final_eval_error only)."""
    Copy(R, C, tmp_path, 1, J1, led={("adamw", "R0"): FAILED_FINAL, ("adamw", "R2"): FAILED_FINAL})
    code, line, doc = check(K, tmp_path, 1, J1)
    c = doc["values"]["methods"]["adamw"]["criteria"]["diagnostics"]
    assert code == 1 and line.startswith("P3-C7 check: NOT DETERMINED") and c["state"] == "not determined"
    assert [x.split(" (")[0] for x in c["not_determined"]] == ["R2", "R0"]
    assert all("final_eval_error" in x for x in c["not_determined"])
    assert states(doc)["adamw"] == dict(saves="not determined", diagnostics="not determined", resume="pass")


@pytest.mark.parametrize("kw, where", [
    (dict(ck={("soap", "R2"): bump("blocks.0.w1.weight")}), "checkpoint"),
    (dict(points={("soap", "R2"): {184: 99.0}}), "points"),
    (dict(norms={("soap", "R2"): lambda g: np.where(np.arange(len(g)) == 99, np.nextafter(g, 9), g)}), "grad_norms")])
def test_t5_final_eval_failed_and_a_difference(K, R, C, tmp_path, stand_ins, kw, where):
    """Sec. 10 Q-A (c): a difference in what was compared stays a difference (a train.py finding)."""
    Copy(R, C, tmp_path, 1, J1, led={("soap", "R2"): FAILED_FINAL}, **kw)
    code, line, doc = check(K, tmp_path, 1, J1)
    c = doc["values"]["methods"]["soap"]["criteria"]["diagnostics"]
    assert code == 1 and line.startswith("P3-C7 check: DIFFERENCE") and c["state"] == "difference"
    assert c["first_difference"]["where"] == where and c["evidence"]["final"]["compared"] is False


@pytest.mark.parametrize("compare_exit, said", [
    ("compare exit 1", "no compare JSON (absent on Bridges-2; the job log says 'compare exit 1')"),
    (None, "no compare JSON (absent on Bridges-2; the job log has no 'compare exit' line)")])
def test_t5_compare_json_absent_names_the_compare_exit(K, R, C, tmp_path, stand_ins, compare_exit, said):
    """Sec. 10 N1."""
    Copy(R, C, tmp_path, 1, J1, absent=(f"compare_{J1}.json",), compare_exit=compare_exit)
    code, _, doc = check(K, tmp_path, 1, J1)
    assert code == 1 and all(c["not_determined"] == [said] for m in METHODS
                             for c in doc["values"]["methods"][m]["criteria"].values())
