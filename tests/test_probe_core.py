"""Spec 9-1 sec. 7, T1-T7 (CPU, tiny model): the per-probe state load, the native step against train.py, the micro-batch,
the probe data, the progress measurement, the curvature and the decay-off displacement (experiments/exp02_probe/
probe_core.py). The checkpoints are written by train.py itself; train.bin has the real number of sequences, so the pool
sits at its real positions."""
import copy
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch._dynamo
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import probe_9a_helpers as H  # noqa: E402

C, T = H.C, H.T
CPU = torch.device("cpu")
pytestmark = pytest.mark.skipif(not (H.REPO / "third_party" / "kl_opt.py").exists(),
                                reason="third_party/kl_opt.py missing: run python scripts/fetch_kl_opt.py")


@pytest.fixture(autouse=True)
def eager(monkeypatch):
    # kl_opt.py's @torch.compile cannot build on this Mac (tests/test_klsoap.py V3); static shapes as in the job.
    monkeypatch.setattr(torch._dynamo.config, "disable", True)
    monkeypatch.setattr(torch._dynamo.config, "automatic_dynamic_shapes", False)
    for name in H.SLURM_VARS:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(scope="session")
def data(tmp_path_factory):
    return H.shared(tmp_path_factory, "data", H.write_data)


@pytest.fixture(scope="session")
def runs(tmp_path_factory, data):
    return H.shared(tmp_path_factory, "runs", lambda out: H.make_runs(data, out))


def stream_of(data):
    return H.PoolStream(data)


def pool_batch(stream, b, i):
    return C.PoolView(stream, C.probe_span(b, i)).batch()


def state(runs, method, u=H.U["constant"], kind="nd"):
    st = C.State(H.ckpt(runs[(method, kind)], u), CPU)
    diffs, bad = st.v1()
    assert diffs == [] and bad == []
    return st


# ----------------------------------------------------------------------------- T1: the state load

@pytest.mark.parametrize("method", H.METHODS)
def test_t1_twenty_probes_leave_the_checkpoint_and_the_reference_unchanged(runs, data, method):
    """u = 10: for SOAP and KL-SOAP every probe step refreshes, replacing exp_avg, Q and exp_avg_sq (F6, F7)."""
    st = state(runs, method)
    saved, ref = copy.deepcopy(st.ckpt), copy.deepcopy(st.ref)
    stream = stream_of(data)
    refresh = []
    for i in range(20):
        step = C.probe(st, *pool_batch(stream, 8, i))
        assert step.v2 == [], (i, step.v2[:3])
        refresh.append(step.refresh)
    assert C.differences(st.ckpt, saved, "ckpt") == []
    assert C.differences(st.ref, ref, "ref") == []
    assert refresh == [method in ("soap", "klsoap")] * 20


@pytest.mark.parametrize("method", ["soap", "muon", "klsoap"])
def test_t1_non_tensor_entries_are_restored(runs, data, method):
    """state["step"] is a Python int (SOAP, KL-SOAP, Muon's aux Adam): the step moves it and the next load puts it back."""
    st = state(runs, method)
    steps = lambda: [s["step"] for s in st.opt.state_dict()["state"].values() if isinstance(s.get("step"), int)]
    before = steps()
    assert before
    C.probe(st, *pool_batch(stream_of(data), 8, 0))
    assert steps() == [x + 1 for x in before]
    st.load()
    assert steps() == before and st.v2() == []


def load_without_copy(self):
    self.model.load_state_dict(self.ckpt["model"])
    self.opt.load_state_dict(self.ckpt["optimizer"])
    for g, base in zip(self.opt.param_groups, self.base_lrs):
        g["lr"] = base * self.multiplier


def load_bound_to_reference(self):
    self.model.load_state_dict(self.ckpt["model"])
    self.opt.load_state_dict(self.ref if self.ref is not None else copy.deepcopy(self.ckpt["optimizer"]))
    for g, base in zip(self.opt.param_groups, self.base_lrs):
        g["lr"] = base * self.multiplier


def load_into_the_same_objects(self):
    """The form spec 9-1 sec. 10 M1 rejects: tensor values written back into the live tensors, ints left alone."""
    self.model.load_state_dict(self.ckpt["model"])
    if not self.opt.state:
        self.opt.load_state_dict(copy.deepcopy(self.ckpt["optimizer"]))
    else:
        def put(live, saved):
            if torch.is_tensor(live):
                live.copy_(saved)
            elif isinstance(live, dict):
                for k in live:
                    put(live[k], saved[k])
            elif isinstance(live, list):
                for a, b in zip(live, saved):
                    put(a, b)
        put(self.opt.state_dict()["state"], self.ckpt["optimizer"]["state"])
    for g, base in zip(self.opt.param_groups, self.base_lrs):
        g["lr"] = base * self.multiplier


# AdamW is left out of the last form: its step is a tensor, so writing the values back restores everything.
ALIASED = ([(m, load_without_copy, 0) for m in H.METHODS] + [(m, load_bound_to_reference, 0) for m in H.METHODS]
           + [(m, load_into_the_same_objects, 1) for m in ("soap", "muon", "klsoap")])


@pytest.mark.parametrize("method, load, first_failing", ALIASED)
def test_t1_v2_catches_an_aliased_load(runs, data, monkeypatch, method, load, first_failing):
    monkeypatch.setattr(C.State, "load", load)
    st = state(runs, method)
    stream = stream_of(data)
    v2 = [C.probe(st, *pool_batch(stream, 8, i)).v2 for i in range(3)]
    assert [bool(x) for x in v2[:first_failing + 1]] == [False] * first_failing + [True], v2


# ----------------------------------------------------------------------------- T2: one native step = one train.py update

@pytest.mark.parametrize("method", H.METHODS)
@pytest.mark.parametrize("phase", ["warmup", "constant", "decay", "clip"])
def test_t2_probe_equals_one_train_py_update(runs, data, tmp_path, method, phase):
    """Delta at the run's own next batch equals train.py --resume --max-steps u + 1 bit for bit (F4: the LR of update
    u + 1 with the run's S and K, not the saved LR of update u), and once with clipping firing."""
    kind = "clip" if phase == "clip" else "nd"
    u = H.U["constant" if phase == "clip" else phase]
    ck = H.ckpt(runs[(method, kind)], u)
    final_dir = H.train(data, tmp_path, method, f"t2{phase}", resume=ck, max_steps=u + 1,
                        clip=H.CLIP if phase == "clip" else None)
    final = torch.load(final_dir / "final.pt", map_location="cpu", weights_only=False)
    st = state(runs, method, u, kind)
    x, y = C.run_batch(stream_of(data), st.cursor, H.B_RUN)
    step = C.probe(st, x, y, keep_after=True)
    assert step.v2 == [] and final["step"] == u + 1
    assert all(torch.equal(a, final["model"][n]) for n, a in zip(st.names, step.after))
    assert st.multiplier == dict(warmup=0.75, constant=1.0, decay=0.64, clip=1.0)[phase]
    assert step.eta == [b * st.multiplier for b in st.base_lrs]
    assert step.fired is (phase == "clip")
    saved_lrs = [g["lr"] for g in st.ckpt["optimizer"]["param_groups"]]
    if phase in ("warmup", "decay"):
        assert saved_lrs != step.eta  # the LR of update u, which a probe must not keep


def test_t2_a_probe_b_other_than_the_run_b_takes_the_run_lr(runs, data):
    """F4: the LR of update u + 1 comes from the run's own B (its S and K), whatever the probe's B. In the decay at
    u = 16 the run's S = 20, K = 5 give 0.64; S and K of B = 16 (S = 10, K = 2) would give a negative value."""
    st = state(runs, "soap", H.U["decay"])
    n = st.n_params
    assert (st.S, st.K) == (20, 5) and T.horizon_steps(n, 16, H.SEQ_LEN, st.args.horizon_ot, 0.25) == (10, 2)
    assert T.lr_multiplier(17, H.WARMUP, 10, 2, 0.1) < 0
    for b in (8, 16, 64):
        step = C.probe(st, *pool_batch(stream_of(data), b, 0))
        assert step.eta == [base * 0.64 for base in st.base_lrs] and st.multiplier == 0.64


# ----------------------------------------------------------------------------- T3: micro-batch

def test_t3_batch_smaller_than_the_run_micro_batch(runs, data):
    st = state(runs, "adamw")
    assert C.micro_for(8, 16) == 8 and C.micro_for(16, 4) == 4 and C.micro_for(4096, 32) == 32
    with pytest.raises(C.DataError):
        C.micro_for(24, 16)
    x, y = pool_batch(stream_of(data), 8, 0)
    st.args.micro_batch = 8
    ref = C.probe(st, x, y)
    st.args.micro_batch = 16
    step = C.probe(st, x, y)
    assert step.micro == 8 and C.norms(step.delta)[0] > 0
    assert all(torch.equal(a, b) for a, b in zip(step.delta, ref.delta))


# ----------------------------------------------------------------------------- T4: the probe data

def test_t4_views_read_exactly_the_pool_ids(runs, data):
    stream = stream_of(data)
    view = C.PoolView(stream, C.probe_span(256, 3))
    ids = stream.order[C.P_END + C.probe_start(256) + 3 * 256 + np.arange(256)]
    assert np.array_equal(view.ids(np.arange(256)), ids)
    x, y = view.batch()
    x2, y2 = stream.s.gather(ids)
    assert torch.equal(x, x2) and torch.equal(y, y2)
    with pytest.raises(IndexError):
        view.ids([256])
    # the evaluation and the gradient read exactly those ids (T.evaluate itself reads file positions 0.., F13)
    st = state(runs, "adamw")
    e = C.PoolView(stream, C.block_span("E_eval", 16))
    stream.read.clear()
    C.evaluate(st.eval_model, e, 16, 4, CPU, "fp32")
    assert stream.read == list(stream.order[C.P_END + 8_192 + np.arange(16)])
    stream.read.clear()
    T.evaluate(st.eval_model, e, 16, 4, CPU, "fp32")
    assert stream.read == list(stream.order[C.P_END + 8_192 + np.arange(16)])
    stream.read.clear()
    T.evaluate(st.eval_model, stream, 16, 4, CPU, "fp32")
    assert stream.read == list(range(16))
    stream.read.clear()
    C.probe(st, *C.PoolView(stream, C.probe_span(8, 5)).batch())
    assert stream.read == list(stream.order[C.P_END + C.probe_start(8) + 40 + np.arange(8)])


def test_t4_blocks_do_not_overlap():
    blocks = sorted(C.BLOCKS.values())
    assert blocks[0][0] == 0 and all(a[0] + a[1] == b[0] for a, b in zip(blocks, blocks[1:]))
    assert blocks[-1][0] + blocks[-1][1] == C.ASSIGNED_END == 1_268_736
    assert [C.probe_start(b) for b in C.GRID] == [241_664, 242_688, 244_736, 252_928, 285_696, 351_232, 482_304,
                                                  744_448]
    spans = [(f"p{b}.{i}", C.probe_span(b, i)) for b in C.GRID for i in (0, 127)]
    spans += [(f"r{k}{h}", C.ref_span(k, 16_384, h)) for k in range(8) for h in (False, True)]
    spans += [("G1", C.g_spans(16_384)[0]), ("G2", C.g_spans(16_384)[1]), ("H", C.block_span("H", 4_096))]
    spans += [("E_sel", C.block_span("E_sel", 8_192)), ("E_eval", C.block_span("E_eval", 16_384))]
    assert C.role_overlaps(spans) == []
    assert max(s[1] + s[2] for _, s in spans) == C.ASSIGNED_END
    assert C.ref_span(7, 16_384, True)[1] + 8_192 == C.BLOCKS["probes"][0]
    assert C.role_overlaps([("sel", ("probes", 0, 8)), ("held", ("probes", 7, 8))]) != []
    for bad in (lambda: C.probe_span(32, 0), lambda: C.probe_span(8, 128), lambda: C.block_span("E_sel", 8_193),
                lambda: C.g_spans(16_386), lambda: C.ref_span(8, 16_384, False), lambda: C.ref_span(0, 16_386, False)):
        with pytest.raises(C.DataError):
            bad()


def test_t4_the_pool_is_disjoint_from_the_consumption_of_every_b_and_horizon():
    """F12: S x B <= P_END for every grid B at 1x and 8x (P measured, F11), and the tail holds the probes."""
    p = 33_460_992
    use = {(ot, b): T.horizon_steps(p, b, 1024, ot, 0.10)[0] * b for ot in (1, 8) for b in C.GRID}
    assert max(use.values()) == C.P_END == use[(8, 1024)] == use[(8, 2048)]
    assert 6_835_938 - C.P_END == 1_607_394 >= C.ASSIGNED_END
    order = np.random.default_rng(101).permutation(6_835_938)
    assert not np.intersect1d(order[:max(use.values())], order[C.P_END:]).size


def test_t4_the_amount_check_stops_a_job_that_would_run_out():
    C.check_pool(6_835_938, C.P_END, C.ASSIGNED_END)
    with pytest.raises(C.DataError, match="the pool has"):
        C.check_pool(C.P_END + C.ASSIGNED_END - 1, 1000, C.ASSIGNED_END)
    with pytest.raises(C.DataError, match="beyond the pool start"):
        C.check_pool(6_835_938, C.P_END + 1, 10)


# ----------------------------------------------------------------------------- T5: progress

def test_t5_a_of_zero_is_zero_and_the_means_average_to_t_evaluate(runs, data):
    st = state(runs, "soap")
    step = C.probe(st, *pool_batch(stream_of(data), 16, 0))
    e = C.PoolView(stream_of(data), C.block_span("E_sel", 16))
    base = {}
    for prec in ("bf16", "fp32"):
        C.restore(st)
        mean, means = C.evaluate(st.eval_model, e, 16, 4, CPU, prec)
        assert mean == T.evaluate(st.eval_model, e, 16, 4, CPU, prec)
        assert len(means) == 4 and math.isclose(mean, float(np.mean(means)), rel_tol=1e-12)
        base[prec] = mean
    # matrices first: a matrix target moves only its matrix, so the others must start at w (not at w' of a step)
    targets = [("qkv", st.matrix_index("qkv")), ("w1", st.matrix_index("w1")), ("whole", None)]
    C.probe(st, *pool_batch(stream_of(data), 16, 1))  # the parameters now sit at w' of that step
    out, _ = C.progress(st, step.delta, ["0", "1"], e, targets, ("bf16", "fp32"), base)
    for t, _ in targets:
        for prec in ("bf16", "fp32"):
            assert out[t][prec]["0"]["A"] == 0.0
            assert out[t][prec]["1"]["A"] != 0.0


def test_t5_a_matrix_probe_changes_only_its_matrix(runs, data):
    st = state(runs, "muon")
    step = C.probe(st, *pool_batch(stream_of(data), 8, 0))
    k = st.matrix_index("w2")
    C.restore(st)
    C.set_params(st, step.delta, 2.0, k)
    changed = [i for i, (p, w) in enumerate(zip(st.params, st.w)) if not torch.equal(p, w)]
    assert changed == [k] and st.names[k] == "blocks.3.w2.weight"
    C.restore(st, k)
    assert all(torch.equal(p, w) for p, w in zip(st.params, st.w))
    with pytest.raises(C.DataError):
        st.matrix_index("w3")


def test_t5_weights_and_state_stay_equal_after_many_evaluations(runs, data):
    st = state(runs, "klsoap")
    step = C.probe(st, *pool_batch(stream_of(data), 8, 0))
    after = copy.deepcopy(st.opt.state_dict())
    e = C.PoolView(stream_of(data), C.block_span("E_eval", 8))
    targets = [("whole", None), ("qkv", st.matrix_index("qkv"))]
    for _ in range(3):
        C.progress(st, step.delta, ["0.25", "1", "4", "16"], e, targets, ("bf16", "fp32"), dict(bf16=0.0, fp32=0.0))
    assert all(torch.equal(p, w) for p, w in zip(st.params, st.w))
    assert C.differences(st.opt.state_dict(), after, "optimizer") == []


# ----------------------------------------------------------------------------- T6: curvature

class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.randn(5, 3, dtype=torch.float64, generator=torch.Generator().manual_seed(0)))

    def forward(self, x, y):
        return F.cross_entropy(x @ self.w.T, y)


class Data:
    def __init__(self, x, y):
        self.x, self.y, self.n_seq = x, y, len(x)

    def gather(self, idx):
        return self.x[idx], self.y[idx]


def test_t6_hvp_against_an_explicit_hessian():
    g = torch.Generator().manual_seed(1)
    toy, data = Toy(), Data(torch.randn(10, 3, dtype=torch.float64, generator=g), torch.randint(0, 5, (10,),
                                                                                               generator=g))
    v = [torch.randn(5, 3, dtype=torch.float64, generator=g)]
    f = lambda flat: F.cross_entropy(data.x @ flat.view(5, 3).T, data.y)
    hess = torch.autograd.functional.hessian(f, toy.w.detach().flatten())
    want = float(v[0].flatten() @ hess @ v[0].flatten())
    for chunk in (1, 3, 10):
        got = C.hvp_quad(toy, [toy.w], data, v, chunk, CPU)
        assert math.isclose(got, want, rel_tol=1e-10), (chunk, got, want)
    assert math.isclose(C.fd_quad(toy, [toy.w], data, v, 3, CPU, 1e-4), want, rel_tol=1e-6)


def test_t6_hvp_on_a_tiny_gpt_in_math_attention(data, monkeypatch):
    from torch.nn.attention import SDPBackend
    import torch.nn.attention as A
    entered = []
    real = A.sdpa_kernel

    def recording(backends, *a, **kw):
        entered.append(backends)
        return real(backends, *a, **kw)
    monkeypatch.setattr(A, "sdpa_kernel", recording)
    torch.manual_seed(3)
    model = T.GPT(64, 16, 4, 2, 32, H.SEQ_LEN)
    params = list(model.parameters())
    view = C.PoolView(stream_of(data), C.block_span("H", 4))
    v = [torch.randn_like(p) * 0.1 for p in params]
    w = [p.detach().clone() for p in params]
    hvp = C.hvp_quad(model, params, view, v, 2, CPU)
    assert entered == [SDPBackend.MATH]
    fd = C.fd_quad(model, params, view, v, 2, CPU, 1e-2)
    assert entered == [SDPBackend.MATH] * 2
    assert abs(hvp - fd) <= 2e-2 * abs(hvp), (hvp, fd)
    assert math.isclose(C.hvp_quad(model, params, view, v, 4, CPU), hvp, rel_tol=1e-5)
    assert all(torch.equal(p, x) for p, x in zip(params, w))  # fd_quad puts the weights back


# ----------------------------------------------------------------------------- T7: wd_off

@pytest.mark.parametrize("method", H.METHODS)
def test_t7_wd_off_equals_a_second_step_without_decay(runs, data, monkeypatch, method):
    st = state(runs, method)
    x, y = pool_batch(stream_of(data), 16, 1)
    step = C.probe(st, x, y, wd_off=True)
    groups = st.groups_of_params()
    real = C.State.load

    def no_decay(self):
        real(self)
        for g in self.opt.param_groups:
            g["weight_decay"] = 0.0
    monkeypatch.setattr(C.State, "load", no_decay)
    nd = C.probe(st, x, y)
    decayed = 0
    for name, d0, d_nd, d, w, (lr, wd) in zip(st.names, step.delta0, nd.delta, step.delta, st.w, groups):
        tol = 8 * torch.finfo(torch.float32).eps * float(w.abs().max()) + 1e-5 * float(d_nd.abs().max())
        assert float((d0 - d_nd).abs().max()) <= tol, name
        if wd > 0 and lr * wd * float(w.abs().max()) > 10 * tol:
            assert not torch.allclose(d, d_nd, rtol=0, atol=tol), name
            decayed += 1
    assert decayed > 0


# ----------------------------------------------------------------------------- the step reads no p.grad afterwards; RNG

@pytest.mark.parametrize("method", H.METHODS)
def test_nothing_reads_p_grad_after_the_step(runs, data, method):
    """Muon rewrites p.grad in its step and clipping scales it in place (spec 9-1 sec. 4.2): filling p.grad with NaN
    right after opt.step() must change nothing the probe returns."""
    st = state(runs, method, kind="clip")
    x, y = pool_batch(stream_of(data), 16, 2)
    ref = C.probe(st, x, y, wd_off=True)
    real = st.opt.step

    def step_then_garbage():
        real()
        for p in st.params:
            if p.grad is not None:
                p.grad.fill_(float("nan"))
    st.opt.step = step_then_garbage
    got = C.probe(st, x, y, wd_off=True)
    assert got.pre_clip_norm == ref.pre_clip_norm and got.fired is ref.fired is True
    assert all(torch.equal(a, b) for a, b in zip(got.delta, ref.delta))
    assert all(torch.equal(a, b) for a, b in zip(got.delta0, ref.delta0))
    assert all(p.grad is None for p in st.params)


def test_every_load_restores_the_checkpoint_rng_state(runs, data):
    """Spec 9-1 sec. 13 Q2: T.set_rng_state(ckpt["rng"]) before every probe; the probe itself draws nothing."""
    st = state(runs, "adamw")
    saved = st.ckpt["rng"]
    torch.manual_seed(12345)
    np.random.seed(5)
    C.probe(st, *pool_batch(stream_of(data), 8, 0))
    assert torch.equal(torch.get_rng_state(), saved["torch"])
    assert C.differences(np.random.get_state(), saved["numpy"], "numpy") == []
