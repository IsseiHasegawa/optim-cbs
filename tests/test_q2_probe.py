"""Spec 14-7 part 1 sec. 7 (exp03 TODO12 Q2): the probe driver scripts/track3_cmp_q2_probe.py, items 1-8 and 12 on
the driver's side. CPU only, synthetic data: a small model of the copied GPT, small shards, saves written here. No GPU,
no network."""
import hashlib
import json
import math
import re
import struct
import subprocess
import sys
import textwrap
import types
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
import track3_cbs_estimators as E  # noqa: E402
import track3_cbs_probe as P  # noqa: E402
import track3_cmp_q2 as Q  # noqa: E402
import track3_cmp_q2_probe as D  # noqa: E402

F64 = torch.float64
SOURCE = "1ad7d1ff43a63476437a7a994165fd18069e3a72"
CODE, COMMON = "c" * 64, "d" * 64
VOCAB = 64
SMALL = dict(PROBE_SEQS=8, MB_SEQ=2, SEQ_LEN=16, N_MATRICES=6, TRAIN_SHARDS=6, RESERVED=2)
SHARD_TOKENS = 600_000  # one batch of 524,288 tokens per shard (track3_sweep_common.shard_plan)
REAL_SHARDS_USED = D.shards_used  # before any test replaces it


# ----------------------------------------------------------------------------- helpers

def tiny(seed=0):
    torch.manual_seed(seed)
    return D.GPT(vocab_size=VOCAB, num_layers=1, model_dim=128)


def tokens(n_seq, seq_len=16, seed=1):
    gen = torch.Generator().manual_seed(seed)
    buf = torch.randint(0, VOCAB, (n_seq * seq_len + 1,), generator=gen)
    return buf[:-1].to(torch.int32).view(n_seq, seq_len), buf[1:].view(n_seq, seq_len)


def section(text, first, last):
    """The lines from the one starting with first to the one starting with last, both kept, with their newlines."""
    lines = text.splitlines(keepends=True)
    a = next(i for i, x in enumerate(lines) if x.startswith(first))
    b = next(i for i in range(a, len(lines)) if lines[i].startswith(last))
    return "".join(lines[a:b + 1])


def git_show(commit, path):
    return subprocess.run(["git", "-C", str(REPO), "show", f"{commit}:{path}"], capture_output=True, text=True,
                          check=True).stdout


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def write_shard(path, n, seed):
    gen = torch.Generator().manual_seed(seed)
    toks = torch.randint(0, VOCAB, (n,), generator=gen).to(torch.int32).numpy().astype("<u2")
    header = struct.pack("<3i", 20240520, 1, n) + b"\0" * (256 * 4 - 12)
    path.write_bytes(header + toks.tobytes())


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("fineweb10B")
    for i in range(SMALL["TRAIN_SHARDS"]):
        write_shard(d / f"fineweb_train_{i + 1:06d}.bin", SHARD_TOKENS, seed=100 + i)
    (d / "fineweb_val_000000.bin").write_bytes(b"not read")
    return d


@pytest.fixture(autouse=True)
def no_block0_constant(monkeypatch):
    """Spec 14-7 part 2b sec. 10-2: block 0 of the small data is not the real one, so its constant is None here."""
    monkeypatch.setattr(D, "BLOCK0_SHA256", None)


@pytest.fixture
def small(monkeypatch):
    """The driver with the small model and probe on the CPU, not compiled; shards_used is the real one unless a test
    replaces it."""
    for k, v in SMALL.items():
        monkeypatch.setattr(D, k, v)
    monkeypatch.setattr(D, "device_of", lambda: torch.device("cpu"))
    monkeypatch.setattr(D, "build_model", lambda device: tiny(0))
    monkeypatch.setattr(D, "shards_used", lambda data_dir, batch, K: 1)


def payload_of(model, step, K, mu=0.95, **over):
    """A save as track3_sweep_common.Recorder.save writes it: AdamW's param groups (betas, no mu), then the matrices'
    optimizer, whose groups hold mu and the 6 matrices of the small model."""
    p = dict(step=step, model=model.state_dict(),
             optimizers=[dict(state={}, param_groups=[dict(lr=0.1, betas=(0.8, 0.95), params=[0]),
                                                      dict(lr=0.1, betas=(0.8, 0.95), params=[1, 2])]),
                         dict(state={}, param_groups=[dict(lr=0.02, mu=mu, params=list(range(6)))])],
             data_position=dict(shard=0, file="x", pos=0), config=dict(batch_tokens=524288, train_steps=K),
             batch_tokens=524288, train_steps=K, code_sha256=CODE, common_sha256=COMMON, torch="2.14.0",
             saved_at="2026-11-20T00:00:00-05:00")
    p.update(over)
    return p


def write_group(project, name, K=3250, steps=None, seeds=None, mu=None, method=None, beta="95", payloads=None,
                content_over=None, setting=None):
    """A group's content and its saves, as select or check-groups writes them."""
    g = Q.BY_NAME[name]
    steps = steps or ([250] if g.kind == "q2chk" else [-(-K * j // 8) for j in range(1, 9)])
    seeds = seeds or list(range(10, 10 + len(steps)))
    ck = Path(project) / "checkpoints" / f"run_{name}"
    ck.mkdir(parents=True, exist_ok=True)
    points = []
    for j, (s, seed) in enumerate(zip(steps, seeds), start=1):
        path = ck / f"step{s:06d}.pt"
        pl = (payloads or {}).get(j) or payload_of(tiny(seed), s, K, mu=Q.BETA_VALUE[g.beta])
        torch.save(pl, path)
        points.append(dict(j=j, s=s, path=str(path), sha256=D.sha256_file(path), bytes=path.stat().st_size))
    content = dict(spec="14-7 part 1", group=name, kind=g.kind, method=g.method, beta=g.beta,
                   beta_value=Q.BETA_VALUE[g.beta], mu=Q.MU_OF[g.beta], seed_of_name=g.seed, seed=g.seed,
                   setting=setting or ("rec" if g.kind == "q2chk" else "dang"), batch_tokens=524288, lr_mult=1.0,
                   run_id=f"run_{name}", job_id="23000001", K_run=K, points=points, code_file="x", code_sha256=CODE,
                   common_sha256=COMMON, selected_at="2026-11-20T00:00:00-05:00")
    content.update(content_over or {})
    sel = Q.places(project)["select"]
    sel.mkdir(parents=True, exist_ok=True)
    (sel / f"{name}.json").write_text(json.dumps(content, indent=1) + "\n")
    return content


def run_driver(capfd, project, data_dir, group, job="7001", skip=None, extra=()):
    argv = ["--group", group, "--data-dir", str(data_dir), *extra]
    if skip:
        argv += ["--skip-j", skip]
    env = dict(PROJECT=str(project), SLURM_JOB_ID=job, SLURM_CLUSTER_NAME="testcluster")
    code = D.main(argv, environ=env)
    out, err = capfd.readouterr()
    return code, out, err


def ledger(project, group, job="7001"):
    return json.loads((Q.places(project)["ledger"] / f"{group}_j{job}.json").read_text())


def log_text(project, group, job="7001"):
    return (Q.places(project)["logs"] / f"{group}_j{job}.log").read_text()


def screen_ok(text, group):
    """Every line of the screen is one of the three forms of sec. 3-7 (no other number than j and the seconds of a
    point, no path, no text of an exception)."""
    codes = "|".join(D.STOP_CODES)
    g = re.escape(group)
    forms = (rf"q2 {g} j[1-8] ok [0-9]+\.[0-9]", rf"q2 {g} stop: ({codes})", rf"q2 {g} end")
    return text.endswith("\n") and all(any(re.fullmatch(f, x) for f in forms) for x in text.splitlines())


# ----------------------------------------------------------------------------- 7-1: the copies

@pytest.mark.parametrize("copy", ["scripts/track3_cmp_w.py", "scripts/track3_cmp_h.py"])
def test_7_1_the_copied_lines_are_the_trainings_at_1ad7d1f(copy):
    src = git_show(SOURCE, copy)
    shard = section(src, "def _load_data_shard", "    return tokens")
    model = section(src, "class RMSNorm", '        return F.cross_entropy(logits.view(targets.numel(), -1), '
                                          'targets.view(-1), reduction="sum")')
    assert (sha(shard), sha(model)) == D.COPY_SHA256
    assert D.copied_sections((REPO / "scripts/track3_cmp_q2_probe.py").read_text()) == [shard, model]
    D.check_copies()


def test_7_1_a_changed_copy_stops_with_sha256(tmp_path, monkeypatch):
    text = (REPO / "scripts/track3_cmp_q2_probe.py").read_text().replace("model_dim: int):", "model_dim: int): ", 1)
    p = tmp_path / "x.py"
    p.write_text(text)
    with pytest.raises(D.Stop) as e:
        D.check_copies(p)
    assert e.value.code == "sha256"


def test_the_real_model_has_the_72_matrices_in_named_parameters_order():
    with torch.device("meta"):
        model = D.GPT(vocab_size=50304, num_layers=12, model_dim=768)
    names, params = D.matrices(model)
    kinds = ("attn.q", "attn.k", "attn.v", "attn.proj", "mlp.fc", "mlp.proj")
    assert names == [f"blocks.{i}.{k}.weight" for i in range(12) for k in kinds]
    assert [tuple(p.shape) for p in params[:6]] == [(768, 768)] * 4 + [(3072, 768), (768, 3072)]


# ----------------------------------------------------------------------------- 7-2: the halves

def groups_of(n, shapes, seed=3):
    gen = torch.Generator().manual_seed(seed)
    return [[torch.randn(s, generator=gen, dtype=F64) for s in shapes] for _ in range(n)]


def same_sums(a, b):
    def eq(x, y):
        return (x is None and y is None) or (x is not None and y is not None and torch.equal(x, y))
    return a.count == b.count and all(
        all(eq(x, y) for x, y in zip(getattr(a, k), getattr(b, k)))
        for k in ("shift", "S_row", "S_col", "sum_a", "sum_b", "Y", "sum_d"))


@pytest.mark.parametrize("shapes", [[(3, 5), (6, 4)], [(4, 40)]])
def test_7_2_the_whole_and_the_halves_are_feed_of_their_microbatches(shapes):
    R, mb = 8, 2
    mbs = groups_of(R, shapes)
    whole, first, second = (P.MuonHSums2(shapes, r, mb) for r in (R, R // 2, R // 2))
    n = D.feed_point(iter(mbs), [(whole, 0, R), (first, 0, R // 2), (second, R // 2, R)], mb)
    assert n == R
    ref = [P.MuonHSums2(shapes, r, mb) for r in (R, R // 2, R // 2)]
    P.feed(ref[0], iter(mbs), 1, mb)
    P.feed(ref[1], iter(mbs[:R // 2]), 1, mb)
    P.feed(ref[2], iter(mbs[R // 2:]), 1, mb)
    assert same_sums(whole, ref[0]) and same_sums(first, ref[1]) and same_sums(second, ref[2])


def test_7_2_a_sums_that_does_not_end_with_its_R_groups_is_an_error():
    shapes = [(3, 5)]
    s = P.MuonHSums2(shapes, 4, 2)
    with pytest.raises(ValueError):
        D.feed_point(iter(groups_of(2, shapes)), [(s, 0, 4)], 2)
    with pytest.raises(ValueError):
        D.feed_point(iter(groups_of(4, shapes)), [(P.MuonHSums2(shapes, 4, 2), 0, 4)], 4)  # b is not mb_seq


# ----------------------------------------------------------------------------- 7-3: the whole is run_probe's

def drop(est):
    return {k: v for k, v in est.items() if k not in ("muonh_up", "null_forms", "seconds", "first_call")}


def strip_s1(est):
    out = drop(est)
    out["s1"] = {f: {k: v for k, v in x.items() if k not in ("N_s1", "n", "m")} for f, x in est["s1"].items()}
    return out


def test_7_3_the_whole_equals_run_probe_on_the_same_input_with_and_without_the_halves(small):
    model = tiny(4)
    names, params = D.matrices(model)
    x, y = tokens(8, seed=5)
    data = dict(inputs=x, targets=y)
    beta, s = 0.95, 407
    with_halves = D.measure_point(model, D.LossSum(model), names, params, data, beta, s, True, P.ProbeTimer())
    without = D.measure_point(model, D.LossSum(model), names, params, data, beta, s, False, P.ProbeTimer())
    ref = P.run_probe(model, params, names, x, y, mb_seq=2, k=1, weights=params, beta=beta, K=s)
    assert strip_s1(with_halves["estimates"]["whole"]) == drop(ref)
    assert with_halves["estimates"]["whole"] == without["estimates"]["whole"]
    assert set(with_halves["estimates"]) == {"whole", "first_half", "second_half"}
    assert set(without["estimates"]) == {"whole"}
    for key, R in (("whole", 4), ("first_half", 2), ("second_half", 2)):
        assert with_halves["estimates"][key]["R"] == R and with_halves["estimates"][key]["b"] == 2
    # the halves are run_probe on their half of the sequences
    half = P.run_probe(model, params, names, x[4:], y[4:], mb_seq=2, k=1, weights=params, beta=beta, K=s)
    assert strip_s1(with_halves["estimates"]["second_half"]) == drop(half)
    assert all(p.grad is None for p in model.parameters())


def test_the_measure_halves_switch_and_the_24_points(monkeypatch):
    monkeypatch.setattr(D, "MEASURE_HALVES", False)
    assert [g.name for g in Q.GROUPS + Q.CHECK_GROUPS if D.halves_of(g)] == [
        "q2_muonh_95_s1", "q2_muonh_975_s1", "q2_muonh_929_s1"]
    monkeypatch.setattr(D, "MEASURE_HALVES", True)
    assert all(D.halves_of(g) for g in Q.GROUPS + Q.CHECK_GROUPS)


# ----------------------------------------------------------------------------- 7-4: muonh_up by hand

def test_7_4_muonh_up_by_hand_from_the_per_matrix_values(small):
    model = tiny(6)
    names, params = D.matrices(model)
    x, y = tokens(8, seed=7)
    out = D.measure_point(model, D.LossSum(model), names, params, dict(inputs=x, targets=y), 0.975, 813, False,
                          P.ProbeTimer())
    whole = out["estimates"]["whole"]
    w = [math.sqrt(sum(float(v) ** 2 for v in p.detach().double().reshape(-1))) for p in params]
    assert out["w_frob"] == pytest.approx(w, rel=1e-12)
    mats = whole["matrices"]
    N = sum(r * m["nu"] for r, m in zip(w, mats))
    D_ = sum(r * (m["D0"] - math.sqrt(max(m["ip_A"] * m["ip_B"], 0.0)) * m["wn"]) for r, m in zip(w, mats))
    kappa = ((1 - 0.975 ** 2) ** 2 + (1 - 0.975) ** 2 * 0.975 ** 4 * (1 - 0.975 ** (2 * 812)) / (1 - 0.975 ** 2)) \
        / (1 - 0.975 ** 814) ** 2
    assert whole["kappa_w"] == pytest.approx(kappa, rel=1e-12)
    up = whole["muonh_up"]
    assert up["N"] == pytest.approx(N, rel=1e-10) and up["D"] == pytest.approx(D_, rel=1e-10)
    assert up["n"] == pytest.approx(kappa * N ** 2, rel=1e-10)
    if D_ > 0 and not any(m["invalid"] for m in mats):
        assert up["m"] == pytest.approx(D_ ** 2, rel=1e-10)
        assert up["b_seq"] == pytest.approx(kappa * N ** 2 / D_ ** 2, rel=1e-10)
        assert up["b_tokens"] == pytest.approx(up["b_seq"] * 1024, rel=1e-12)
    # s1: n = N_s1^2, m = D^2
    for f, key in (("d0", "D0"), ("di", "Di")):
        d = sum(m[key] for m in mats)
        assert whole["s1"][f]["n"] == pytest.approx(sum(m["rho_row"] for m in mats) ** 2, rel=1e-10)
        assert whole["s1"][f]["m"] == (pytest.approx(d ** 2, rel=1e-10) if d > 0 else None)


def fake_mats(D0, invalid=False):
    return [dict(nu=1.0, D0=D0, ip_A=0.0, ip_B=0.0, wn=1.0, invalid=invalid)]


def test_7_4_no_B_when_m_is_none_or_a_matrix_is_invalid():
    up = D.muonh_up(fake_mats(-1.0), [2.0], 0.5)  # D <= 0: m None
    assert up["m"] is None and up["b_seq"] is None and up["b_tokens"] is None and up["note"]
    up = D.muonh_up(fake_mats(0.0), [2.0], 0.5)  # D = 0
    assert up["m"] is None and up["b_seq"] is None
    up = D.muonh_up(fake_mats(3.0, invalid=True), [2.0], 0.5)
    assert up["m"] == 36.0 and up["invalid"] and up["b_seq"] is None
    up = D.muonh_up(fake_mats(3.0), [2.0], 0.5)
    assert up["b_seq"] == pytest.approx(0.5 * 4.0 / 36.0) and up["b_tokens"] == pytest.approx(0.5 * 4.0 / 36.0 * 1024)
    # revision 1: a null B does not make the point invalid; only the shared code's mark does
    assert D.invalid_of(dict(whole=dict(invalid=False, invalid_reason=None, muonh_up=dict(b_seq=None, note="x")))) \
        == (False, None)
    assert D.invalid_of(dict(whole=dict(invalid=True, invalid_reason="r", muonh_up=dict(b_seq=1.0, note=None)))) \
        == (True, "r")
    assert D.invalid_of(dict(whole=dict(invalid=False, invalid_reason=None, muonh_up=dict(b_seq=1.0, note=None)))) \
        == (False, None)


def values(up=1.0, d0=1.0, di=1.0, forms=None):
    """The fields null_forms reads, with a B of each form (None: null)."""
    forms = forms or {}
    return dict(muonh_up=dict(b_seq=up), s1=dict(d0=dict(b_s1_seq=d0), di=dict(b_s1_seq=di)),
                muonh={f: dict(b_muonh_seq=forms.get(f, 1.0)) for f in ("up", "lo", "d0t0", "dit0")})


def test_3_5_null_forms_names_each_form_without_B():
    assert D.NULL_FORMS == ("muonh_up", "s1_d0", "s1_di", "muonh.up", "muonh.lo", "muonh.d0t0", "muonh.dit0")
    assert D.null_forms(values()) == []
    assert D.null_forms(values(up=None)) == ["muonh_up"]
    assert D.null_forms(values(d0=None)) == ["s1_d0"]
    assert D.null_forms(values(di=None)) == ["s1_di"]
    for f in ("up", "lo", "d0t0", "dit0"):
        assert D.null_forms(values(forms={f: None})) == [f"muonh.{f}"]
    assert D.null_forms(values(up=None, d0=None, di=None, forms=dict.fromkeys(("up", "lo", "d0t0", "dit0")))) == \
        list(D.NULL_FORMS)


# ----------------------------------------------------------------------------- 7-5: the lr multiplier

def set_hparams_of(copy):
    """set_hparams of the training copy at 1ad7d1f, run on one param group with initial_lr 1 (its lr is eta)."""
    src = git_show(SOURCE, copy)
    lines = src.splitlines(keepends=True)
    a = next(i for i, x in enumerate(lines) if x.lstrip().startswith("def set_hparams"))
    b = next(i for i in range(a + 1, len(lines)) if lines[i].strip() and
             len(lines[i]) - len(lines[i].lstrip()) <= len(lines[a]) - len(lines[a].lstrip()))
    code = textwrap.dedent("".join(lines[a:b]))

    def eta(step, K, cf):
        group = dict(initial_lr=1.0, cooldown_frac=cf, lr=None)
        ns = dict(train_steps=K, optimizers=[types.SimpleNamespace(param_groups=[group])],
                  hp=types.SimpleNamespace(cooldown_frac=cf))
        exec(code, ns)
        ns["set_hparams"](step)
        return group["lr"]
    return eta


@pytest.mark.parametrize("method,copy,setting,want_cf", [
    ("muonw", "scripts/track3_cmp_w.py", "dang", 0.7), ("muon1", "scripts/track3_cmp_w.py", "dang", 0.7),
    ("muonh", "scripts/track3_cmp_h.py", "dang", 1.0), ("muon2", "scripts/track3_cmp_h.py", "dang", 1.0),
    ("muonw", "scripts/track3_cmp_w.py", "rec", 0.7), ("muonh", "scripts/track3_cmp_h.py", "rec", 1.0)])
def test_7_5_the_lr_multiplier_is_set_hparams_eta(method, copy, setting, want_cf):
    content = dict(method=method, setting=setting, mu=None, lr_mult=1.0, batch_tokens=524288)
    cf = D.cooldown_frac(content)
    assert cf == want_cf
    eta = set_hparams_of(copy)
    for K in (3250, 2600, 4875):
        steps = sorted({-(-K * j // 8) for j in range(1, 8)} | {1, 250, K // 2, int(K * 0.3), int(K * 0.3) + 1, K - 1})
        for s in steps:
            assert D.lr_mult(s, K, cf) == eta(s, K, cf), (method, K, s)
        assert D.lr_mult(K, K, cf) == 0.0


def test_7_5_cooldown_frac_refused_settings_stop_with_check():
    with pytest.raises(D.Stop) as e:
        D.cooldown_frac(dict(method="muonw", setting="rec", mu=None, lr_mult=1.0, batch_tokens=131072))
    assert e.value.code == "check"


# ----------------------------------------------------------------------------- 7-6: the loss wrapper

def test_7_6_the_wrapper_returns_the_forwards_loss_and_keeps_its_sum(small):
    model = tiny(8)
    wrap = D.LossSum(model)
    x, y = tokens(8, seed=9)
    losses = [wrap(x[i:i + 2], y[i:i + 2]) for i in range(0, 8, 2)]
    plain = [model(x[i:i + 2], y[i:i + 2]) for i in range(0, 8, 2)]
    assert all(torch.equal(a, b) for a, b in zip(losses, plain))
    assert wrap.calls == 4
    assert wrap.total_value() == pytest.approx(sum(float(v.detach()) for v in plain), rel=1e-12)
    names, params = D.matrices(model)
    via_wrap = list(P.probe_grads(D.LossSum(model), params, x, y, 2, names=names))
    via_model = list(P.probe_grads(model, params, x, y, 2, names=names))
    assert all(torch.equal(a, b) for ga, gb in zip(via_wrap, via_model) for a, b in zip(ga, gb))
    wrap.reset()
    assert wrap.total_value() is None and wrap.calls == 0


# ----------------------------------------------------------------------------- 7-7, 7-8, 7-12: the driver end to end

def test_a_check_group_is_measured_and_recorded(small, capfd, tmp_path, data_dir):
    content = write_group(tmp_path, "q2chk_muonh")
    code, out, err = run_driver(capfd, tmp_path, data_dir, "q2chk_muonh")
    assert code == 0 and err == ""
    lines = out.splitlines()
    assert len(lines) == 2 and re.fullmatch(r"q2 q2chk_muonh j1 ok [0-9]+\.[0-9]", lines[0])
    assert lines[1] == "q2 q2chk_muonh end"
    led = ledger(tmp_path, "q2chk_muonh")
    assert led["status"] == "complete" and led["points_measured"] == 1 and led["points_dir"] == "q2chk_muonh"
    assert led["cluster"] == "testcluster" and led["driver_sha256"] == D.sha256_file(D.__file__)
    assert led["block"]["index"] == 0 and led["block"]["pos"] == 0 and led["first_reserved_index"] == 4
    rec = json.loads((Q.places(tmp_path)["points"] / "q2chk_muonh" / "j1.json").read_text())
    assert rec["s"] == 250 and rec["K_run"] == 3250 and rec["run_id"] == content["run_id"]
    assert rec["cooldown_frac"] == 1.0 and rec["lr_mult"] == pytest.approx(1 - 250 / 3250)
    assert set(rec["estimates"]) == {"whole", "first_half", "second_half"}
    whole = rec["estimates"]["whole"]
    for k in ("muonh_up", "muonh", "s1", "simple", "radial", "width", "invalid", "invalid_reason", "kappa_w",
              "kappa_stationary", "matrices"):
        assert k in whole
    assert set(whole["muonh"]) == {"up", "lo", "d0t0", "dit0"} and set(whole["s1"]) == {"d0", "di"}
    assert rec["probe"]["microbatches"] == 4 and rec["probe"]["loss_mean"] > 0
    assert rec["probe"]["block"]["sha256"] == led["block"]["sha256"]
    for k in ("load", "forward_backward", "copy_accumulate", "decomposition", "estimate", "total"):
        assert rec["seconds"][k] >= 0
    assert rec["save"]["keys_as_recorder_save"] is True and rec["save"]["mu"] == 0.95
    assert rec["first_call"] is True and rec["torch_version"] == torch.__version__
    assert "q2 driver q2chk_muonh" in log_text(tmp_path, "q2chk_muonh")


def stop_case(capfd, tmp_path, data_dir, group, code_want, job="7001", skip=None):
    code, out, err = run_driver(capfd, tmp_path, data_dir, group, job=job, skip=skip)
    assert code == 2, out
    assert out.splitlines()[-1] == f"q2 {group} stop: {code_want}"
    assert err == "" and screen_ok(out, group), out
    led = ledger(tmp_path, group, job)
    assert led["status"] == "stopped" and led["stop"]["code"] == code_want and led["stop"]["detail"]
    assert "Traceback" in log_text(tmp_path, group, job)
    return out, led


def test_7_7_the_save_sha256_differs(small, capfd, tmp_path, data_dir):
    write_group(tmp_path, "q2chk_muonw")
    p = Q.places(tmp_path)["select"] / "q2chk_muonw.json"
    c = json.loads(p.read_text())
    c["points"][0]["sha256"] = "0" * 64
    p.write_text(json.dumps(c))
    stop_case(capfd, tmp_path, data_dir, "q2chk_muonw", "sha256")


def test_7_7_block_0_against_its_constant(small, capfd, tmp_path, data_dir, monkeypatch):
    write_group(tmp_path, "q2chk_muonw")
    monkeypatch.setattr(D, "BLOCK0_SHA256", "0" * 64)
    stop_case(capfd, tmp_path, data_dir, "q2chk_muonw", "sha256")
    first = ledger(tmp_path, "q2chk_muonw")
    monkeypatch.setattr(D, "BLOCK0_SHA256", None)
    code, out, _ = run_driver(capfd, tmp_path, data_dir, "q2chk_muonw", job="7002")
    assert code == 0
    monkeypatch.setattr(D, "BLOCK0_SHA256", ledger(tmp_path, "q2chk_muonw", "7002")["block"]["sha256"])
    code, out, _ = run_driver(capfd, tmp_path, data_dir, "q2chk_muonw", job="7003")
    assert code == 0 and first["stop"]["code"] == "sha256"


def test_7_7_the_copies_differ(small, capfd, tmp_path, data_dir, monkeypatch):
    write_group(tmp_path, "q2chk_muonw")
    monkeypatch.setattr(D, "COPY_SHA256", ("0" * 64, "1" * 64))
    stop_case(capfd, tmp_path, data_dir, "q2chk_muonw", "sha256")


@pytest.mark.parametrize("what", ["step", "train_steps", "code_sha256", "common_sha256", "mu", "strict",
                                  "two_with_mu", "none_with_mu", "five_params", "seven_params", "mu_not_float",
                                  "second_group_mu"])
def test_7_7_the_save_against_the_group(small, capfd, tmp_path, data_dir, what):
    bad = payload_of(tiny(1), 250, 3250)
    adam, mat = (o["param_groups"] for o in bad["optimizers"])
    if what == "step":
        bad["step"] = 251
    elif what == "train_steps":
        bad["train_steps"] = 3251
    elif what in ("code_sha256", "common_sha256"):
        bad[what] = "e" * 64
    elif what == "mu":
        mat[0]["mu"] = 0.975
    elif what == "strict":
        bad["model"] = {k: v for k, v in bad["model"].items() if "mlp.fc" not in k}
    elif what == "two_with_mu":
        adam[1]["mu"] = 0.95
    elif what == "none_with_mu":
        del mat[0]["mu"]
    elif what == "five_params":
        mat[0]["params"] = list(range(5))
    elif what == "seven_params":
        mat.append(dict(lr=0.02, mu=0.95, params=[6]))
    elif what == "mu_not_float":
        mat[0]["mu"] = 1
    else:
        mat[:] = [dict(lr=0.02, mu=0.95, params=[0, 1, 2]), dict(lr=0.02, mu=0.975, params=[3, 4, 5])]
    write_group(tmp_path, "q2chk_muon1", payloads={1: bad})
    stop_case(capfd, tmp_path, data_dir, "q2chk_muon1", "check")


def test_the_matrices_optimizer_is_the_one_with_mu_wherever_it_is(small, capfd, tmp_path, data_dir):
    """The answer of 2026-11-18: the optimizer whose param groups hold mu, not optimizers[1]; its groups may be several
    if together they hold the matrices."""
    p = payload_of(tiny(1), 250, 3250)
    p["optimizers"].reverse()
    p["optimizers"][0]["param_groups"] = [dict(lr=0.02, mu=0.95, params=[0, 1, 2]),
                                          dict(lr=0.02, mu=0.95, params=[3, 4, 5])]
    assert D.matrix_optimizer(p) == (0, [0.95, 0.95], 6)
    write_group(tmp_path, "q2chk_muonw", payloads={1: p})
    code, out, _ = run_driver(capfd, tmp_path, data_dir, "q2chk_muonw")
    assert code == 0, out
    rec = json.loads((Q.places(tmp_path)["points"] / "q2chk_muonw" / "j1.json").read_text())
    assert rec["save"]["matrix_optimizer"] == 0 and rec["save"]["matrix_optimizer_params"] == 6
    assert rec["save"]["mu"] == 0.95
    assert D.matrix_optimizer(dict(optimizers=[dict(param_groups=[dict(params=[0])])])) is None
    assert D.matrix_optimizer(dict(optimizers="x")) is None


def test_7_7_no_selection_file_and_a_wrong_content(small, capfd, tmp_path, data_dir):
    stop_case(capfd, tmp_path, data_dir, "q2chk_muon2", "check")
    write_group(tmp_path, "q2chk_muon2", content_over=dict(beta_value=0.975))
    stop_case(capfd, tmp_path, data_dir, "q2chk_muon2", "check", job="7002")


def test_7_7_nan_in_the_weights(small, capfd, tmp_path, data_dir):
    m = tiny(2)
    with torch.no_grad():
        m.blocks[0].attn.q.weight[0, 0] = float("nan")
    write_group(tmp_path, "q2chk_muonw", payloads={1: payload_of(m, 250, 3250)})
    stop_case(capfd, tmp_path, data_dir, "q2chk_muonw", "nan")


def test_7_7_the_save_cannot_be_read(small, capfd, tmp_path, data_dir):
    write_group(tmp_path, "q2chk_muonw")
    c = json.loads((Q.places(tmp_path)["select"] / "q2chk_muonw.json").read_text())
    Path(c["points"][0]["path"]).unlink()
    stop_case(capfd, tmp_path, data_dir, "q2chk_muonw", "load")
    junk = Path(c["points"][0]["path"])
    junk.write_bytes(b"not a torch file")
    c["points"][0]["sha256"] = D.sha256_file(junk)
    (Q.places(tmp_path)["select"] / "q2chk_muonw.json").write_text(json.dumps(c))
    stop_case(capfd, tmp_path, data_dir, "q2chk_muonw", "load", job="7002")


def test_7_7_the_data_cannot_be_read(small, capfd, tmp_path, data_dir, monkeypatch):
    write_group(tmp_path, "q2chk_muonw")
    monkeypatch.setattr(D, "TRAIN_SHARDS", 7)
    stop_case(capfd, tmp_path, data_dir, "q2chk_muonw", "data")


def test_7_7_overlap_with_the_trainings_shards(small, capfd, tmp_path, data_dir, monkeypatch):
    monkeypatch.setattr(D, "shards_used", REAL_SHARDS_USED)
    write_group(tmp_path, "q2chk_muonw", K=5, steps=[5])
    out, led = stop_case(capfd, tmp_path, data_dir, "q2chk_muonw", "overlap")
    write_group(tmp_path, "q2chk_muon1", K=4, steps=[4])
    code, out, _ = run_driver(capfd, tmp_path, data_dir, "q2chk_muon1", job="7002")
    assert code == 0 and ledger(tmp_path, "q2chk_muon1", "7002")["shards_used"] == 4


def test_shards_used_is_the_trainings_shard_plan(data_dir):
    # one batch of 524,288 tokens per 600,000-token shard; K = 6 uses the six; K = 7 runs out (SystemExit -> data)
    assert [REAL_SHARDS_USED(data_dir, 524288, K) for K in (1, 4, 6)] == [1, 4, 6]
    with pytest.raises(D.Stop) as e:
        REAL_SHARDS_USED(data_dir, 524288, 7)
    assert e.value.code == "data"
    assert REAL_SHARDS_USED(data_dir, 131072, 8) == 2  # four batches of 131,072 per shard


@pytest.mark.parametrize("exc,code_want", [
    (torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB (GPU 0; 79.11 GiB total)"), "oom"),
    (RuntimeError("boom 12345 at /some/path/step000407.pt"), "other"),
    (P.ProbeError("the loss of microbatch 17 is nan"), "nan")])
def test_7_7_oom_other_and_probe_error(small, capfd, tmp_path, data_dir, monkeypatch, exc, code_want):
    write_group(tmp_path, "q2chk_muonw")

    def boom(*a, **k):
        raise exc
    monkeypatch.setattr(D, "measure_point", boom)
    out, led = stop_case(capfd, tmp_path, data_dir, "q2chk_muonw", code_want)
    assert str(exc) in log_text(tmp_path, "q2chk_muonw") and str(exc) in led["stop"]["detail"]


def test_7_7_choosing_again_gives_another_run(small, capfd, tmp_path, data_dir, monkeypatch):
    write_group(tmp_path, "q2_muonh_975_s1", steps=[407] * 8)
    monkeypatch.setattr(Q, "choose", lambda g, plan, runs: (None, dict(run_id="another"), "x"))
    out, led = stop_case(capfd, tmp_path, data_dir, "q2_muonh_975_s1", "check")
    assert "another" in led["stop"]["detail"] and "another" not in out
    monkeypatch.setattr(Q, "choose", lambda g, plan, runs: None)
    stop_case(capfd, tmp_path, data_dir, "q2_muonh_975_s1", "check", job="7002")


def test_7_7_a_wrong_group_job_or_project_shows_only_the_code(capfd, tmp_path):
    for argv, env in ((["--group", "q2_muonh_99_s1", "--data-dir", "/x"], dict(PROJECT=str(tmp_path),
                                                                              SLURM_JOB_ID="1")),
                      (["--group", "q2chk_muonw", "--data-dir", "/x"], dict(PROJECT=str(tmp_path))),
                      (["--group", "q2chk_muonw", "--data-dir", "/x"], dict(SLURM_JOB_ID="1")),
                      (["--group", "q2chk_muonw"], dict(PROJECT=str(tmp_path), SLURM_JOB_ID="1")),
                      (["--bogus", "3250"], dict(PROJECT=str(tmp_path), SLURM_JOB_ID="1"))):
        assert D.main(argv, environ=env) == 2
        out, err = capfd.readouterr()
        assert err == "" and out in ("q2 ? stop: check\n", "q2 q2chk_muonw stop: check\n")


def test_7_7_the_screen_of_a_real_process_has_no_traceback(tmp_path):
    """The driver as a process (no monkeypatch): no selection file, so it stops with check; the screen has one line."""
    env = dict(PATH="/usr/bin:/bin", PROJECT=str(tmp_path), SLURM_JOB_ID="7009", HOME=str(tmp_path))
    r = subprocess.run([sys.executable, str(REPO / "scripts/track3_cmp_q2_probe.py"), "--group", "q2chk_muonh",
                        "--data-dir", str(tmp_path / "nodata")], capture_output=True, text=True, env=env,
                       cwd=str(tmp_path), timeout=300)
    assert r.returncode == 2 and r.stdout == "q2 q2chk_muonh stop: check\n" and r.stderr == ""
    assert "Traceback" in (tmp_path / "q2" / "logs" / "q2chk_muonh_j7009.log").read_text()


def test_7_8_skip_j_records_an_invalid_point_without_measuring_it(small, capfd, tmp_path, data_dir, monkeypatch):
    write_group(tmp_path, "q2_muonw_975_s1")
    monkeypatch.setattr(Q, "choose", lambda g, plan, runs: (None, dict(run_id="run_q2_muonw_975_s1"), "x"))
    calls = []
    real = D.measure_point

    def counting(*a, **k):
        calls.append(a[6])  # s
        return real(*a, **k)
    monkeypatch.setattr(D, "measure_point", counting)
    code, out, err = run_driver(capfd, tmp_path, data_dir, "q2_muonw_975_s1", skip="3,5")
    assert code == 0 and err == ""
    lines = out.splitlines()
    assert [re.sub(r" ok [0-9.]+$", "", x) for x in lines[:8]] == [f"q2 q2_muonw_975_s1 j{j}" for j in range(1, 9)]
    assert lines[8] == "q2 q2_muonw_975_s1 end" and screen_ok(out, "q2_muonw_975_s1")
    steps = [-(-3250 * j // 8) for j in range(1, 9)]
    assert calls == [s for j, s in enumerate(steps, start=1) if j not in (3, 5)]
    d = Q.places(tmp_path)["points"] / "q2_muonw_975_s1"
    for j in range(1, 9):
        rec = json.loads((d / f"j{j}.json").read_text())
        assert rec["skipped"] is (j in (3, 5)) and rec["s"] == steps[j - 1]
        if j in (3, 5):
            assert rec["invalid"] is True and "estimates" not in rec and rec["null_forms"] is None
    led = ledger(tmp_path, "q2_muonw_975_s1")
    assert led["skip_j"] == [3, 5] and led["points_measured"] == 8 and led["points_invalid"] >= 2
    assert led["measure_halves"] is True
    for bad in ("9", "0", "3;4", "a"):
        stop_case(capfd, tmp_path, data_dir, "q2_muonw_975_s1", "check", job=f"80{len(bad)}{ord(bad[0])}", skip=bad)


def test_7_12_records_are_made_exclusively_and_a_measurement_again_goes_to_r_n(small, capfd, tmp_path, data_dir):
    write_group(tmp_path, "q2chk_muonh")
    assert run_driver(capfd, tmp_path, data_dir, "q2chk_muonh", job="7001")[0] == 0
    pts = Q.places(tmp_path)["points"]
    first = (pts / "q2chk_muonh" / "j1.json").read_bytes()
    led1 = (Q.places(tmp_path)["ledger"] / "q2chk_muonh_j7001.json").read_bytes()
    assert run_driver(capfd, tmp_path, data_dir, "q2chk_muonh", job="7002")[0] == 0
    assert run_driver(capfd, tmp_path, data_dir, "q2chk_muonh", job="7003")[0] == 0
    assert (pts / "q2chk_muonh" / "j1.json").read_bytes() == first
    assert (pts / "q2chk_muonh_r1" / "j1.json").is_file() and (pts / "q2chk_muonh_r2" / "j1.json").is_file()
    assert ledger(tmp_path, "q2chk_muonh", "7002")["points_dir"] == "q2chk_muonh_r1"
    # the same job id again: refused, nothing replaced
    code, out, _ = run_driver(capfd, tmp_path, data_dir, "q2chk_muonh", job="7001")
    assert code == 2 and out == "q2 q2chk_muonh stop: check\n"
    assert (Q.places(tmp_path)["ledger"] / "q2chk_muonh_j7001.json").read_bytes() == led1
    assert not (pts / "q2chk_muonh_r3").exists()
    with pytest.raises(FileExistsError):
        D.write_ledger(pts / "q2chk_muonh" / "j1.json", dict(x=1), create=True)


def test_3_5_a_muonw_point_without_muonh_up_but_with_s1_d0_is_not_invalid(small, capfd, tmp_path, data_dir,
                                                                           monkeypatch):
    """Revision 1 (must-fix 1): muonh_up null and s1_d0 with a value: invalid false, null_forms only muonh_up, in the
    point's record and in each probe's values; the screen and the group as for any point."""
    write_group(tmp_path, "q2chk_muonw")
    real = D.MC.composite_R
    monkeypatch.setattr(D.MC, "composite_R",
                        lambda mats, w, k: dict(real(mats, w, k), D=-1.0, m=None, note="signal <= 0: D = -1.0"))
    code, out, _ = run_driver(capfd, tmp_path, data_dir, "q2chk_muonw")
    assert code == 0 and re.fullmatch(r"q2 q2chk_muonw j1 ok [0-9]+\.[0-9]\nq2 q2chk_muonw end\n", out)
    rec = json.loads((Q.places(tmp_path)["points"] / "q2chk_muonw" / "j1.json").read_text())
    assert rec["method"] == "muonw" and rec["invalid"] is False and rec["invalid_reason"] is None
    assert rec["null_forms"] == ["muonh_up"] and rec["estimates"]["whole"]["null_forms"] == ["muonh_up"]
    for key in ("whole", "first_half", "second_half"):
        est = rec["estimates"][key]
        b = dict(muonh_up=est["muonh_up"]["b_seq"], s1_d0=est["s1"]["d0"]["b_s1_seq"],
                 s1_di=est["s1"]["di"]["b_s1_seq"],
                 **{f"muonh.{f}": est["muonh"][f]["b_muonh_seq"] for f in ("up", "lo", "d0t0", "dit0")})
        # each probe lists its own null forms (the halves of this small probe have R = 2)
        assert est["null_forms"] == [f for f in D.NULL_FORMS if b[f] is None] and "muonh_up" in est["null_forms"]
        assert b["s1_d0"] is not None and est["invalid"] is False
    assert ledger(tmp_path, "q2chk_muonw")["points_invalid"] == 0


def test_3_5_a_point_the_shared_code_marks_invalid_is_invalid(small, capfd, tmp_path, data_dir, monkeypatch):
    write_group(tmp_path, "q2chk_muon1")
    real = D.P.composite2
    reason = "eigenvalue ratio below -1e-10: blocks.0.attn.q.weight"
    monkeypatch.setattr(D.P, "composite2", lambda *a: dict(real(*a), invalid=True, invalid_reason=reason))
    code, out, _ = run_driver(capfd, tmp_path, data_dir, "q2chk_muon1")
    assert code == 0 and out.splitlines()[-1] == "q2 q2chk_muon1 end"
    rec = json.loads((Q.places(tmp_path)["points"] / "q2chk_muon1" / "j1.json").read_text())
    assert rec["invalid"] is True and rec["invalid_reason"] == reason
    assert rec["null_forms"] == rec["estimates"]["whole"]["null_forms"]
    assert ledger(tmp_path, "q2chk_muon1")["points_invalid"] == 1


def test_the_screen_of_a_complete_group_and_its_invalid_points(small, capfd, tmp_path, data_dir, monkeypatch):
    """An invalid point is shown as ok and recorded as invalid; the group goes on (sec. 3-5)."""
    write_group(tmp_path, "q2chk_muonw")
    monkeypatch.setattr(D, "invalid_of", lambda est: (True, "a reason"))
    code, out, _ = run_driver(capfd, tmp_path, data_dir, "q2chk_muonw")
    assert code == 0 and re.fullmatch(r"q2 q2chk_muonw j1 ok [0-9]+\.[0-9]\nq2 q2chk_muonw end\n", out)
    rec = json.loads((Q.places(tmp_path)["points"] / "q2chk_muonw" / "j1.json").read_text())
    assert rec["invalid"] is True and rec["invalid_reason"] == "a reason"
