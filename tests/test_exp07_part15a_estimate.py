"""exp07 part 15a (the request of 2026-12-26, sec. 7.1, item 2): todo5_estimate, the estimator F16 (todo5 図Bの推定 3's
CPU tests) and the first check's comparison. CPU only, compile off, seq_len 64, N = 16 probe sequences in microbatches
of 1 (the smallest N at which both B = 64 and B = 128 tokens make 8 blocks). The small runs, their data and the probe
file are made here in part 4a's way (its helpers copied, not imported). Tests that run a whole estimate are SLOW.
"""
import json
import math
import re
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp07_full_float32 import (exp07_full_float32_module, exp07_full_float32_test,  # noqa: E402,F401
                               exp07_process_state_module, exp07_process_state_test)
from test_exp07_part15a_world import C, F16, FE, I5, INF, SLOW, T  # noqa: E402

FP = F16.FP
CPU = torch.device("cpu")
SEQ, VCS = 64, 2
N_PROBE = 16
VAL_FILE_TOKENS = 8 * VCS * SEQ + 2 + 30
RESERVED = "fineweb_train_000018.bin"
ROW_LINE = re.compile(r"^[0-9]+/[0-9]+ [A-Za-z0-9_]+ step [0-9]+ (estimated|skipped_done|nonfinite_weights|failed) "
                      r"([0-9]+\.[0-9]{3}|-)s max_gpu_memory_allocated_bytes ([0-9]+|-)$")
NO_DECIMAL = re.compile(r"\d\.\d|e[-+]\d")


# ----------------------------------------------------------------------------- part 4a's helpers (copied)

def write_shard(path, toks):
    header = np.zeros(256, dtype=np.int32)
    header[0], header[1], header[2] = 20240520, 1, len(toks)
    with open(path, "wb") as f:
        f.write(header.tobytes())
        f.write(np.asarray(toks, dtype=np.uint16).tobytes())


def reserved_files(root, n_tokens, *, seed=5):
    d = root / "reserved"
    d.mkdir(parents=True, exist_ok=True)
    toks = np.random.default_rng(seed).integers(0, T.VOCAB_SIZE, size=n_tokens)
    write_shard(d / RESERVED, toks)
    js = root / "reserved_files.json"
    js.write_text(json.dumps({"train_files": ["fineweb_train_000001.bin", "fineweb_train_000002.bin"], "reserved": [
        {"name": RESERVED, "sha256": C.sha256_file(d / RESERVED)},
        {"name": "fineweb_train_000019.bin", "sha256": "0" * 64}]}))
    return SimpleNamespace(dir=d, json=js, path=d / RESERVED)


def make_data(root, sizes, *, seed=0):
    data = root / "train"
    data.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    for i, n in enumerate(sizes, start=1):
        write_shard(data / f"fineweb_train_{i:06d}.bin", rng.integers(0, T.VOCAB_SIZE, size=n))
    write_shard(data / "fineweb_val_000000.bin", rng.integers(0, T.VOCAB_SIZE, size=VAL_FILE_TOKENS))
    res = reserved_files(root, 64 * 40 + 9)
    spec = json.loads(res.json.read_text())
    spec["train_files"] = [f"fineweb_train_{i:06d}.bin" for i in range(1, len(sizes) + 1)]
    res.json.write_text(json.dumps(spec))
    return SimpleNamespace(dir=data, json=res.json, reserved=res)


def run_spec(rid, data, **kw):
    run = dict(run_id=rid, polar="ns5", mu=0.95, batch_tokens=4 * SEQ, lr_ref=0.018, aux_mult=1.0, warmup_steps=0,
               seed=1, microbatch_seqs=1, max_steps=3, data_dir=str(data.dir), reserved_files=str(data.json),
               ewa_taus=[0.9], ewa_radius=["keep"], val_subset_m=8, val_microbatch_seqs=1, val_grid="ends",
               target_loss=None, fine_margin=None, fine_from_start=False, stop_at_target=False, stop_versions=None,
               ckpt_grid=4)
    run.update(kw)
    return T.validate_run(run, SEQ, VCS)


def train(runs, out):
    old = T.GRID_T0
    T.GRID_T0 = 64
    try:
        res = T.run_all(runs, out, device=CPU, compile_on=False, process=dict(test=True), code="",
                        on_nonfinite="stop_process", resume_every="none", seq_len=SEQ, val_class_seqs=VCS,
                        restore_check="always")
    finally:
        T.GRID_T0 = old
    assert res.exit_code == 0 and all(r["status"] == "complete" for r in res), res
    return res


def drop_pt(root):
    for f in list(Path(root).rglob("*.pt")) + list(Path(root).rglob("*.pt.tmp")):
        if f.is_file():
            f.unlink()


def keys_of(x, out=None):
    out = set() if out is None else out
    if isinstance(x, dict):
        for k, v in x.items():
            out.add(k)
            keys_of(v, out)
    elif isinstance(x, (list, tuple)):
        for v in x:
            keys_of(v, out)
    return out


def numbers_of(x, out=None):
    out = [] if out is None else out
    if isinstance(x, torch.Tensor):
        out.extend(x.flatten().tolist())
    elif isinstance(x, dict):
        for v in x.values():
            numbers_of(v, out)
    elif isinstance(x, (list, tuple)):
        for v in x:
            numbers_of(v, out)
    elif isinstance(x, float):
        out.append(x)
    return out


# ----------------------------------------------------------------------------- bit equality

def same(a, b, path="."):
    """a and b bit for bit: the same nested structure (key order included), tensors of the same dtype, shape and bits,
    numbers equal with the same type (nan equal to nan)."""
    assert type(a) is type(b), (path, type(a), type(b))
    if isinstance(a, torch.Tensor):
        assert a.dtype == b.dtype and a.shape == b.shape, path
        if a.is_floating_point():
            iv = {torch.float32: torch.int32, torch.float64: torch.int64, torch.float16: torch.int16,
                  torch.bfloat16: torch.int16}[a.dtype]
            assert torch.equal(a.contiguous().view(iv), b.contiguous().view(iv)), path
        else:
            assert torch.equal(a, b), path
    elif isinstance(a, dict):
        assert list(a) == list(b), path
        for k in a:
            same(a[k], b[k], f"{path}/{k}")
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            same(x, y, f"{path}/{i}")
    elif isinstance(a, float):
        assert a == b or (math.isnan(a) and math.isnan(b)), path
        assert math.copysign(1.0, a) == math.copysign(1.0, b), path
    else:
        assert a == b, path


# ----------------------------------------------------------------------------- the runs and the plan

RUNS = (dict(run_id="run_l3_b128", line=3, batch=128, seed=2, role="required", polar="ns5", mu=0.95),
        dict(run_id="run_l1_b64", line=1, batch=64, seed=2, role="required", polar="svd", mu=0.0),
        dict(run_id="run_l2_b64", line=2, batch=64, seed=2, role="appendix", polar="ns5", mu=0.0))


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """Lines 3, 1 and 2 at 2 steps each (line 3 at B = 128 tokens, lines 1 and 2 at 64): checkpoints at steps 1 and 2,
    under <root>/todo4/<run_id>/ with a mirror_log.jsonl (ok, the index's SHA-256) as the supervisor writes it."""
    root = tmp_path_factory.mktemp("f16")
    data = make_data(root, [800, 800])
    todo4 = root / "todo4"
    for batch in (128, 64):  # one batch per training process
        train([run_spec(r["run_id"], data, polar=r["polar"], mu=r["mu"], batch_tokens=batch, max_steps=2, seed=2)
               for r in RUNS if r["batch"] == batch], todo4)
    for r in RUNS:
        rd = todo4 / r["run_id"]
        rows = C.read_jsonl(rd / "ckpt_index.jsonl")
        with open(rd / "mirror_log.jsonl", "w") as f:
            for row in rows:
                f.write(json.dumps(dict(file=row["file"], step=row["step"], size=row["size"], sha256=row["sha256"],
                                        seconds=0.0, result="ok")) + "\n")
    probe = root / "probe_seqs_16.json"
    probe.write_text(FP.record_text(FP.make_record(data.reserved.dir, data.json, n=N_PROBE, seq_len=SEQ)))
    plan = I5.estimate_plan(root, [dict(r) for r in RUNS], root / "est")
    assert plan["consult"] == [] and plan["excluded"] == []
    rows = {(r["run_id"], r["step"]): r for r in plan["rows"]}
    yield SimpleNamespace(root=root, data=data, probe=probe, plan=plan, rows=rows)
    drop_pt(root)


def row(w, rid, step, **kw):
    r = dict(w.rows[(rid, step)])
    r.update(kw)
    return r


def write_plan(path, rows):
    C.write_checked(path, C.json_text(dict(format=I5.PLAN_FORMAT, rows=rows)))
    return path


def argv(w, plan, record):
    return ["estimate", "--plan", str(plan), "--probe-seqs", str(w.probe), "--reserved-dir", str(w.data.reserved.dir),
            "--reserved-json", str(w.data.json), "--probe-mbs", "8", "--record", str(record)]


def f16(w, plan, record, monkeypatch):
    """F16's command line at the tests' sizes (b_mb 1 through MBS_CHOICES, as part 4a's test 8 does)."""
    monkeypatch.setattr(FE, "MBS_CHOICES", (1, 8, 32))
    a = argv(w, plan, record)
    a[a.index("--probe-mbs") + 1] = "1"
    return F16.main(a, n=N_PROBE, seq_len=SEQ, compile_on=False, device=CPU)


def files(prefix):
    return sorted(p.name for p in prefix.parent.glob(prefix.name + ".*"))


def nan_ckpt(w, rid, step, path):
    """A copy of a checkpoint with a nan in one matrix and two +inf in another (the meta unchanged)."""
    ck = torch.load(w.rows[(rid, step)]["ckpt"], map_location="cpu", weights_only=True)
    names = [n for n, p in ck["params"].items() if p.ndim == 2]
    ck["params"][names[0]][0, 0] = math.nan
    ck["params"][names[1]][1, :2] = math.inf
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ck, path)
    return path, {names[0]: 1, names[1]: 2}


# ----------------------------------------------------------------------------- the whole estimate

@SLOW
def test_one_process_is_bit_equal_to_a_fresh_run_at_every_point(runs, tmp_path, monkeypatch, capsys):
    """Line 3, line 1, line 2 (another batch), line 3's other checkpoint twice in a row, then a row whose ckpt_sha256
    is not its file's: five estimates, the sixth row stops the process with nothing written. Each estimate is
    figb_estimate.run()'s, called afresh, bit for bit; the next process estimates none of the five again."""
    w = runs
    L3, L1, L2 = (r["run_id"] for r in RUNS)
    est = w.root / "est"
    shutil.rmtree(est, ignore_errors=True)
    r4 = row(w, L3, 2)
    r5 = row(w, L3, 2, out_prefix=r4["out_prefix"] + "_again")
    bad = row(w, L2, 1, ckpt_sha256="0" * 64)
    rows = [row(w, L3, 1), row(w, L1, 2), row(w, L2, 2), r4, r5, bad]
    plan = write_plan(tmp_path / "plan.json", rows)
    # leftovers of an interrupted estimate at the first row (no .sha256.json): replaced
    p1 = Path(rows[0]["out_prefix"])
    p1.parent.mkdir(parents=True)
    for ext in (".pt", ".json", ".pt.tmp", ".json.tmp"):
        p1.with_name(p1.name + ext).write_bytes(b"left over")

    captured, loads = [], []
    real_comp, real_load = FE.composites, FE.load_ckpt

    def spy_comp(materials):
        out = real_comp(materials)
        captured.append((materials, out))
        return out

    def spy_load(path):
        loads.append(Path(path).name)
        return real_load(path)
    monkeypatch.setattr(FE, "composites", spy_comp)
    monkeypatch.setattr(FE, "load_ckpt", spy_load)
    record = tmp_path / "process1.json"
    assert f16(w, plan, record, monkeypatch) == 1
    cap = capsys.readouterr()
    lines = cap.out.strip().splitlines()
    assert len(lines) == 6 and all(ROW_LINE.match(x) for x in lines), lines
    assert [x.split()[4] for x in lines] == ["estimated"] * 5 + ["failed"]
    assert [x.split()[0] for x in lines] == [f"{i}/6" for i in range(1, 7)]
    assert cap.err == "failed: see process1.json\n"
    rec = json.loads(record.read_text())
    assert rec["format"] == F16.RECORD_FORMAT and rec["status"] == "failed" and rec["n_rows"] == 6
    assert [r["status"] for r in rec["rows"]] == ["estimated"] * 5 + ["failed"]
    assert rec["counts"] == dict(estimated=5, skipped_done=0, nonfinite_weights=0, failed=1)
    assert rec["exception_type"] == "ValueError" and rec["exception_text"] == (
        f"{L2} step 1: step0000001.pt's SHA-256 is not the plan's ckpt_sha256; nothing estimated")
    assert rec["exception_where"] and rec["plan_sha256"] == C.sha256_file(plan) and rec["prep_seconds"] > 0
    assert loads == ["step0000001.pt", "step0000002.pt", "step0000002.pt", "step0000002.pt", "step0000002.pt"]
    assert not Path(bad["out_prefix"]).parent.exists() or files(Path(bad["out_prefix"])) == []
    assert len(captured) == 5
    jsons = []
    for i, r in enumerate(rows[:5]):
        prefix = Path(r["out_prefix"])
        assert files(prefix) == sorted(prefix.name + e for e in (".json", ".pt", ".sha256.json"))
        shas = json.loads(prefix.with_name(prefix.name + ".sha256.json").read_text())
        assert shas == {prefix.name + e: C.sha256_file(prefix.with_name(prefix.name + e)) for e in (".pt", ".json")}
        materials, comps = captured[i]
        same(torch.load(prefix.with_name(prefix.name + ".pt"), map_location="cpu", weights_only=True), materials)
        js = json.loads(prefix.with_name(prefix.name + ".json").read_text())
        assert js["composites"] == json.loads(C.json_text(FE.jsonable(comps)))
        pt = js["point"]
        assert (pt["run_id"], pt["step"], pt["tokens"], pt["ckpt_sha256"]) == (r["run_id"], r["step"], r["tokens"],
                                                                              r["ckpt_sha256"])
        assert (pt["index_in_process"], pt["model_reused"], pt["role"], pt["kinds"]) == (i + 1, i > 0, r["role"],
                                                                                          r["kinds"])
        assert pt["plan_sha256"] == rec["plan_sha256"] and pt["probe_mbs"] == 1
        assert pt["code"]["todo5_estimate_sha256"] == C.sha256_file(F16.HERE / "todo5_estimate.py")
        assert pt["val_raw"] == FE.val_losses(r["val_jsonl"], r["step"])
        assert set(pt["seconds"]) <= set(FE.STAGES) and "first_microbatch" in pt["seconds"]
        jsons.append(js)
    same(captured[3], captured[4])  # the same checkpoint twice in a row

    # fresh figb_estimate.run() at each point: lines 3, 1 and 2 directly, line 3's step 2 through estimate_command
    for i in range(3):
        r = rows[i]
        m, c, _ = FE.run(r["ckpt"], w.probe, w.data.reserved.dir, w.data.json, b_mb=1, device=CPU, compile_on=False,
                         n=N_PROBE, seq_len=SEQ)
        same(captured[i][0], m)
        same(captured[i][1], c)
        del m, c
    fresh = []
    real_run = FE.run

    def spy_run(*a, **k):
        fresh.append(real_run(*a, **k))
        return fresh[-1]
    monkeypatch.setattr(FE, "run", spy_run)
    ref = tmp_path / "ref" / "point"
    ref.parent.mkdir()
    args = SimpleNamespace(ckpt=r4["ckpt"], probe_seqs=str(w.probe), reserved_dir=str(w.data.reserved.dir),
                           reserved_json=str(w.data.json), probe_mbs=1, out=str(ref), val_jsonl=r4["val_jsonl"])
    assert FE.estimate_command(args, n=N_PROBE, seq_len=SEQ, compile_on=False, device=CPU) == 0
    capsys.readouterr()
    assert len(fresh) == 1
    for i in (3, 4):
        same(captured[i][0], fresh[0][0])
        same(captured[i][1], fresh[0][1])
    ref_js = json.loads(ref.with_name("point.json").read_text())
    assert jsons[3]["composites"] == ref_js["composites"] == jsons[4]["composites"]
    added = {"role", "kinds", "plan_sha256", "index_in_process", "model_reused"}
    assert [k for k in jsons[3]["point"] if k not in added] == list(ref_js["point"])
    assert set(jsons[3]["point"]) - set(ref_js["point"]) == added
    assert set(jsons[3]["point"]["code"]) == set(ref_js["point"]["code"]) | {"todo5_estimate_sha256"}

    # no value in the process record or the exception text (part 4a's test 8's way, and exactly)
    names = set(captured[0][0]["run"]["names"])
    value_keys = set()
    vals = []
    for m, c in captured:
        value_keys |= (keys_of(m["matrices"]) | keys_of(c)) - names
        vals += numbers_of(m["matrices"]) + numbers_of(c)
    assert not (keys_of(rec) & value_keys), keys_of(rec) & value_keys
    exact = {v for v in vals if math.isfinite(v) and abs(v) not in (0.0, 1.0)}
    assert not ({v for v in numbers_of(rec) if abs(v) not in (0.0, 1.0)} & exact)
    text = record.read_text()
    six = {f"{v:.6g}" for v in exact}
    assert not [v for v in six if "." in v and re.search(r"(?<![0-9.])" + re.escape(v) + r"(?![0-9])", text)]
    assert not NO_DECIMAL.search(rec["exception_text"])

    # the next process: the sixth row's checkpoint is now a copy with non-finite weights (its SHA-256 right), and a
    # seventh row has the same checkpoint: nothing of the five estimated again, both non-finite rows written
    before = {r["out_prefix"]: {f: C.sha256_file(Path(r["out_prefix"]).parent / f) for f in files(Path(r["out_prefix"]))}
              for r in rows[:5]}
    nanp, counts = nan_ckpt(w, L2, 1, tmp_path / "nan" / "step0000001.pt")
    r6 = dict(bad, ckpt=str(nanp), ckpt_sha256=C.sha256_file(nanp))
    r7 = dict(r6, out_prefix=r6["out_prefix"] + "_again")
    plan2 = write_plan(tmp_path / "plan2.json", rows[:5] + [r6, r7])
    captured.clear()
    record2 = tmp_path / "process2.json"
    assert f16(w, plan2, record2, monkeypatch) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert all(ROW_LINE.match(x) for x in lines) and [x.split()[4] for x in lines] == (
        ["skipped_done"] * 5 + ["nonfinite_weights"] * 2)
    rec2 = json.loads(record2.read_text())
    assert rec2["status"] == "complete" and rec2["counts"] == dict(estimated=0, skipped_done=5, nonfinite_weights=2,
                                                                   failed=0)
    assert captured == []
    for r in rows[:5]:
        p = Path(r["out_prefix"])
        assert {f: C.sha256_file(p.parent / f) for f in files(p)} == before[r["out_prefix"]]
    for r in (r6, r7):
        p = Path(r["out_prefix"])
        assert files(p) == [p.name + ".nonfinite.json", p.name + ".sha256.json"]
        nf = json.loads(p.with_name(p.name + ".nonfinite.json").read_text())
        assert nf == dict(run_id=L2, step=1, ckpt="step0000001.pt", ckpt_sha256=r6["ckpt_sha256"],
                          nonfinite_params=counts)
        assert json.loads(p.with_name(p.name + ".sha256.json").read_text()) == {
            p.name + ".nonfinite.json": C.sha256_file(p.with_name(p.name + ".nonfinite.json"))}
    del captured, fresh
    drop_pt(tmp_path)
    drop_pt(est)


# ----------------------------------------------------------------------------- the stops (no estimate)

def stop_case(w, tmp_path, monkeypatch, rows):
    plan = write_plan(tmp_path / "plan.json", rows)
    calls = []
    monkeypatch.setattr(FE, "composites", lambda m: calls.append(1))
    record = tmp_path / "r.json"
    code = f16(w, plan, record, monkeypatch)
    return code, json.loads(record.read_text()), calls


def test_a_sha256_json_that_does_not_match_stops(runs, tmp_path, monkeypatch, capsys):
    w = runs
    r = row(w, RUNS[0]["run_id"], 1, out_prefix=str(tmp_path / "est" / "x" / "step0000001"))
    prefix = Path(r["out_prefix"])
    prefix.parent.mkdir(parents=True)
    pt, js = prefix.with_name(prefix.name + ".pt"), prefix.with_name(prefix.name + ".json")
    pt.write_bytes(b"a")
    js.write_bytes(b"b")
    C.write_checked(prefix.with_name(prefix.name + ".sha256.json"),
                    C.json_text({pt.name: C.sha256_file(pt), js.name: "f" * 64}))
    code, rec, calls = stop_case(w, tmp_path, monkeypatch, [r])
    assert code == 1 and calls == [] and rec["rows"][0]["status"] == "failed"
    assert rec["exception_text"] == ("step0000001.sha256.json: step0000001.json is not there with its SHA-256; "
                                     "nothing is written over")
    assert (pt.read_bytes(), js.read_bytes()) == (b"a", b"b")
    js.unlink()  # a named file missing
    code, rec, _ = stop_case(w, tmp_path, monkeypatch, [r])
    assert code == 1 and "step0000001.json is not there" in rec["exception_text"]
    # all there with their SHA-256: skipped_done without reading the checkpoint
    js.write_bytes(b"b")
    C.write_checked(prefix.with_name(prefix.name + ".sha256.json"),
                    C.json_text({pt.name: C.sha256_file(pt), js.name: C.sha256_file(js)}))
    monkeypatch.setattr(FE, "load_ckpt", lambda p: pytest.fail("a done row must not load its checkpoint"))
    code, rec, calls = stop_case(w, tmp_path, monkeypatch, [r])
    assert code == 0 and rec["counts"]["skipped_done"] == 1 and calls == []
    assert ROW_LINE.match(capsys.readouterr().out.strip().splitlines()[-1])


@pytest.mark.parametrize("field", ["ckpt_sha256", "run_id", "step", "tokens"])
def test_a_checkpoint_or_meta_that_is_not_the_plans_stops(runs, tmp_path, monkeypatch, field):
    w = runs
    base = row(w, RUNS[1]["run_id"], 2, out_prefix=str(tmp_path / "est" / "y" / "step0000002"))
    if field == "ckpt_sha256":
        r = dict(base, ckpt_sha256="1" * 64)
        want = f"{base['run_id']} step 2: step0000002.pt's SHA-256 is not the plan's ckpt_sha256; nothing estimated"
    else:
        r = dict(base, **{field: {"run_id": "run_other", "step": 3, "tokens": base["tokens"] + 1}[field]})
        want = f"{r['run_id']} step {r['step']}: the checkpoint's meta run_id, step or tokens is not the plan's"
    loads = []
    real = FE.load_ckpt
    monkeypatch.setattr(FE, "load_ckpt", lambda p: loads.append(1) or real(p))
    code, rec, calls = stop_case(w, tmp_path, monkeypatch, [r])
    assert code == 1 and calls == [] and rec["exception_text"] == want and not NO_DECIMAL.search(want)
    assert loads == ([] if field == "ckpt_sha256" else [1])
    assert not Path(r["out_prefix"]).parent.exists()


def test_nonfinite_weights_write_their_record_and_go_on(runs, tmp_path, monkeypatch, capsys):
    w = runs
    rid = RUNS[0]["run_id"]
    nanp, counts = nan_ckpt(w, rid, 2, tmp_path / "nan" / "step0000002.pt")
    r1 = row(w, rid, 2, ckpt=str(nanp), ckpt_sha256=C.sha256_file(nanp),
             out_prefix=str(tmp_path / "est" / rid / "step0000002"))
    r2 = dict(r1, out_prefix=r1["out_prefix"] + "_b")
    code, rec, calls = stop_case(w, tmp_path, monkeypatch, [r1, r2])
    assert code == 0 and calls == [] and rec["status"] == "complete"
    assert [x["status"] for x in rec["rows"]] == ["nonfinite_weights"] * 2
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 2 and all(ROW_LINE.match(x) for x in lines)
    nf = json.loads((tmp_path / "est" / rid / "step0000002.nonfinite.json").read_text())
    assert nf["nonfinite_params"] == counts and all(type(v) is int for v in nf["nonfinite_params"].values())
    assert not numbers_of(nf)  # names, the step and counts only
    # a later process skips both
    code, rec, _ = stop_case(w, tmp_path, monkeypatch, [r1, r2])
    assert code == 0 and rec["counts"]["skipped_done"] == 2


@pytest.mark.parametrize("case", ["format", "twice", "missing"])
def test_the_plan_is_checked_before_anything(runs, tmp_path, monkeypatch, case):
    w = runs
    r = row(w, RUNS[0]["run_id"], 1, out_prefix=str(tmp_path / "est" / "z"))
    doc = dict(format=I5.PLAN_FORMAT, rows=[r, dict(r, step=2)])
    if case == "format":
        doc["format"] = "exp07-todo5-plan-0"
        want = f"plan.json: format is not {I5.PLAN_FORMAT} with rows"
    elif case == "twice":
        want = f"plan.json: out_prefix in two rows: ['{r['out_prefix']}']"
    else:
        del doc["rows"][1]["ckpt_sha256"]
        doc["rows"][1]["out_prefix"] += "_2"
        want = "plan.json: row 2 lacks ['ckpt_sha256']"
    plan = tmp_path / "plan.json"
    C.write_checked(plan, C.json_text(doc))
    monkeypatch.setattr(T, "build_model", lambda *a: pytest.fail("the plan is checked first"))
    record = tmp_path / "r.json"
    assert f16(w, plan, record, monkeypatch) == 1
    rec = json.loads(record.read_text())
    assert rec["status"] == "failed" and rec["rows"] == [] and rec["exception_text"] == want
    assert rec["prep_seconds"] is None


def test_one_checkpoint_in_two_rows_is_allowed(tmp_path):
    rows = [dict(run_id="r", step=1, tokens=64, role="required", kinds=[], ckpt="c", ckpt_sha256="0", out_prefix=p)
            for p in ("a", "b")]
    p = tmp_path / "plan.json"
    p.write_text(json.dumps(dict(format=I5.PLAN_FORMAT, rows=rows)))
    assert len(F16.read_plan(p)["rows"]) == 2


def test_the_row_line_has_no_value():
    r = dict(run_id="run_l3_b128", step=12)
    assert F16.row_line(3, 7, r, "estimated", 1.23456, None) == \
        "3/7 run_l3_b128 step 12 estimated 1.235s max_gpu_memory_allocated_bytes -"
    assert F16.row_line(1, 1, r, "failed", None, dict(max_allocated=123)) == \
        "1/1 run_l3_b128 step 12 failed -s max_gpu_memory_allocated_bytes 123"
    assert ROW_LINE.match(F16.row_line(3, 7, r, "skipped_done", 0.0, None))


# ----------------------------------------------------------------------------- compare

QUANTS = F16.COMPARE_QUANTITIES


def doc(vals, run_id="run_l3_b262144_p4_s2", step=8, sha="ab" * 32):
    comps = {}
    for q, v in zip(QUANTS, vals):
        x = comps
        for k in q[:-1]:
            x = x.setdefault(k, {})
        x[q[-1]] = dict(seq=FE.jsonable(v), token=FE.jsonable(v * 3))
    return dict(point=dict(run_id=run_id, step=step, ckpt_sha256=sha), composites=comps)


BASE = [4321000.0, 2.5e-7, 77.125, 5.5e8, 3.0e4]


@pytest.mark.parametrize("case,changed,passed,worst", [
    ("same", None, True, 0.0),
    ("exactly 1e-3", 4316679.0, True, 1e-3),
    ("above", 4316678.0, False, 4322.0 / 4321000.0),
    ("both +inf", "inf_all", True, 0.0),
    ("one +inf", INF, False, INF),
    ("nan", math.nan, False, INF),
])
def test_compare(case, changed, passed, worst):
    a, b, c = list(BASE), list(BASE), list(BASE)
    if changed == "inf_all":
        a[0] = b[0] = c[0] = INF
    elif changed is not None:
        c[0] = changed
    rec = F16.compare(dict(a=doc(a), b=doc(b), c=doc(c)))
    assert rec["passed"] is passed and rec["max_relative_difference"] == worst
    d = rec["relative_differences"]["versions.main.A.U"]
    assert d["a-b"] == 0.0 and d["a-c"] == d["b-c"] == worst
    assert all(v == 0.0 for k, x in rec["relative_differences"].items() if k != "versions.main.A.U" for v in x.values())
    assert list(rec["relative_differences"]) == [".".join(q) for q in QUANTS] and rec["threshold"] == 1e-3


def test_rel_diff_conventions():
    assert F16.rel_diff(0.0, 0.0) == 0.0 and F16.rel_diff(INF, INF) == 0.0
    assert F16.rel_diff(INF, 1.0) == INF and F16.rel_diff(1.0, -INF) == INF and F16.rel_diff(math.nan, math.nan) == INF
    assert F16.rel_diff(-2.0, 2.0) == 2.0 and F16.rel_diff(0.0, 3.0) == 1.0


@pytest.mark.parametrize("field", ["run_id", "step", "ckpt_sha256"])
def test_compare_refuses_another_point(field, tmp_path, capsys):
    other = dict(run_id="run_x", step=9, ckpt_sha256="cd" * 32)[field]
    kw = dict(run_id="run_l3_b262144_p4_s2", step=8, sha="ab" * 32)
    kw[{"ckpt_sha256": "sha"}.get(field, field)] = other
    paths = {}
    for k, d in (("a", doc(BASE)), ("b", doc(BASE)), ("c", doc(BASE, **kw))):
        paths[k] = tmp_path / f"{k}.json"
        paths[k].write_text(json.dumps(d))
    out = tmp_path / "cmp.json"
    assert F16.main(["compare", "--a", str(paths["a"]), "--b", str(paths["b"]), "--c", str(paths["c"]), "--out",
                     str(out)]) == 1
    cap = capsys.readouterr()
    assert cap.out == "" and cap.err == ("ERROR: ValueError: the three estimates are not of the same run_id, step and "
                                         "ckpt_sha256\n")
    assert not out.exists()


@pytest.mark.parametrize("changed,code", [(4316679.0, 0), (4316678.0, 1)])
def test_compare_command_writes_and_shows_no_value(tmp_path, capsys, changed, code):
    c = list(BASE)
    c[0] = changed
    paths = {}
    for k, d in (("a", doc(BASE)), ("b", doc(BASE)), ("c", doc(c))):
        paths[k] = tmp_path / f"{k}.json"
        paths[k].write_text(json.dumps(d))
    out = tmp_path / "cmp.json"
    assert F16.main(["compare", "--a", str(paths["a"]), "--b", str(paths["b"]), "--c", str(paths["c"]), "--out",
                     str(out)]) == code
    screen = capsys.readouterr().out
    rec = json.loads(out.read_text())
    assert rec["format"] == F16.COMPARE_FORMAT and rec["passed"] is (code == 0)
    assert rec["files"] == {k: dict(name=f"{k}.json", sha256=C.sha256_file(p)) for k, p in paths.items()}
    lines = screen.strip().splitlines()
    assert len(lines) == 7 and lines[-1] == f"written: cmp.json sha256 {C.sha256_file(out)}"
    assert lines[-2].endswith("passed" if code == 0 else "not passed")
    for q in QUANTS:
        assert any(x.startswith(".".join(q) + ": a-b ") for x in lines)
    text = out.read_text() + screen
    for v in BASE + [changed]:
        for form in (repr(v), f"{v:.6g}", f"{v:.3e}", f"{3 * v:.6g}", repr(3 * v)):
            assert form not in text, form
    assert not (set(numbers_of(rec)) & set(BASE + [changed, *(3 * x for x in BASE)]))
