"""exp07 part 20a (the request of 2026-12-29, sec. 5.1 items 1 and 15): todo7_inputs on a made-up world. Every number
here is made up (no value of production or of todo5); no other part's test file is imported.

The world: <root>/todo5/check/todo5_<time>.json (passed), <root>/todo5/figA/<time>/ and <root>/todo5/figB/<time>/
with run_record.json and out/ (the files todo7 reads, each in out/manifest.json; Figure B's out/P/ copies of P1 and
P2), <root>/todo4/<run_id>/ with config.json, end.json, ckpt_index.jsonl, mirror_log.jsonl and two small checkpoints
(params empty, meta of train_exp07's form), and a reserved shard (header and sparse zeros, 8,192 sequences of 1,024
tokens and one) with its reserved_files.json and probe record, made once per module.
"""
import copy
import importlib.util
import json
import math
import re
import struct
import sys
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
EXP = REPO / "experiments" / "exp07_colab_abcd"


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
IN6 = _load("todo6_inputs", "exp07_todo6_inputs")
TI = _load("todo7_inputs", "exp07_todo7_inputs")
StopAndAsk = TI.StopAndAsk

RID = "exp07-todo4-FAKERUNIDD7-l3-b262144-s2"
RID_MARK = "FAKERUNIDD7"
B = 262144
STEP1, STEP2 = 600, 150
LR = 0.0123456789
FA_NAME, FB_NAME = "20261228T100000Z", "20261228T110000Z"
SUMMARY = "todo5_20261228T120000Z.json"
SHARD = "fineweb_val_000099_made_up.bin"
NAMES = [n for n, _ in FE.expected_muonh()]


@pytest.fixture(scope="module")
def reserved(tmp_path_factory):
    d = tmp_path_factory.mktemp("reserved")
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


def per_matrix(d0_zero=None):
    out = {}
    for i, n in enumerate(NAMES):
        out[n] = dict(nu1=1.0, a=0.5, b=0.25, rho=0.1, ell_max=3.0, ell_min=1.0, sv_G=[3.0, 4.0, 0.001],
                      D0=0.0 if n == d0_zero else 2.0 + i, Di=1.0, X=0.1, Y=0.2, Z=0.3, w_s1=0.4, W_fro=5.0,
                      numerator={})
    return out


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))
    return C.sha256_file(path)


def save_ckpt(path, meta):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(params={}, meta=meta, momentum={}), path)
    return C.sha256_file(path)


def build(tmp, res, *, p1_why=None, p2_why=None, p2_step=STEP2, meta1=None, copy1=None, mirror_bad=False,
          d0_zero=None):
    root = tmp / "root"
    t5 = root / "todo5"
    # todo4: the run's checkpoints
    rd = root / "todo4" / RID
    write_json(rd / "config.json", dict(run=dict(batch_tokens=B, max_steps=1000, common_step=None)))
    write_json(rd / "end.json", dict(steps=1000))
    index, mirror, shas = [], [], {}
    for step in sorted({STEP1, STEP2, p2_step}):
        meta = dict(run_id=RID, step=step, tokens=step * B, batch_tokens=B, seed=2, polar="ns5", mu=0.95,
                    matrix_lr=LR, aux_lr=0.1, lr_mult=1.0, kappa=0.03, momentum_unit="made up")
        if step == STEP1:
            meta.update(meta1 or {})
        f = f"ckpt/step{step:07d}.pt"
        shas[step] = save_ckpt(rd / f, meta)
        index.append(dict(step=step, file=f, sha256=shas[step], tokens=step * B))
        mirror.append(dict(file=f, result="failed" if (mirror_bad and step == STEP1) else "ok", sha256=shas[step]))
    (rd / "ckpt_index.jsonl").write_text("".join(json.dumps(r) + "\n" for r in index))
    (rd / "mirror_log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in mirror))
    # Figure A
    fa = t5 / "figA" / FA_NAME
    outs = {}
    outs["figA_groups.json"] = write_json(fa / "out" / "figA_groups.json", dict(groups=[
        dict(line=3, batch=B, main=dict(E2=1.5e8, E2_reason=None))]))
    outs["figA_lines.json"] = write_json(fa / "out" / "figA_lines.json", dict(lines=[
        dict(line=line, targets=[dict(k=0, fits=dict(main=dict(B_crit=3e5 * line, interval=[1e5, dict(infinite=True)],
                                                               marks={})))]) for line in (2, 3)]))
    write_json(fa / "out" / "manifest.json", dict(outputs=outs, tool=dict(made="up A"), FOR_CD={}))
    write_json(fa / "run_record.json", dict(exit_code=0, comparison=dict(same=True)))
    # Figure B
    fb = t5 / "figB" / FB_NAME
    ob = {}
    pts = dict(status="estimated", drawn=True, excluded_reasons=[], values=dict(
        main_A_U=dict(token=1.0, nonfinite=False, nonpositive=False), naganuma_U=dict(nonfinite=False), ceiling=1.0,
        main_A_L=1.0, B_U=1.0))
    ob["figB_points.json"] = write_json(fb / "out" / "figB_points.json", dict(runs=[
        dict(line=3, batch=b, seed=2, points=[pts]) for b in (65536, B)]))
    ob["figB_windows.json"] = write_json(fb / "out" / "figB_windows.json", dict(lines=[
        dict(line=line, T_a=1, main=dict(versions={v: dict(mean=1.0 + line) for v in FB.WINDOW_VERSIONS}))
        for line in (2, 3)], common={}))
    ob["figB_divergence.json"] = write_json(fb / "out" / "figB_divergence.json", dict(runs=[]))
    recs = {}
    for tag, step, why in (("P1", STEP1, p1_why), ("P2", p2_step, p2_why)):
        rec = dict(rule="made up", step=step, tokens=step * B, items=None, copies=None, source_sha256=None, why=why)
        if why is None:
            point = dict(run_id=RID, step=step, ckpt_sha256=shas[step], probe_seqs_sha256=res["probe_sha"],
                         reserved_file=SHARD, reserved_file_sha256=res["file_sha"], params_sha256="ab" * 32)
            if tag == "P1":
                point.update(copy1 or {})
            js_sha = write_json(fb / "out" / "P" / f"l3_{tag}.json", dict(point=point, composites={}))
            pt = fb / "out" / "P" / f"l3_{tag}.pt"
            pt.write_bytes(f"made up {tag}".encode())
            pt_sha = C.sha256_file(pt)
            ob[f"P/l3_{tag}.json"], ob[f"P/l3_{tag}.pt"] = js_sha, pt_sha
            rec.update(items=dict(main_A_U=1.0, K_ck=step + 1, per_matrix=per_matrix(d0_zero)),
                       copies={f"P/l3_{tag}.pt": dict(source=f"{RID}/step{step:07d}.pt", sha256=pt_sha),
                               f"P/l3_{tag}.json": dict(source=f"{RID}/step{step:07d}.json", sha256=js_sha)},
                       source_sha256={"made": "up"})
        recs[tag] = rec
    ob["figB_P.json"] = write_json(fb / "out" / "figB_P.json", dict(lines=[
        dict(line=3, run_id=RID, E=1.5e8, **recs),
        dict(line=2, run_id=RID.replace("l3", "l2"), E=None,
             P1=dict(rule="r", step=None, tokens=None, items=None, copies=None, source_sha256=None, why="made up"),
             P2=dict(rule="r", step=None, tokens=None, items=None, copies=None, source_sha256=None, why="made up"))]))
    write_json(fb / "out" / "manifest.json", dict(outputs=ob, tool=dict(made="up B"),
                                                  FOR_CD=json.loads(json.dumps(FB.FOR_CD_ALL))))
    write_json(fb / "run_record.json", dict(exit_code=0, comparison=dict(same=True), scope="all"))
    write_json(t5 / "check" / SUMMARY, dict(all_passed=True, criteria={
        "6": dict(folder=FA_NAME), "7": dict(folder=FB_NAME),
        "8": dict(figA=dict(folder=FA_NAME), figB_all=dict(folder=FB_NAME))}))
    return root


def read(root, res, probe=None):
    return TI.read_inputs(root, probe or res["probe"], res["dir"], res["json"])


def stops(root, res, text, probe=None):
    with pytest.raises(StopAndAsk, match=text) as e:
        read(root, res, probe)
    t = str(e.value)
    assert RID_MARK not in t and "0.0123456789" not in t and str(root) not in t
    return t


def update_manifest(root, name):
    out = root / "todo5" / "figB" / FB_NAME / "out"
    man = json.loads((out / "manifest.json").read_text())
    man["outputs"][name] = C.sha256_file(out / name)
    (out / "manifest.json").write_text(json.dumps(man))


# ----------------------------------------------------------------------------- item 1

def test_01_a_the_world_reads(tmp_path, reserved):
    root = build(tmp_path, reserved)
    got = read(root, reserved)
    assert got["summary_name"] == SUMMARY == IN6.choose_folders(root)["summary_name"]
    assert (got["figA_name"], got["figB_name"]) == (FA_NAME, FB_NAME)
    assert got["measure"] == {"P1": dict(ok=True, why=None), "P2": dict(ok=True, why=None)}
    p1 = got["points"]["P1"]
    assert p1["name"] == "l3_b262144_s2_P1" and p1["checkpoint"]["_matrix_lr"] == LR
    assert p1["checkpoint"]["params_sha256"] == "ab" * 32 and got["points"]["P2"]["checkpoint"] is not None
    assert got["probe"] == dict(probe_seqs_sha256=reserved["probe_sha"], reserved_file=SHARD,
                                reserved_file_sha256=reserved["file_sha"])
    assert set(got["fits"]) == {2, 3} and set(got["windows"][3]) == set(FB.WINDOW_VERSIONS)
    assert set(got["P"]) == {2, 3} and got["P"][2]["P1"]["why"] == "made up"
    paths = [f["path"] for f in got["files"]]
    assert f"todo5/figB/{FB_NAME}/out/P/l3_P1.pt" in paths and f"todo4/{RID}/ckpt/step{STEP1:07d}.pt" in paths


def test_01_b_manifest_mismatches_stop(tmp_path, reserved):
    root = build(tmp_path, reserved)
    out = root / "todo5" / "figB" / FB_NAME / "out"
    man = json.loads((out / "manifest.json").read_text())
    del man["outputs"]["figB_divergence.json"]
    (out / "manifest.json").write_text(json.dumps(man))
    stops(root, reserved, "figB_divergence.json's SHA-256 is not out/manifest.json's")
    root = build(tmp_path / "b", reserved)
    (root / "todo5" / "figB" / FB_NAME / "out" / "figB_windows.json").write_text("{}")
    stops(root, reserved, "analysis_ok")


def test_01_c_a_copy_mismatch_stops(tmp_path, reserved):
    root = build(tmp_path, reserved)
    (root / "todo5" / "figB" / FB_NAME / "out" / "P" / "l3_P1.pt").write_bytes(b"other")
    update_manifest(root, "P/l3_P1.pt")
    stops(root, reserved, r"out/P/l3_P1.pt's SHA-256 is not out/manifest.json's or figB_P.json's")


def test_01_d_checkpoint_checks_stop(tmp_path, reserved):
    root = build(tmp_path, reserved, mirror_bad=True)
    stops(root, reserved, "l3_b262144_s2_P1: the checkpoint is among run_checkpoints' excluded rows")
    root = build(tmp_path / "b", reserved, copy1=dict(ckpt_sha256="0" * 64))
    stops(root, reserved, "the checkpoint's SHA-256 is not ckpt_index.jsonl's or the copy's ckpt_sha256")
    root = build(tmp_path / "c", reserved)
    rd = root / "todo4" / RID
    ck = rd / f"ckpt/step{STEP1:07d}.pt"
    ck.write_bytes(ck.read_bytes() + b"x")
    stops(root, reserved, "the checkpoint's SHA-256 is not ckpt_index.jsonl's")
    root = build(tmp_path / "d", reserved)
    (root / "todo4" / RID / "end.json").unlink()
    stops(root, reserved, r"checkpoint records could not be read \(FileNotFoundError\)")


@pytest.mark.parametrize("key,val", [("run_id", "exp07-todo4-OTHER"), ("step", STEP1 + 1), ("tokens", 1),
                                     ("batch_tokens", 131072), ("mu", 0.9), ("polar", "svd")])
def test_01_e_meta_differences_stop(tmp_path, reserved, key, val):
    root = build(tmp_path, reserved, meta1={key: val})
    stops(root, reserved, f"meta {key} is not the expected one")


@pytest.mark.parametrize("val", [0.0, -0.01, math.inf, math.nan, "0.01", True, None])
def test_01_f_matrix_lr_must_be_positive_and_finite(tmp_path, reserved, val):
    root = build(tmp_path, reserved, meta1=dict(matrix_lr=val))
    stops(root, reserved, "matrix_lr is not a positive finite number")


def test_01_g_load_ckpt_refusal_is_wrapped(tmp_path, reserved):
    data = b"not a torch file"
    sha = C.sha256_bytes(data)
    root = build(tmp_path, reserved, copy1=dict(ckpt_sha256=sha))
    rd = root / "todo4" / RID
    (rd / f"ckpt/step{STEP1:07d}.pt").write_bytes(data)
    for name in ("ckpt_index.jsonl", "mirror_log.jsonl"):
        rows = [json.loads(x) for x in (rd / name).read_text().splitlines()]
        for r in rows:
            if r["file"].endswith(f"{STEP1:07d}.pt"):
                r["sha256"] = sha
        (rd / name).write_text("".join(json.dumps(r) + "\n" for r in rows))
    # only load_ckpt can refuse it now: the SHA-256 checks pass
    t = stops(root, reserved, r"figb_estimate.load_ckpt refused the checkpoint \(")
    assert "torch file" not in t


def test_01_h_probe_checks_stop(tmp_path, reserved):
    root = build(tmp_path, reserved)
    bad = json.loads(reserved["probe"].read_text())
    bad["seqs"][0], bad["seqs"][1] = bad["seqs"][1], bad["seqs"][0]
    probe = tmp_path / "probe_bad.json"
    probe.write_text(FP.record_text(bad))
    t = stops(root, reserved, r"the probe record or the reserved file was refused \(ProbeError\)", probe=probe)
    assert SHARD not in t
    root = build(tmp_path / "b", reserved, copy1=dict(probe_seqs_sha256="1" * 64))
    stops(root, reserved, "probe_seqs.json's SHA-256 is not the copy's probe_seqs_sha256")
    root = build(tmp_path / "c", reserved, copy1=dict(reserved_file_sha256="2" * 64))
    stops(root, reserved, "the reserved file's SHA-256 is not the copy's reserved_file_sha256")


def test_01_i_p1_or_p2_not_measured_by_input(tmp_path, reserved):
    root = build(tmp_path, reserved, p1_why="no sqrt(2)-grid checkpoint with tokens <= E")
    import shutil
    shutil.rmtree(root / "todo4")  # nothing of the run is read when P1 is not measured
    got = read(root, reserved)
    assert got["measure"]["P1"]["ok"] is False and got["measure"]["P1"]["why"].startswith("input: ")
    assert got["measure"]["P2"] == dict(ok=False, why="input: P1 is not measured")
    assert got["probe"] is None and got["pre_probe"] is None and got["points"]["P1"]["checkpoint"] is None
    got = read(build(tmp_path / "b", reserved, p2_why="P1 is not there"), reserved)
    assert got["measure"]["P1"]["ok"] and not got["measure"]["P2"]["ok"]
    assert got["points"]["P2"]["checkpoint"] is None
    got = read(build(tmp_path / "c", reserved, p2_step=STEP1), reserved)
    assert got["measure"]["P2"] == dict(ok=False, why="input: P2's step is P1's")


def test_01_j_pre_probe_record(tmp_path, reserved):
    got = read(build(tmp_path, reserved, d0_zero=NAMES[5]), reserved)
    pre = got["pre_probe"]
    assert [r["name"] for r in pre["matrices"]] == NAMES
    r0 = pre["matrices"][0]
    assert r0["n_sv"] == 3 and r0["n_small"] == 1 and r0["frac_small"] == pytest.approx(1 / 3)
    assert r0["Di_over_D0"] == pytest.approx(0.5)
    assert pre["matrices"][5]["Di_over_D0"] is None and pre["matrices"][5]["ratio_reason"] == "D0 is not positive"
    want = 48.0 / sum(0.0 if i == 5 else 2.0 + i for i in range(48))
    assert pre["total"]["Di_over_D0"] == pytest.approx(want)
    items = dict(main_A_U=1.0, K_ck=1, per_matrix=per_matrix())
    items["per_matrix"][NAMES[0]]["sv_G"] = [0.0, 0.0]
    rec = TI.pre_probe_record(items)
    assert rec["matrices"][0]["n_small"] is None and rec["matrices"][0]["small_reason"]
    del items["per_matrix"][NAMES[1]]
    with pytest.raises(StopAndAsk, match="the 48 matrices"):
        TI.pre_probe_record(items)


def test_01_k_the_run_id_only_in_paths(tmp_path, reserved):
    got = read(build(tmp_path, reserved), reserved)
    rec = TI.inputs_record(got)
    text = C.json_text(FE.jsonable(rec))
    assert "0.0123456789" not in text and "per_matrix" not in text and "B_crit" not in text
    for f in rec["files"]:
        f["path"] = f["path"].replace(RID, "<run>")
    for p in rec["points"].values():
        if p["checkpoint"]:
            p["checkpoint"]["path"] = p["checkpoint"]["path"].replace(RID, "<run>")
    assert RID_MARK not in C.json_text(FE.jsonable(rec))
    assert TI.inputs_record(copy.deepcopy(got)) == TI.inputs_record(got)


def test_01_l_types_checked(tmp_path, reserved):
    root = build(tmp_path, reserved)
    out = root / "todo5" / "figB" / FB_NAME / "out"
    doc = json.loads((out / "figB_P.json").read_text())
    doc["lines"][0]["P1"]["step"] = "600"
    (out / "figB_P.json").write_text(json.dumps(doc))
    update_manifest(root, "figB_P.json")
    stops(root, reserved, re.escape("figB_P.json: lines/[line=3]/P1/step is not there or not of its type"))
    root = build(tmp_path / "b", reserved)
    out = root / "todo5" / "figB" / FB_NAME / "out"
    doc = json.loads((out / "figB_P.json").read_text())
    del doc["lines"][0]["P1"]["items"]["per_matrix"][NAMES[0]]["W_fro"]
    (out / "figB_P.json").write_text(json.dumps(doc))
    update_manifest(root, "figB_P.json")
    stops(root, reserved, "W_fro|per_matrix")
