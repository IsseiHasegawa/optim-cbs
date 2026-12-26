"""exp07 TODO5's estimator F16 (todo/todo5.md 図Bの推定 2, 3 and 5; the part 15a request of 2026-12-26, sec. 3): Figure
B's estimate at many checkpoints in one process with one model, and the first check's comparison.

    python -u todo5_estimate.py estimate --plan <plan.json> --probe-seqs <json> --reserved-dir <dir>
        --reserved-json <json> --probe-mbs {8,32} --record <process_record.json>
    python -u todo5_estimate.py compare --a <json> --b <json> --c <json> --out <json>

estimate: figb_estimate.py is not changed and holds every computation; this file holds only the order and the records.
Once per process: the plan's checks (format exp07-todo5-plan-1, no out_prefix twice; one checkpoint in two rows is
allowed), train_exp07.check_float32_precision, the device, the probe record and file (figb_probe.read_record,
checked_file), figb_estimate.probe_tensors, train_exp07.build_model and figb_estimate.muonh_named. Then per row, in the
plan's order:
  (a) <prefix>.sha256.json there and every file it names there with its SHA-256: skipped_done; there with a file
      missing or of another SHA-256: stop (nothing written over). Not there: estimated (old .pt, .json, .tmp replaced).
  (b) the checkpoint's SHA-256 is the row's ckpt_sha256, or stop before estimating (todo5 図Bの推定 7 の 2).
  (c) figb_estimate.load_ckpt; meta's run_id, step and tokens are the row's, or stop.
  (d) a parameter with a non-finite element: no estimate; <prefix>.nonfinite.json (run_id, step, the checkpoint's name
      and SHA-256, the names of such parameters and their counts; no value) and <prefix>.sha256.json; the next row
      (nonfinite_weights).
  (e) figb_estimate.run()'s lines 438 to 510 in their order, the model, the 48 matrices and the probe tensors of the
      process reused: check_float32_precision, reset_cuda_peak, settings_of, put_params and the params_sha256 check,
      the momentum (beta > 0), cfg.update, Sums and gradients R times, numerators, denominators, block_inputs and
      block_constants, the materials, composites, and the params_sha256 check after the estimate; the Stages names are
      run()'s (each checkpoint's first microbatch is first_microbatch; probe_data is the reused tensors, 0 s).
  (f) <prefix>.pt (write_replace, torch.save(materials)), <prefix>.json (jsonable(point, composites)) and
      <prefix>.sha256.json, as figb_estimate._estimate's lines 806 to 827; point has _estimate's keys, code with
      todo5_estimate_sha256, and role, kinds, plan_sha256, index_in_process (the n-th estimated in this process, from
      1) and model_reused (true from the 2nd).
  (g) the screen: one line per row (ROW_LINE: i/n, run_id, step, status, seconds, the largest GPU memory). No value.
The process record (--record) is written again after every row: status (running, complete, failed), the
preparation's seconds, each row's status, seconds, GPU memory and prefix, the counts, and for an exception its type,
text and where (figb_estimate.exception_where). An exception marks its row failed, writes the record and ends the
process with exit code 1 (the next row is not started; the retry is part 15b's). torch's version and the GPU kind are
checked by part 15b's start; F16 records env only. No exception raised here carries a value (names, steps, files).

compare: the three .json of the first check (F16 twice, figb_estimate.py estimate once) must have the same run_id, step
and ckpt_sha256. For versions.main.A.U, versions.main.A.L, B.U, naganuma.U and ceiling (their seq), the relative
difference |x - y| / max(|x|, |y|) of a-b, a-c and b-c (0 when both are 0 or both +inf; +inf when one only is
non-finite or either is nan); passed when all 15 are at most 1e-3. The record and the screen hold the differences and
the verdict only.
"""
import argparse
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent


def _load(name, alias):
    if alias in sys.modules:
        return sys.modules[alias]
    spec = importlib.util.spec_from_file_location(alias, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


T = _load("train_exp07", "exp07_train")
C = _load("exp07_common", "exp07_common")
FP = _load("figb_probe", "exp07_figb_probe")
FE = _load("figb_estimate", "exp07_figb_estimate")
I5 = _load("todo5_items", "exp07_todo5_items")

STATUSES = ("estimated", "skipped_done", "nonfinite_weights", "failed")
RECORD_FORMAT = "exp07-todo5-estimate-process-1"
COMPARE_FORMAT = "exp07-todo5-first-check-1"
COMPARE_QUANTITIES = (("versions", "main", "A", "U"), ("versions", "main", "A", "L"), ("B", "U"), ("naganuma", "U"),
                      ("ceiling",))
PAIRS = (("a", "b"), ("a", "c"), ("b", "c"))


def row_line(i, n, row, status, seconds, gpu):
    """The one screen line of a row."""
    mem = "-" if not gpu else str(gpu.get("max_allocated"))
    sec = "-" if seconds is None else f"{seconds:.3f}"
    return f"{i}/{n} {row.get('run_id')} step {row.get('step')} {status} {sec}s max_gpu_memory_allocated_bytes {mem}"


# ----------------------------------------------------------------------------- the plan and the preparation

def read_plan(path):
    plan = json.loads(Path(path).read_text())
    if not isinstance(plan, dict) or plan.get("format") != I5.PLAN_FORMAT or not isinstance(plan.get("rows"), list):
        raise ValueError(f"{Path(path).name}: format is not {I5.PLAN_FORMAT} with rows")
    prefixes = [r.get("out_prefix") for r in plan["rows"]]
    twice = sorted({p for p in prefixes if prefixes.count(p) > 1})
    if twice:
        raise ValueError(f"{Path(path).name}: out_prefix in two rows: {twice}")
    keys = ("run_id", "step", "tokens", "role", "kinds", "ckpt", "ckpt_sha256", "out_prefix")
    for i, r in enumerate(plan["rows"], start=1):
        missing = [k for k in keys if k not in r]
        if missing:
            raise ValueError(f"{Path(path).name}: row {i} lacks {missing}")
    return plan


def prepare(probe_path, reserved_dir, reserved_json, *, b_mb, device, compile_on, n, seq_len):
    """Once per process: precision, the probe tensors, the model and its 48 matrices."""
    t0 = time.perf_counter()
    T.check_float32_precision()
    probe = FP.read_record(probe_path, reserved_dir, reserved_json, n, seq_len)
    path, _, file_sha = FP.checked_file(reserved_dir, reserved_json)
    inputs, targets = FE.probe_tensors(path, probe["seqs"], seq_len, device)
    model = T.build_model(device, compile_on)
    named = FE.muonh_named(model)
    code = dict(figb_estimate_sha256=T.sha256_file(HERE / "figb_estimate.py"),
                figb_probe_sha256=T.sha256_file(HERE / "figb_probe.py"), train=T.code_record(),
                todo5_estimate_sha256=T.sha256_file(Path(__file__)))
    T._sync(device)
    return dict(device=device, compile_on=bool(compile_on), b_mb=b_mb, n=n, seq_len=seq_len, inputs=inputs,
                targets=targets, model=model, named=named, probe_seqs_sha256=T.sha256_file(probe_path),
                reserved_file=probe["file"], reserved_file_sha256=file_sha, code=code,
                seconds=time.perf_counter() - t0)


# ----------------------------------------------------------------------------- one checkpoint

def done_files(prefix):
    """(a): None when <prefix>.sha256.json is not there; True when every file it names is there with its SHA-256;
    raises otherwise (nothing is written over)."""
    sha_file = prefix.with_name(prefix.name + ".sha256.json")
    if not sha_file.is_file():
        return None
    shas = json.loads(sha_file.read_text())
    if not isinstance(shas, dict) or not shas:
        raise ValueError(f"{sha_file.name} names no file")
    for name, sha in shas.items():
        f = prefix.parent / name
        if not f.is_file() or T.sha256_file(f) != sha:
            raise ValueError(f"{sha_file.name}: {name} is not there with its SHA-256; nothing is written over")
    return True


def nonfinite_params(params):
    """{name: count} of the parameters with a non-finite element (no value)."""
    out = {}
    for name, p in params.items():
        k = int((~torch.isfinite(p)).sum())
        if k:
            out[name] = k
    return out


def estimate_point(prep, row, ckpt, ckpt_sha, st, precision):
    """(e): run()'s lines 446 to 510 on the checkpoint do_row has checked and loaded (lines 442 to 445: precision,
    reset_cuda_peak and load_ckpt, in do_row), with the process's model, matrices and probe tensors. Returns
    (materials, composites, info)."""
    device, b_mb, n, seq_len = prep["device"], prep["b_mb"], prep["n"], prep["seq_len"]
    meta = ckpt["meta"]
    cfg = FE.settings_of(meta, n, b_mb, seq_len, FE.N_BLOCKS)
    st.mark("ckpt_load")
    inputs, targets = prep["inputs"], prep["targets"]
    st.mark("probe_data")

    model, named = prep["model"], prep["named"]
    FE.put_params(model, ckpt["params"])
    want = FE.ckpt_params_sha256(ckpt["params"], model)
    if T.params_sha256(model) != want:
        raise ValueError("the model's parameters are not the checkpoint's after loading")
    beta, polar = meta["mu"], meta["polar"]
    momentum = None
    if beta > 0:
        mom = ckpt["momentum"]
        if sorted(mom) != sorted(name for name, _ in named):
            raise ValueError("the checkpoint's momentum is not the 48 MuonH matrices'")
        momentum = {}
        for name, p in named:
            if mom[name].dtype != torch.float32 or mom[name].shape != p.shape:
                raise ValueError(f"momentum {name}: {mom[name].dtype} {tuple(mom[name].shape)}")
            momentum[name] = mom[name].to(device, copy=True)
    cfg.update(compiled=prep["compile_on"], n_matrices=len(named), names=[name for name, _ in named],
               shapes=[list(p.shape) for _, p in named])
    st.mark("model")

    acc = FE.Sums({name: tuple(p.shape) for name, p in named}, n=n, b_mb=b_mb, seq_len=seq_len, b_B=cfg["b_B"],
                  n_blocks=FE.N_BLOCKS, device=device)
    for j in range(cfg["R"]):
        acc.add(FE.gradients(model, named, inputs[j * b_mb:(j + 1) * b_mb], targets[j * b_mb:(j + 1) * b_mb], b_mb))
        st.mark("first_microbatch" if j == 0 else "other_microbatches")

    mats = {name: dict(shape=list(p.shape), r=min(p.shape)) for name, p in named}
    for name, rec in acc.numerators().items():
        mats[name].update(rec)
    st.mark("eigenvalues")
    for name, rec in acc.denominators({name: ckpt["params"][name] for name, _ in named}).items():
        mats[name].update(rec)
    blocks = acc.blocks
    acc.free()
    st.mark("denominator_svd")

    for name, _ in named:
        mats[name]["blocks"] = []
    for k in range(FE.N_BLOCKS):
        Ck = FE.block_inputs(blocks[k], momentum, beta)
        for name, _ in named:
            mats[name]["blocks"].append(FE.block_constants(Ck[name], polar))
        blocks[k] = Ck = None
    st.mark("block_constants")

    materials = dict(format=FE.MATERIALS_FORMAT, run=cfg, matrices=mats)
    comps = FE.composites(materials)
    st.mark("composite_sums")
    if T.params_sha256(model) != want:
        raise ValueError("the model's parameters changed during the estimate")
    st.mark("weights_check")
    info = dict(precision=precision, params_sha256=want, ckpt=Path(row["ckpt"]).name, ckpt_sha256=ckpt_sha,
                probe_seqs_sha256=prep["probe_seqs_sha256"], reserved_file=prep["reserved_file"],
                reserved_file_sha256=prep["reserved_file_sha256"], meta={k: v for k, v in meta.items()})
    return materials, comps, info


def write_sha(prefix, files):
    shas = {f.name: T.sha256_file(f) for f in files}
    C.write_checked(prefix.with_name(prefix.name + ".sha256.json"), C.json_text(shas))


def do_row(prep, row, *, plan_sha, index_in_process):
    """One row, (a) to (f). Returns (status, seconds, gpu memory)."""
    t0 = time.perf_counter()
    prefix = Path(row["out_prefix"])
    if done_files(prefix):
        return "skipped_done", time.perf_counter() - t0, None
    device = prep["device"]
    st = FE.Stages(device)
    t_start = T._utc_now()
    precision = T.check_float32_precision()
    FE.reset_cuda_peak(device)
    if T.sha256_file(row["ckpt"]) != row["ckpt_sha256"]:
        raise ValueError(f"{row['run_id']} step {row['step']}: {Path(row['ckpt']).name}'s SHA-256 is not the "
                         "plan's ckpt_sha256; nothing estimated")
    ckpt_sha = row["ckpt_sha256"]
    ckpt = FE.load_ckpt(row["ckpt"])
    meta = ckpt["meta"]
    if meta.get("run_id") != row["run_id"] or meta.get("step") != row["step"] or meta.get("tokens") != row["tokens"]:
        raise ValueError(f"{row['run_id']} step {row['step']}: the checkpoint's meta run_id, step or tokens is not "
                         "the plan's")
    prefix.parent.mkdir(parents=True, exist_ok=True)
    bad = nonfinite_params(ckpt["params"])
    if bad:
        nf = prefix.with_name(prefix.name + ".nonfinite.json")
        C.write_checked(nf, C.json_text(dict(run_id=row["run_id"], step=row["step"], ckpt=Path(row["ckpt"]).name,
                                             ckpt_sha256=ckpt_sha, nonfinite_params=bad)))
        write_sha(prefix, [nf])
        return "nonfinite_weights", time.perf_counter() - t0, None
    materials, comps, info = estimate_point(prep, row, ckpt, ckpt_sha, st, precision)
    gpu = FE.gpu_memory(device)
    point = dict(run_id=meta["run_id"], step=meta["step"], tokens=meta.get("tokens"),
                 lr=dict(matrix_lr=meta.get("matrix_lr"), aux_lr=meta.get("aux_lr"), lr_mult=meta.get("lr_mult")),
                 val_raw=FE.val_losses(row["val_jsonl"], meta["step"]) if row.get("val_jsonl") else None,
                 K=materials["run"]["K"], kappa_w=comps["kappa_w"], probe_mbs=prep["b_mb"], env=T.env_record(device),
                 started_at=t_start, seconds=dict(st.seconds), seconds_total=st.total(), gpu_memory=gpu,
                 code=prep["code"], ckpt=info["ckpt"], ckpt_sha256=info["ckpt_sha256"],
                 probe_seqs_sha256=info["probe_seqs_sha256"], reserved_file=info["reserved_file"],
                 reserved_file_sha256=info["reserved_file_sha256"], params_sha256=info["params_sha256"],
                 precision=info["precision"], role=row["role"], kinds=row["kinds"], plan_sha256=plan_sha,
                 index_in_process=index_in_process, model_reused=index_in_process > 1)
    pt, js = prefix.with_name(prefix.name + ".pt"), prefix.with_name(prefix.name + ".json")
    FE.write_replace(pt, lambda tmp: torch.save(materials, tmp))
    C.write_checked(js, C.json_text(FE.jsonable(dict(point=point, composites=comps))))
    write_sha(prefix, [pt, js])
    del materials, comps, info
    return "estimated", time.perf_counter() - t0, gpu


# ----------------------------------------------------------------------------- the estimate command

def estimate_command(args, *, n, seq_len, compile_on, device):
    t0 = time.perf_counter()
    rec = dict(format=RECORD_FORMAT, status="running", plan=Path(args.plan).name, plan_sha256=None,
               started_at=C.iso(), probe_mbs=args.probe_mbs, prep_seconds=None, rows=[],
               counts={s: 0 for s in STATUSES}, n_rows=None, seconds_total=None, exception_type=None,
               exception_text=None, exception_where=None)

    def save():
        rec["seconds_total"] = time.perf_counter() - t0
        C.write_checked(args.record, C.json_text(rec))
    current = None
    try:
        plan = read_plan(args.plan)
        rec["plan_sha256"] = T.sha256_file(args.plan)
        rec["n_rows"] = len(plan["rows"])
        dev = device if device is not None else FE.gpu_device()
        prep = prepare(args.probe_seqs, args.reserved_dir, args.reserved_json, b_mb=args.probe_mbs, device=dev,
                       compile_on=compile_on, n=n, seq_len=seq_len)
        rec["prep_seconds"] = prep["seconds"]
        save()
        n_rows, estimated = len(plan["rows"]), 0
        for i, row in enumerate(plan["rows"], start=1):
            current = dict(index=i, run_id=row["run_id"], step=row["step"], prefix=row["out_prefix"], status=None,
                           seconds=None, gpu_memory=None)
            status, sec, gpu = do_row(prep, row, plan_sha=rec["plan_sha256"], index_in_process=estimated + 1)
            if status == "estimated":
                estimated += 1
            current.update(status=status, seconds=sec, gpu_memory=gpu)
            rec["rows"].append(current)
            rec["counts"][status] += 1
            current = None
            save()
            print(row_line(i, n_rows, row, status, sec, gpu), flush=True)
        rec["status"] = "complete"
        save()
        return 0
    except Exception as e:  # noqa: BLE001 - the record keeps the type, the text and where; the screen no value
        if current is not None:
            current["status"] = "failed"
            rec["rows"].append(current)
            rec["counts"]["failed"] += 1
            print(row_line(current["index"], rec["n_rows"], current, "failed", None, None), flush=True)
        rec.update(status="failed", exception_type=type(e).__name__, exception_text=str(e),
                   exception_where=FE.exception_where(e))
        save()
        print(f"failed: see {Path(args.record).name}", file=sys.stderr, flush=True)
        return 1


# ----------------------------------------------------------------------------- the compare command

def _number(x):
    """A composite value as written by figb_estimate.jsonable: a number, {"infinite": true[, "sign"]} or
    {"nan": true}."""
    if isinstance(x, dict):
        if x.get("nan"):
            return math.nan
        if x.get("infinite"):
            return -math.inf if x.get("sign") == "negative" else math.inf
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        return float(x)
    raise ValueError(f"not a composite number: {type(x).__name__}")


def rel_diff(x, y):
    """The request's relative difference: |x - y| / max(|x|, |y|); 0 for both 0 or both +inf; +inf when one only is
    non-finite or either is nan."""
    if math.isnan(x) or math.isnan(y):
        return math.inf
    if x == y and (x == 0 or math.isinf(x)):
        return 0.0
    if math.isinf(x) or math.isinf(y):
        return math.inf
    return abs(x - y) / max(abs(x), abs(y))


def _seq(comps, path):
    x = comps
    for k in path:
        x = x[k]
    return _number(x["seq"])


def compare(docs):
    """docs: {"a", "b", "c": the .json documents}. The record (no value)."""
    ids = {k: (d["point"]["run_id"], d["point"]["step"], d["point"]["ckpt_sha256"]) for k, d in docs.items()}
    if len(set(ids.values())) != 1:
        raise ValueError("the three estimates are not of the same run_id, step and ckpt_sha256")
    diffs = {}
    for q in COMPARE_QUANTITIES:
        name = ".".join(q)
        vals = {k: _seq(d["composites"], q) for k, d in docs.items()}
        diffs[name] = {f"{a}-{b}": rel_diff(vals[a], vals[b]) for a, b in PAIRS}
    worst = max(v for d in diffs.values() for v in d.values())
    return dict(format=COMPARE_FORMAT, run_id=ids["a"][0], step=ids["a"][1], ckpt_sha256=ids["a"][2],
                threshold=I5.FIRST_CHECK_REL, relative_differences=diffs, max_relative_difference=worst,
                passed=worst <= I5.FIRST_CHECK_REL)


def compare_command(args):
    try:
        docs = {k: json.loads(Path(getattr(args, k)).read_text()) for k in ("a", "b", "c")}
        rec = compare(docs)
        rec["files"] = {k: dict(name=Path(getattr(args, k)).name, sha256=T.sha256_file(getattr(args, k)))
                        for k in ("a", "b", "c")}
    except Exception as e:  # noqa: BLE001 - type and text only (no value)
        print(f"ERROR: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    C.write_checked(args.out, C.json_text(FE.jsonable(rec)))
    for name, d in rec["relative_differences"].items():
        print(f"{name}: " + ", ".join(f"{k} {v:.3e}" for k, v in d.items()))
    print(f"max relative difference {rec['max_relative_difference']:.3e}, threshold {rec['threshold']:.0e}: "
          + ("passed" if rec["passed"] else "not passed"))
    print(f"written: {Path(args.out).name} sha256 {T.sha256_file(args.out)}")
    return 0 if rec["passed"] else 1


# ----------------------------------------------------------------------------- the command line

def parse(argv):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("estimate")
    p.add_argument("--plan", required=True)
    p.add_argument("--probe-seqs", required=True)
    p.add_argument("--reserved-dir", required=True)
    p.add_argument("--reserved-json", required=True)
    p.add_argument("--probe-mbs", required=True, type=int, choices=FE.MBS_CHOICES)
    p.add_argument("--record", required=True)
    q = sub.add_parser("compare")
    for k in ("a", "b", "c"):
        q.add_argument(f"--{k}", required=True)
    q.add_argument("--out", required=True)
    return ap.parse_args(argv)


def main(argv=None, *, n=FP.PROBE_N, seq_len=T.SEQ_LEN, compile_on=True, device=None):
    """The command line (production values only); the keywords are the tests' way to smaller sizes on the CPU."""
    args = parse(sys.argv[1:] if argv is None else argv)
    if args.cmd == "compare":
        return compare_command(args)
    return estimate_command(args, n=n, seq_len=seq_len, compile_on=compile_on, device=device)


if __name__ == "__main__":
    sys.exit(main())
