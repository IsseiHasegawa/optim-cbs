"""exp07 TODO1 tests 1, 2 and 4 (todo/todo1.md revision 3), run in a process of their own by todo1_run.py (torch).

    python -u todo1_gputests.py data --data <dir> --reserved <reserved_files.json> --out <json>
    python -u todo1_gputests.py ns5 --part random --out <json>
    python -u todo1_gputests.py ns5 --part real --dump <dump_step109.pt> --out <json>
    python -u todo1_gputests.py momtest --config <config.json> --ckpt <ckpt/step0000108.pt> --dump <dump_step109.pt>
        --data <dir> --reserved <reserved_files.json> --step 109 --out <json>

data (test 4): (a) seed 1's first 2 batches of 524,288 are the first 16 batches of 65,536 joined, inputs and targets;
(b) seed 2's stream starts with the first token of fineweb_train_000009.bin; (c) train_exp07.check_data holds (the
reserved files are not in the training folder and the folder holds exactly train_files).
ns5 (test 1): for each matrix C (random: 384x384, 1,536x384, 384x1,536 from a fixed seed; real: the 48 C of the dump):
  - NS5 (train_exp07.zeropower_via_newtonschulz5): max_i |sigma_i(out) - f(s_i)| <= 1e-5, s_i = sigma_i(C) / ||C||_F,
    f = phi^5, phi(x) = a x + b x^3 + c x^5 with train_exp07's (a, b, c); f is not monotonic, so both sets are
    sorted before they are compared;
  - (a) the compiled training path (train_exp07.muon_update_compiled, line 3: beta 0.95, Nesterov, a zero momentum):
    the same criterion, its output divided by muon_update's max(1, rows/cols)^0.5;
  - (b) the SVD polar P (train_exp07.polar_via_svd): max_i |sigma_i(P) - 1| <= 1e-5 and |<C, P> - ||C||_S1| /
    ||C||_S1 <= 1e-5, ||C||_S1 in float64;
  and torch.get_float32_matmul_precision() is "highest" with TF32 off for matmuls. The singular values of the
reference are taken in float64 on the CPU. real also records, never judges (the part 4 request, sec. 3.4), the relative
differences between figb_estimate's a, b and l of each C (from f(s)) and the same read off the NS5 output; only the
differences, not a, b or l.
momtest (test 2, the part 4 request, sec. 3.2): gpucheck seed 1's checkpoint of step k - 1 = 108 in the compiled model,
step k's and step k + 1's batches from the run's data order, the gradient by figb_estimate.gradients (the estimator's
own path) with the run's microbatch; with relative differences of the 48 matrices joined (Frobenius, float64):
  (a) e_a = the larger of g1's and g2's differences from the training's G_raw (the dump), e11 = g1 against g2;
      passed when e_a <= 10 e11 (e11 = 0: e_a <= 1e-6);
  (b) M' = M.lerp(G_raw, 1 - beta), C' = G_raw.lerp(M', beta) in float32 on the device from the checkpoint's momentum:
      both within 1e-6 of the dump's M and C;
  (c) step k + 1's gradient differs from G_raw by at least 10 e_a;
  (d) record only: step k's batch as figb_estimate builds a block (b_mb 8 and 32) against G_raw;
  (e) record only: the checkpoint's 48 matrices and momentum bit for bit against the dump's W_prev and M_prev.
"""
import argparse
import hashlib
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
TOL = 1e-5
RANDOM_SHAPES = ((384, 384), (1536, 384), (384, 1536))
RANDOM_SEED = 20261222
MOMTEST_TOL = 1e-6  # (a) with e11 = 0 and (b)
MOMTEST_FACTOR = 10  # (a) and (c)
MOMTEST_BLOCK_MBS = (8, 32)  # (d): figb_estimate's b_mb choices


def _train():
    if "exp07_train" in sys.modules:
        return sys.modules["exp07_train"]
    spec = importlib.util.spec_from_file_location("exp07_train", HERE / "train_exp07.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["exp07_train"] = mod
    spec.loader.exec_module(mod)
    return mod


T = _train()


def _figb():
    if "exp07_figb_estimate" in sys.modules:
        return sys.modules["exp07_figb_estimate"]
    spec = importlib.util.spec_from_file_location("exp07_figb_estimate", HERE / "figb_estimate.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["exp07_figb_estimate"] = mod
    spec.loader.exec_module(mod)
    return mod


FE = _figb()
f_ns5 = FE.f_ns5  # the part 4 request, sec. 2.5: one f for test 1 and Figure B's estimator, defined there


def svals64(x):
    return torch.linalg.svdvals(x.detach().to("cpu", torch.float64))


def ns5_judge(C, out):
    """max_i |sigma_i(out) - f(s_i)| over the min(m, n) singular values. f is not monotonic on [0, 1] (phi rises to
    x = 0.55 and falls after), so the two sets are each sorted and compared in order: the output's singular values
    against the f(s_i) as sets, which is what NS5 makes of them."""
    s = svals64(C)
    s = s / torch.sqrt((C.detach().to("cpu", torch.float64) ** 2).sum())
    want = torch.sort(f_ns5(s)).values
    have = torch.sort(svals64(out)).values
    if len(want) != len(have):
        raise ValueError(f"{len(have)} singular values of the output, {len(want)} of the input")
    err = float((have - want).abs().max())
    return dict(max_abs_diff=err, passed=err <= TOL)


def svd_judge(C, P):
    c64, p64 = C.detach().to("cpu", torch.float64), P.detach().to("cpu", torch.float64)
    sv = svals64(P)
    nuclear = float(torch.linalg.svdvals(c64).sum())
    inner = float((c64 * p64).sum())
    dev = float((sv - 1).abs().max())
    rel = abs(inner - nuclear) / nuclear
    return dict(max_abs_sv_minus_1=dev, inner=inner, nuclear=nuclear, rel_diff=rel,
                passed=dev <= TOL and rel <= TOL)


def compiled_ns5(C, compiled=True):
    """The training path of line 3: muon_update(_compiled) with beta 0.95, Nesterov, a zero momentum; the NS5 input is
    (1 - 0.95^2) C, the same singular directions and ratios. Its scale factor is taken off."""
    fn = T.muon_update_compiled if compiled else T.muon_update
    grad, mom = C.clone(), torch.zeros_like(C)
    out = fn(grad, mom, 0.95, True, polar="ns5")
    return out / max(1, C.size(-2) / C.size(-1)) ** 0.5


def judge_matrix(name, C, compiled=True):
    rec = dict(name=name, shape=list(C.shape))
    rec["ns5"] = ns5_judge(C, T.zeropower_via_newtonschulz5(C))
    rec["ns5_compiled"] = ns5_judge(C, compiled_ns5(C, compiled))
    rec["svd"] = svd_judge(C, T.polar_via_svd(C))
    rec["passed"] = rec["ns5"]["passed"] and rec["ns5_compiled"]["passed"] and rec["svd"]["passed"]
    return rec


def precision_record():
    prec = torch.get_float32_matmul_precision()
    tf32 = torch.backends.cuda.matmul.allow_tf32
    return dict(float32_matmul_precision=prec, cuda_matmul_allow_tf32=tf32,
                cudnn_allow_tf32=torch.backends.cudnn.allow_tf32, passed=prec == "highest" and tf32 is False)


def random_matrices(device):
    g = torch.Generator(device="cpu").manual_seed(RANDOM_SEED)
    return [(f"random_{m}x{n}", torch.randn(m, n, generator=g, dtype=torch.float32).to(device))
            for m, n in RANDOM_SHAPES]


def ns5_part(part, device, dump=None, compiled=True):
    t0 = time.time()
    if part == "random":
        mats = random_matrices(device)
        source = dict(seed=RANDOM_SEED, shapes=[list(s) for s in RANDOM_SHAPES])
    else:
        obj = torch.load(dump, map_location="cpu", weights_only=True)
        mats = [(name, obj["C"][name].float().to(device)) for name in obj["names"]]
        source = dict(dump=str(dump), dump_sha256=hashlib.sha256(Path(dump).read_bytes()).hexdigest(),
                      step=obj["step"], n=len(mats))
    rows = [judge_matrix(name, C, compiled) for name, C in mats]
    prec = precision_record()
    worst = dict(ns5=max(r["ns5"]["max_abs_diff"] for r in rows),
                 ns5_compiled=max(r["ns5_compiled"]["max_abs_diff"] for r in rows),
                 svd_sv=max(r["svd"]["max_abs_sv_minus_1"] for r in rows),
                 svd_rel=max(r["svd"]["rel_diff"] for r in rows))
    out = dict(part=part, device=str(device), torch=torch.__version__, source=source, tolerance=TOL,
               precision=prec, matrices=rows, worst=worst, passed=all(r["passed"] for r in rows) and prec["passed"])
    if part == "real":
        out["gains"] = gains_check(mats)
    out["seconds"] = time.time() - t0
    return out


def gains_check(mats):
    """The part 4 request, sec. 3.4, record only: for each C, the relative differences between figb_estimate's a, b
    and l (block_constants, from f(s)) and the same read off the training's NS5 output in float64: <C, NS5(C)> /
    ||C||_S1, ||NS5(C)||_S_inf and ||NS5(C)||_F. The estimator computes its constants from f, so this checks on the GPU
    that f gives what NS5 does on the real inputs. Only the differences are kept, never a, b or l themselves."""
    rows = []
    for name, C in mats:
        k = FE.block_constants(C, "ns5")
        O = T.zeropower_via_newtonschulz5(C).detach().to("cpu", torch.float64)
        c = C.detach().to("cpu", torch.float64)
        direct = dict(a=float((c * O).sum() / torch.linalg.svdvals(c).sum()), b=float(torch.linalg.svdvals(O).max()),
                      ell=float(O.square().sum().sqrt()))
        rows.append(dict(name=name, **{f"{x}_rel": abs(k[x] - direct[x]) / abs(direct[x]) for x in ("a", "b", "ell")}))
        del k, direct
    return dict(matrices=rows, max={key: max(r[key] for r in rows) for key in ("a_rel", "b_rel", "ell_rel")})


def data_test(data, reserved, device="cpu"):
    data, reserved = Path(data), Path(reserved)
    out = {}
    try:
        train = T.check_data(data, reserved)
        out["c"] = dict(passed=True, train_files=train)
    except ValueError as e:
        out["c"] = dict(passed=False, error=str(e))
        return dict(tests=out, passed=False)
    files1 = [data / n for n in T.data_order(train, 1)]
    big = T.TokenStream(files1, 524288, T.SEQ_LEN, device)
    small = T.TokenStream(files1, 65536, T.SEQ_LEN, device)
    bx = [big.next_batch() for _ in range(2)]
    sx = [small.next_batch() for _ in range(16)]
    xb = torch.cat([x.reshape(-1) for x, _ in bx])
    yb = torch.cat([y.reshape(-1) for _, y in bx])
    xs = torch.cat([x.reshape(-1) for x, _ in sx])
    ys = torch.cat([y.reshape(-1) for _, y in sx])
    out["a"] = dict(passed=bool(torch.equal(xb.long(), xs.long()) and torch.equal(yb, ys)), tokens=int(xb.numel()))
    files2 = [data / n for n in T.data_order(train, 2)]
    first2 = T.TokenStream(files2, T.SEQ_LEN, T.SEQ_LEN, device).next_batch()[0].reshape(-1)[0].item()
    nine = T._load_data_shard(data / "fineweb_train_000009.bin")[0].item()
    out["b"] = dict(passed=files2[0].name == "fineweb_train_000009.bin" and first2 == nine, first_file=files2[0].name,
                    first_token=int(first2), file9_first_token=int(nine))
    return dict(tests=out, passed=all(v["passed"] for v in out.values()))


def rel_diff(a, b):
    """||a - b||_F / ||b||_F of the matrices joined (b's names), in float64 on the CPU, where the dump's tensors
    are."""
    def f64(x):
        return x.detach().to("cpu", torch.float64)
    num = sum(float((f64(a[n]) - f64(b[n])).square().sum()) for n in b)
    den = sum(float(f64(b[n]).square().sum()) for n in b)
    if den == 0:
        return 0.0 if num == 0 else math.inf
    return math.sqrt(num) / math.sqrt(den)


def judge_a(e_a, e11):
    return e_a <= MOMTEST_TOL if e11 == 0 else e_a <= MOMTEST_FACTOR * e11


def judge_b(rel_m, rel_c):
    return rel_m <= MOMTEST_TOL and rel_c <= MOMTEST_TOL


def judge_c(e_c, e_a):
    return e_c >= MOMTEST_FACTOR * e_a


def momtest(config, ckpt, dump, data, reserved, step, *, device, compile_on=True, seq_len=None,
            block_mbs=MOMTEST_BLOCK_MBS):
    """Test 2 (the part 4 request, sec. 3.2). step is the dump's k (109); seq_len and block_mbs are the tests' (the
    command line has train_exp07's 1,024 and (8, 32)). Raises ValueError when an input is not the run's."""
    t0 = time.time()
    seconds = {}
    precision = T.check_float32_precision()
    cfg = json.loads(Path(config).read_text())
    run = cfg["run"]
    seq_len = T.SEQ_LEN if seq_len is None else seq_len
    B, beta, mbs = run["batch_tokens"], run["mu"], run["microbatch_seqs"]
    dp = torch.load(dump, map_location="cpu", weights_only=True)
    ck = FE.load_ckpt(ckpt)
    meta = ck["meta"]
    if dp["step"] != step or dp["batch_start_token"] != (step - 1) * B or dp["batch_tokens"] != B:
        raise ValueError(f"{Path(dump).name}: step {dp['step']}, batch_start_token {dp['batch_start_token']}, batch "
                         f"{dp['batch_tokens']}; step {step}, {(step - 1) * B} and {B} expected")
    if meta["step"] != step - 1 or meta["run_id"] != run["run_id"]:
        raise ValueError(f"{Path(ckpt).name}: step {meta['step']} of {meta['run_id']}; step {step - 1} of "
                         f"{run['run_id']} expected")
    if dp["mu"] != beta or meta["mu"] != beta or beta <= 0:
        raise ValueError(f"beta: config {beta}, dump {dp['mu']}, checkpoint {meta['mu']} (line 3 expected)")
    model = T.build_model(device, compile_on)
    named = FE.muonh_named(model)
    names = [n for n, _ in named]
    if dp["names"] != names:
        raise ValueError(f"{Path(dump).name}: its names are not the 48 MuonH matrices in order")
    FE.put_params(model, ck["params"])
    want_sha = FE.ckpt_params_sha256(ck["params"], model)
    if T.params_sha256(model) != want_sha:
        raise ValueError("the model's parameters are not the checkpoint's after loading")
    train = T.check_data(data, reserved)
    order = T.data_order(train, run["seed"])
    if order != cfg["data"]["order"]:
        raise ValueError("config.json's data order is not train_exp07.data_order of its seed")
    files = [Path(data) / n for n in order]
    x1, y1 = T.TokenStream(files, B, seq_len, device, start=(step - 1) * B).next_batch()
    x2, y2 = T.TokenStream(files, B, seq_len, device, start=step * B).next_batch()
    seconds["load"] = time.time() - t0

    G = {n: dp["G_raw"][n].to(device=device, dtype=torch.float32) for n in names}
    t = time.time()
    g1 = FE.gradients(model, named, x1, y1, mbs)
    seconds["g1"] = time.time() - t
    t = time.time()
    g2 = FE.gradients(model, named, x1, y1, mbs)
    seconds["g2"] = time.time() - t
    e_g1, e_g2, e11 = rel_diff(g1, G), rel_diff(g2, G), rel_diff(g2, g1)
    e_a = max(e_g1, e_g2)
    a = dict(e_a=e_a, e_g1=e_g1, e_g2=e_g2, e11=e11, passed=judge_a(e_a, e11))
    del g1, g2

    Mp, Cp = {}, {}
    for n in names:
        Mp[n], Cp[n] = FE.nesterov_input(G[n], ck["momentum"][n].to(device=device, dtype=torch.float32), beta)
    rel_m, rel_c = rel_diff(Mp, dp["M"]), rel_diff(Cp, dp["C"])
    b = dict(rel_M=rel_m, rel_C=rel_c, passed=judge_b(rel_m, rel_c))
    del Mp, Cp

    t = time.time()
    g3 = FE.gradients(model, named, x2, y2, mbs)
    seconds["g_next"] = time.time() - t
    e_c = rel_diff(g3, G)
    c = dict(e_c=e_c, passed=judge_c(e_c, e_a))
    del g3

    d = {}
    for bm in block_mbs:
        t = time.time()
        d[str(bm)] = rel_diff(FE.block_gradient(model, named, x1, y1, bm), G)
        seconds[f"block_{bm}"] = time.time() - t
    e = dict(params_equal=all(torch.equal(ck["params"][n], dp["W_prev"][n]) for n in names),
             momentum_equal=all(torch.equal(ck["momentum"][n], dp["M_prev"][n]) for n in names),
             params_unequal=[n for n in names if not torch.equal(ck["params"][n], dp["W_prev"][n])],
             momentum_unequal=[n for n in names if not torch.equal(ck["momentum"][n], dp["M_prev"][n])])
    if T.params_sha256(model) != want_sha:
        raise ValueError("the model's parameters changed during momtest")
    gpu = torch.cuda.get_device_name(device) if device.type == "cuda" else None
    return dict(step=step, run_id=run["run_id"], batch_tokens=B, microbatch_seqs=mbs, beta=beta, seq_len=seq_len,
                device=str(device), gpu=gpu, torch=torch.__version__, cuda=torch.version.cuda,
                compiled=bool(compile_on),
                precision=precision, inputs={k: dict(file=Path(v).name, sha256=T.sha256_file(v))
                                             for k, v in (("config", config), ("ckpt", ckpt), ("dump", dump))},
                a=a, b=b, c=c, d=d, e=e, seconds=dict(seconds, total=time.time() - t0),
                passed=a["passed"] and b["passed"] and c["passed"])


def main(argv=None, *, device=None, compile_on=True, seq_len=None, block_mbs=MOMTEST_BLOCK_MBS):
    """The command line; the keywords are the tests' way to the CPU and small sizes (momtest only)."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("data")
    d.add_argument("--data", required=True)
    d.add_argument("--reserved", required=True)
    d.add_argument("--out", required=True)
    n = sub.add_parser("ns5")
    n.add_argument("--part", required=True, choices=("random", "real"))
    n.add_argument("--dump")
    n.add_argument("--out", required=True)
    m = sub.add_parser("momtest")
    for key in ("--config", "--ckpt", "--dump", "--data", "--reserved", "--out"):
        m.add_argument(key, required=True)
    m.add_argument("--step", required=True, type=int)
    args = ap.parse_args(argv)
    if args.cmd == "data":
        res = data_test(args.data, args.reserved)
    elif args.cmd == "momtest":
        if device is None:
            if not torch.cuda.is_available():
                print("ERROR: momtest runs on the GPU", file=sys.stderr)
                return 1
            device = torch.device("cuda")
        res = momtest(args.config, args.ckpt, args.dump, args.data, args.reserved, args.step, device=device,
                      compile_on=compile_on, seq_len=seq_len, block_mbs=block_mbs)
        Path(args.out).write_text(json.dumps(res, indent=1, allow_nan=False) + "\n")
        print(json.dumps({k: res[k] for k in ("a", "b", "c", "d", "passed")}))
        return 0 if res["passed"] else 1
    else:
        if args.part == "real" and not args.dump:
            ap.error("--part real needs --dump")
        if not torch.cuda.is_available():
            print("ERROR: ns5 runs on the GPU", file=sys.stderr)
            return 1
        res = ns5_part(args.part, torch.device("cuda"), args.dump)
    Path(args.out).write_text(json.dumps(res, indent=1, allow_nan=False) + "\n")
    print(json.dumps(dict(passed=res["passed"], **({"worst": res["worst"]} if "worst" in res else {}))))
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
