"""exp07 TODO1 tests 1 and 4 (todo/todo1.md revision 3), run in a process of their own by todo1_run.py (torch).

    python -u todo1_gputests.py data --data <dir> --reserved <reserved_files.json> --out <json>
    python -u todo1_gputests.py ns5 --part random --out <json>
    python -u todo1_gputests.py ns5 --part real --dump <dump_step109.pt> --out <json>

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
reference are taken in float64 on the CPU.
"""
import argparse
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
TOL = 1e-5
RANDOM_SHAPES = ((384, 384), (1536, 384), (384, 1536))
RANDOM_SEED = 20261222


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
    return dict(part=part, device=str(device), torch=torch.__version__, source=source, tolerance=TOL,
                precision=prec, matrices=rows, worst=worst, seconds=time.time() - t0,
                passed=all(r["passed"] for r in rows) and prec["passed"])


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


def main(argv=None):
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
    args = ap.parse_args(argv)
    if args.cmd == "data":
        res = data_test(args.data, args.reserved)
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
