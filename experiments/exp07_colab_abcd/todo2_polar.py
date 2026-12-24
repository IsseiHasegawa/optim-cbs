"""exp07 TODO2: line 1's polar candidates (todo/todo2.md "線1のpolarの候補と受け入れの規則" and 決め方 H; the part 10
request of 2026-12-24, sec. 2.6), run in a process of their own (torch).

    python -u todo2_polar.py measure --dump <dump_step109.pt> --dump-sha256 <hex> --out <json>
    python -u todo2_polar.py detcall --dump <dump> --dump-sha256 <hex> [--impls <name,...>] --out <json>
    python -u todo2_polar.py postcheck --dump <dump_step382.pt> --dump-sha256 <hex> --impl <name> --out <json>

The candidates are train_exp07.POLAR_IMPLS (todo2.md's B1a, B1b, B2, B3a, B3b, B4) with the settings fixed there;
"current" is line 1's method before part 10 (train_exp07.polar_many(None, ...): polar_via_svd, one matrix at a time).
Each matrix is judged in float64 on the CPU: (i) max_i |sigma_i(P) - 1|, (ii) |<C, P> - ||C||_S1| / ||C||_S1 (both as
todo1_gputests.svd_judge computes them), (iii) ||P - P_cur||_F / ||P_cur||_F, P_cur the current method's P of the same
input on the same device. Acceptance 2: (i) and (ii) <= 1e-6; acceptance 3: (iii) <= 1e-6.

measure: the dump's SHA-256 must be --dump-sha256, and outside the test mode the dump has the 48 MuonH matrices (32 of
384x384, 8 of 1,536x384, 8 of 384x1,536). The 99 inputs (float32, on the measuring device): todo1_gputests'
3 random matrices (one call each), the dump's 48 C (one call) and its 48 G_raw (one call). The time: G_raw's 48
matrices in one call, 1 warm-up call, then 5 calls each between a synchronize and time.perf_counter() (the copies to
the CPU and back are in the call); a method that raises has no time. The rule: of the six candidates that meet 2 and 3
on all 99 matrices and whose median time is shorter than the current method's, the shortest median, ties to the
earlier in POLAR_IMPLS; none: null (the current method stays).
detcall (決め方 H): CUBLAS_WORKSPACE_CONFIG=:4096:8 and deterministic algorithms first (as train_exp07.py
--deterministic), then the current method and each of --impls (none when omitted) called once on G_raw's 48 matrices;
whether each raised is recorded, P is not judged.
postcheck (todo2.md "方法を替えた場合は…"): a line-1 run's dump (polar "svd", mu 0.0, polar_impl --impl); --impl and the
current method on its 48 G_raw, judged by 2 and 3; passed only when every matrix meets both.

Outside the test mode (exp07_common.test_mode()) a command starts only with CUDA and train_exp07's float32 check; in
the test mode it runs on the CPU. A command that does not start writes nothing and exits with 2; --out must not exist
(a record is never overwritten). No training loss is read or written.
"""
import argparse
import importlib.util
import math
import os
import statistics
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


C = _load("exp07_common", "exp07_common")
T = _load("train_exp07", "exp07_train")  # the alias todo1_gputests uses, so both share one module
G = _load("todo1_gputests", "exp07_todo1_gputests_tool")

SV_TOL = 1e-6  # acceptance 2: (i)
INNER_TOL = 1e-6  # acceptance 2: (ii)
CUR_TOL = 1e-6  # acceptance 3: (iii)
TIME_WARMUP = 1
TIME_REPS = 5
N_MATRICES = 48
SHAPES = {(384, 384): 32, (1536, 384): 8, (384, 1536): 8}
CURRENT = "current"
CURRENT_SETTINGS = dict(orientation="as given", grouped_by_shape=False, dtype="float64",
                        call="train_exp07.polar_via_svd: torch.linalg.svd(G.double(), full_matrices=False), one matrix"
                             " at a time on the inputs' device", P="U V^T")
EXIT_REFUSED = 2


class Refused(Exception):
    """The command does not start; nothing is written."""


def symbol(impl):
    return CURRENT if impl is None else T.POLAR_IMPL_SYMBOLS[impl]


def name_of(impl):
    return CURRENT if impl is None else impl


def settings_of(impl):
    return dict(CURRENT_SETTINGS) if impl is None else dict(T.POLAR_IMPL_SETTINGS[impl])


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _num(x):
    """A finite float for the strict JSON, else None."""
    return float(x) if x is not None and math.isfinite(float(x)) else None


def _error(e):
    return dict(type=type(e).__name__, message=str(e))


def device_or_refuse():
    if C.test_mode():
        return torch.device("cpu")
    if not torch.cuda.is_available():
        raise Refused("no CUDA: the candidates are measured on the GPU")
    try:
        T.check_float32_precision()
    except RuntimeError as e:
        raise Refused(str(e))
    return torch.device("cuda", 0)


def load_dump(path, sha256):
    path = Path(path)
    if not path.is_file():
        raise Refused(f"no dump at {path}")
    found = T.sha256_file(path)
    if found != sha256.lower():
        raise Refused(f"the dump's SHA-256 is {found}, not --dump-sha256 {sha256}")
    obj = torch.load(path, map_location="cpu", weights_only=True)
    names = obj.get("names") if isinstance(obj, dict) else None
    if not (isinstance(names, list) and names and all(n in obj.get(k, {}) for k in ("G_raw", "C") for n in names)):
        raise Refused(f"{path.name} is not a train_exp07 dump with names, G_raw and C")
    if not C.test_mode():
        for key in ("G_raw", "C"):
            counts = {}
            for n in names:
                counts[tuple(obj[key][n].shape)] = counts.get(tuple(obj[key][n].shape), 0) + 1
            if len(names) != N_MATRICES or counts != SHAPES:
                raise Refused(f"{path.name}: {len(names)} names and {key} shapes {counts}, not the 48 MuonH matrices"
                              f" {SHAPES}")
    return obj, found


def dump_record(path, sha, obj):
    return dict(path=str(Path(path).resolve()), sha256=sha, step=obj.get("step"), mu=obj.get("mu"),
                polar=obj.get("polar"), polar_impl=obj.get("polar_impl"), batch_tokens=obj.get("batch_tokens"),
                n_matrices=len(obj["names"]))


def versions():
    own = Path(__file__).resolve()
    gt = HERE / "todo1_gputests.py"
    return dict(train_exp07=T.code_record(), todo2_polar=dict(path=str(own), sha256=T.sha256_file(own)),
                todo1_gputests=dict(path=str(gt), sha256=T.sha256_file(gt)), torch=torch.__version__,
                cuda=torch.version.cuda)


def header(command, device, argv):
    return dict(tool="todo2_polar.py", command=command, argv=list(sys.argv if argv is None else argv),
                test_mode=C.test_mode(), started_at=C.iso(), version=versions(), env=T.env_record(device),
                gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                precision=G.precision_record())


def call(impl, mats, ns_max_iter=None):
    """One call of a method on a list; (P list, None) or (None, the exception's type and text)."""
    try:
        P = T.polar_many(impl, mats, ns_max_iter=ns_max_iter)
        return P, None
    except Exception as e:
        return None, _error(e)


def judge(C_in, P, P_cur):
    """(i), (ii) and (iii) of one matrix in float64 on the CPU, with acceptances 2 and 3."""
    row = dict(sv_minus_1_max=None, inner_rel=None, cur_rel=None)
    if not bool(torch.isfinite(P).all()):
        row["judge_error"] = "P has NaN or Inf"
        return dict(row, accept2=False, accept3=False)
    try:
        j = G.svd_judge(C_in, P)
        row.update(sv_minus_1_max=_num(j["max_abs_sv_minus_1"]), inner_rel=_num(j["rel_diff"]))
    except Exception as e:
        row["judge_error"] = f"{type(e).__name__}: {e}"
    if P_cur is not None:
        p, q = P.detach().to("cpu", torch.float64), P_cur.detach().to("cpu", torch.float64)
        row["cur_rel"] = _num((p - q).square().sum().sqrt() / q.square().sum().sqrt())
    else:
        row["cur_error"] = "the current method raised on this call"
    accept2 = (row["sv_minus_1_max"] is not None and row["sv_minus_1_max"] <= SV_TOL
               and row["inner_rel"] is not None and row["inner_rel"] <= INNER_TOL)
    accept3 = row["cur_rel"] is not None and row["cur_rel"] <= CUR_TOL
    return dict(row, accept2=accept2, accept3=accept3)


def time_method(impl, mats, device, ns_max_iter=None):
    """1 warm-up call, then TIME_REPS calls, each between a synchronize and time.perf_counter(); no time when the
    method raises."""
    try:
        for _ in range(TIME_WARMUP):
            T.polar_many(impl, mats, ns_max_iter=ns_max_iter)
        times = []
        for _ in range(TIME_REPS):
            sync(device)
            t = time.perf_counter()
            T.polar_many(impl, mats, ns_max_iter=ns_max_iter)
            sync(device)
            times.append(time.perf_counter() - t)
        return dict(times_s=times, median_s=statistics.median(times), time_error=None)
    except Exception as e:
        return dict(times_s=None, median_s=None, time_error=_error(e))


def choose(candidates, current_median):
    """The rule: candidates are the six methods' {name, accept2, accept3, median_s}. Returns (name or None, reason,
    the names that met 2 and 3 with a time)."""
    ok = [r for r in candidates if r["accept2"] and r["accept3"] and r["median_s"] is not None]
    names = [r["name"] for r in ok]
    if current_median is None:
        return None, "the current method has no time (it raised), so no candidate is shorter than it", names
    faster = [r for r in ok if r["median_s"] < current_median]
    if not faster:
        why = "no candidate met 2 and 3 on all 99 matrices" if not ok else \
            "no candidate that met 2 and 3 has a median time shorter than the current method's"
        return None, why, names
    order = {n: i for i, n in enumerate(T.POLAR_IMPLS)}
    best = min(faster, key=lambda r: (r["median_s"], order[r["name"]]))
    return best["name"], (f"the shortest median time ({best['median_s']!r} s, the current method's"
                          f" {current_median!r} s) of the candidates that met 2 and 3 on all 99 matrices"), names


def measure(dump, dump_sha256, *, device, argv=None, ns_max_iter=None):
    t0 = time.perf_counter()
    obj, sha = load_dump(dump, dump_sha256)
    out = header("measure", device, argv)
    names = obj["names"]
    calls = [("random", [(n, m.to(device))]) for n, m in G.random_matrices(device)]
    calls += [(key, [(f"{key}/{n}", obj[key][n].to(device=device, dtype=torch.float32)) for n in names])
              for key in ("C", "G_raw")]
    methods = []
    P_cur_calls = None
    for impl in (None,) + T.POLAR_IMPLS:
        rows, call_rows, P_calls = [], [], []
        for k, (group, mats) in enumerate(calls):
            P, err = call(impl, [m for _, m in mats], ns_max_iter)
            P_calls.append(P)
            call_rows.append(dict(group=group, n=len(mats), error=err))
            for j, (mname, m) in enumerate(mats):
                base = dict(input=mname, group=group, shape=list(m.shape))
                if err is not None:
                    rows.append(dict(base, sv_minus_1_max=None, inner_rel=None, cur_rel=None, error=err,
                                     accept2=False, accept3=False))
                else:
                    cur = P if impl is None else P_cur_calls[k]  # the current method's P of this call, or None
                    rows.append(dict(base, **judge(m, P[j], None if cur is None else cur[j]), error=None))
        if impl is None:
            P_cur_calls = P_calls
        timing = time_method(impl, [m for _, m in calls[-1][1]], device, ns_max_iter)
        worst = {key: max((r[key] for r in rows if r[key] is not None), default=None)
                 for key in ("sv_minus_1_max", "inner_rel", "cur_rel")}
        methods.append(dict(name=name_of(impl), todo2=symbol(impl), settings=settings_of(impl), calls=call_rows,
                            matrices=rows, accept2=all(r["accept2"] for r in rows),
                            accept3=all(r["accept3"] for r in rows),
                            failed2=sum(not r["accept2"] for r in rows), failed3=sum(not r["accept3"] for r in rows),
                            worst=worst, **timing))
        del P_calls
    current = methods[0]
    chosen, reason, eligible = choose(methods[1:], current["median_s"])
    out.update(dump=dump_record(dump, sha, obj), n_inputs=sum(len(m) for _, m in calls),
               criteria=dict(sv_minus_1_max=SV_TOL, inner_rel=INNER_TOL, cur_rel=CUR_TOL,
                             time=f"G_raw's {len(names)} matrices in one call: {TIME_WARMUP} warm-up call, then"
                                  f" {TIME_REPS} calls between synchronizes; the median",
                             rule="of the six candidates meeting 2 and 3 on every input with a median shorter than"
                                  " the current method's, the shortest median; ties to the earlier in POLAR_IMPLS;"
                                  " none: null"),
               polar_impls=list(T.POLAR_IMPLS), methods=methods,
               choice=dict(polar_impl=chosen, todo2=None if chosen is None else symbol(chosen), reason=reason,
                           met_2_and_3_with_a_time=eligible, current_median_s=current["median_s"]),
               ended_at=C.iso(), seconds=time.perf_counter() - t0)
    return out


def set_deterministic():
    """train_exp07.py --deterministic's two lines, before any CUDA use (whether CUDA was initialized is recorded)."""
    before = torch.cuda.is_initialized()
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    return dict(cublas_workspace_config=os.environ["CUBLAS_WORKSPACE_CONFIG"],
                deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                cuda_initialized_before=before)


def detcall(dump, dump_sha256, impls, *, device, deterministic, argv=None):
    t0 = time.perf_counter()
    obj, sha = load_dump(dump, dump_sha256)
    out = header("detcall", device, argv)
    mats = [obj["G_raw"][n].to(device=device, dtype=torch.float32) for n in obj["names"]]
    rows = []
    for impl in [None] + list(impls):
        try:
            T.polar_many(impl, mats)
            sync(device)
            rows.append(dict(name=name_of(impl), todo2=symbol(impl), raised=False, error=None))
        except Exception as e:
            rows.append(dict(name=name_of(impl), todo2=symbol(impl), raised=True, error=_error(e)))
    out.update(dump=dump_record(dump, sha, obj), deterministic=deterministic, inputs=f"G_raw's {len(mats)} matrices",
               methods=rows, ended_at=C.iso(), seconds=time.perf_counter() - t0)
    return out


def postcheck(dump, dump_sha256, impl, *, device, argv=None, ns_max_iter=None):
    t0 = time.perf_counter()
    obj, sha = load_dump(dump, dump_sha256)
    if obj.get("polar") != "svd" or obj.get("mu") != 0.0 or obj.get("polar_impl") != impl:
        raise Refused(f"the dump has polar {obj.get('polar')!r}, mu {obj.get('mu')!r} and polar_impl"
                      f" {obj.get('polar_impl')!r}, not a line-1 run's (svd, 0.0) with {impl!r}")
    out = header("postcheck", device, argv)
    mats = [(f"G_raw/{n}", obj["G_raw"][n].to(device=device, dtype=torch.float32)) for n in obj["names"]]
    P_cur, err_cur = call(None, [m for _, m in mats])
    P, err = call(impl, [m for _, m in mats], ns_max_iter)
    rows = []
    for j, (mname, m) in enumerate(mats):
        base = dict(input=mname, shape=list(m.shape))
        if err is not None:
            rows.append(dict(base, sv_minus_1_max=None, inner_rel=None, cur_rel=None, error=err, accept2=False,
                             accept3=False))
        else:
            rows.append(dict(base, **judge(m, P[j], None if P_cur is None else P_cur[j]), error=None))
    out.update(dump=dump_record(dump, sha, obj), polar_impl=impl, todo2=symbol(impl), settings=settings_of(impl),
               criteria=dict(sv_minus_1_max=SV_TOL, inner_rel=INNER_TOL, cur_rel=CUR_TOL), error=err,
               current_error=err_cur, matrices=rows, failed2=sum(not r["accept2"] for r in rows),
               failed3=sum(not r["accept3"] for r in rows),
               passed=all(r["accept2"] and r["accept3"] for r in rows), ended_at=C.iso(),
               seconds=time.perf_counter() - t0)
    return out


def _impl_list(text):
    names = [x for x in text.split(",")]
    if not names or any(n not in T.POLAR_IMPLS for n in names) or len(set(names)) != len(names):
        raise argparse.ArgumentTypeError(f"{text!r} is not a list of distinct names of {list(T.POLAR_IMPLS)}")
    return names


def _impl(text):
    if text not in T.POLAR_IMPLS:
        raise argparse.ArgumentTypeError(f"{text!r} is not one of {list(T.POLAR_IMPLS)}")
    return text


def main(argv=None, *, ns_max_iter=None):
    """The command line; ns_max_iter is the tests' smaller cap of ns_converged (the command line has the fixed 100)."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    parsers = {cmd: sub.add_parser(cmd) for cmd in ("measure", "detcall", "postcheck")}
    for p in parsers.values():
        p.add_argument("--dump", required=True)
        p.add_argument("--dump-sha256", required=True)
        p.add_argument("--out", required=True)
    # part 11: optional, so that the current method alone is called when no candidate met 2 and 3 (rule H needs it)
    parsers["detcall"].add_argument("--impls", default=[], type=_impl_list)
    parsers["postcheck"].add_argument("--impl", required=True, type=_impl)
    args = ap.parse_args(argv)
    deterministic = set_deterministic() if args.cmd == "detcall" else None  # before any CUDA use
    try:
        if Path(args.out).exists():
            raise Refused(f"{args.out} exists: a record is not overwritten")
        device = device_or_refuse()
        if args.cmd == "measure":
            res = measure(args.dump, args.dump_sha256, device=device, argv=argv, ns_max_iter=ns_max_iter)
        elif args.cmd == "detcall":
            res = detcall(args.dump, args.dump_sha256, args.impls, device=device, deterministic=deterministic,
                          argv=argv)
        else:
            res = postcheck(args.dump, args.dump_sha256, args.impl, device=device, argv=argv,
                            ns_max_iter=ns_max_iter)
    except Refused as e:
        print(f"todo2_polar {args.cmd}: not started: {e}", file=sys.stderr)
        return EXIT_REFUSED
    C.write_checked(args.out, C.json_text(res))
    if args.cmd == "measure":
        for m in res["methods"]:
            med = "null" if m["median_s"] is None else f"{m['median_s']:.4f} s"
            print(f"{m['name']:13s} {m['todo2']:7s} acceptance 2 {'passed' if m['accept2'] else 'failed'},"
                  f" acceptance 3 {'passed' if m['accept3'] else 'failed'}, median {med}")
        print(f"chosen: {res['choice']['polar_impl']}")
    elif args.cmd == "detcall":
        for m in res["methods"]:
            print(f"{m['name']:13s} {'raised ' + m['error']['type'] if m['raised'] else 'no exception'}")
    else:
        print(f"postcheck {res['polar_impl']}: {'passed' if res['passed'] else 'failed'}"
              f" (failed 2: {res['failed2']}, failed 3: {res['failed3']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
