"""exp07 TODO6 (Figure C): the decision-point estimator process (todo/todo6.md "固定する条件" の推定; the part 19a request
of 2026-12-27, sec. 3).

    python -u todo6_estimate.py serve --probe-seqs <json> --reserved-dir <dir> --reserved-json <json> --probe-mbs 8
        --process-log <jsonl> [--no-compile]

todo5_estimate.prepare runs once (the model, the 48 matrices, the probe tensors); then one line "ready" goes to the
stdout (no value). Each line of the stdin is a row (run_id, step, tokens, role, kinds, ckpt, ckpt_sha256, out_prefix,
val_jsonl): its checkpoint's SHA-256 and figb_estimate.load_ckpt's meta run_id, step and tokens are checked first (the
answer refused when one is not the row's), then todo5_estimate.do_row(prep, row, plan_sha=None, index_in_process=<the
estimates of this process + 1>), unchanged, writes <prefix>.pt, .json and .sha256.json. One answer line per row: kind
answer, status (estimated, skipped_done, nonfinite_weights, refused or failed), the seconds, the GPU memory, the files
<prefix>.sha256.json names with their SHA-256, the row's SHA-256 (in place of plan_sha) and, for failed, the exception's
type and where it was raised. An exception in a row answers failed and ends the process with exit code 1 (the next row
is not started); an exception in the preparation ends it with 1 and no ready line. The end of the stdin ends it with 0.
Answers and process records carry no value: no loss, step, token or estimate.

The process records (--process-log, todo6_train.ProcessLog): process_start (role estimate), alive, a row per request
(index, status, seconds, GPU memory, the row's SHA-256) and process_end.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import signal
import sys
import time
from pathlib import Path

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
TE = _load("todo5_estimate", "exp07_todo5_estimate")
TR = _load("todo6_train", "exp07_todo6_train")

ROW_KEYS = ("run_id", "step", "tokens", "role", "kinds", "ckpt", "ckpt_sha256", "out_prefix", "val_jsonl")


def code_sha256():
    return {name: T.sha256_file(HERE / name) for name in ("todo6_estimate.py", "todo5_estimate.py",
                                                          "figb_estimate.py", "figb_probe.py")}


def files_of(prefix):
    """The files <prefix>.sha256.json names with their SHA-256 (do_row has checked or written them)."""
    sha_file = prefix.with_name(prefix.name + ".sha256.json")
    return json.loads(sha_file.read_text()) if sha_file.is_file() else {}


def refused(row):
    """The checks of do_row's (b) and (c), made before do_row: None, or the reason's kind (no value)."""
    if not Path(row["ckpt"]).is_file() or T.sha256_file(row["ckpt"]) != row["ckpt_sha256"]:
        return "ckpt_sha256"
    meta = FE.load_ckpt(row["ckpt"])["meta"]
    if meta.get("run_id") != row["run_id"] or meta.get("step") != row["step"] or meta.get("tokens") != row["tokens"]:
        return "ckpt_meta"
    return None


class _Terminated(Exception):
    """SIGTERM from the training process (todo6_train.Estimator.stop)."""


_ending = False  # set once the process writes its end: a SIGTERM then is ignored, so process_end is written


def serve(args, *, n, seq_len, compile_on, device, stdin, stdout, argv):
    process = Path(args.process_log).stem
    plog = TR.ProcessLog(args.process_log, process)
    plog.start("estimate", argv, code_sha256())

    def say(obj):
        stdout.write(json.dumps(obj) + "\n")
        stdout.flush()
    code, ended_by, err = 1, "exception", None
    try:
        try:
            dev = device if device is not None else FE.gpu_device()
            prep = TE.prepare(args.probe_seqs, args.reserved_dir, args.reserved_json, b_mb=args.probe_mbs, device=dev,
                              compile_on=compile_on, n=n, seq_len=seq_len)
        except Exception as e:  # noqa: BLE001 - no ready line; the record keeps the type and where
            code, ended_by, err = 1, "prepare_failed", TR.error_of(e)
            return code
        say(dict(kind="ready", seconds=prep["seconds"], gpu_memory=FE.gpu_memory(dev)))
        estimated = 0
        index = 0
        for line in stdin:
            if not line.strip():
                continue
            index += 1
            row_sha = hashlib.sha256(line.strip().encode()).hexdigest()
            t0 = time.perf_counter()
            try:
                row = json.loads(line)
                missing = [k for k in ROW_KEYS if k not in row]
                if missing:
                    raise ValueError(f"the row lacks {missing}")
                why = refused(row)
                if why is not None:
                    ans = dict(kind="answer", status="refused", reason=why, seconds=time.perf_counter() - t0,
                               gpu_memory=None, files={}, row_sha256=row_sha)
                else:
                    status, sec, gpu = TE.do_row(prep, row, plan_sha=None, index_in_process=estimated + 1)
                    if status == "estimated":
                        estimated += 1
                    ans = dict(kind="answer", status=status, seconds=sec, gpu_memory=gpu,
                               files=files_of(Path(row["out_prefix"])), row_sha256=row_sha)
            except Exception as e:  # noqa: BLE001 - answered failed; the process ends (todo5_estimate's rule)
                err = TR.error_of(e)
                say(dict(kind="answer", status="failed", seconds=time.perf_counter() - t0,
                         gpu_memory=FE.gpu_memory(dev), files={}, row_sha256=row_sha, exception_type=err["type"],
                         exception_where=err["where"]))
                plog.row("request", index=index, status="failed", seconds=time.perf_counter() - t0,
                         gpu_memory=FE.gpu_memory(dev), row_sha256=row_sha)
                code, ended_by = 1, "row_failed"
                return code
            plog.row("request", index=index, status=ans["status"], seconds=ans["seconds"],
                     gpu_memory=ans["gpu_memory"], row_sha256=row_sha)
            say(ans)
        code, ended_by = 0, "stdin_closed"
        return code
    except _Terminated:
        code, ended_by = 0, "terminated"
        return code
    except BaseException as e:  # noqa: BLE001 - every exit after process_start has its process_end
        code, ended_by, err = 1, "exception", TR.error_of(e)
        return code
    finally:
        global _ending
        _ending = True
        plog.end(code, ended_by, err)


def parse(argv):
    ap = argparse.ArgumentParser(description="exp07 TODO6: the decision-point estimator process.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("serve")
    p.add_argument("--probe-seqs", required=True)
    p.add_argument("--reserved-dir", required=True)
    p.add_argument("--reserved-json", required=True)
    p.add_argument("--probe-mbs", required=True, type=int, choices=FE.MBS_CHOICES)
    p.add_argument("--process-log", required=True)
    p.add_argument("--no-compile", action="store_true")
    return ap.parse_args(argv)


def _on_term(signum, frame):
    if not _ending:
        raise _Terminated()


def main(argv=None, *, n=FP.PROBE_N, seq_len=T.SEQ_LEN, compile_on=True, device=None, stdin=None, stdout=None):
    """The command line (production values only); the keywords are the tests' way to small sizes on the CPU. Without
    stdin and stdout (the command line) the answers go to the original stdout and every other print to the stderr,
    and SIGTERM ends the process with its process_end."""
    argv = list(sys.argv[1:] if argv is None else argv)
    args = parse(argv)
    if stdout is None:
        stdout = os.fdopen(os.dup(1), "w")
        os.dup2(2, 1)
        sys.stdout = sys.stderr
        signal.signal(signal.SIGTERM, _on_term)
    if stdin is None:
        stdin = sys.stdin
    return serve(args, n=n, seq_len=seq_len, compile_on=compile_on and not args.no_compile, device=device,
                 stdin=stdin, stdout=stdout, argv=argv)


if __name__ == "__main__":
    sys.exit(main())
