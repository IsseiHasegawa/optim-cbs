"""Log the 2026-09-25 diagnostics to W&B (group "diagnostics", run "diag_2026-09-25").

These checks were first run by hand on the Bridges-2 login node and the Mac (notebook/2026-09-25.md).
This script re-runs them so that the numbers in W&B come straight from code:
  1. train.bin read time on Ocean with the memmap reader used by train.py before 07432df: random unread
     sequences, re-reading cached sequences, one contiguous block, and a sequential 1 GiB read.
     These are NEW measurements (seed --seed, not used before), so they differ somewhat from the notebook.
  2. Job 47052691: fp32 deterministic runs, memmap vs in-memory -> final weights and optimizer state.
  3. Determinism warnings in the correctness logs (46980411: warn_only=True, 47052690: warn_only=False).
  4. scripts/compare_results.py on paper/experiments (whole-name and legacy skip rules; run as a
     subprocess, so the exact committed code is used) and the B(1-R) values of general_curvature.json.
Run from anywhere on a login node (no GPU, no SU):
  $PROJECT/envs/soap/bin/python scripts/log_diagnostics_2026-09-25.py
"""
import argparse
import json
import os
import platform
import re
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
PROJECT = Path(os.environ.get("PROJECT", "."))
LINE = re.compile(r"^(\S+\.json): (MATCH|CHECK)\s+\(values compared: (\d+), mismatches: (\d+), "
                  r"keys in only one file: (\d+)\)")


def git_commit():
    try:
        out = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True,
                                      stderr=subprocess.DEVNULL).strip()
        dirty = subprocess.check_output(["git", "-C", str(REPO), "status", "--porcelain"], text=True,
                                        stderr=subprocess.DEVNULL).strip()
        return out + ("-dirty" if dirty else "")
    except Exception:
        return None


def io_timing(path, seed, seq_len=1024):
    from train import TokenStream  # the reader used by the training runs
    s = TokenStream(path, seq_len, seed, in_memory=False)
    rows = []
    for n in (16, 256, 1024):
        t = time.time(); s.take(n); dt = time.time() - t
        rows.append(["random_unread", n, dt, 1000 * dt / n])
    s.cursor = 0
    t = time.time(); s.take(1296); dt = time.time() - t
    rows.append(["cached_reread", 1296, dt, 1000 * dt / 1296])
    start = s.n_seq - 20000  # the morning check used n_seq - 5000
    t = time.time(); s.gather(np.arange(start, start + 1024)); dt = time.time() - t
    rows.append(["contiguous", 1024, dt, 1000 * dt / 1024])
    # sequential 1 GiB from 6 GiB into the file (the morning dd read 1 GiB from 3.2 GB)
    chunk, total, offset, got = 16 << 20, 1 << 30, 6 << 30, 0
    t = time.time()
    with open(path, "rb", buffering=0) as f:
        f.seek(offset)
        while got < total:
            b = f.read(chunk)
            if not b:
                break
            got += len(b)
    dt = time.time() - t
    seq = dict(n_seq=int(s.n_seq), sequential_bytes=got, sequential_s=dt,
               sequential_MBps=got / 1e6 / dt if dt > 0 else None,
               file_bytes=os.path.getsize(path))
    return rows, seq


def equiv_weights(job):
    import torch
    d = PROJECT / "equiv_ckpt" / str(job)
    a = torch.load(d / "equiv_fp32_det_no-data-in-memory" / "final.pt", map_location="cpu", weights_only=False)
    b = torch.load(d / "equiv_fp32_det_data-in-memory" / "final.pt", map_location="cpu", weights_only=False)

    def tensors(o):
        if torch.is_tensor(o):
            yield o
        elif isinstance(o, dict):
            for v in o.values():
                yield from tensors(v)
        elif isinstance(o, (list, tuple)):
            for v in o:
                yield from tensors(v)

    wdiff = max((a["model"][k].double() - b["model"][k].double()).abs().max().item() for k in a["model"])
    sa = [t for t in tensors(a["optimizer"]["state"]) if t.is_floating_point()]
    sb = [t for t in tensors(b["optimizer"]["state"]) if t.is_floating_point()]
    assert len(sa) == len(sb), "different optimizer state structure"
    odiff = max((x.double() - y.double()).abs().max().item() for x, y in zip(sa, sb))
    return dict(job=job, max_abs_weight_diff=wdiff, max_abs_optimizer_state_diff=odiff,
                n_weight_tensors=len(a["model"]), n_state_tensors=len(sa),
                cursor_memmap=a["cursor"], cursor_in_memory=b["cursor"], step_memmap=a["step"], step_in_memory=b["step"],
                args_that_differ=sorted(k for k in a["args"] if a["args"][k] != b["args"].get(k)))


def determinism_warnings(job):
    logs = sorted((PROJECT / "correctness" / str(job)).glob("*.log"))
    lines = [l for p in logs for l in p.read_text(errors="replace").splitlines() if "deterministic" in l.lower()]
    kinds = sorted({re.sub(r"^.*?UserWarning: ", "", l)[:200] for l in lines})
    return dict(job=job, n_logs=len(logs), n_lines=len(lines), kinds=kinds)


def compare_results(legacy):
    cmd = [sys.executable, str(REPO / "scripts" / "compare_results.py")] + (["--legacy-skip"] if legacy else [])
    out = subprocess.run(cmd, cwd=REPO / "paper", capture_output=True, text=True, check=True).stdout
    rows = [[m[1], "legacy" if legacy else "whole-name", m[2], int(m[3]), int(m[4]), int(m[5])]
            for m in (LINE.match(l) for l in out.splitlines()) if m]
    return rows, out


def b_one_minus_r():
    exp = REPO / "paper" / "experiments"
    a = json.loads((exp / "results" / "general_curvature.json").read_text())["rows"]
    b = json.loads((exp / "results_rerun_mac" / "general_curvature.json").read_text())["rows"]
    rows = []
    for i, (ra, rb) in enumerate(zip(a, b)):
        fields = {k: v for k, v in ra.items() if isinstance(v, (int, float, str)) and k != "B_times_one_minus_R"}
        rows.append([i, ra["B_times_one_minus_R"], rb["B_times_one_minus_R"],
                     rb["B_times_one_minus_R"] - ra["B_times_one_minus_R"], json.dumps(fields)[:300]])
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=998, help="TokenStream seed for the I/O test (not used before)")
    p.add_argument("--train-bin", default=str(PROJECT / "data" / "fineweb_edu_gpt2" / "train.bin"))
    p.add_argument("--equiv-job", type=int, default=47052691)
    p.add_argument("--warn-jobs", type=int, nargs="+", default=[46980411, 47052690])
    p.add_argument("--no-wandb", action="store_true")
    args = p.parse_args()

    config = dict(git_commit=git_commit(), host=socket.gethostname(), python=platform.python_version(),
                  numpy=np.__version__, seed=args.seed, train_bin=args.train_bin, equiv_job=args.equiv_job,
                  warn_jobs=args.warn_jobs, started=time.strftime("%Y-%m-%d %H:%M:%S %Z"),
                  note="re-run of the 2026-09-25 manual checks; I/O numbers are new measurements on this host")
    io_rows, seq = io_timing(args.train_bin, args.seed)
    equiv = equiv_weights(args.equiv_job)
    warns = [determinism_warnings(j) for j in args.warn_jobs]
    cmp_rows, cmp_text = [], ""
    for legacy in (False, True):
        r, t = compare_results(legacy)
        cmp_rows += r
        cmp_text += t
    bmr = b_one_minus_r()

    print(json.dumps(dict(config=config, io=io_rows, sequential=seq, equiv=equiv, warnings=warns,
                          compare=cmp_rows), indent=2, default=str))
    if args.no_wandb:
        return
    import wandb
    run = wandb.init(entity="hasegawa01-allegheny-college", project="soap-cbs", group="diagnostics",
                     name="diag_2026-09-25", job_type="diagnostics", config=config)
    run.log({
        "io_timing": wandb.Table(columns=["read", "n_seq", "seconds", "ms_per_seq"], data=io_rows),
        "determinism_warnings": wandb.Table(columns=["job", "n_logs", "n_lines", "kinds"],
                                            data=[[w["job"], w["n_logs"], w["n_lines"], " | ".join(w["kinds"])]
                                                  for w in warns]),
        "compare_results": wandb.Table(columns=["file", "rule", "verdict", "values_compared", "mismatches",
                                                "keys_only_in_one"], data=cmp_rows),
        "general_curvature_B_one_minus_R": wandb.Table(columns=["row", "original", "rerun", "rerun_minus_original",
                                                                "row_fields"], data=bmr),
    })
    run.summary.update({f"io/{k}": v for k, v in seq.items()})
    run.summary.update({f"equiv/{k}": v for k, v in equiv.items()})
    for w in warns:
        run.summary[f"warnings/{w['job']}_lines"] = w["n_lines"]
    run.summary["compare/max_abs_B_one_minus_R_diff"] = max(abs(r[3]) for r in bmr)
    artifact = wandb.Artifact("notes_2026-09-25", type="notes",
                              description="notebook entry and compare_results.py output for the 2026-09-25 checks")
    artifact.add_file(str(REPO / "notebook" / "2026-09-25.md"))
    out = Path(f"/tmp/compare_results_{os.getpid()}.txt")
    out.write_text(cmp_text)
    artifact.add_file(str(out), name="compare_results_output.txt")
    run.log_artifact(artifact)
    run.finish()


if __name__ == "__main__":
    main()
