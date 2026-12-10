"""What a run would run on (spec 17-1 sec. 5; exp04 TODO1 step 0). Standard library only: torch is looked at in a
child process, never imported here (an import in the notebook kernel would show an older version, todo1.md step 0.3).

    python -u env_probe.py --out /content/exp04_tmp/<name>.json [--expect-a100] [--torchrun <path>]

Writes <out> and pip_freeze.txt next to it, both in the temporary folder (/content/exp04_tmp/); the caller moves them
once every check has passed. The torch child gets the same environment as a run (secret-looking names left out). The
GPU's memory.used and its processes are read after that child has ended, so that it is not counted.
--expect-a100 exits 1 with the reasons unless: GPU NVIDIA A100-SXM4-40GB with 40,960 MiB, torch 2.14.0+cu130, CUDA
13.0 and available, no process on the GPU, memory.used <= 100 MiB, PYTORCH_CUDA_ALLOC_CONF not set, and the torchrun
shebang names this Python (os.path.realpath). The CUDA and shebang checks are the tool's own (spec sec. 5, proposal).
Tests replace nvidia-smi and the Python that looks at torch with EXP04_NVIDIA_SMI and EXP04_PYTHON_FOR_PROBE.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp04_common as K  # noqa: E402

# As VERSIONS_PY of experiments/exp03_track3_baseline/todo1_train.sbatch, with cuda_available added
VERSIONS_PY = '''
import json, sys
import torch
def get(f):
    try:
        return f()
    except Exception as e:
        return f"unavailable: {type(e).__name__}"
def triton_version():
    import triton
    return triton.__version__
print(json.dumps(dict(python=sys.version.split()[0], torch=torch.__version__, cuda=torch.version.cuda,
                      cudnn=get(torch.backends.cudnn.version),
                      nccl=get(lambda: ".".join(map(str, torch.cuda.nccl.version()))),
                      triton=get(triton_version), cuda_available=get(torch.cuda.is_available)), sort_keys=True))
'''
# Failures that todo1.md step 0 items 1 and 3 call "stop and ask"; after r1 has started they are recorded in
# stop_and_ask/ (user's decision 2026-12-10, todo1.md revision 7). Every other failure is a refusal only.
RECORDED = ("gpu", "torch")


def nvidia_smi():
    return os.environ.get("EXP04_NVIDIA_SMI") or "nvidia-smi"


def probe_python():
    return os.environ.get("EXP04_PYTHON_FOR_PROBE") or sys.executable


def run(cmd, env=None, timeout=300):
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=timeout, check=False)
    except (OSError, subprocess.TimeoutExpired) as e:
        return None, f"{type(e).__name__}: {e}"
    if res.returncode != 0:
        return None, f"exit {res.returncode}: {res.stderr.strip()[-500:]}"
    return res.stdout, None


def torch_versions(env):
    out, err = run([probe_python(), "-c", VERSIONS_PY], env=env)
    if out is None:
        return dict(error=err)
    try:
        return json.loads(out.strip().splitlines()[-1])
    except (ValueError, IndexError) as e:
        return dict(error=f"the torch probe printed no JSON: {e}")


def gpu_state():
    out, err = run([nvidia_smi(), "--query-gpu=name,memory.total,driver_version,memory.used",
                    "--format=csv,noheader,nounits"], timeout=60)
    state = dict(gpu_name=None, gpu_memory_total_mib=None, gpu_driver=None, gpu_memory_used_mib=None,
                 gpu_processes=None, gpu_error=None)
    if out is None:
        state["gpu_error"] = err
        return state
    lines = [x for x in out.splitlines() if x.strip()]
    state["gpu_count"] = len(lines)
    try:
        name, total, driver, used = [f.strip() for f in lines[0].split(",")]
        state.update(gpu_name=name, gpu_memory_total_mib=int(total), gpu_driver=driver, gpu_memory_used_mib=int(used))
    except (ValueError, IndexError) as e:
        state["gpu_error"] = f"nvidia-smi output cannot be read: {e}: {out.strip()[:200]}"
        return state
    apps, err = run([nvidia_smi(), "--query-compute-apps=pid", "--format=csv,noheader"], timeout=60)
    if apps is None:
        state["gpu_error"] = f"--query-compute-apps: {err}"
    else:
        state["gpu_processes"] = len([x for x in apps.splitlines() if x.strip()])
    return state


def torchrun_path(given):
    return given or os.environ.get("EXP04_TORCHRUN") or shutil.which("torchrun")


def shebang_python(path):
    """The interpreter a script's shebang names (/usr/bin/env <name> is resolved on PATH), or None."""
    try:
        with open(path, "rb") as f:
            first = f.readline(512).decode("utf-8", errors="replace").strip()
    except OSError:
        return None
    if not first.startswith("#!"):
        return None
    words = first[2:].split()
    if not words:
        return None
    if os.path.basename(words[0]) == "env" and len(words) > 1:
        return shutil.which(words[1])
    return words[0]


def failures(info):
    """[(kind, reason)] of the --expect-a100 conditions that do not hold."""
    out = []
    if info.get("gpu_name") != K.EXPECT_GPU:
        out.append(("gpu", f"GPU {info.get('gpu_name')!r}, {K.EXPECT_GPU} expected"
                    + (f" ({info['gpu_error']})" if info.get("gpu_error") else "")))
    if info.get("gpu_memory_total_mib") != K.EXPECT_GPU_MIB:
        out.append(("gpu", f"memory.total {info.get('gpu_memory_total_mib')} MiB, {K.EXPECT_GPU_MIB} expected"))
    if info.get("torch") != K.EXPECT_TORCH:
        out.append(("torch", f"torch {info.get('torch')!r}, {K.EXPECT_TORCH} expected"
                    + (f" ({info['torch_error']})" if info.get("torch_error") else "")))
    if info.get("cuda") != K.EXPECT_CUDA:
        out.append(("cuda", f"torch.version.cuda {info.get('cuda')!r}, {K.EXPECT_CUDA} expected"))
    if info.get("cuda_available") is not True:
        out.append(("cuda", f"torch.cuda.is_available() is {info.get('cuda_available')!r}"))
    if info.get("gpu_processes") != 0:
        out.append(("busy", f"{info.get('gpu_processes')} processes on the GPU, 0 expected"))
    used = info.get("gpu_memory_used_mib")
    if used is None or used > K.GPU_FREE_MIB:
        out.append(("busy", f"memory.used {used} MiB, at most {K.GPU_FREE_MIB} expected"))
    if "PYTORCH_CUDA_ALLOC_CONF" in os.environ:
        out.append(("alloc_conf", "PYTORCH_CUDA_ALLOC_CONF is set"))
    exe = os.path.realpath(sys.executable)
    named = info.get("torchrun_shebang_python")
    if not info.get("torchrun") or named is None or os.path.realpath(named) != exe:
        out.append(("shebang", f"torchrun {info.get('torchrun')!r} names {named!r}, not this Python {exe}"))
    return out


def probe(out, torchrun=None):
    """Look at everything, write <out> and pip_freeze.txt, return the record."""
    env = K.child_env()
    order = []
    info = dict(test_mode=K.test_mode(), probed_at=K.iso(), sys_executable=sys.executable, platform=sys.platform)
    order.append("torch")
    versions = torch_versions(env)
    if "error" in versions:
        info["torch_error"] = versions.pop("error")
    for k in ("python", "torch", "cuda", "cudnn", "nccl", "triton", "cuda_available"):
        info[k] = versions.get(k)
    info["probe_python"] = probe_python()
    tr = torchrun_path(torchrun)
    info["torchrun"] = tr
    info["torchrun_shebang_python"] = shebang_python(tr) if tr else None
    order.append("gpu")  # after the torch child has ended (spec sec. 5)
    info.update(gpu_state())
    order.append("pip_freeze")
    freeze, err = run([sys.executable, "-m", "pip", "freeze"], env=env)
    pip_path = Path(out).parent / "pip_freeze.txt"
    if freeze is None:
        info.update(pip_freeze_sha256=None, pip_freeze_error=err)
    else:
        K.write_local(pip_path, freeze)
        info.update(pip_freeze_sha256=K.sha256_bytes(freeze.encode()), pip_freeze_file=pip_path.name)
    info["env"] = K.env_record(env)
    info["order"] = order
    info["probe_end_epoch"] = time.time()
    found = failures(info)
    info["failures"] = [dict(kind=k, reason=r) for k, r in found]
    K.write_local(out, K.plain_json_text(info))
    return info


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--expect-a100", action="store_true")
    ap.add_argument("--torchrun")
    args = ap.parse_args(argv)
    out = Path(args.out)
    if not K.inside(out.parent, K.tmp_dir()):
        print(f"ERROR: --out must be in {K.tmp_dir()} (the caller moves it once the checks pass)", file=sys.stderr)
        return 1
    out.parent.mkdir(parents=True, exist_ok=True)
    info = probe(out, args.torchrun)
    keys = ("gpu_name", "gpu_memory_total_mib", "gpu_driver", "gpu_memory_used_mib", "gpu_processes", "python", "torch",
            "cuda", "cudnn", "nccl", "triton", "cuda_available", "torchrun", "pip_freeze_sha256")
    for k in keys:
        print(f"{k}: {info.get(k)}")
    print(f"written: {out}")
    if args.expect_a100 and info["failures"]:
        for f in info["failures"]:
            print(f"NOT MET ({f['kind']}): {f['reason']}", file=sys.stderr)
        return 1
    if args.expect_a100:
        print("all --expect-a100 conditions hold")
    return 0


if __name__ == "__main__":
    sys.exit(main())
