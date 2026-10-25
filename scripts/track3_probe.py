"""Observation run of a Track 3 code (spec 10-2 sec. 7; exp03 TODO2).

    PROBE_TARGET=<absolute path of the code> PROBE_OUT=<dir> PROBE_DETERMINISTIC=1|0 [PROBE_SEED=<n>] \
        [PROBE_STEPS=0,1,2,3,10,50,125,250] [PROBE_STOP=250] \
        torchrun --standalone --nproc_per_node=1 scripts/track3_probe.py

Runs the code unchanged in this process (runpy, as __main__, with sys.argv = [code]: the code reads sys.argv[0] at
line 10 and sys.argv[-1] at line 257). Every optimizer the code makes is recorded in the order it is made; a global
step pre-hook checks that each optimizer steps exactly once per update in that order and counts the updates s from the
first optimizer's calls. Just before the first optimizer's step after s updates, for s in PROBE_STEPS, it saves every
parameter of every param_group of every optimizer (optimizer, group and parameter order), its optimizer state (every
entry, tensors and numbers) and each group's settings (every key but params) to PROBE_OUT/s%06d.pt. After the save at
s = PROBE_STOP it writes PROBE_OUT/probe_meta.json, destroys the process group and exits 0.
With PROBE_DETERMINISTIC=1, CUBLAS_WORKSPACE_CONFIG must already be :4096:8 (the job sets it before the process
starts) and torch.use_deterministic_algorithms(True, warn_only=False) is called; TF32 and cuDNN settings are not
touched. PROBE_SEED (an integer >= 0) is required with PROBE_DETERMINISTIC=1 and optional with 0; when it is given,
torch.manual_seed(PROBE_SEED) is called after the deterministic settings and just before the code runs (spec 10-2
revision 2, R9): #36 sets no seed, and in det job 49822575 its random initial weights differed between processes, so
runs compared must start from the same seed. probe_meta.json records the seed (null if none was given). The saves only
read: no tensor is written and no random number is drawn.
"""
import functools
import json
import os
import re
import runpy
import socket
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.distributed as dist
from torch.optim.optimizer import register_optimizer_step_pre_hook

sys.path.insert(0, str(Path(__file__).resolve().parent))
import track3_sweep_common as common  # noqa: E402

DEFAULT_STEPS = (0, 1, 2, 3, 10, 50, 125, 250)
DEFAULT_STOP = 250
CUBLAS = ":4096:8"
MAX_SEED = 2**64 - 1  # the largest seed torch.manual_seed takes


@dataclass(frozen=True)
class Settings:
    target: Path
    steps: tuple
    stop: int
    out: Path
    deterministic: bool
    seed: int | None


def settings(env):
    """The PROBE_* settings; SystemExit if one is wrong."""
    target = env.get("PROBE_TARGET", "")
    if not os.path.isabs(target) or not os.path.isfile(target):
        raise SystemExit(f"probe: PROBE_TARGET must be the absolute path of a file, not {target!r}")
    text = env.get("PROBE_STEPS", ",".join(map(str, DEFAULT_STEPS)))
    if not re.fullmatch(r"[0-9]+(,[0-9]+)*", text):
        raise SystemExit(f"probe: PROBE_STEPS must be comma-separated integers, not {text!r}")
    steps = [int(x) for x in text.split(",")]
    if len(set(steps)) != len(steps):
        raise SystemExit(f"probe: PROBE_STEPS has duplicates: {text}")
    stop_text = env.get("PROBE_STOP", str(DEFAULT_STOP))
    if not re.fullmatch(r"[0-9]+", stop_text) or int(stop_text) != max(steps):
        raise SystemExit(f"probe: PROBE_STOP must equal the largest of PROBE_STEPS ({max(steps)}), not {stop_text!r}")
    out = env.get("PROBE_OUT", "")
    if not out:
        raise SystemExit("probe: PROBE_OUT is required")
    if os.path.lexists(out):
        raise SystemExit(f"probe: PROBE_OUT {out} exists; it is not reused")
    det = env.get("PROBE_DETERMINISTIC")
    if det not in ("0", "1"):
        raise SystemExit(f"probe: PROBE_DETERMINISTIC must be 1 or 0, not {det!r}")
    seed = env.get("PROBE_SEED")
    if seed is None and det == "1":
        raise SystemExit("probe: PROBE_SEED is required with PROBE_DETERMINISTIC=1 (the runs compared must start from "
                         "the same initial weights)")
    if seed is not None and not (re.fullmatch(r"[0-9]+", seed) and int(seed) <= MAX_SEED):
        raise SystemExit(f"probe: PROBE_SEED must be an integer from 0 to {MAX_SEED}, not {seed!r}")
    return Settings(Path(target), tuple(sorted(steps)), int(stop_text), Path(out), det == "1",
                    None if seed is None else int(seed))


def to_cpu(v):
    """A CPU copy of every tensor in v (dicts, lists and tuples followed); other values as they are."""
    if isinstance(v, torch.Tensor):
        return v.detach().cpu().clone()
    if isinstance(v, dict):
        return {k: to_cpu(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return type(v)(to_cpu(x) for x in v)
    return v


def snapshot(optimizers):
    """Every optimizer's groups: settings, parameters (with shapes and dtypes) and states, in order."""
    out = []
    for opt in optimizers:
        groups = []
        for g in opt.param_groups:
            params = g["params"]
            groups.append(dict(
                config=to_cpu({k: v for k, v in g.items() if k != "params"}),
                params=[to_cpu(p) for p in params],
                shapes=[list(p.shape) for p in params],
                dtypes=[str(p.dtype) for p in params],
                # .get-like access: indexing the defaultdict would add an empty state for a parameter without one
                state=[to_cpu(dict(opt.state[p])) if p in opt.state else {} for p in params],
            ))
        out.append(dict(cls=type(opt).__name__, groups=groups))
    return out


class Probe:
    def __init__(self, cfg):
        self.cfg = cfg
        self.optimizers = []
        self.pos = 0  # the optimizer expected next within an update
        self.updates = 0  # calls of the first optimizer so far = updates made
        self.saved = []
        self.rank0 = True
        self.target_sha256 = common.sha256_file(cfg.target)
        self.start_time = common.now_text()

    def install(self):
        original = torch.optim.Optimizer.__init__
        probe = self

        @functools.wraps(original)
        def init(opt, *args, **kwargs):
            original(opt, *args, **kwargs)
            if not any(o is opt for o in probe.optimizers):
                probe.optimizers.append(opt)

        torch.optim.Optimizer.__init__ = init
        register_optimizer_step_pre_hook(self.pre_hook)

    def pre_hook(self, opt, args, kwargs):
        if not self.optimizers or opt is not self.optimizers[self.pos]:
            order = [type(o).__name__ for o in self.optimizers]
            raise AssertionError(f"probe: {type(opt).__name__} stepped where optimizer {self.pos} of {order} was "
                                 f"expected (update {self.updates}); each must step once per update, in this order")
        if self.pos == 0:
            s = self.updates
            if s in self.cfg.steps:
                self.save(s)
            if s == self.cfg.stop:
                self.stop(s)
            self.updates += 1
        self.pos = (self.pos + 1) % len(self.optimizers)
        return None

    def save(self, s):
        self.rank0 = not (dist.is_available() and dist.is_initialized()) or dist.get_rank() == 0
        if not self.rank0:
            return
        with open(self.cfg.out / f"s{s:06d}.pt", "xb") as f:
            torch.save(dict(s=s, optimizers=snapshot(self.optimizers)), f)
        self.saved.append(s)

    def write_meta(self, stopped_at):
        if not self.rank0:
            return
        meta = dict(target=str(self.cfg.target), target_sha256=self.target_sha256, steps=list(self.cfg.steps),
                    stop=self.cfg.stop, saved=self.saved, stopped_at=stopped_at, updates=self.updates,
                    deterministic=self.cfg.deterministic, seed=self.cfg.seed, backend=common.backend_settings(), torch=torch.__version__,
                    hostname=socket.gethostname(), start_time=self.start_time, end_time=common.now_text())
        with open(self.cfg.out / "probe_meta.json", "x") as f:
            f.write(json.dumps(meta, indent=1) + "\n")

    def stop(self, s):
        self.write_meta(s)
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()
        raise SystemExit(0)


def main():
    cfg = settings(os.environ)
    if cfg.deterministic:
        have = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
        if have != CUBLAS:
            raise SystemExit(f"probe: CUBLAS_WORKSPACE_CONFIG is {have!r}, {CUBLAS} expected (set it before the "
                             "process starts)")
        torch.use_deterministic_algorithms(True, warn_only=False)
    cfg.out.mkdir(parents=True)
    probe = Probe(cfg)
    probe.install()
    if cfg.seed is not None:
        torch.manual_seed(cfg.seed)
    sys.argv = [str(cfg.target)]
    runpy.run_path(str(cfg.target), run_name="__main__")
    # The code ended before PROBE_STOP: the meta says so, and the exit code is not 0.
    probe.write_meta(None)
    print(f"probe: the code ended after {probe.updates} updates, before PROBE_STOP {cfg.stop}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
