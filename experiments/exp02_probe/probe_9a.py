"""exp02 probe 9A (spec 9-1 sec. 4.4-4.5, 6, 13, 18 and 19): one process of the cost and variance job, of the c-hat scan
or of the deterministic-probe check.

  probe_9a.py --process 2 --checkpoints <R1 u=350> <R1 u=375> --t2-final 350=<final.pt> 375=<final.pt> --out DIR ...
  probe_9a.py --process 1 --timing <P3 1> --checkpoints <P5 5> <P5 10> [measurement arguments] --out DIR ...
  probe_9a.py --process D|N --checkpoints <P5 5> <P5 10> --delta-dir DIR [--grid --n-probes --e-sel --matrices] ...
(the jobs' commands come from probe_9a_runs.py argv, scan argv and det argv; the scan is process 1 without --timing).

Process 2, deterministic mode, train.bin by memmap (spec sec. 6, 7, 13 C, 14). Per checkpoint: V1; warm-up; the GPU T2
batch (the run's own next batch, order[cursor:cursor + B]), whose weights after the step must equal bit for bit those of
the final.pt of train.py's one-update resume; its repeat; probe 0 at B = 16 and 256 with their repeats (V3); L_E(w)
twice in bf16 and fp32 on the first 256 sequences of E_sel (V4); at the first checkpoint the HVP twice on the first 16
sequences of H_batch in chunks of --hvp-chunk (as process 1), both recorded only (sec. 14 S1, 16 J2). A repeat that is
not bitwise equal or two L_E(w) that differ stop the process (sec. 14 S3 A), so process 1 does not start.
Process 1, the run's mode, train.bin in memory. First the timing checkpoint (sec. 16 J3: the only step without a
refresh is not lost to the cap): V1, warm-up, one probe, timing only. Then per full checkpoint, in the order of sec.
4.5: V1; warm-up; G; L_E(w); for each B its probes and the repeat of its first probe; the reference sizes; the repeat
of the checkpoint's first probe; L_E(w) again. An HVP that raises is recorded (hvp_error) and that probe's curvature
comes from the finite difference instead (hessian_fd, sec. 14 S1); the job goes on.
Every L_E(w) is timed per E and precision between GPU synchronisations, with the number of sequences of E (sec. 16
J1).
Processes D and N (sec. 19) read checkpoints made without --deterministic. D runs in deterministic mode (train.bin by
memmap, no GPU T2), N in the run's mode (train.bin in memory). Per checkpoint: V1; warm-up; probes 0..n-probes-1 of
each B, each computed twice (V3 recorded, never a stop); L_E(w) twice on the first --e-sel sequences of E_sel in bf16
and fp32 (V4 recorded, never a stop). D saves the Delta of each probe's first computation under --delta-dir with its
SHA-256 (<name>.sha256, as shasum writes it); N compares each of its two computations with it, ||Delta_N - Delta_D|| /
||Delta_N|| for the whole model and the --matrices, or records "no D: <reason>" when the file is missing or its
SHA-256 differs.
--check-only (sec. 14 S2, on a login node, no GPU work): every check that needs no GPU (the arguments of every listed
checkpoint against train.py's, the pool and the data amount, the data manifest, the planned names), each failure
listed; nothing is written. The GPU T2 final.pt files do not exist yet and are not checked.

Every probe loads the state again (V2) and appends one strict-JSON row at once. Each checkpoint gets one ledger record
(protocol sec. 13.2; every required field is checked before the first probe of the process) and, unless --no-wandb,
one W&B run (job_type probe). A cap check (the job's cap, counted from --job-start) comes before every probe.
Exit 0: done; 2: refused before any GPU work; 3: stopped by V1, V2, GPU T2, V3 or V4 in process 2 or a non-finite
state, or by the cap (stopped_cap); 1: another error (the ledger records it as failed).
"""
import time

START = time.time()  # before the heavy imports, as train.py's PROCESS_START

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import signal  # noqa: E402
import socket  # noqa: E402
import sys  # noqa: E402
from argparse import Namespace  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import probe_core as C  # noqa: E402
import probe_9a_runs as RUNS  # noqa: E402

T = C.T
SOAP_LIKE = ("soap", "klsoap")


class Refused(Exception):
    """A check before any GPU work failed (exit 2)."""


class Stop(Exception):
    """A validity check or the cap stopped the process (exit 3)."""

    def __init__(self, status, reason, checks=None):
        super().__init__(reason)
        self.status, self.reason, self.checks = status, reason, checks


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                allow_abbrev=False)
    p.add_argument("--process", required=True, choices=["1", "2", "D", "N"])
    p.add_argument("--checkpoints", nargs="+", required=True)
    p.add_argument("--timing", default=None, help="process 1: the checkpoint of the timing probe")
    p.add_argument("--timing-b", type=int, default=RUNS.COST["timing_b"])
    p.add_argument("--t2-final", nargs="+", default=[], help="process 2: u=<final.pt of train.py's resume at u>")
    p.add_argument("--out", required=True)
    p.add_argument("--ledger-dir", default=os.path.join(os.environ.get("PROJECT", "."), "ledger", "runs"))
    p.add_argument("--wandb-group", default=RUNS.GROUP)
    p.add_argument("--no-wandb", action="store_true")
    p.add_argument("--est-gpu-hours", type=float, required=True, help="the job's estimate")
    p.add_argument("--cap-gpu-hours", type=float, required=True, help="the job's cap, counted from --job-start")
    p.add_argument("--job-start", default=None, help="seconds since the epoch (default: this process's start)")
    p.add_argument("--check-only", action="store_true", help="the checks that need no GPU, then exit (sec. 14 S2)")
    p.add_argument("--job-id", default=None, help="--check-only: the job id in the planned names (default as train.py)")
    s = RUNS.COST
    p.add_argument("--grid", type=int, nargs="+", default=list(s["grid"]))
    p.add_argument("--n-sel", type=int, default=s["n_sel"])
    p.add_argument("--n-held", type=int, default=s["n_held"])
    p.add_argument("--c", nargs="+", default=list(s["c"]))
    p.add_argument("--matrices", nargs="*", default=list(s["matrices"]))
    p.add_argument("--e-sel", type=int, default=s["e_sel"])
    p.add_argument("--e-eval", type=int, default=s["e_eval"])
    p.add_argument("--g", type=int, default=s["g"], help="|G| (0: no inner products)")
    p.add_argument("--h", type=int, default=s["h"], help="|H_batch| (0: no curvature)")
    p.add_argument("--hvp-chunk", type=int, default=RUNS.HVP_CHUNK)
    p.add_argument("--curvature", choices=["hvp", "fd"], default="hvp")
    p.add_argument("--fd-eps", type=float, default=1.0,
                   help="finite-difference step in units of delta (1: w +- delta, the scale of the step itself)")
    p.add_argument("--b-ref", type=int, default=s["b_ref"], help="0: no reference batches")
    p.add_argument("--n-ref", type=int, default=s["n_ref"])
    p.add_argument("--precisions", nargs="+", default=list(s["precisions"]))
    p.add_argument("--wd-off-b", type=int, nargs="*", default=list(s["wd_off_b"]))
    p.add_argument("--big-eval", nargs="*", default=[str(x) for x in s["big_eval"]],
                   help="B c N precision: the held-out probes of B also on the first N sequences of E_eval at c "
                        "(nothing: none)")
    p.add_argument("--n-probes", type=int, default=RUNS.DET["n_probes"], help="processes D and N: probes per B")
    p.add_argument("--delta-dir", default=None, help="processes D and N: the Delta files (D writes, N reads)")
    return p.parse_args(argv)


def check_settings(a):
    """The measurement settings (spec 9-1 sec. 3, 6, 8): refused before any GPU work."""
    bad = []
    if a.process != "1" and a.timing:
        bad.append("--timing belongs to process 1")
    if a.process != "2" and a.t2_final:
        bad.append("--t2-final belongs to process 2")
    if (a.process in ("D", "N")) != bool(a.delta_dir):
        bad.append("--delta-dir belongs to processes D and N, which need it")
    if not 1 <= a.n_probes <= C.PROBES_PER_B:
        bad.append(f"--n-probes must be 1 to {C.PROBES_PER_B}")
    if not a.wandb_group.startswith("exp02-"):
        bad.append("--wandb-group must start with exp02-")
    if not (math.isfinite(a.cap_gpu_hours) and a.cap_gpu_hours > 0):
        bad.append("--cap-gpu-hours must be finite and > 0")
    if a.job_start is not None and not a.job_start.isdigit():
        bad.append("--job-start must be seconds since the epoch")
    if a.job_id is not None and not a.check_only:
        bad.append("--job-id belongs to --check-only (the job takes its id from Slurm)")
    if len(set(a.checkpoints)) != len(a.checkpoints):
        bad.append("a checkpoint is listed twice")
    try:
        for b in [*a.grid, a.timing_b]:
            C.probe_start(b)
        if list(a.grid) != sorted(set(a.grid)):
            bad.append("--grid must be ascending without repeats")
        if a.n_sel < 1 or a.n_held < 1 or a.n_sel + a.n_held > C.PROBES_PER_B:
            bad.append(f"--n-sel and --n-held must be >= 1 with a sum of at most {C.PROBES_PER_B}")
        cs = [float(c) for c in a.c]
        if not cs or cs != sorted(set(cs)) or not all(math.isfinite(c) for c in cs):
            bad.append("--c must be finite, ascending, without repeats")
        if len(set(a.matrices)) != len(a.matrices) or not set(a.matrices) <= set(C.MATRICES):
            bad.append(f"--matrices must come from {C.MATRICES} (spec 9-1 sec. 8 Q1), each once")
        C.block_span("E_sel", a.e_sel)
        C.block_span("E_eval", a.e_eval)
        if a.g:
            C.g_spans(a.g)
        if a.h:
            C.block_span("H", a.h)
        if a.hvp_chunk < 1 or a.fd_eps <= 0:
            bad.append("--hvp-chunk must be >= 1 and --fd-eps > 0")
        if a.b_ref:
            C.ref_span(0, a.b_ref, False)
            if a.b_ref <= max(a.grid):
                bad.append("--b-ref must be larger than the largest grid B (spec 9-1 sec. 2)")
            if a.n_ref % 2 or not 2 <= a.n_ref <= C.N_REF_MAX:
                bad.append(f"--n-ref must be even, 2 to {C.N_REF_MAX}")
        if not a.precisions or len(set(a.precisions)) != len(a.precisions) or not set(a.precisions) <= {"bf16",
                                                                                                         "fp32"}:
            bad.append("--precisions: bf16 and / or fp32, each once")
        if a.process in ("D", "N"):  # wd_off and the 8,192-sequence term belong to process 1 (spec 9-1 sec. 19)
            pass
        elif not set(a.wd_off_b) <= set(a.grid):
            bad.append("--wd-off-b must be grid values")
        if a.big_eval and a.process not in ("D", "N"):
            if len(a.big_eval) != 4:
                bad.append("--big-eval takes B c N precision")
            else:
                b, c, n, prec = a.big_eval
                if int(b) not in a.grid or float(c) not in cs or prec not in ("bf16", "fp32"):
                    bad.append("--big-eval: B in the grid, c in --c, precision bf16 or fp32")
                C.block_span("E_eval", int(n))
    except C.DataError as e:
        bad.append(str(e))
    except ValueError as e:
        bad.append(f"a number cannot be read: {e}")
    if bad:
        raise Refused("; ".join(bad))


def settings_of(a):
    big = (int(a.big_eval[0]), a.big_eval[1], int(a.big_eval[2]), a.big_eval[3]) if a.big_eval else ()
    return RUNS.Settings(grid=tuple(a.grid), n_sel=a.n_sel, n_held=a.n_held, c=tuple(a.c), matrices=tuple(a.matrices),
                         e_sel=a.e_sel, e_eval=a.e_eval, g=a.g, h=a.h, b_ref=a.b_ref, n_ref=a.n_ref,
                         precisions=tuple(a.precisions), wd_off_b=tuple(a.wd_off_b), big_eval=big)


def dynamo_settings():
    import torch._dynamo.config as dc
    return dict(automatic_dynamic_shapes=dc.automatic_dynamic_shapes, recompile_limit=dc.recompile_limit)


# ----------------------------------------------------------------------------- the plan of one checkpoint

class Plan:
    """What the process does at one checkpoint: the spans with their roles (V7), the gradient shapes of the warm-up,
    the evaluation sizes and the planned sequences (ledger planned_tokens)."""

    def __init__(self, a, kind, saved, hvp_trial=False):
        self.kind, self.a, self.hvp_trial = kind, a, hvp_trial
        micro, b_run = saved["micro_batch"], saved["global_batch"]
        self.spans = []  # (role, span)
        self.grad_seqs = 0
        self.eval_seqs = 0
        e_sizes = []
        if kind == "full":
            for b in a.grid:
                for i in range(a.n_sel + a.n_held):
                    self.spans.append(("sel" if i < a.n_sel else "held", C.probe_span(b, i)))
            self.spans += [("E_sel", C.block_span("E_sel", a.e_sel)), ("E_eval", C.block_span("E_eval", a.e_eval))]
            e_sizes += [a.e_sel, a.e_eval]
            if a.big_eval:
                self.spans.append(("E_eval", C.block_span("E_eval", int(a.big_eval[2]))))
                e_sizes.append(int(a.big_eval[2]))
            if a.g:
                g1, g2 = C.g_spans(a.g)
                self.spans += [("G1", g1), ("G2", g2)]
            if a.h:
                self.spans.append(("H", C.block_span("H", a.h)))
            if a.b_ref:
                for half in (False, True):
                    for k in range(a.n_ref):
                        self.spans.append(("ref_sel" if k < a.n_ref // 2 else "ref_held", C.ref_span(k, a.b_ref, half)))
            batches = [*a.grid] + ([a.b_ref, a.b_ref // 2] if a.b_ref else [])
            self.shapes = sorted({C.micro_for(b, micro) for b in batches} | ({micro} if a.g else set()))
            n = RUNS.counts(settings_of(a))
            self.grad_seqs = n["grad_total"]
            self.eval_seqs = sum(n["evals"].values()) + sum(n["baseline"].values())
            self.eval_warm = len(set(a.precisions) | ({a.big_eval[3]} if a.big_eval else set())) * micro
        elif kind == "deterministic":
            for b in RUNS.P2_GRID:
                self.spans.append(("sel", C.probe_span(b, 0)))
            self.spans.append(("E_sel", C.block_span("E_sel", RUNS.P2_E)))
            e_sizes.append(RUNS.P2_E)
            self.shapes = sorted({C.micro_for(b, micro) for b in (b_run, *RUNS.P2_GRID)})
            self.grad_seqs = 2 * b_run + 2 * sum(RUNS.P2_GRID)
            if hvp_trial:
                self.spans.append(("H", C.block_span("H", RUNS.P2_HVP)))
                self.grad_seqs += RUNS.P2_HVP_TRIALS * RUNS.P2_HVP
            self.eval_seqs = 2 * 2 * RUNS.P2_E
            self.eval_warm = 2 * micro
        elif kind in ("D", "N"):  # spec 9-1 sec. 19
            for b in a.grid:
                for i in range(a.n_probes):
                    self.spans.append(("probe", C.probe_span(b, i)))
            self.spans.append(("E_sel", C.block_span("E_sel", a.e_sel)))
            e_sizes.append(a.e_sel)
            self.shapes = sorted({C.micro_for(b, micro) for b in a.grid})
            self.grad_seqs = RUNS.DET_REPEATS * a.n_probes * sum(a.grid)
            self.eval_seqs = 2 * 2 * a.e_sel
            self.eval_warm = 2 * micro
        else:  # timing
            self.spans.append(("sel", C.probe_span(a.timing_b, 0)))
            self.shapes = [C.micro_for(a.timing_b, micro)]
            self.grad_seqs = a.timing_b
            self.eval_warm = 0
        for n_e in e_sizes:
            if n_e % micro:
                raise Refused(f"an evaluation of {n_e} sequences is not a multiple of the run's micro-batch {micro}: "
                              "its last micro-batch would be a shape without a warm-up (spec 9-1 sec. 4.4)")
        self.warm_seqs = sum(self.shapes) + self.eval_warm
        self.sequences = self.grad_seqs + self.eval_seqs + self.warm_seqs
        self.end = max(s[1] + s[2] for _, s in self.spans) if self.spans else 0
        overlaps = C.role_overlaps(self.spans)
        if overlaps:
            raise Refused(f"V7: sample ids in two roles: {overlaps[:3]}")


# ----------------------------------------------------------------------------- the process

class Process:
    def __init__(self, a):
        self.a = a
        self.check_only = a.check_only
        self.code_version = T.read_code_version("probe")
        if not self.check_only:
            T.require_cuda("probe")
        self.device = torch.device("cuda" if torch.cuda.is_available() and not self.check_only else "cpu")
        self.dynamo = dynamo_settings()
        print(f"dynamo: automatic_dynamic_shapes {self.dynamo['automatic_dynamic_shapes']}, recompile_limit "
              f"{self.dynamo['recompile_limit']}", flush=True)
        if self.dynamo["automatic_dynamic_shapes"] is not False and not self.check_only:
            raise Refused("automatic_dynamic_shapes is not False: the job script sets "
                          "TORCH_DYNAMO_AUTOMATIC_DYNAMIC_SHAPES=0 (spec 9-1 sec. 4.4)")
        check_settings(a)
        self.job_start = float(a.job_start) if a.job_start else START
        self.out = Path(a.out)
        self.ledger_dir = Path(a.ledger_dir)
        # process 1: the timing checkpoint first (spec 9-1 sec. 16 J3)
        kind = dict(zip("12DN", ("full", "deterministic", "D", "N")))[a.process]
        kinds = ([("timing", a.timing)] if a.timing else []) + [(kind, p) for p in a.checkpoints]
        t2 = {}
        for item in a.t2_final:
            u, sep, path = item.partition("=")
            if not sep or not u.isdigit() or u in t2:
                raise Refused(f"--t2-final {item!r}: expected u=<path>, each u once")
            t2[int(u)] = path
        self.items, errors = [], []
        for k, (kind, path) in enumerate(kinds):
            try:
                self.items.append(self.header(kind, path, t2, hvp_trial=a.process == "2" and k == 0))
            except Refused as e:
                if not self.check_only:
                    raise
                errors.append(str(e))  # --check-only lists every failure
        # D is the one process whose mode differs from its checkpoints' (spec 9-1 sec. 19, without GPU T2)
        need, want = a.process == "2", a.process in ("2", "D")
        for it in self.items:
            if it["saved"]["deterministic"] is not need:
                errors.append(f"{it['path']}: process {a.process} needs checkpoints made {'with' if need else 'without'}"
                              " --deterministic (spec 9-1 sec. 4.4: the mode is never switched inside a process)")
        names = [it["record"]["run_id"] for it in self.items]
        if len(set(names)) != len(names):
            errors.append(f"the planned run names collide: {sorted(n for n in set(names) if names.count(n) > 1)}")
        if errors:
            raise Refused("; ".join(errors))
        self.deterministic = want
        if not self.check_only:
            if want and os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
                raise Refused("deterministic mode needs CUBLAS_WORKSPACE_CONFIG=:4096:8 from the job script "
                              "(spec 9-1 sec. 4.4)")
            if a.process == "2" and sorted(t2) != sorted(it["u"] for it in self.items):
                raise Refused(f"--t2-final must give one final.pt per checkpoint update "
                              f"{[it['u'] for it in self.items]}")
        self.t2 = t2
        self.streams = {}
        self.done = []
        self.peak, self.counts, self.time_sums = 0.0, {}, {}

    def header(self, kind, path, t2, hvp_trial=False):
        """Everything about one checkpoint that can fail before any GPU work: the file, its arguments, the pool, the
        planned spans, the ledger record and its required fields."""
        a = self.a
        if not Path(path).is_file():
            raise Refused(f"checkpoint {path} does not exist")
        ck = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        try:
            C.check_args(ck["args"])
        except C.DataError as e:
            raise Refused(f"{path}: {e}") from None
        saved = dict(ck["args"])
        u, n_params = ck["step"], sum(t.numel() for t in ck["model"].values())
        del ck
        args = Namespace(**saved)
        plan = Plan(a, kind, saved, hvp_trial)
        data_dir = Path(saved["data_dir"])
        train_bin = data_dir / "train.bin"
        if not train_bin.is_file():
            raise Refused(f"{train_bin} does not exist")
        manifest = data_dir / "manifest.json"
        if not manifest.is_file() or json.loads(manifest.read_bytes()).get("complete") is not True:
            raise Refused(f"{manifest}: missing or complete is not true (train.py 1092-1096)")
        n_seq = T.n_seq_from_size(train_bin, saved["seq_len"])
        try:
            C.check_pool(n_seq, C.consumption(args, n_params), plan.end)
        except C.DataError as e:
            raise Refused(f"{path}: {e}") from None
        if kind == "deterministic" and not self.check_only:  # train.py writes them in the job, before process 2
            final = t2.get(u)
            if final is None or not Path(final).is_file():
                raise Refused(f"GPU T2: no final.pt for u = {u} ({final})")
        if kind in ("full", "D", "N") and a.matrices and saved["n_layer"] <= C.MATRIX_BLOCK:
            raise Refused(f"{path}: the model has {saved['n_layer']} blocks, the matrices are in block {C.MATRIX_BLOCK}")
        run_id = RUNS.probe_run_name(saved["optimizer"], RUNS.Ckpt(kind, path, u, saved["global_batch"],
                                                                   saved["horizon_ot"], saved["seed"]),
                                     a.wandb_group, a.process if a.process in ("D", "N") else None)
        run_id += f"_j{a.job_id}" if a.job_id else T.run_id_suffix(None)  # _j<job id> in Slurm (spec 9-1 sec. 4.5)
        S, K = T.horizon_steps(n_params, args.global_batch, args.seq_len, args.horizon_ot, args.decay_frac)
        estimates = RUNS.checkpoint_estimates()
        if kind == "full":
            _, seconds = RUNS.checkpoint_seconds(settings_of(a))
            est = (seconds + RUNS.WARM_S) / 3600
        else:
            est = estimates[kind]
        record = dict(
            run_id=run_id, protocol_revision=self.code_version, role="probe", status="running",
            method=saved["optimizer"], horizon_ot=saved["horizon_ot"], global_sequences=saved["global_batch"],
            tokens_per_update=saved["global_batch"] * saved["seq_len"], seed_role=saved["seed_role"],
            seed=saved["seed"], model_parameters=n_params, planned_tokens=plan.sequences * saved["seq_len"],
            gpu_model=torch.cuda.get_device_name(0) if self.device.type == "cuda" else "cpu",
            gpu_count=1 if self.device.type == "cuda" else 0, estimated_gpu_hours=est,
            hard_gpu_hour_cap=a.cap_gpu_hours, actual_gpu_hours=None, parent_checkpoint=str(path),
            data_manifest_hash=hashlib.sha256(manifest.read_bytes()).hexdigest(),
            optimizer_config_hash=T.sha256_json(T.optimizer_config(args)),
            lr_schedule_hash=T.sha256_json(T.schedule_block(args, S, K)),
            failure_reason=None, artifact_paths=[], experiment="exp02",
            # Not in protocol sec. 13.2:
            kind=kind, process=int(a.process) if a.process.isdigit() else a.process, cap_scope="job",
            job_estimated_gpu_hours=a.est_gpu_hours,
            parent_run_id=saved["run_id"], parent_update=u, probe_update=u + 1, planned_sequences=plan.sequences,
            deterministic=saved["deterministic"], rng_restored=True, wandb_group=a.wandb_group,
            slurm_job_id=os.environ.get("SLURM_JOB_ID"), host=socket.gethostname().split(".")[0],
            started_at=None, ended_at=None, checkpoint_wall_s=None, actual_su=None,
            **(dict(mode_deterministic=a.process == "D") if a.process in ("D", "N") else {}))
        try:
            T.check_required_fields(record)
        except RuntimeError as e:
            raise Refused(f"{path}: {e}") from None
        ledger = self.ledger_dir / f"{run_id}.json"
        if ledger.exists():
            raise Refused(f"{ledger} exists: run_id {run_id} is already used")
        return dict(kind=kind, path=str(path), u=u, saved=saved, plan=plan, record=record, ledger=ledger,
                    rows=self.out / f"{run_id}.jsonl", train_bin=train_bin, n_seq=n_seq)

    # --- helpers

    def stream(self, it):
        key = (str(it["train_bin"]), it["saved"]["seq_len"], it["saved"]["seed"])
        if key not in self.streams:
            s = T.TokenStream(it["train_bin"], it["saved"]["seq_len"], it["saved"]["seed"],
                              in_memory=self.a.process in ("1", "N"))  # spec 9-1 sec. 6, 19: 2 and D by memmap
            if s.n_seq != it["n_seq"]:
                raise RuntimeError(f"{it['train_bin']}: {s.n_seq} sequences read, {it['n_seq']} from its size")
            self.streams[key] = s
        return self.streams[key]

    def write(self, it, row):
        role = row.get("role")
        self.counts[role] = self.counts.get(role, 0) + 1
        total = lambda v: sum(total(x) for x in v.values()) if isinstance(v, dict) else v
        for k, v in (row.get("times") or {}).items():
            self.time_sums[k] = self.time_sums.get(k, 0.0) + total(v)
        T.append_strict_jsonl(it["rows"], dict(run_id=it["record"]["run_id"], checkpoint=it["path"],
                                               method=it["saved"]["optimizer"], u=it["u"], **row))

    def cap_check(self):
        hours = (time.time() - self.job_start) / 3600
        if hours > self.a.cap_gpu_hours:
            raise Stop("stopped_cap", f"the job's cap of {self.a.cap_gpu_hours} GPU-h reached ({hours:.3f} h since "
                                      "the job start)")

    def probe(self, it, state, span, x, y, role, b, i, **kw):
        self.cap_check()
        step = C.probe(state, x, y, **kw)
        if step.v2:
            self.write(it, dict(role=role, B=b, i=i, sample_ids=[span], v2=step.v2))
            raise Stop("failed", f"V2 at {role} B = {b} i = {i}: {step.v2[:3]}")
        return step

    def base_row(self, it, state, step, role, b, i, span):
        exp = (it["u"] % 10 == 0) if state.method in SOAP_LIKE else None  # F9
        return dict(role=role, B=b, i=i, sample_ids=[list(span)], micro=step.micro,
                    eval_micro=state.args.micro_batch, eta=step.eta,
                    pre_clip_norm=step.pre_clip_norm, fired=step.fired, refresh=step.refresh, refresh_expected=exp,
                    rng_restored=True, v2=[], times=dict(step.times))

    def warm_up(self, it, state, stream, precisions):
        """One discarded call per gradient shape (the full probe path, so the optimizer's compiled functions are built
        too) and per evaluation precision, before any timed or compared call (spec 9-1 sec. 4.4). The data: the first
        sequences of E_sel (role warmup; nothing is kept, so V7 leaves them out)."""
        micro = it["saved"]["micro_batch"]
        for m in it["plan"].shapes:
            span = C.block_span("E_sel", m)
            x, y = C.PoolView(stream, span).batch()
            step = self.probe(it, state, span, x, y, "warmup", m, 0)
            self.write(it, dict(role="warmup", shape=m, sample_ids=[list(span)], times=step.times))
        view = C.PoolView(stream, C.block_span("E_sel", micro))
        for prec in precisions:
            C.sync(state.device)
            t = time.time()
            C.evaluate(state.eval_model, view, micro, micro, state.device, prec)
            C.sync(state.device)
            self.write(it, dict(role="warmup", precision=prec, sample_ids=[list(view.span)],
                                times=dict(eval_s=time.time() - t)))

    def baseline(self, state, views, index):
        """L_E(w) on each E in each of its precisions, with the micro-batch means (V4: index 1 and 2), each evaluation
        timed between GPU synchronisations (spec 9-1 sec. 16 J1: the evaluation cost of both modes for P6 E9)."""
        C.restore(state)
        out, seconds = {}, {}
        for name, (view, precs) in views.items():
            for prec in precs:
                C.sync(state.device)
                t = time.time()
                loss, means = C.evaluate(state.eval_model, view, view.n_seq, state.args.micro_batch, state.device, prec)
                C.sync(state.device)
                seconds.setdefault(name, {})[prec] = time.time() - t
                out.setdefault(name, {})[prec] = dict(loss=loss, means=means)
        return dict(role="baseline", index=index, sample_ids=[list(v.span) for v, _ in views.values()], L=out,
                    n_seq={name: view.n_seq for name, (view, _) in views.items()}, times=dict(eval_s=seconds))

    def v1(self, it, state):
        diffs, bad = state.v1()
        # the analysis reads the process's mode here; in D it differs from the checkpoint's (spec 9-1 sec. 19)
        mode = dict(deterministic=self.deterministic, checkpoint_deterministic=state.args.deterministic) if \
            self.a.process in ("D", "N") else dict(deterministic=state.args.deterministic)
        self.write(it, dict(role="v1", differences=diffs, non_finite=bad, multiplier=state.multiplier, eta0=state.eta0,
                            base_lrs=state.base_lrs, n_params=state.n_params, **mode,
                            micro_batch=state.args.micro_batch))
        if state.n_params != it["record"]["model_parameters"]:
            raise Stop("failed", f"V1: the model has {state.n_params} parameters, the checkpoint "
                                 f"{it['record']['model_parameters']}")
        if diffs:
            raise Stop("failed", f"V1: {diffs[:3]}")
        if bad:
            raise Stop("failed", f"non-finite state: {bad[:3]}")

    # --- process 2

    def p2(self, it, state, stream):
        """GPU T2, V3 and V4 in deterministic mode (spec 9-1 sec. 6, 7, 13 C)."""
        self.v1(it, state)
        self.warm_up(it, state, stream, ("bf16", "fp32"))
        b_run, cursor = it["saved"]["global_batch"], state.cursor
        x, y = C.run_batch(stream, cursor, b_run)
        span = ("run", cursor, b_run)  # outside the pool: the run's own batch
        step = self.probe(it, state, span, x, y, "t2", b_run, 0, keep_after=True)
        final = torch.load(self.t2[it["u"]], map_location="cpu", weights_only=False)
        diffs = [] if final["step"] == it["u"] + 1 else [f"final.pt step {final['step']}, expected {it['u'] + 1}"]
        for name, after in zip(state.names, step.after):
            diffs += C.differences(after.cpu(), final["model"][name], f"model.{name}")
        del final
        row = self.base_row(it, state, step, "t2", b_run, 0, span)
        row.update(t2_final=self.t2[it["u"]], t2_equal=not diffs, t2_differences=diffs[:20])
        self.write(it, row)
        checks = dict(t2_equal=not diffs, v3={}, v4={})
        if diffs:
            raise Stop("failed", f"GPU T2: the probe's weights differ from train.py's final.pt: {diffs[:3]}")
        rep = self.probe(it, state, span, x, y, "repeat", b_run, 0)
        checks["v3"]["t2"] = self.repeat_row(it, state, rep, step.delta, b_run, span, "t2")
        for b in RUNS.P2_GRID:
            span = C.probe_span(b, 0)
            x, y = C.PoolView(stream, span).batch()
            first = self.probe(it, state, span, x, y, "sel", b, 0)
            row = self.base_row(it, state, first, "sel", b, 0, span)
            row.update(delta_norm=C.norms(first.delta)[0], non_finite=self.finite_flags(first, {}))
            self.write(it, row)
            rep = self.probe(it, state, span, x, y, "repeat", b, 0)
            checks["v3"][str(b)] = self.repeat_row(it, state, rep, first.delta, b, span, str(b))
        view = C.PoolView(stream, C.block_span("E_sel", RUNS.P2_E))
        views = {"E_sel": (view, ("bf16", "fp32"))}
        rows = [self.baseline(state, views, k) for k in (1, 2)]
        for r in rows:
            self.write(it, r)
        checks["v4"] = {p: abs(rows[0]["L"]["E_sel"][p]["loss"] - rows[1]["L"]["E_sel"][p]["loss"]) for p in
                        ("bf16", "fp32")}
        if it["plan"].hvp_trial:
            checks["hvp_trials"] = self.hvp_trials(it, state, stream, step.delta)
        v3 = [k for k, v in checks["v3"].items() if not v["bitwise"]]
        v4 = [p for p, x in checks["v4"].items() if x != 0]
        if v3 or v4:
            raise Stop("failed", f"deterministic mode: V3 not bitwise for {v3}, V4 not 0 in {v4} (spec 9-1 sec. 14 "
                                 "S3 A)", checks)
        return checks

    def hvp_trials(self, it, state, stream, delta):
        """Spec 9-1 sec. 14 S1 and 16 J2: the HVP on the first 16 sequences of H_batch, twice, at the first checkpoint
        of process 2 (the second one is the warm time to set against the process-1 HVPs); each recorded (success or
        the exception, seconds, peak memory), neither a reason to stop, and a failed first one does not skip the
        second."""
        view = C.PoolView(stream, C.block_span("H", RUNS.P2_HVP))
        trials = []
        for trial in range(1, RUNS.P2_HVP_TRIALS + 1):
            out = self.curvature(state, view, delta, fallback=False)
            self.write(it, dict(role="hvp_trial", trial=trial, **out))
            trials.append(dict(trial=trial, **{k: out[k] for k in ("ok", "error", "seconds", "peak_gb")}))
        return trials

    def mark_peak(self):
        if self.device.type == "cuda":
            self.peak = max(self.peak, torch.cuda.max_memory_allocated() / 2**30)

    def curvature(self, state, view, delta, fallback=True):
        """v^T H v / eta0^2 = u^T H u with v = delta: the HVP (or --curvature fd); if the HVP raises, the exception is
        recorded and, with fallback, the finite difference is taken instead (spec 9-1 sec. 14 S1). The peak memory of
        this computation alone is recorded; the checkpoint's own peak is kept across the reset."""
        a, dev = self.a, state.device
        C.restore(state)
        self.mark_peak()
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        C.sync(dev)
        t = time.time()
        q, kind, errors = None, a.curvature, {}
        if kind == "hvp":
            try:
                q = C.hvp_quad(state.model, state.params, view, delta, a.hvp_chunk, dev)
            except T.Terminated:
                raise
            except Exception as e:
                errors["hvp_error"] = repr(e)
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
                C.restore(state)
                kind = "fd" if fallback else None
        if kind == "fd":
            try:
                q = C.fd_quad(state.model, state.params, view, delta, a.hvp_chunk, dev, a.fd_eps)
            except T.Terminated:
                raise
            except Exception as e:
                errors["fd_error"] = repr(e)
                C.restore(state)
        C.sync(dev)
        value = q / state.eta0 ** 2 if q is not None else None
        return dict(ok=q is not None, error=errors.get("hvp_error") or errors.get("fd_error"), value=value,
                    sign=(value > 0) - (value < 0) if value is not None else None,
                    kind=C.CURVATURE_KIND[kind] if kind else None, fd_eps=a.fd_eps if kind == "fd" else None,
                    chunk=a.hvp_chunk, H=list(view.span), seconds=time.time() - t,
                    peak_gb=torch.cuda.max_memory_allocated() / 2**30 if dev.type == "cuda" else None, **errors)

    def repeat_row(self, it, state, rep, delta, b, span, of):
        bitwise, rel = C.same_delta(delta, rep.delta)
        row = self.base_row(it, state, rep, "repeat", b, 0, span)
        row.update(repeat_of=of, bitwise=bitwise, rel_diff=rel)
        self.write(it, row)
        return dict(bitwise=bitwise, rel_diff=rel)

    # --- process 1

    def finite_flags(self, step, values):
        """V5: the names of the non-finite values of a probe."""
        bad = [] if all(bool(torch.isfinite(d).all()) for d in step.delta) else ["delta"]
        if not math.isfinite(step.pre_clip_norm):
            bad.append("pre_clip_norm")
        found = []
        T.finite_or_null(values, "", found)
        return bad + found

    def full(self, it, state, stream):
        a = self.a
        self.v1(it, state)
        precs = tuple(a.precisions)
        big = a.big_eval
        self.warm_up(it, state, stream, tuple(sorted(set(precs) | ({big[3]} if big else set()))))
        g1 = g2 = None
        if a.g:
            span1, span2 = C.g_spans(a.g)
            C.sync(state.device)
            t = time.time()
            g1 = C.gradient_at_w(state, C.PoolView(stream, span1))
            g2 = C.gradient_at_w(state, C.PoolView(stream, span2))
            C.sync(state.device)
            self.write(it, dict(role="G", sample_ids=[list(span1), list(span2)], times=dict(gradient_s=time.time() - t),
                                g_norm=[C.norms(g1)[0], C.norms(g2)[0]]))
        e_sel = C.PoolView(stream, C.block_span("E_sel", a.e_sel))
        e_eval = C.PoolView(stream, C.block_span("E_eval", a.e_eval))
        views = {"E_sel": (e_sel, precs), "E_eval": (e_eval, precs)}
        if big:
            e_big = C.PoolView(stream, C.block_span("E_eval", int(big[2])))
            views["E_big"] = (e_big, (big[3],))
        base = [self.baseline(state, views, 1)]
        self.write(it, base[0])
        L = {name: {p: v["loss"] for p, v in d.items()} for name, d in base[0]["L"].items()}
        targets = [("whole", None)] + [(m, state.matrix_index(m)) for m in a.matrices]
        h_view = C.PoolView(stream, C.block_span("H", a.h)) if a.h else None
        ctx = dict(it=it, state=state, targets=targets, e_sel=e_sel, e_eval=e_eval, L=L, g=(g1, g2), h_view=h_view,
                   precs=precs)
        checks = dict(v3={}, fired={}, non_finite={})
        first_ck = None
        for b in a.grid:
            first = None
            for i in range(a.n_sel + a.n_held):
                role = "sel" if i < a.n_sel else "held"
                span = C.probe_span(b, i)
                x, y = C.PoolView(stream, span).batch()
                step = self.probe(it, state, span, x, y, role, b, i, wd_off=role == "held" and b in a.wd_off_b)
                self.measure(ctx, step, role, b, i, span, hvp=role == "held",
                             big=e_big if big and role == "held" and b == int(big[0]) else None, checks=checks)
                if i == 0:
                    first = (span, x, y, step.delta)
                    first_ck = first_ck or (b, *first)
                del step
            span, x, y, delta = first
            rep = self.probe(it, state, span, x, y, "repeat", b, 0)
            checks["v3"][str(b)] = self.repeat_row(it, state, rep, delta, b, span, str(b))
        if a.b_ref:
            for half in (False, True):
                b = a.b_ref // 2 if half else a.b_ref
                for k in range(a.n_ref):
                    role = "ref_sel" if k < a.n_ref // 2 else "ref_held"
                    span = C.ref_span(k, a.b_ref, half)
                    x, y = C.PoolView(stream, span).batch()
                    step = self.probe(it, state, span, x, y, role, b, k)
                    self.measure(ctx, step, role, b, k, span, hvp=role == "ref_held" and not half, big=None,
                                 checks=checks)
                    del step
        b, span, x, y, delta = first_ck
        rep = self.probe(it, state, span, x, y, "repeat", b, 0)
        checks["v3"]["checkpoint"] = self.repeat_row(it, state, rep, delta, b, span, "checkpoint")
        base.append(self.baseline(state, views, 2))
        self.write(it, base[1])
        checks["v4"] = {name: {p: abs(base[0]["L"][name][p]["loss"] - base[1]["L"][name][p]["loss"]) for p in d}
                        for name, d in base[0]["L"].items()}
        return checks

    def measure(self, ctx, step, role, b, i, span, hvp, big, checks):
        """The row of one probe: A(c) for every c, target and precision on E_sel (selection) or E_eval (held-out), the
        wd_off values, the 8,192-sequence term, the inner products with g_G1 and g_G2, u^T H u, the norms."""
        a, it, state = self.a, ctx["it"], ctx["state"]
        held = role in ("held", "ref_held")
        e = ctx["e_eval"] if held else ctx["e_sel"]
        e_name = "E_eval" if held else "E_sel"
        row = self.base_row(it, state, step, role, b, i, span)
        row["E"] = [e_name, list(e.span)]
        row["A"], row["times"]["eval_s"] = C.progress(state, step.delta, a.c, e, ctx["targets"], ctx["precs"],
                                                      ctx["L"][e_name])
        if step.delta0 is not None:
            row["wd_off"], row["times"]["wd_off_eval_s"] = C.progress(
                state, step.delta0, a.c, e, [("whole", None)], ctx["precs"], ctx["L"][e_name])
            row["wd_off_delta_norm"] = C.norms(step.delta0)[0]
        if big is not None:
            row["E_big"] = list(big.span)
            row["A_big"], row["times"]["big_eval_s"] = C.progress(
                state, step.delta, [a.big_eval[1]], big, [("whole", None)], (a.big_eval[3],), ctx["L"]["E_big"])
        total, per = C.norms(step.delta, [ix for _, ix in ctx["targets"] if ix is not None])
        row["delta_norm"] = dict(total=total, **{n: per[ix] for n, ix in ctx["targets"] if ix is not None})
        g1, g2 = ctx["g"]
        if g1 is not None:
            row["inner"] = dict(g1u=C.inner(g1, step.delta, state.eta0), g2u=C.inner(g2, step.delta, state.eta0))
        row["eta0"] = state.eta0
        if hvp and ctx["h_view"] is not None:
            out = self.curvature(state, ctx["h_view"], step.delta)
            row["times"]["curvature_s"] = out.pop("seconds")
            row["uHu"] = out
        row["non_finite"] = self.finite_flags(step, dict(A=row["A"], wd_off=row.get("wd_off"), A_big=row.get("A_big"),
                                                         inner=row.get("inner"), uHu=row.get("uHu")))
        if row["non_finite"]:
            checks["non_finite"].setdefault(str(b), []).append(i)
        if step.fired:
            checks["fired"].setdefault(str(b), []).append(i)
        self.write(it, row)

    # --- processes D and N (spec 9-1 sec. 19)

    def det(self, it, state, stream):
        """Each probe twice (V3 recorded), D saving the first Delta, N comparing both with it; L_E(w) twice (V4
        recorded). Neither V3 nor V4 stops the process."""
        a = self.a
        self.v1(it, state)
        self.warm_up(it, state, stream, ("bf16", "fp32"))
        targets = [(m, state.matrix_index(m)) for m in a.matrices]
        checks = dict(v3={}, non_finite={}, fired={})
        if a.process == "N":
            checks.update(vs_D={}, no_D={})
        for b in a.grid:
            for i in range(a.n_probes):
                key = f"{b}/{i}"
                span = C.probe_span(b, i)
                x, y = C.PoolView(stream, span).batch()
                first = self.probe(it, state, span, x, y, "probe", b, i)
                row = self.base_row(it, state, first, "probe", b, i, span)
                row.update(computation=1, delta_norm=self.delta_norms(first.delta, targets),
                           non_finite=self.finite_flags(first, {}))
                if a.process == "D":
                    row.update(self.save_delta(it, b, i, first.delta, state.names))
                self.write(it, row)
                second = self.probe(it, state, span, x, y, "repeat", b, i)
                bitwise, rel = relative(first.delta, second.delta, targets)
                rep = self.base_row(it, state, second, "repeat", b, i, span)
                rep.update(computation=2, repeat_of=key, bitwise=bitwise, rel_diff=rel["whole"], rel_diff_parts=rel,
                           non_finite=self.finite_flags(second, {}))
                checks["v3"][key] = dict(bitwise=bitwise, rel_diff=rel["whole"])
                if a.process == "N":
                    delta_d, reason = self.load_delta(it, b, i, state.names, state.device)
                    if delta_d is None:
                        rep["vs_D"] = checks["no_D"][key] = reason
                    else:
                        # spec 9-1 sec. 19: ||Delta_N - Delta_D|| / ||Delta_N|| (Delta_N the reference)
                        rep["vs_D"] = checks["vs_D"][key] = [relative(d, delta_d, targets)[1]
                                                             for d in (first.delta, second.delta)]
                    del delta_d
                self.write(it, rep)
                for step in (first, second):
                    if step.fired:
                        checks["fired"].setdefault(str(b), []).append(i)
                if row["non_finite"] or rep["non_finite"]:
                    checks["non_finite"].setdefault(str(b), []).append(i)
                del first, second
        view = C.PoolView(stream, C.block_span("E_sel", a.e_sel))
        rows = [self.baseline(state, {"E_sel": (view, ("bf16", "fp32"))}, k) for k in (1, 2)]
        for r in rows:
            self.write(it, r)
        checks["v4"] = {p: abs(rows[0]["L"]["E_sel"][p]["loss"] - rows[1]["L"]["E_sel"][p]["loss"]) for p in
                        ("bf16", "fp32")}
        return checks

    @staticmethod
    def delta_norms(delta, targets):
        total, per = C.norms(delta, [ix for _, ix in targets])
        return dict(total=total, **{n: per[ix] for n, ix in targets})

    def delta_path(self, it, b, i):
        return Path(self.a.delta_dir) / f"u{it['u']}_B{b}_i{i}.pt"

    def save_delta(self, it, b, i, delta, names):
        """D: the Delta as {parameter name: fp32 CPU tensor}, written under a temporary name, hashed, renamed, and its
        SHA-256 next to it as <name>.sha256 (shasum -c reads it)."""
        path = self.delta_path(it, b, i)
        if path.exists():
            raise RuntimeError(f"{path} exists: a Delta file is never overwritten")
        path.parent.mkdir(parents=True, exist_ok=True)
        t = time.time()
        tmp = path.with_name(path.name + ".tmp")
        torch.save({n: d.detach().cpu() for n, d in zip(names, delta)}, tmp)
        sha = sha256_file(tmp)
        tmp.rename(path)
        path.with_name(path.name + ".sha256").write_text(f"{sha}  {path.name}\n")
        return dict(delta_file=str(path), delta_sha256=sha, delta_save_s=time.time() - t)

    def load_delta(self, it, b, i, names, device):
        """N: (D's Delta on the device, None), or (None, "no D: <reason>") if the file or its .sha256 is missing, the
        SHA-256 differs or the parameters do not match."""
        path = self.delta_path(it, b, i)
        side = path.with_name(path.name + ".sha256")
        if not path.is_file() or not side.is_file():
            return None, f"no D: {path.name} or its .sha256 is not in {path.parent}"
        want, have = side.read_text().split()[0], sha256_file(path)
        if want != have:
            return None, f"no D: the SHA-256 of {path.name} is {have}, its .sha256 says {want}"
        saved = torch.load(path, map_location=device, weights_only=True)
        if list(saved) != list(names):
            return None, f"no D: the parameters of {path.name} differ from the model's"
        return [saved[n] for n in names], None

    def timing(self, it, state, stream):
        self.v1(it, state)
        self.warm_up(it, state, stream, ())
        b = self.a.timing_b
        span = C.probe_span(b, 0)
        x, y = C.PoolView(stream, span).batch()
        step = self.probe(it, state, span, x, y, "timing", b, 0)
        row = self.base_row(it, state, step, "timing", b, 0, span)
        row["non_finite"] = self.finite_flags(step, {})
        self.write(it, row)
        return dict(refresh=step.refresh, times=step.times)

    # --- the run

    def ledger(self, it, create=False):
        T.write_ledger(it["ledger"], it["record"], create=create)

    def run(self):
        C.apply_mode(self.deterministic)
        signal.signal(signal.SIGTERM, T.raise_on_sigterm)
        self.out.mkdir(parents=True, exist_ok=True)
        self.ledger_dir.mkdir(parents=True, exist_ok=True)
        process = int(self.a.process) if self.a.process.isdigit() else self.a.process
        self.summary = dict(process=process, status="running", dynamo=self.dynamo, deterministic=self.deterministic,
                            checkpoints=[], started_at=T.iso_time(START), device=str(self.device),
                            torch=torch.__version__,
                            CUBLAS_WORKSPACE_CONFIG=os.environ.get("CUBLAS_WORKSPACE_CONFIG"))
        try:
            for it in self.items:
                self.checkpoint(it)
            self.summary["status"] = "complete"
        except Stop as e:
            self.summary.update(status=e.status, failure_reason=e.reason)
            raise
        except (Exception, KeyboardInterrupt) as e:
            self.summary.update(status="failed", failure_reason=repr(e))
            raise
        finally:
            self.finish()

    def checkpoint(self, it):
        rec = it["record"]
        rec.update(started_at=T.iso_time(time.time()), env=T.environment(self.device), dynamo=self.dynamo,
                   artifact_paths=[str(it["rows"])])
        self.ledger(it, create=True)
        self.done.append(it)
        entry = dict(path=it["path"], kind=it["kind"], run_id=rec["run_id"], status="running")
        self.summary["checkpoints"].append(entry)
        run = None
        t0 = time.time()
        self.peak, self.counts, self.time_sums = 0.0, {}, {}
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()  # the checkpoint's own peak (spec 9-1 sec. 14)
        try:
            if not self.a.no_wandb:
                import wandb
                run = wandb.init(entity="hasegawa01-allegheny-college", project="soap-cbs", group=self.a.wandb_group,
                                 name=rec["run_id"], job_type="probe",
                                 config=dict(ledger=rec, argv=sys.argv, settings=vars(self.a)))
            print(f"checkpoint {it['kind']} {it['path']} u {it['u']}: run {rec['run_id']}", flush=True)
            stream = self.stream(it)
            state = C.State(it["path"], self.device)
            work = dict(full=self.full, deterministic=self.p2, timing=self.timing, D=self.det, N=self.det)[it["kind"]]
            checks = work(it, state, stream)
            del state
            entry.update(status="complete", checks=checks)
            rec["status"] = "complete"
        except Stop as e:
            entry.update(status=e.status, failure_reason=e.reason, checks=e.checks)
            rec.update(status=e.status, failure_reason=e.reason)
            raise
        except (Exception, KeyboardInterrupt) as e:
            entry.update(status="failed", failure_reason=repr(e))
            rec.update(status="failed", failure_reason=repr(e))
            raise
        finally:
            rec.update(checkpoint_wall_s=time.time() - t0, ended_at=T.iso_time(time.time()), checks=entry.get("checks"))
            self.mark_peak()
            summary = dict(status=entry["status"], wall_s=rec["checkpoint_wall_s"], rows=dict(self.counts),
                           time_sums_s=dict(self.time_sums), checks=entry.get("checks"),
                           peak_vram_gb=self.peak if self.device.type == "cuda" else None)
            rec["summary"] = summary
            self.ledger(it)
            self.write(it, dict(role="checkpoint", failure_reason=entry.get("failure_reason"), **summary))
            if run:
                run.summary.update(summary)
                run.save(str(it["rows"]), base_path=str(it["rows"].parent), policy="now")
                run.finish(exit_code=0 if entry["status"] == "complete" else 1)
            print(f"checkpoint {rec['run_id']}: {entry['status']}"
                  + (f" ({entry['failure_reason']})" if entry.get("failure_reason") else ""), flush=True)

    def finish(self):
        """actual_gpu_hours: this process's time, from before its imports, apportioned to its checkpoints by their wall
        times (spec 9-1 sec. 4.5)."""
        wall = time.time() - START
        walls = [it["record"]["checkpoint_wall_s"] or 0.0 for it in self.done]
        total = sum(walls)
        for it, w in zip(self.done, walls):
            rec = it["record"]
            hours = wall / 3600 * (w / total if total else 1 / len(walls)) * max(rec["gpu_count"], 1)
            rec["actual_gpu_hours"] = hours if rec["gpu_count"] else 0.0
            rate = T.su_per_gpu_hour(rec["gpu_model"])
            rec["actual_su"] = rec["actual_gpu_hours"] * rate if rate is not None else None
            self.ledger(it)
        self.summary.update(ended_at=T.iso_time(time.time()), wall_s=wall,
                            not_run=[it["path"] for it in self.items if it not in self.done])
        self.out.mkdir(parents=True, exist_ok=True)
        path = self.out / f"process{self.a.process}.json"
        found = []
        clean = T.finite_or_null(self.summary, "", found)
        clean["nonfinite_fields"] = found
        path.write_text(json.dumps(clean, indent=2, default=str, allow_nan=False) + "\n")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def relative(ref, other, targets):
    """(bitwise equal, {whole, <matrix>: ||other - ref|| / ||ref||}), C.same_delta's direction: ref is the reference
    (spec 9-1 sec. 19: ||Delta_N - Delta_D|| / ||Delta_N|| is relative(Delta_N, Delta_D))."""
    bitwise, whole = C.same_delta(ref, other)
    return bitwise, dict(whole=whole, **{n: C.same_delta([ref[ix]], [other[ix]])[1] for n, ix in targets})


def main(argv=None):
    a = parse_args(argv)
    try:
        proc = Process(a)
    except (Refused, C.DataError) as e:
        print(f"ERROR: {e}; nothing was run", file=sys.stderr, flush=True)
        return 2
    if a.check_only:
        for it in proc.items:
            print(f"check ok: {it['kind']} {it['path']} u {it['u']} run {it['record']['run_id']} pool end "
                  f"{it['plan'].end} of {it['n_seq'] - C.P_END}", flush=True)
        print(f"check-only, process {a.process}: {len(proc.items)} checkpoint(s) passed; nothing was run", flush=True)
        return 0
    try:
        proc.run()
    except Stop as e:
        print(f"STOPPED ({e.status}): {e.reason}", file=sys.stderr, flush=True)
        return 3
    print(f"process {a.process}: complete", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
