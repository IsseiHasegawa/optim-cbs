"""exp04 TODO3: stream M's record of the training's microbatches for train_small37_cbs.py (todo/todo3.md revision 1).

This is the MUONH_TRAIN_CBS part of stream M's Hooks (scripts/track3_sweep37_cbs.py), run as stream M runs it with
MUONH_TRAIN_CBS=steps, MUONH_PROBE=off, MUONH_NS=off and MUONH_CBS_DETERMINISM=keep. At each step s of --cbs-steps
(m = 1, 2, ... in order), begin_microbatches(s, ...) builds spec 13-2's collector_v2 before the microbatch loop,
after_microbatch(i) feeds it after each backward, and before_opt_step(s), after the all_reduce and before opt.step()
(muon_update overwrites p.grad), runs ProbeRecorder.record_train with the Newton-Schulz input record: beta is MuonH's
mu, K = s + 1, the LR multiplier is #37's set_hparams at s. scripts/track3_cbs_probe.py, scripts/track3_cbs_estimators.py
and stream M's lr_mult, cbs_determinism and helpers are imported unchanged.

Where this differs from stream M's Hooks (nothing of it is in the estimates): the matrices are every 2-D parameter of
the model's blocks, as many as the model has (48 for 8 layers), where stream M asks for exactly 72; there is no probe,
no reserved shard and no shard plan, so the train_batch row of cbs_events.jsonl has tokens_before (s x batch) where
stream M has data_position, and the summary has no reserved shards.

Records, in out: cbs_train.jsonl holds the estimates (they are written nowhere else); cbs_events.jsonl holds the radius
|W_l|_F of the matrices, each point's status, determinism settings and seconds, and the training batch's SHA-256;
cbs_summary.json is written at the end (or at exit). The log and the console get the status, the point and the seconds
only, and one config line (the steps, the sizes and the code's SHA-256, no path).

Nothing here changes the training: p.grad, the parameters and the optimizer state are only read (the state through
opt.state.get, which adds no entry), no random numbers are drawn, and an exception during training is recorded, never
raised. A wrong setting stops with SystemExit before training.
"""
import atexit
import hashlib
import json
import socket
import sys
import time
from collections import Counter
from pathlib import Path

import torch

sys.path.append(str(Path(__file__).resolve().parents[2] / "scripts"))
import track3_cbs_estimators as E  # noqa: E402
import track3_cbs_probe as P  # noqa: E402
import track3_sweep37_cbs as S37  # noqa: E402

TRAIN_FILE = P.TRAIN_FILE  # "cbs_train" -> cbs_train.jsonl
EVENTS_FILE, SUMMARY_FILE = S37.EVENTS_FILE, S37.SUMMARY_FILE
DETERMINISM = "keep"  # stream M's MUONH_CBS_DETERMINISM default
CODE_FILES = {name: Path(path) for name, path in (
    ("exp04_cbs", __file__), ("track3_cbs_estimators", E.__file__), ("track3_cbs_probe", P.__file__),
    ("track3_sweep37_cbs", S37.__file__))}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def code_files():
    return {name: dict(file=str(path.resolve()), sha256=sha256_file(path)) for name, path in CODE_FILES.items()}


def plan_points(steps, train_steps):
    """{s: m} with m = 1, 2, ... in the order of steps; SystemExit unless the steps are ascending, without repeats and
    in 1..K-1 (stream M's rule for MUONH_CBS_STEPS)."""
    steps = tuple(steps)
    if not steps or list(steps) != sorted(set(steps)):
        raise SystemExit(f"exp04_cbs: the steps {steps} are not ascending without repeats")
    bad = [s for s in steps if not 1 <= s <= train_steps - 1]
    if bad:
        raise SystemExit(f"exp04_cbs: the steps {bad} are not in 1..{train_steps - 1}")
    return {s: m for m, s in enumerate(steps, 1)}


class Hooks:
    """Built once after the optimizers (SystemExit on a wrong setting, before training); then, per step s:
    begin_microbatches(s, ...) before the microbatch loop, after_microbatch(i) after each backward, before_opt_step(s)
    after the all_reduce; finish() after the loop. Rank 0 writes; the estimates need world size 1. mb_seq is the
    training's microbatch in sequences (#37's mbs, 64)."""

    def __init__(self, model, optimizers, *, batch_size, train_steps, steps, out, print0, ns_fn, mb_seq=E.MBS):
        self.model, self.B, self.K = model, batch_size, train_steps
        self.print0, self.ns_fn, self.train_mb_seq = print0, ns_fn, mb_seq
        self.rank, world = S37._rank_world()
        if world != 1:
            raise SystemExit(f"exp04_cbs: the estimates need world size 1, not {world}")
        named = [(n, p) for n, p in model.named_parameters() if n.startswith("blocks.") and p.ndim == 2]
        if not named:
            raise SystemExit("exp04_cbs: the model has no matrices in its blocks")
        muonh = [o for o in optimizers if type(o).__name__ == "MuonH"]
        if len(muonh) != 1 or len(muonh[0].param_groups) != 1:
            raise SystemExit("exp04_cbs: one MuonH optimizer with one param group expected")
        self.opt, group = muonh[0], muonh[0].param_groups[0]
        if len(group["params"]) != len(named) or set(group["params"]) != {p for _, p in named}:
            raise SystemExit(f"exp04_cbs: MuonH's params are not the {len(named)} matrices of the blocks")
        self.names, self.params = [n for n, _ in named], [p for _, p in named]
        self.mu, self.cooldown_frac = group["mu"], group["cooldown_frac"]
        self.points = plan_points(steps, train_steps)
        self.tracker_train = E.Alg1Tracker(P.PROBE_KEYS)
        self.collector, self.collector_error, self.sync_seconds = None, None, 0.0
        self.done = []  # per point: step, m, status, total seconds
        self.errors = []
        self.w_first = self.w_last = None
        self.finished = False
        self.start_time = S37.sweep.now_text()
        if self.rank != 0:
            return
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.events = open(self.out / EVENTS_FILE, "x")
        self.recorder = P.ProbeRecorder(self.out, TRAIN_FILE)
        atexit.register(self._at_exit)
        self.w_first = self.w_last = self._norms()
        self._event(dict(kind="radius", step=0, when="before step 0", names=self.names,
                         shapes=[list(p.shape) for p in self.params], w_frob=self.w_first))
        # no path in the log: a line holding "val_loss" before the first val would make the log unreadable (track3_log)
        self.print0("muonh_cbs: config " + json.dumps(dict(
            steps=list(self.points), batch_tokens=self.B, train_steps=self.K, n_matrices=len(self.params),
            mb_seq=self.train_mb_seq, beta=self.mu, cooldown_frac=self.cooldown_frac, determinism=DETERMINISM,
            code_sha256={k: v["sha256"] for k, v in code_files().items()}), sort_keys=True), console=True)
        self._say(f"points: train {len(self.points)}; {len(self.params)} matrices")

    # ------------------------------------------------------------------ small parts (as stream M's)

    def lr_mult(self, step):
        return S37.lr_mult(step, self.K, self.cooldown_frac)

    def _norms(self):
        """|W_l|_F of the matrices in float64 (read only)."""
        with torch.no_grad():
            return torch.stack([p.detach().to(torch.float64).norm() for p in self.params]).tolist()

    def _norms_safe(self, row):
        try:
            row["w_frob"] = self.w_last = self._norms()
        except Exception as e:  # noqa: BLE001 - recorded, never stops the training
            row["w_frob"], row["w_frob_error"] = None, S37._error(e)

    def _event(self, row):
        try:
            self.events.write(json.dumps(row) + "\n")
            self.events.flush()
        except Exception as e:  # noqa: BLE001
            self.errors.append(f"{row.get('kind')} step {row.get('step')}: cbs_events not written: {S37._error(e)}")

    def _say(self, text):
        """Status, point and seconds only: the estimates never go to the log or the console."""
        try:
            self.print0(f"muonh_cbs: {text}", console=True)
        except Exception as e:  # noqa: BLE001
            self.errors.append(f"print: {S37._error(e)}")

    def _ns_sources(self):
        """(p.grad, momentum) of each matrix before opt.step(). The state is read with opt.state.get: opt.state is a
        defaultdict, so opt.state[p] would add an empty entry. Before the first step MuonH has no momentum yet and
        starts from zeros, as MuonH.step does."""
        out = []
        for p in self.params:
            state = self.opt.state.get(p)
            momentum = state.get("momentum") if state else None
            out.append((p.grad, momentum if momentum is not None else torch.zeros_like(p)))
        return out

    # ------------------------------------------------------------------ the hooks

    def begin_microbatches(self, step, n_mb, inputs, targets):
        """At a point: the collector, and the training batch's SHA-256 (inputs and the last target, the B + 1 tokens
        of buf, as uint16 little-endian bytes: read_block's rule) with the tokens trained before this step."""
        self.collector, self.collector_error, self.sync_seconds = None, None, 0.0
        if self.rank != 0 or step not in self.points:
            return
        t0 = time.perf_counter()
        row = dict(kind="train_batch", step=step, m=self.points[step])
        try:
            self.collector = P.collector_v2(self.params, n_mb, k=1, mb_seq=self.train_mb_seq, names=self.names)
        except Exception as e:  # noqa: BLE001 - the point is recorded as invalid in before_opt_step
            self.collector_error = f"collector: {S37._error(e)}"
            row["collector_error"] = self.collector_error
        try:
            buf = torch.cat([inputs.detach().reshape(-1).to(torch.int64),
                             targets.detach().reshape(-1)[-1:].to(torch.int64)])
            raw = buf.cpu().numpy().astype("<u2").tobytes()
            row.update(sha256=hashlib.sha256(raw).hexdigest(), tokens=buf.numel(), tokens_before=step * self.B)
        except Exception as e:  # noqa: BLE001
            row["error"] = S37._error(e)
        row["seconds"] = time.perf_counter() - t0
        self._event(row)

    def after_microbatch(self, i):
        """At a point: synchronize first, so the rest of the backward is not counted in the collector's seconds (the
        synchronization's seconds go to the point's cbs_events row), then the collector."""
        c = self.collector
        if c is None:
            return
        t0 = time.perf_counter()
        try:
            if self.params[0].is_cuda:
                torch.cuda.synchronize()
        except Exception as e:  # noqa: BLE001
            self.errors.append(f"synchronize, microbatch {i}: {S37._error(e)}")
        self.sync_seconds += time.perf_counter() - t0
        c.after_microbatch(i)

    def before_opt_step(self, step):
        """After the all_reduce, before opt.step(): the record of the training's microbatches (record_train, with the
        Newton-Schulz input record)."""
        if self.rank != 0 or step not in self.points:
            self.collector = None
            return
        t0 = time.perf_counter()
        m = self.points[step]
        row = dict(kind="train_step", step=step, m=m, record=TRAIN_FILE)
        try:
            sources = self._ns_sources()
            lr = self.lr_mult(step)
            with S37.cbs_determinism(DETERMINISM, row):
                out = self._record_train(step, lr, sources)
            row["status"] = out["status"]
        except Exception as e:  # noqa: BLE001 - recorded, never stops the training
            row.update(status="error", error=S37._error(e))
        finally:
            self.collector = None
        row["sync_seconds"] = self.sync_seconds
        self._norms_safe(row)
        row["seconds"] = time.perf_counter() - t0
        self._event(row)
        self._say(f"{row['record']} step {step} m {m} {row['status']} {row['seconds']:.3f}s")

    def _record_train(self, step, lr, sources):
        if self.collector is not None:
            out = self.recorder.record_train(
                self.collector, self.tracker_train, step=step, tokens=step * self.B, lr_mult=lr, weights=self.params,
                beta=self.mu, K=step + 1, ns_sources=sources, ns_fn=self.ns_fn)
        else:  # collector_v2 itself failed
            reason = self.collector_error or "collector: not built"
            out = dict(kind="cbs_train", step=step, tokens=step * self.B, lr_mult=lr, beta=self.mu, K=step + 1,
                       status="invalid", reason=reason,
                       alg1=self.tracker_train.update(None, lr, invalid=reason), seconds=dict(total=0.0))
            try:
                self.recorder.write(out)
            except Exception as e:  # noqa: BLE001
                out["write_error"] = S37._error(e)
        sec = out.get("seconds")
        self.done.append(dict(step=step, m=self.points[step], status=out.get("status"),
                              seconds=sec.get("total") if isinstance(sec, dict) else None))
        return out

    # ------------------------------------------------------------------ the end

    def summary(self, finished):
        rel = None
        if self.w_first is not None and self.w_last is not None:
            rel = max(abs(b - a) / a for a, b in zip(self.w_first, self.w_last))
        return dict(
            finished=finished, code_files=code_files(), batch_tokens=self.B, train_steps=self.K,
            n_matrices=len(self.params), mb_seq=self.train_mb_seq, beta=self.mu, determinism=DETERMINISM,
            points=[[s, m] for s, m in sorted(self.points.items())], done=self.done,
            counts=dict(Counter(r["status"] for r in self.done)),
            train_seconds_median=S37._median([r["seconds"] for r in self.done if r["seconds"] is not None]),
            w_frob_rel_diff_max=rel, errors=self.errors, torch=torch.__version__, hostname=socket.gethostname(),
            start_time=self.start_time, end_time=S37.sweep.now_text())

    def _write_summary(self, finished):
        for f in (self.events, self.recorder.file):
            f.close()
        with open(self.out / SUMMARY_FILE, "w") as f:
            f.write(json.dumps(self.summary(finished), indent=1) + "\n")

    def finish(self):
        if self.rank != 0 or self.finished:
            return
        self._write_summary(True)
        self.finished = True
        atexit.unregister(self._at_exit)
        self.print0(f"muonh_cbs: wrote {self.out}", console=True, log=False)

    def _at_exit(self):
        if self.finished:
            return
        try:
            self._write_summary(False)
        except Exception as e:  # nothing may hide the run's own exit status
            print(f"muonh_cbs: {SUMMARY_FILE} not written at exit: {S37._error(e)}", file=sys.stderr)
