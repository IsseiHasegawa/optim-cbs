"""exp03 TODO14 (Figure C), spec 16-1 sec. 6: the launcher of one Figure C run. It runs a copy unchanged
(scripts/track3_sweep37_adapt.py for adapt, ramp, bbar and replay; scripts/track3_sweep37_tuned.py for q, x1, big2 and
big4) with the settings of one run file, wrapped from outside by the substitutions of sec. 6-2 (the eval points, the
initial weights' hash, the stop on a val loss that is not finite, the batch and the LR and betas of bbar and replay,
the first shard, and for a check run the stop, the saves and the state's hash). No function or class of the copy or of
the files it reads is changed inside.

    torchrun --standalone --nproc_per_node=1 scripts/track3_figc_launch.py --run-file <path>

Exit codes (sec. 6-3): 0 finished, or stopped at check.stop_at; 2 a run file or an environment that breaks a rule
(nothing is written); 3 a val loss not finite at an eval point; 4 a check of the launcher failed; on the copy's
SystemExit its code (1 if not an integer); 1 any other exception, raised again after the record. The launcher writes
<run_dir>/figc_launch.json, figc_lr.jsonl (bbar and replay with the LR override) and figc_evals.json, never a loss,
and prints status, steps, SHA-256 and paths only. For adapt and ramp the plan file's SHA-256 goes only to the closed
<run_dir>/figc_closed.json (mode 600), never to those files or the screen (revision 2). torch is not imported before
the copy's variables are set.
"""
import datetime
import functools
import math
import os
import runpy
import socket
import sys
import time
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
import track3_figc_common as F  # noqa: E402

# Their SHA-256 go to figc_launch.json, with the copy's (sec. 7)
CODE_FILES = ("track3_figc_launch.py", "track3_figc_common.py", "track3_muonh_s3.py", "track3_sweep_common.py",
              "track3_sweep37_cbs.py", "track3_muonh_hparams.py", "track3_muonh_composite.py")
LAUNCH_FILE, LR_FILE, EVALS_FILE, SAVES_DIR = "figc_launch.json", "figc_lr.jsonl", "figc_evals.json", "figc_saves"
CLOSED_FILE = "figc_closed.json"
ENV_REFUSED = ("TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR")


# The three stops are BaseException so that no `except Exception` inside the copy catches them.
class FigcStop(BaseException):
    def __init__(self, step):
        super().__init__(step)
        self.step = step


class FigcNonFinite(BaseException):
    def __init__(self, step):
        super().__init__(step)
        self.step = step


class FigcMismatch(BaseException):
    def __init__(self, check, step=None):
        super().__init__(check, step)
        self.check, self.step = check, step


class Refused(Exception):
    """Steps 1 to 4 of sec. 6-1 refused the run: exit 2, nothing written."""


def now_text():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def say(text):
    print(f"figc_launch: {text}", flush=True)


# ----------------------------------------------------------------------------- steps 1 and 3 of sec. 6-1

def parse_args(argv):
    if len(argv) != 2 or argv[0] != "--run-file":
        raise Refused("the only argument is --run-file <path>")
    return argv[1]


def check_env(run, env):
    """B5 and B2: no variable of the copy set from outside, world size 1, CUBLAS_WORKSPACE_CONFIG only with
    check.deterministic (and then :4096:8)."""
    set_outside = sorted(k for k in env if k.startswith(("MUONH_", "SWEEP_")) or k in ENV_REFUSED)
    if set_outside:
        raise Refused(f"environment: {', '.join(set_outside)} must not be set (the run file is the only source)")
    if env.get("WORLD_SIZE") != "1":
        raise Refused("environment: WORLD_SIZE must be 1")
    cublas = env.get("CUBLAS_WORKSPACE_CONFIG")
    if run.deterministic and cublas != F.CUBLAS:
        raise Refused(f"environment: CUBLAS_WORKSPACE_CONFIG must be {F.CUBLAS} with check.deterministic")
    if not run.deterministic and cublas is not None:
        raise Refused("environment: CUBLAS_WORKSPACE_CONFIG must not be set without check.deterministic")


def patch_names(run):
    """The substitutions of sec. 6-2 that this run gets, in the order they are put in."""
    off = run.patches_off
    names = [] if "eval" in off else ["eval_points"]
    names += ["init_hash", "nonfinite_stop"]
    if run.stage == 3:
        names.append("recorder")
    if run.cond == "bbar":
        names.append("bbar_batch")
    if run.cond in ("bbar", "replay") and "lr" not in off:
        names.append("lr_override")
    if run.start_shard > 0:
        names.append("start_shard")
    if run.check is not None:
        names.append("stop_save")
    return names


# ----------------------------------------------------------------------------- the run's state and records (sec. 7)

class State:
    """The run, what the launcher holds of the copy (the model and the optimizers), and the records."""

    def __init__(self, run, n_T):
        self.run = run
        self.dir = Path(run.run_dir)
        self.copy_path = F.REPO / run.copy
        self.env = F.copy_env(run)
        self.patches = patch_names(run)
        self.model = self.optimizers = None
        self.eval_steps = []
        self.lr_file = None
        # revision 2: the plan file's SHA-256 is not here but in figc_closed.json (create_closed)
        plan = None if run.plan_path is None else dict(plan_path=run.plan_path, plan_key=run.plan_key)
        self.record = dict(
            schema=F.LAUNCH_SCHEMA, run_file=run.path, run_file_sha256=run.sha256, run=run.data,
            copy_file=str(self.copy_path), copy_sha256=F.sha256_file(self.copy_path),
            code_sha256={name: F.sha256_file(SCRIPTS / name) for name in CODE_FILES},
            copy_env=self.env, patches=self.patches, seed=run.seed, torch_initial_seed=None,
            deterministic=run.deterministic, deterministic_algorithms=None,
            bbar=run.bbar_info,
            replay=None if run.replay is None else dict(points=run.replay.points, steps=run.replay.steps),
            start_shard=run.start_shard, n_T=n_T, plan=plan, init_weights_sha256=None, state_sha256=None, saves=[],
            status="running", stop_step=None, nonfinite_step=None, mismatch=None, copy_exit=None, error=None,
            exit_code=None, torch=None, hostname=socket.gethostname(), start_time=now_text(), end_time=None)

    # -------------------------------------------------------------- files

    def create_record(self):
        text = F.dumps_guarded(self.record, indent=1) + "\n"
        with open(self.dir / LAUNCH_FILE, "x") as f:
            f.write(text)

    def create_closed(self):
        """Revision 2, adapt and ramp: figc_closed.json, a new file of mode 600 holding only the plan file's SHA-256
        (null if the file cannot be read: the copy's load_config stops on it). Its content never goes to the screen."""
        if self.run.plan_path is None:
            return
        try:
            plan_sha = F.sha256_file(self.run.plan_path)
        except OSError:
            plan_sha = None
        text = F.dumps_closed(dict(schema=F.CLOSED_SCHEMA, plan_sha256=plan_sha)) + "\n"
        path = self.dir / CLOSED_FILE
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as f:
            os.fchmod(f.fileno(), 0o600)  # a umask could have taken the owner's write bit
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        say(f"closed record {path} (mode 600)")

    def _rewrite_record(self):
        text = F.dumps_guarded(self.record, indent=1) + "\n"
        tmp = self.dir / f".{LAUNCH_FILE}.tmp"
        with open(tmp, "w") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.dir / LAUNCH_FILE)

    def lr_row(self, row):
        line = F.dumps_guarded(row) + "\n"
        if self.lr_file is None:
            self.lr_file = open(self.dir / LR_FILE, "x")
        self.lr_file.write(line)
        self.lr_file.flush()

    # -------------------------------------------------------------- called from the wrappers

    def on_built(self, model, optimizers):
        """After ProbeDriver.__init__ (stage 3) or Hooks.__init__ (stage 2): the copy's model and optimizers, and the
        initial weights' SHA-256 (A3)."""
        self.model, self.optimizers = model, optimizers
        self.record["init_weights_sha256"] = F.params_sha256(model)
        say(f"initial weights sha256 {self.record['init_weights_sha256']}")

    def on_eval(self, step, val_loss):
        """After the copy's own eval record: the step is kept, and a value that is not finite stops the run (B3). The
        value itself is never kept."""
        self.eval_steps.append(step)
        if not math.isfinite(float(val_loss)):
            raise FigcNonFinite(step)

    def save(self, step):
        """B4's save at the start of step `step`: the model's and the optimizers' state_dict, to a new file only."""
        import torch

        d = self.dir / SAVES_DIR
        d.mkdir(exist_ok=True)
        path = d / f"step{step:06d}.pt"
        with open(path, "xb") as f:
            torch.save(dict(step=step, model=self.model.state_dict(),
                            optimizers=[o.state_dict() for o in self.optimizers]), f)
            f.flush()
            os.fsync(f.fileno())
        sha = F.sha256_file(path)
        self.record["saves"].append(dict(step=step, path=str(path), sha256=sha))
        say(f"saved step {step} {path} sha256 {sha}")

    def stop(self, step):
        if self.run.check["state_hash"]:
            self.record["state_sha256"] = F.state_sha256(self.model, self.optimizers)
            say(f"state at step {step} sha256 {self.record['state_sha256']['all']}")
        raise FigcStop(step)

    # -------------------------------------------------------------- the end (sec. 6-1 step 11, 6-3)

    def finish(self, exc):
        """(exit code, raise again): the record rewritten, figc_evals.json written, the process group destroyed."""
        status, code, again = outcome(exc)
        rec = self.record
        rec.update(status=status, exit_code=code, end_time=now_text())
        if isinstance(exc, FigcStop):
            rec["stop_step"] = exc.step
        elif isinstance(exc, FigcNonFinite):
            rec["nonfinite_step"] = exc.step
        elif isinstance(exc, FigcMismatch):
            rec["mismatch"] = dict(check=exc.check, step=exc.step)
        elif isinstance(exc, SystemExit):
            c = exc.code
            rec["copy_exit"] = dict(code=c if isinstance(c, int) else None,
                                    kind="int" if isinstance(c, int) else "none" if c is None else "message")
        elif exc is not None:
            rec["error"] = type(exc).__name__
        if self.lr_file is not None:
            self.lr_file.close()
        self._rewrite_record()
        text = F.dumps_guarded(dict(eval_steps=self.eval_steps, n=len(self.eval_steps))) + "\n"
        with open(self.dir / EVALS_FILE, "x") as f:
            f.write(text)
        dist = sys.modules.get("torch.distributed")
        if dist is not None and dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()
        say(f"status {status} exit {code} record {self.dir / LAUNCH_FILE}")
        if isinstance(exc, SystemExit) and exc.code is not None and not isinstance(exc.code, int):
            print(exc.code, file=sys.stderr)  # what Python prints for a SystemExit with a message
        return code, again


def outcome(exc):
    """(status, exit code, raise again) of sec. 6-3."""
    if exc is None:
        return "finished", 0, False
    if isinstance(exc, FigcStop):
        return "stopped_at", 0, False
    if isinstance(exc, FigcNonFinite):
        return "nonfinite", 3, False
    if isinstance(exc, FigcMismatch):
        return "mismatch", 4, False
    if isinstance(exc, SystemExit):
        return "copy_exit", exc.code if isinstance(exc.code, int) else 1, False
    return "error", 1, True


# ----------------------------------------------------------------------------- the substitutions (sec. 6-2)

def wrap_eval_due(orig):
    """A1: the original first (its TokenPoints moves on once per boundary), then also every step that is a multiple of
    125, recorded as the original records its own points."""
    @functools.wraps(orig)
    def eval_due(self, read, step):
        due = orig(self, read, step)
        if due:
            return due
        if step % F.EVAL_EVERY == 0:
            self.eval_steps.add(step)
            self._eval_open = time.perf_counter()
            return True
        return False
    return eval_due


def wrap_eval_steps(orig):
    """A2: the original steps and 0, 125, 250, ... below K, ascending."""
    @functools.wraps(orig)
    def eval_steps(B, K, I):
        return sorted(set(orig(B, K, I)) | set(range(0, K, F.EVAL_EVERY)))
    return eval_steps


def wrap_built(orig, st):
    """A3: ProbeDriver.__init__ or Hooks.__init__ as it is, then the launcher takes the model and the optimizers."""
    @functools.wraps(orig)
    def __init__(self, cfg, model, optimizers, *args, **kwargs):
        orig(self, cfg, model, optimizers, *args, **kwargs)
        st.on_built(model, optimizers)
    return __init__


def wrap_recorder_eval(orig, st):
    """B3 for stage 2: sweep.Recorder.eval as it is, then the check of the value."""
    @functools.wraps(orig)
    def eval(self, step, val_loss, training_time):
        orig(self, step, val_loss, training_time)
        st.on_eval(step, val_loss)
    return eval


def wrap_bbar(orig, run):
    """A7: at step k the copy must have read read_bbar(k); the batch is set to b(k) before the original (forced with
    one point leaves it there), which must return it."""
    b = F.bbar(run.tokens, run.steps)

    @functools.wraps(orig)
    def before_step(self, step, read):
        if not 0 <= step < b.S or read != F.bbar_read(b, step):
            raise FigcMismatch("bbar_read", step)
        want = F.bbar_batch(b, step)
        self.B = want
        got = orig(self, step, read)
        if got != want:
            raise FigcMismatch("bbar_batch", step)
        return got
    return before_step


def wrap_stop(orig, st):
    """B4, outside every other wrapper: at the start of step s, the save if s is in save_at, then the stop at stop_at
    (after the state's hash if asked)."""
    save_at, stop_at = set(st.run.save_at), st.run.stop_at

    @functools.wraps(orig)
    def before_step(self, step, *args):
        if step in save_at:
            st.save(step)
        if step == stop_at:
            st.stop(step)
        return orig(self, step, *args)
    return before_step


def make_loader(base, cbs, k):
    """A4: the training's shards from shard k on (self.files stays whole, so the records keep the whole list's
    numbers); after the first load the original next() goes on."""
    class FigcTokenLoader(base):
        def next(self, B):
            if self._iter is None:
                self._iter = iter(cbs.guard_train_files(self.files[k:]))
                self._load()
            return super().next(B)
    FigcTokenLoader.figc_start_shard = k
    return FigcTokenLoader


def wrap_steps(optimizers, loader, run, st):
    """A6, B1: each optimizer's step wrapped. At step k = loader.batches - 1 the AdamW groups get the LRs and betas of
    4-3 and MuonH its LR, after the copy's set_hparams; before MuonH's step the tokens read must be read_bbar(k + 1)
    (bbar) or replay_read(k + 1) (replay); after it the groups' actual LRs and betas go to figc_lr.jsonl."""
    muonh = [o for o in optimizers if type(o).__name__ == "MuonH"]
    adamw = [o for o in optimizers if type(o).__name__ != "MuonH"]
    if len(muonh) != 1 or len(adamw) != 1 or len(adamw[0].param_groups) != 3 or len(muonh[0].param_groups) != 1:
        raise FigcMismatch("optimizers")
    a, m = adamw[0], muonh[0]
    T, S, mult = run.tokens, run.steps, run.mult
    b = F.bbar(T, S)
    read_after = (lambda j: F.bbar_read(b, j)) if run.cond == "bbar" else (lambda j: run.replay.read[j])
    a_step, m_step = a.step, m.step

    def values():
        k = loader.batches - 1
        if not 0 <= k < S:
            raise FigcMismatch("lr_step", k)
        cfs = [g["cooldown_frac"] for g in a.param_groups] + [m.param_groups[0]["cooldown_frac"]]
        return (k,) + F.lr_betas(k, T, S, mult, cfs)

    def adamw_step(*args, **kwargs):
        _, lrs, betas = values()
        for g, name in zip(a.param_groups, F.AUX_GROUPS):
            g["lr"], g["betas"] = lrs[name], betas
        return a_step(*args, **kwargs)

    def muonh_step(*args, **kwargs):
        k, lrs, _ = values()
        if loader.read != read_after(k + 1):
            raise FigcMismatch("lr_read", k)
        m.param_groups[0]["lr"] = lrs["matrix"]
        out = m_step(*args, **kwargs)
        lr = {name: g["lr"] for name, g in zip(F.AUX_GROUPS, a.param_groups)}
        lr["matrix"] = m.param_groups[0]["lr"]
        st.lr_row(dict(step=k, read_bbar=F.bbar_read(b, k), lr=lr, betas=list(a.param_groups[0]["betas"])))
        return out

    a.step, m.step = adamw_step, muonh_step


def make_recorder(base, run, st):
    """S3.AdaptRecorder replaced by a subclass: eval as it is, then B3's check; for bbar and replay (unless lr is in
    patches_off) the optimizers' steps wrapped (wrap_steps)."""
    override = run.cond in ("bbar", "replay") and "lr" not in run.patches_off

    class FigcRecorder(base):
        def __init__(self, cfg, optimizers, loader, print0):
            super().__init__(cfg, optimizers, loader, print0)
            if override:
                wrap_steps(optimizers, loader, run, st)

        def eval(self, step, val_loss, training_time, read):
            super().eval(step, val_loss, training_time, read)
            st.on_eval(step, val_loss)
    return FigcRecorder


def install(st, patch=setattr):
    """Steps 8 and 9 of sec. 6-1: the modules the copy reads, imported first (the stage-3 torch parts made once), then
    the substitutions of st.patches put in with patch(owner, name, value)."""
    import track3_muonh_s3 as S3
    import track3_sweep37_cbs as cbs
    import track3_sweep_common as sweep

    run, names = st.run, st.patches
    if run.stage == 3:
        D, R, L = S3.ProbeDriver, S3.AdaptRecorder, S3.TokenLoader
        if "eval_points" in names:
            patch(D, "eval_due", wrap_eval_due(D.eval_due))
        patch(D, "__init__", wrap_built(D.__init__, st))
        patch(S3, "AdaptRecorder", make_recorder(R, run, st))
        if "bbar_batch" in names:
            patch(D, "before_step", wrap_bbar(D.before_step, run))
        if "start_shard" in names:
            patch(S3, "TokenLoader", make_loader(L, cbs, run.start_shard))
        if "stop_save" in names:
            patch(D, "before_step", wrap_stop(D.before_step, st))
    else:
        if "eval_points" in names:
            patch(sweep, "eval_steps", wrap_eval_steps(sweep.eval_steps))
        patch(cbs.Hooks, "__init__", wrap_built(cbs.Hooks.__init__, st))
        patch(sweep.Recorder, "eval", wrap_recorder_eval(sweep.Recorder.eval, st))
        if "stop_save" in names:
            patch(cbs.Hooks, "before_step", wrap_stop(cbs.Hooks.before_step, st))


# ----------------------------------------------------------------------------- sec. 6-1

def prepare(argv, env):
    """Steps 1 to 5 up to figc_launch.json (status running): the State. Refused or F.RunFileError before anything
    is written. figc_closed.json, the rest of step 5, is made by main."""
    run = F.load_run(parse_args(argv))
    check_env(run, env)
    n_T = None
    if run.start_shard > 0:
        try:
            n_T = F.start_shard_check(run.tokens, run.start_shard)
        except ValueError as e:
            raise Refused(str(e)) from None
    st = State(run, n_T)
    st.create_record()
    say(f"run file {run.path} sha256 {run.sha256}")
    say(f"copy {st.copy_path} sha256 {st.record['copy_sha256']}")
    say(f"status running record {st.dir / LAUNCH_FILE}")
    return st


def launch(st):
    """Steps 6 to 10: the copy's variables, torch with the seed (and determinism for a check run that asks), the
    substitutions, then the copy itself."""
    os.environ.update(st.env)
    import torch

    if st.run.deterministic:
        torch.use_deterministic_algorithms(True, warn_only=False)
    torch.manual_seed(st.run.seed)
    st.record.update(torch=str(torch.__version__), torch_initial_seed=torch.initial_seed(),
                     deterministic_algorithms=torch.are_deterministic_algorithms_enabled())
    sys.path.insert(0, str(SCRIPTS))
    install(st)
    copy = str(st.copy_path)
    sys.argv = [copy]
    runpy.run_path(copy, run_name="__main__")


def main(argv=None, env=None):
    argv = sys.argv[1:] if argv is None else argv
    env = os.environ if env is None else env
    try:
        st = prepare(argv, env)
    except (Refused, F.RunFileError, OSError) as e:
        print(f"figc_launch: refused, nothing written: {e}", file=sys.stderr)
        return 2
    try:
        # inside the guard, as figc_launch.json exists already: a failure here is recorded as an error
        st.create_closed()
        launch(st)
    except BaseException as e:  # noqa: BLE001 - every ending is recorded (sec. 6-3)
        code, again = st.finish(e)
        if again:
            raise
        return code
    return st.finish(None)[0]


if __name__ == "__main__":
    sys.exit(main())
