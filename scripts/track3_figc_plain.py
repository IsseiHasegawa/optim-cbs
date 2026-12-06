"""exp03 TODO14 (Figure C), spec 16-2 sec. 4 (D2, R1-S5): the plain launcher of the DeltaAI check job. It runs a copy
unchanged (scripts/track3_sweep37_adapt.py for stage 3, scripts/track3_sweep37_tuned.py for stage 2) with the copy's
variables of a run file, the seed and the deterministic mode, and nothing else of the launcher (no eval points, no
initial weights' hash, no stop on a val loss, no other substitution). To see the state it wraps only the stage-3
copy's ProbeDriver.before_step, or the stage-2 copy's track3_sweep37_cbs.Hooks.__init__ (which keeps the optimizers it
is given) and Hooks.before_step, and only when the run file asks for a stop or a save.

    torchrun --standalone --nproc_per_node=1 scripts/track3_figc_plain.py --run-file <path>

Exit codes: 0 finished, or stopped at stop_at; 2 a run file or an environment that breaks a rule (nothing is
written); on the copy's SystemExit its code (1 if not an integer); 1 any other exception, raised again after the
record. It writes <run_dir>/figc_plain.json (never a loss and never a plan's SHA-256) and the saves, and prints
status, steps, SHA-256 and paths only. torch is not imported before the copy's variables are set.
"""
import datetime
import functools
import hashlib
import json
import os
import re
import runpy
import socket
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
import track3_figc_common as F  # noqa: E402

PLAIN_SCHEMA = "figc-plain/1"
RECORD_SCHEMA = "figc-plain-record/1"
PLAIN_FILE, SAVES_DIR = "figc_plain.json", "figc_saves"
PLAIN_FIELDS = ("schema", "stage", "env", "seed", "run_dir", "stop_at", "state_hash", "save_at", "deterministic",
                "made_from")
RUN_DIR_NAMES = ("sweep", PLAIN_FILE, SAVES_DIR)
PATH_KEYS = ("SWEEP_OUT", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR")
PATH_DIRS = {"SWEEP_OUT": "sweep", "TORCHINDUCTOR_CACHE_DIR": "inductor_cache", "TRITON_CACHE_DIR": "triton_cache"}
# The saves are this tool's own; trace and normalize are the check job of stage 3's, never a copy as Figure C runs it
ENV_REFUSED_KEYS = ("SWEEP_SAVE_STEPS", "SWEEP_SAVE_DIR", "MUONH_S3_TRACE", "MUONH_S3_NORMALIZE")
CODE_FILES = ("track3_figc_plain.py", "track3_figc_common.py", "track3_muonh_s3.py", "track3_sweep_common.py",
              "track3_sweep37_cbs.py", "track3_muonh_hparams.py", "track3_muonh_composite.py")
SHA256_TEXT = re.compile(r"[0-9a-f]{64}")


class PlainFileError(ValueError):
    """A rule of sec. 4 broken: the text names the field and the rule only."""


class Refused(Exception):
    """Steps 1 and 2 refused the run: exit 2, nothing written."""


# BaseException, so that no `except Exception` inside the copy catches it.
class PlainStop(BaseException):
    def __init__(self, step):
        super().__init__(step)
        self.step = step


def now_text():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def say(text):
    print(f"figc_plain: {text}", flush=True)


# ----------------------------------------------------------------------------- step 1: the run file

class Plain:
    """A plain run file that passed sec. 4."""

    def __init__(self, path, sha256, data):
        self.path, self.sha256, self.data = path, sha256, data
        self.stage, self.env, self.seed = data["stage"], data["env"], data["seed"]
        self.run_dir, self.stop_at, self.state_hash = data["run_dir"], data["stop_at"], data["state_hash"]
        self.save_at, self.deterministic, self.made_from = tuple(data["save_at"]), data["deterministic"], \
            data["made_from"]
        self.copy = F.COPIES[self.stage]


def _need(ok, field, rule):
    if not ok:
        raise PlainFileError(f"{field}: {rule}")


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def check_env_field(env, run_dir):
    _need(isinstance(env, dict) and all(isinstance(k, str) and isinstance(v, str) for k, v in env.items()), "env",
          "must be an object of strings")
    bad = sorted(k for k in env if not (k.startswith(("MUONH_", "SWEEP_")) or k in PATH_KEYS))
    _need(not bad, "env", f"keys other than MUONH_*, SWEEP_*, {', '.join(PATH_KEYS[1:])}: {', '.join(bad)}")
    refused = sorted(k for k in env if k in ENV_REFUSED_KEYS)
    _need(not refused, "env", f"must not hold {', '.join(refused)}")
    for key in PATH_KEYS:
        want = str(Path(run_dir) / PATH_DIRS[key])
        _need(env.get(key) == want, "env", f"{key} must be <run_dir>/{PATH_DIRS[key]}")


def check_plain(d):
    """The rules of the table of sec. 4 on the object d (run_dir as it is at the time of the call)."""
    _need(isinstance(d, dict), "run file", "must be one JSON object")
    missing, extra = sorted(set(PLAIN_FIELDS) - set(d)), sorted(set(d) - set(PLAIN_FIELDS))
    _need(not missing, "run file", f"fields missing: {', '.join(missing)}")
    _need(not extra, "run file", f"unknown fields: {', '.join(extra)}")
    _need(isinstance(d["schema"], str) and d["schema"] == PLAIN_SCHEMA, "schema", f"must be {PLAIN_SCHEMA!r}")
    _need(_is_int(d["stage"]) and d["stage"] in (2, 3), "stage", "must be 2 or 3")
    seed = d["seed"]
    _need(_is_int(seed) and 0 <= seed < F.SEED_LIMIT, "seed", "must be an integer from 0 to 2^63 - 1")
    run_dir = d["run_dir"]
    _need(isinstance(run_dir, str) and os.path.isabs(run_dir), "run_dir", "must be an absolute path")
    _need(os.path.isdir(run_dir), "run_dir", "must be an existing folder")
    _need(not any(os.path.lexists(os.path.join(run_dir, n)) for n in RUN_DIR_NAMES), "run_dir",
          f"must hold none of {', '.join(RUN_DIR_NAMES)}")
    check_env_field(d["env"], run_dir)
    stop = d["stop_at"]
    _need(stop is None or (_is_int(stop) and stop >= 1), "stop_at", "must be null or an integer of at least 1")
    _need(isinstance(d["state_hash"], bool), "state_hash", "must be true or false")
    _need(not d["state_hash"] or stop is not None, "state_hash", "true needs stop_at")
    save = d["save_at"]
    _need(isinstance(save, list) and all(_is_int(s) for s in save), "save_at", "must be a list of integers")
    _need(all(a < b for a, b in zip(save, save[1:])), "save_at", "must be ascending without duplicates")
    _need(all(s >= 1 for s in save), "save_at", "must be at least 1")
    _need(stop is None or all(s <= stop for s in save), "save_at", "must be at most stop_at")
    _need(isinstance(d["deterministic"], bool), "deterministic", "must be true or false")
    m = d["made_from"]
    if m is not None:
        _need(isinstance(m, dict) and set(m) == {"run_file", "sha256"}, "made_from",
              "must be null or an object of run_file and sha256")
        _need(isinstance(m["run_file"], str) and os.path.isabs(m["run_file"]), "made_from.run_file",
              "must be an absolute path")
        _need(isinstance(m["sha256"], str) and SHA256_TEXT.fullmatch(m["sha256"]) is not None, "made_from.sha256",
              "must be 64 lower-case hexadecimal digits")


def load_plain(path):
    """The run file at path checked by every rule of sec. 4: a Plain with the SHA-256 of the bytes read."""
    path = Path(path)
    try:
        raw = path.read_bytes()
    except OSError:
        raise PlainFileError("run file: cannot be read") from None
    try:
        d = json.loads(raw)
    except ValueError:
        raise PlainFileError("run file: not JSON") from None
    check_plain(d)
    return Plain(str(path.resolve()), hashlib.sha256(raw).hexdigest(), d)


def parse_args(argv):
    if len(argv) != 2 or argv[0] != "--run-file":
        raise Refused("the only argument is --run-file <path>")
    return argv[1]


def check_env(plain, env):
    """Step 2, as the launcher's step 3: no variable of the copy set from outside, world size 1, CUBLAS_WORKSPACE_CONFIG
    only with deterministic (and then :4096:8)."""
    set_outside = sorted(k for k in env if k.startswith(("MUONH_", "SWEEP_")) or k in PATH_KEYS[1:])
    if set_outside:
        raise Refused(f"environment: {', '.join(set_outside)} must not be set (the run file is the only source)")
    if env.get("WORLD_SIZE") != "1":
        raise Refused("environment: WORLD_SIZE must be 1")
    cublas = env.get("CUBLAS_WORKSPACE_CONFIG")
    if plain.deterministic and cublas != F.CUBLAS:
        raise Refused(f"environment: CUBLAS_WORKSPACE_CONFIG must be {F.CUBLAS} with deterministic")
    if not plain.deterministic and cublas is not None:
        raise Refused("environment: CUBLAS_WORKSPACE_CONFIG must not be set without deterministic")


# ----------------------------------------------------------------------------- the record, the saves and the stop

class State:
    def __init__(self, plain):
        self.plain = plain
        self.dir = Path(plain.run_dir)
        self.copy_path = F.REPO / plain.copy
        self.model = self.optimizers = None
        self.record = dict(
            schema=RECORD_SCHEMA, run_file=plain.path, run_file_sha256=plain.sha256, run=plain.data,
            copy_file=str(self.copy_path), copy_sha256=F.sha256_file(self.copy_path),
            code_sha256={name: F.sha256_file(SCRIPTS / name) for name in CODE_FILES}, env=plain.env, patches=[],
            seed=plain.seed, torch_initial_seed=None, deterministic=plain.deterministic,
            deterministic_algorithms=None, state_sha256=None, saves=[], status="running", stop_step=None,
            copy_exit=None, error=None, exit_code=None, torch=None, hostname=socket.gethostname(),
            start_time=now_text(), end_time=None)

    def create_record(self):
        text = F.dumps_guarded(self.record, indent=1) + "\n"
        with open(self.dir / PLAIN_FILE, "x") as f:
            f.write(text)

    def _rewrite_record(self):
        text = F.dumps_guarded(self.record, indent=1) + "\n"
        tmp = self.dir / f".{PLAIN_FILE}.tmp"
        with open(tmp, "w") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.dir / PLAIN_FILE)

    def on_built(self, model, optimizers):
        self.model, self.optimizers = model, optimizers

    def save(self, step):
        """The launcher's save (B4): the model's and the optimizers' state_dict at the start of step `step`, to a new
        file only, then its SHA-256."""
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
        if self.plain.state_hash:
            self.record["state_sha256"] = F.state_sha256(self.model, self.optimizers)
            say(f"state at step {step} sha256 {self.record['state_sha256']['all']}")
        raise PlainStop(step)

    def finish(self, exc):
        """(exit code, raise again): the record rewritten, the process group destroyed."""
        status, code, again = outcome(exc)
        rec = self.record
        rec.update(status=status, exit_code=code, end_time=now_text())
        if isinstance(exc, PlainStop):
            rec["stop_step"] = exc.step
        elif isinstance(exc, SystemExit):
            c = exc.code
            rec["copy_exit"] = dict(code=c if isinstance(c, int) else None,
                                    kind="int" if isinstance(c, int) else "none" if c is None else "message")
        elif exc is not None:
            rec["error"] = type(exc).__name__
        self._rewrite_record()
        dist = sys.modules.get("torch.distributed")
        if dist is not None and dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()
        say(f"status {status} exit {code} record {self.dir / PLAIN_FILE}")
        if isinstance(exc, SystemExit) and exc.code is not None and not isinstance(exc.code, int):
            print(exc.code, file=sys.stderr)  # what Python prints for a SystemExit with a message
        return code, again


def outcome(exc):
    if exc is None:
        return "finished", 0, False
    if isinstance(exc, PlainStop):
        return "stopped_at", 0, False
    if isinstance(exc, SystemExit):
        return "copy_exit", exc.code if isinstance(exc.code, int) else 1, False
    return "error", 1, True


# ----------------------------------------------------------------------------- the wrappers (step 7)

def wrap_built(orig, st):
    """Stage 2 (R1-S5 1): Hooks.__init__ as it is, then the model and the optimizers it was given are kept; Hooks
    itself holds MuonH only."""
    @functools.wraps(orig)
    def __init__(self, cfg, model, optimizers, *args, **kwargs):
        orig(self, cfg, model, optimizers, *args, **kwargs)
        st.on_built(model, optimizers)
    return __init__


def wrap_stop(orig, st, from_self):
    """At the start of step s: the save if s is in save_at, then the stop at stop_at (after the state's hash if
    asked), then the original. from_self(self) gives the model and the optimizers (stage 3), or None (stage 2, taken
    by wrap_built)."""
    save_at, stop_at = set(st.plain.save_at), st.plain.stop_at

    @functools.wraps(orig)
    def before_step(self, step, *args):
        if from_self is not None and (step in save_at or step == stop_at):
            st.on_built(*from_self(self))
        if step in save_at:
            st.save(step)
        if step == stop_at:
            st.stop(step)
        return orig(self, step, *args)
    return before_step


def install(st, patch=setattr):
    """Steps 6 and 7: the modules the copy reads imported (the stage-3 torch parts made once), then the wrappers put
    in with patch(owner, name, value) when the run file asks for a stop or a save; their names go to the record."""
    import track3_muonh_s3 as S3
    import track3_sweep37_cbs as cbs
    import track3_sweep_common  # noqa: F401 - the copy's module, read before it as the launcher reads it

    if st.plain.stage == 3:
        S3.ProbeDriver  # noqa: B018 - makes the torch parts, which the copy would make at its first use
    if st.plain.stop_at is None and not st.plain.save_at:
        return []
    if st.plain.stage == 3:
        D = S3.ProbeDriver
        patch(D, "before_step", wrap_stop(D.before_step, st, lambda self: (self.model, self.optimizers)))
        names = ["ProbeDriver.before_step"]
    else:
        H = cbs.Hooks
        patch(H, "__init__", wrap_built(H.__init__, st))
        patch(H, "before_step", wrap_stop(H.before_step, st, None))
        names = ["Hooks.__init__", "Hooks.before_step"]
    st.record["patches"] = names
    return names


# ----------------------------------------------------------------------------- sec. 4, the order

def prepare(argv, env):
    """Steps 1 to 3: the State, figc_plain.json written with status running. Refused or PlainFileError before
    anything is written."""
    plain = load_plain(parse_args(argv))
    check_env(plain, env)
    st = State(plain)
    st.create_record()
    say(f"run file {plain.path} sha256 {plain.sha256}")
    say(f"copy {st.copy_path} sha256 {st.record['copy_sha256']}")
    say(f"status running record {st.dir / PLAIN_FILE}")
    return st


def launch(st):
    """Steps 4 to 8."""
    os.environ.update(st.plain.env)
    import torch

    if st.plain.deterministic:
        torch.use_deterministic_algorithms(True, warn_only=False)
    torch.manual_seed(st.plain.seed)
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
    except (Refused, PlainFileError, OSError) as e:
        print(f"figc_plain: refused, nothing written: {e}", file=sys.stderr)
        return 2
    try:
        launch(st)
    except BaseException as e:  # noqa: BLE001 - every ending is recorded
        code, again = st.finish(e)
        if again:
            raise
        return code
    return st.finish(None)[0]


if __name__ == "__main__":
    sys.exit(main())
