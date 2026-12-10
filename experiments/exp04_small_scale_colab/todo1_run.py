"""Start, supervise, watch and stop one exp04 TODO1 trial on Colab (spec 17-1 sec. 7). Standard library only.

    python -u todo1_run.py start --role memcheck|r1|r2|r3 --units-before <left> [--data <dir>] [--drive <dir>]
                                 [--torchrun <path>] [--dry-run]
    python -u todo1_run.py watch --run-id <run_id>
    python -u todo1_run.py stop --run-id <run_id>

start checks everything (the repository, the data, the GPU and software, the session, the earlier trials, the role's
condition, the units left), makes the trial's folders and its running record, then starts a supervisor process
detached from the notebook cell (its own session; it ignores SIGINT) and returns once the supervisor has started
torchrun. The attempt number and retry_of are set here, never by hand. The supervisor runs
`torchrun --standalone --nproc_per_node=1 <repo>/third_party/modded_nanogpt/track3_36_muon.py` in the work dir with
empty compile caches, samples nvidia-smi (5 s for the memory check, 30 s for r1-r3), writes a heartbeat every 300 s,
copies the files to Drive every 300 s in a daemon thread, stops the memory check at the step 250 line, stops a run
that still trains 6 h after torchrun started, and closes the record (todo1_ledger.py). A cell's stop button stops
watch only. `stop` is the only way for a person to stop a run; while it trains, that makes TODO1 end with no verdict.
watch prints the step and the time, never a val loss (todo1.md revision 5).
--dry-run prints the checks, what would be made and the commands, and makes and starts nothing; on a machine that is
not Linux it skips the checks that need Colab (GPU, Drive, data, the /content/optim-cbs clone) and lists them.
With EXP04_TEST set, start refuses unless --dry-run: tests call start() with _test_overrides from another process.
"""
import argparse
import os
import platform
import re
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import exp04_common as K  # noqa: E402
import exp04_todo1_check as CHK  # noqa: E402
import session as S  # noqa: E402
import todo1_ledger as LED  # noqa: E402

ENV_PROBE = HERE / "env_probe.py"
TRAIN_LINE = re.compile(r"^step:(\d+)/(\d+) train_time:")
RECORDED_PROBE_KINDS = ("gpu", "torch")  # recorded in stop_and_ask/ once r1 has begun (user's decision 2026-12-10)


class ExternalStop(BaseException):
    """SIGTERM or SIGHUP to the supervisor: it was stopped from outside (todo1.md revision 6: tool_error)."""


# ----------------------------------------------------------------------------- start

class Checks:
    """The checks of start, in order. A real start stops at the first failure; --dry-run goes on and lists all."""

    def __init__(self, dry):
        self.dry, self.lines, self.failed, self.skipped = dry, [], [], []

    def ok(self, name, detail=""):
        self.lines.append(f"ok      {name}" + (f": {detail}" if detail else ""))

    def fail(self, name, problems):
        problems = [problems] if isinstance(problems, str) else list(problems)
        self.failed.append(name)
        self.lines.append(f"FAILED  {name}: " + "; ".join(problems))
        if not self.dry:
            raise K.ToolError(f"{name}: " + "; ".join(problems))

    def skip(self, name, why):
        self.skipped.append(name)
        self.lines.append(f"skipped {name}: {why}")

    def need(self, name, problems, detail=""):
        if problems:
            self.fail(name, problems)
            return False
        self.ok(name, detail)
        return True


def run_probe(out, torchrun):
    cmd = [sys.executable, "-u", str(ENV_PROBE), "--expect-a100", "--out", str(out)]
    if torchrun:
        cmd += ["--torchrun", torchrun]
    res = subprocess.run(cmd, capture_output=True, text=True, env=K.child_env(), check=False)
    probe = K.read_json(out) if Path(out).exists() else dict(failures=[dict(kind="probe", reason=res.stderr.strip())])
    return res.returncode, probe


def ledgered(trials):
    """The trials that have a ledger.json. A Drive folder without one is a start that failed before torchrun
    (start_failed): its number is skipped and it is not an attempt (fix 1 of spec 17-1, decided 2026-12-10)."""
    return [t for t in trials if t[2] is not None]


def failed_starts(by_role):
    return [rid for trials in by_role.values() for _, rid, rec in trials if rec is None]


def bad_trials(by_role, allow_test):
    """Problems of the earlier trials that refuse every start (spec sec. 7 step 5; todo1.md revision 6)."""
    out = []
    for role, trials in by_role.items():
        trials = ledgered(trials)
        for attempt, rid, rec in trials:
            if rec.get("status") == "running":
                out.append(f"{rid} is still running (classify it first: todo1_ledger.py classify)")
            if rec.get("status") in LED.STOP_AND_ASK:
                out.append(f"{rid} ended {rec['status']}: no later trial starts (todo1.md revision 6)")
            if rec.get("test_mode") and not allow_test:
                out.append(f"{rid} is a test record (test_mode)")
        if len(trials) > K.MAX_ATTEMPTS:
            out.append(f"{role} has {len(trials)} attempts, at most {K.MAX_ATTEMPTS}")
    return out


def attempt_of(role, by_role):
    """(attempt, retry_of) of the next trial of role, or raises ToolError. The number follows every folder of the
    role, failed starts included; the limit and retry_of count only the trials with a ledger.json."""
    number = max((a for a, _, _ in by_role[role]), default=0) + 1
    trials = ledgered(by_role[role])
    done = [rid for _, rid, rec in trials if rec.get("status") in ("complete", "memcheck_stopped")]
    if done:
        raise K.ToolError(f"{role} already has {done}; it is not run again")
    if not trials:
        return number, None
    if any(rec.get("status") != "interrupted" for _, _, rec in trials):
        raise K.ToolError(f"{role}: earlier attempts are not all interrupted: "
                          f"{[(rid, rec.get('status')) for _, rid, rec in trials]}")
    n = len(trials) + 1
    if n > K.MAX_ATTEMPTS:
        raise K.ToolError(f"{role}: {len(trials)} interrupted attempts; one more exceeds the limit of "
                          f"{K.MAX_ATTEMPTS}: TODO1 has no verdict (todo1.md)")
    return number, trials[-1][1]


def complete_of(by_role, role):
    done = [rec for _, _, rec in by_role[role] if rec and rec.get("status") == "complete"]
    return done[0] if len(done) == 1 else None


def version_problems(r1, probe):
    have = {k: probe.get(k) for k in K.VERSION_KEYS}
    want = r1.get("software") or {}
    return [f"{k} {have[k]!r}, r1 had {want.get(k)!r}" for k in K.VERSION_KEYS if have[k] != want.get(k)]


def env_differences(r1, run_env):
    a = (r1.get("env") or {}).get("values", {})
    b = K.env_record(run_env)["values"]
    return {k: [a.get(k), b.get(k)] for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)}


def units_needed(role, by_role, sessions):
    if role in K.UNITS_EXPECTED:
        return K.UNITS_EXPECTED[role], f"the tool's estimate for {role}"
    r1 = complete_of(by_role, "r1")
    value, _, _ = S.trial_consumption(sessions, r1)
    return float(value), f"r1's consumption ({r1['run_id']})"


def take_lock():
    """/content/exp04_tmp/start.lock, made before any check reads Drive: a second start must never read the folder
    the first one has just made (fix 1 of spec 17-1). Removed only by the start that made it."""
    K.tmp_dir().mkdir(parents=True, exist_ok=True)
    lock = K.tmp_dir() / "start.lock"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise K.ToolError(f"{lock} exists: another start runs (if none does, delete it and start again)") from None
    try:
        os.write(fd, f"{os.getpid()} {K.iso()}\n".encode())
    finally:
        os.close(fd)
    return lock


def record_failed_starts(drive, by_role, dry):
    """(note, problems) for the Drive folders without ledger.json: a real start writes each one it is the first to
    find into the session as start_failed (fix 1 of spec 17-1)."""
    names = failed_starts(by_role)
    if not names:
        return "", []
    if dry:
        return f"; failed starts skipped: {names} (would be recorded in the session if not yet)", []
    try:
        _, new = S.add_start_failed(drive, names)
    except K.ToolError as e:
        return "", [f"the failed starts {names} could not be recorded in the session: {e}"]
    return f"; failed starts skipped: {names}" + (f", recorded now: {new}" if new else ", recorded before"), []


def start(args, *, _test_overrides=None):
    """The start command. _test_overrides (tests only, never from the command line): EXP04_* settings applied to this
    process and its children; every record then has test_mode: true. A real start takes start.lock before
    anything else and refuses at once if it exists."""
    if _test_overrides is not None:
        os.environ.update({k: str(v) for k, v in _test_overrides.items()})
        os.environ["EXP04_TEST"] = "1"
    elif K.test_mode() and not args.dry_run:
        raise K.ToolError("EXP04_TEST is set: start refuses (only --dry-run)")
    if args.dry_run:
        return checks_and_launch(args)
    lock = take_lock()
    try:
        return checks_and_launch(args)
    finally:
        lock.unlink(missing_ok=True)


def checks_and_launch(args):
    test = K.test_mode()
    dry = args.dry_run
    c = Checks(dry)
    role = args.role
    away = dry and platform.system() != "Linux" and not test
    colab = "needs Colab (dry run on " + platform.system() + ")"
    drive = Path(args.drive) if args.drive else K.default_drive()
    data = Path(args.data) if args.data else K.default_data()

    probe_dir_made, made_tmp = [], []
    try:
        if dry:
            if away:
                c.skip("no start.lock", colab)
            else:
                lock = K.tmp_dir() / "start.lock"
                c.need("no start.lock", [f"{lock} exists: another start runs"] if lock.exists() else [], str(lock))
        # 1. Drive, the repository
        if away:
            c.skip("Drive is mounted", colab)
            c.skip(f"the repository is {K.colab_repo()}", colab)
        else:
            c.need("Drive is mounted", [] if K.drive_mounted() else [f"nothing mounted at {K.mount_point()}"],
                   str(K.mount_point()))
            c.need(f"the repository is {K.colab_repo()}",
                   [] if K.REPO.resolve() == K.colab_repo().resolve() else [f"the tools run from {K.REPO}"])
            if not dry:
                LED.repush_pending()
        c.need("git status --porcelain is empty, SHA256SUMS", K.repo_problems(), str(K.REPO))
        code_sha = K.sha256_file(K.code_path())
        c.need("the code's SHA-256", [] if code_sha == K.CODE_SHA256 else [f"{code_sha}, {K.CODE_SHA256} expected"],
               f"{K.CODE_REL} {code_sha[:12]}")
        commit = K.commit()

        # 2. the data
        manifest = K.manifest_of(data)
        manifest_sha = None
        if away:
            c.skip("the data manifest", colab)
        else:
            manifest_sha = K.sha256_file(manifest) if manifest.exists() else None
            want = K.expected_manifest()
            c.need("the data manifest", [] if manifest_sha == want else
                   [f"{manifest} sha256 {manifest_sha}, {want} expected"], str(manifest))

        # 3. the GPU and the software (env_probe --expect-a100), into a temporary folder
        probe, probe_file = None, None
        by_role = {r: [] for r in K.ROLES}
        if away:
            c.skip("env_probe --expect-a100", colab)
        else:
            made_tmp.append(not K.tmp_dir().exists())
            K.tmp_dir().mkdir(parents=True, exist_ok=True)
            probe_dir = Path(tempfile.mkdtemp(prefix="start_probe_", dir=K.tmp_dir()))
            probe_dir_made.append(probe_dir)
            probe_file = probe_dir / "env_probe.json"
            code, probe = run_probe(probe_file, args.torchrun)
            failures = probe.get("failures", [])
            recorded = [f for f in failures if f["kind"] in RECORDED_PROBE_KINDS]
            if failures and recorded and K.drive_mounted() and LED.r1_started(drive):
                if dry:
                    note = "would be recorded in stop_and_ask/ (dry run)"
                else:
                    path = LED.write_stop_and_ask(drive, role, "environment", [f["reason"] for f in recorded], probe)
                    note = f"recorded {path}"
                failures = failures + [dict(kind="recorded", reason=f"r1 has begun: {note}; TODO1 has no verdict")]
            c.need("env_probe --expect-a100", [f"{f['kind']}: {f['reason']}" for f in failures] or
                   ([] if code == 0 else [f"env_probe exit {code}"]),
                   f"{probe.get('gpu_name')}, torch {probe.get('torch')}, driver {probe.get('gpu_driver')}")

        # 4. the session
        sess = None
        if away:
            c.skip("an open session of this runtime", colab)
        else:
            try:
                sess = S.current(drive)
                problems = [] if (sess.get("test_mode") is True) == test else [
                    f"session {sess['session_id']} test_mode {sess.get('test_mode')}, this start {test}"]
                c.need("an open session of this runtime", problems,
                       f"{sess['session_id']}, runtime {sess['runtime_id']}")
            except K.ToolError as e:
                c.fail("an open session of this runtime", str(e))

        # 5. the attempt number
        attempt, retry_of = None, None
        if away:
            c.skip("earlier trials and the attempt number", colab)
        else:
            by_role = LED.trials_by_role(drive)
            note, problems = record_failed_starts(drive, by_role, dry)
            problems += bad_trials(by_role, allow_test=test)
            problems += [f"{p.name}: a closed record met a newer end (stop and ask)" for p in K.late_finishes(drive)]
            stops = K.stop_and_ask_records(drive)
            problems += [f"stop_and_ask/ {s.get('at')} ({s.get('role')}): {s.get('reasons')}" for s in stops]
            if not test:
                problems += [f"session {s['session_id']} is a test record" for s in K.sessions(drive)
                             if s.get("test_mode")]
            if not problems:
                try:
                    attempt, retry_of = attempt_of(role, by_role)
                    if (drive / K.run_id(role, attempt)).exists():
                        problems.append(f"{drive / K.run_id(role, attempt)} exists")
                except K.ToolError as e:
                    problems.append(str(e))
            c.need("earlier trials and the attempt number", problems,
                   f"attempt a{attempt}" + (f", retry of {retry_of}" if retry_of else "") + note)

        # 6. the role's condition
        sessions = K.sessions(drive) if not away else []
        r1 = complete_of(by_role, "r1")
        if away:
            if role != "memcheck":
                c.skip(f"the condition of {role}", colab)
        elif role == "r1":
            mc = [rec for _, _, rec in by_role["memcheck"] if rec and rec.get("status") == "memcheck_stopped"]
            if not mc:
                c.fail("the memory check says go on", "no memcheck trial ended memcheck_stopped")
            else:
                d = CHK.memcheck_decision(mc[0], drive)
                c.need("the memory check says go on",
                       [] if d["decision"] == CHK.GO_ON else [d["decision"]] + d["notes"], mc[0]["run_id"])
        elif role in ("r2", "r3"):
            if role == "r2":
                g = CHK.gate(drive, write=False, allow_test=test)
                c.need("gate (r1's condition and the cost estimate)", [] if g["ok"] else g["problems"],
                       f"estimate {(g.get('cost') or {}).get('estimate')} <= {K.COST_CAP_UNITS}")
            else:
                r2 = complete_of(by_role, "r2")
                if r2 is None:
                    c.fail("r2 is complete", "no complete r2 trial (if every r2 attempt was interrupted, run r2 again)")
                else:
                    problems = CHK.line_problems(r2)
                    if problems and not dry:
                        path = LED.write_stop_and_ask(drive, role, "r2_running_line", problems)
                        problems.append(f"recorded {path}: TODO1 has no verdict")
                    c.need("r2 is complete; its Running PyTorch line and code", problems, r2["run_id"])
            if r1 is None:
                c.fail("r1 is complete", "no complete r1 trial")
            else:
                same = []
                if r1.get("protocol_revision") != commit:
                    same.append(f"commit {commit}, r1 ran {r1.get('protocol_revision')} (stop and ask)")
                if r1.get("code_sha256") != code_sha:
                    same.append(f"code {code_sha}, r1 ran {r1.get('code_sha256')} (stop and ask)")
                c.need("the commit and the code are r1's", same, commit[:12])
                if probe is not None:
                    problems = version_problems(r1, probe)
                    if problems and not dry:
                        path = LED.write_stop_and_ask(drive, role, "versions", problems, probe)
                        problems.append(f"recorded {path}: TODO1 has no verdict")
                    c.need("the software is r1's", problems, ", ".join(f"{k} {probe.get(k)}" for k in K.VERSION_KEYS))

        # 7. the units left
        if away:
            if role in K.UNITS_EXPECTED:
                need, why = K.UNITS_EXPECTED[role], f"the tool's estimate for {role}"
                c.need("the units left", [] if args.units_before > need else
                       [f"{args.units_before} <= {need} ({why}): buy units first (and session.py purchase)"],
                       f"{args.units_before} > {need}")
            else:
                c.skip("the units left", colab)
        else:
            try:
                need, why = units_needed(role, by_role, sessions)
                c.need("the units left", [] if args.units_before > need else
                       [f"{args.units_before} <= {need} ({why}): buy units first (and session.py purchase)"],
                       f"{args.units_before} > {need} ({why})")
            except (K.ToolError, TypeError) as e:
                c.fail("the units left", str(e))

        rid = K.run_id(role, attempt or 1) if attempt or away else None
        work = K.work_root() / (rid or "<run_id>")
        run_env = K.child_env()
        run_env.update(TORCHINDUCTOR_CACHE_DIR=str(work / "cache" / "inductor"),
                       TRITON_CACHE_DIR=str(work / "cache" / "triton"))
        torchrun = (probe or {}).get("torchrun") or args.torchrun or "torchrun"
        cmd = [torchrun, "--standalone", "--nproc_per_node=1", str(K.colab_repo() / K.CODE_REL)]
        if dry:
            lines = ["dry run: nothing is made and nothing is started", *c.lines,
                     f"run id: {rid}" + (" (attempt not known: Drive was not read)" if away else ""),
                     f"would make: {work}/ with data/fineweb10B -> {data}, empty cache/inductor and cache/triton, "
                     f"ledger.json (running), and {drive / (rid or '<run_id>')}/ with ledger.json",
                     f"would record: session.py units {args.units_before} and the run id in the open session",
                     f"supervisor: {sys.executable} -u {Path(__file__).resolve()} supervise --run-id {rid} "
                     "(own session, SIGINT ignored, output to supervisor.out)",
                     f"torchrun (by the supervisor, in {work}): {' '.join(cmd)}",
                     f"  added to the environment: TORCHINDUCTOR_CACHE_DIR={run_env['TORCHINDUCTOR_CACHE_DIR']} "
                     f"TRITON_CACHE_DIR={run_env['TRITON_CACHE_DIR']}",
                     f"nvidia-smi every {K.SMI_MEMCHECK_S if role == 'memcheck' else K.SMI_RUN_S} s: "
                     "--query-gpu=timestamp,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits",
                     f"result: {'checks failed: ' + ', '.join(c.failed) if c.failed else 'every check that ran holds'}"]
            if c.skipped:
                lines.append("skipped (not Linux): " + ", ".join(c.skipped))
            print("\n".join(lines))
            return 1 if c.failed else 0
    finally:
        if dry:  # the dry run leaves nothing behind
            for d in probe_dir_made:
                shutil.rmtree(d, ignore_errors=True)
            if made_tmp and made_tmp[0] and K.tmp_dir().is_dir() and not any(K.tmp_dir().iterdir()):
                K.tmp_dir().rmdir()
    return launch(role, attempt, retry_of, rid, work, data, drive, probe, probe_file, commit, manifest_sha,
                  args.units_before, run_env, test, c, r1 if role in ("r2", "r3") else None)


def launch(role, attempt, retry_of, rid, work, data, drive, probe, probe_file, commit, manifest_sha, units_before,
           run_env, test, c, r1):
    """Step 8 of spec sec. 7, in its order, under the start.lock that start took first: the folders; the record
    (local, then Drive with a read back), then the units reading and the run id in the session; the supervisor and
    its started.json."""
    drive_dir = drive / rid
    if work.exists():
        raise K.ToolError(f"{work} exists")
    if drive_dir.exists():
        raise K.ToolError(f"{drive_dir} exists")
    (work / "data").mkdir(parents=True)
    (work / "data" / "fineweb10B").symlink_to(data)
    for sub in ("cache/inductor", "cache/triton"):
        (work / sub).mkdir(parents=True)
    ok, err = K.call_with_timeout(lambda: drive_dir.mkdir(parents=True))
    if not ok:
        shutil.rmtree(work)  # made by this call a moment ago; nothing ran in it
        raise K.ToolError(f"{drive_dir} could not be made ({err}); nothing was started")
    for name in ("env_probe.json", "pip_freeze.txt"):
        if (probe_file.parent / name).exists():
            shutil.move(str(probe_file.parent / name), work / name)
    shutil.rmtree(probe_file.parent, ignore_errors=True)
    rec = LED.new_record(role=role, attempt=attempt, retry_of=retry_of, commit=commit, probe=probe,
                         manifest_sha=manifest_sha, session_id=S.current(drive)["session_id"],
                         units_before=units_before, units_before_epoch=time.time(), work_dir=work,
                         drive_dir=drive_dir, run_env=run_env, test_mode=test)
    rec["checks"] = c.lines
    if r1 is not None:
        rec["env_differences_from_r1"] = env_differences(r1, run_env)  # recorded only (spec sec. 7 step 6)
    K.write_local(work / "ledger.json", K.json_text(rec), create=True)
    try:
        K.drive_write(drive_dir / "ledger.json", K.json_text(rec), create=True)
    except K.DriveError as e:
        os.replace(work / "ledger.json", work / "ledger.start_failed.json")
        raise K.ToolError(f"the start record could not be written to Drive ({e}); torchrun was not started. "
                          f"{drive_dir} stays: without ledger.json it is a failed start that the next start "
                          "records and skips; with one, the next start refuses until it is classified") from None
    try:
        S.add_run_id(drive, rid, units_before)
    except K.ToolError as e:
        rec.update(LED.finish_fields(work, rec, exit_code=None, stop_kind=None,
                                     tool_error=f"the start could not record the units in the session: {e}"))
        LED.close_local_and_drive(work, rec)
        raise K.ToolError(f"the session could not be updated ({e}); torchrun was not started and {rid} was "
                          "closed as tool_error") from None
    K.write_local(K.tmp_dir() / "current_run_id", rid + "\n")
    out = open(work / "supervisor.out", "ab")
    sup = subprocess.Popen([sys.executable, "-u", str(Path(__file__).resolve()), "supervise", "--run-id", rid],
                           cwd=work, env=K.child_env(), stdin=subprocess.DEVNULL, stdout=out,
                           stderr=subprocess.STDOUT, start_new_session=True)
    out.close()
    started = work / "started.json"
    wait = K.test_value("START_WAIT_S")
    deadline = time.monotonic() + wait
    while time.monotonic() < deadline and not started.exists() and sup.poll() is None:
        time.sleep(0.1)
    if not started.exists():
        K.stop_tree(sup.pid, reap=sup.poll)
        try:
            sup.wait(timeout=60)
        except subprocess.TimeoutExpired:
            pass
        local = K.read_json(work / "ledger.json")
        if local.get("status") == "running":
            local.update(LED.finish_fields(work, local, exit_code=None, stop_kind=None,
                                           tool_error=f"started.json did not appear within {wait:g} s"))
            LED.close_local_and_drive(work, local)
        raise K.ToolError(f"the supervisor did not start torchrun within {wait:g} s; {rid} was closed as "
                          f"{K.read_json(work / 'ledger.json').get('status')}")
    print(f"run id: {rid}")
    print(f"started: {started.read_text().strip()}")
    print("the supervisor runs on its own; a cell's stop button stops only `watch`")
    return 0


# ----------------------------------------------------------------------------- supervisor

class Sampler(threading.Thread):
    """nvidia-smi once per interval, each sample appended to gpu_memory.csv, flushed and fsynced (spec sec. 7)."""

    def __init__(self, path, interval):
        super().__init__(daemon=True)
        self.path, self.interval = path, interval
        self.halt = threading.Event()
        self.failures = 0

    def run(self):
        t0, k = time.monotonic(), 0
        smi = os.environ.get("EXP04_NVIDIA_SMI") or "nvidia-smi"
        while not self.halt.is_set():
            try:
                res = subprocess.run([smi, "--query-gpu=timestamp,memory.used,memory.total,utilization.gpu",
                                      "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20,
                                     check=False)
                if res.returncode != 0:
                    raise OSError(f"exit {res.returncode}")
                for line in res.stdout.splitlines():
                    if line.strip():
                        K.append_line(self.path, line.strip())
            except (OSError, subprocess.TimeoutExpired) as e:
                self.failures += 1
                print(f"{K.iso()} nvidia-smi failed: {e}", flush=True)
            k += 1
            self.halt.wait(max(0.0, t0 + k * self.interval - time.monotonic()))

    def stop(self):
        self.halt.set()
        self.join(timeout=30)


class DriveSync(threading.Thread):
    """Copies the trial's files and running record to Drive every DRIVE_SYNC_S seconds or on request. One copy at a
    time, each in its own daemon thread given up after DRIVE_TIMEOUT_S; failures are counted, never raised."""

    def __init__(self, work, drive_dir, interval):
        super().__init__(daemon=True)
        self.work, self.drive_dir, self.interval = Path(work), Path(drive_dir), interval
        self.wake, self.halt = threading.Event(), threading.Event()
        self.failures, self.errors = 0, []
        self.copier = None

    def request(self):
        self.wake.set()

    def once(self):
        LED.copy_run_files_plain(self.work, self.drive_dir)
        with LED.PUSH_LOCK:
            if self.halt.is_set():  # the end of the trial writes the closed record itself
                return
            LED.push_ledger(K.read_json(self.work / "ledger.json"), self.drive_dir, final=False)

    def run(self):
        while not self.halt.is_set():
            self.wake.wait(self.interval)
            self.wake.clear()
            if self.halt.is_set():
                break
            if self.copier is not None and self.copier.is_alive():
                self.failures += 1
                self.errors.append(f"{K.iso()} the previous copy still hangs")
                continue
            box = {}

            def copy():
                try:
                    self.once()
                except BaseException as e:  # noqa: BLE001 - counted, never raised
                    box["error"] = e
            self.copier = threading.Thread(target=copy, daemon=True)
            self.copier.start()
            self.copier.join(K.test_value("DRIVE_TIMEOUT_S"))
            if self.copier.is_alive():
                self.failures += 1
                self.errors.append(f"{K.iso()} no answer within {K.test_value('DRIVE_TIMEOUT_S')} s")
            elif "error" in box:
                self.failures += 1
                self.errors.append(f"{K.iso()} {type(box['error']).__name__}: {box['error']}")
            self.errors = self.errors[-20:]

    def stop(self):
        self.halt.set()
        self.wake.set()
        self.join(timeout=5)


def gpu_after():
    smi = os.environ.get("EXP04_NVIDIA_SMI") or "nvidia-smi"
    out = {}
    for key, query in (("memory_used_mib", ["--query-gpu=memory.used", "--format=csv,noheader,nounits"]),
                       ("processes", ["--query-compute-apps=pid", "--format=csv,noheader"])):
        try:
            res = subprocess.run([smi, *query], capture_output=True, text=True, timeout=30, check=False)
            lines = [x.strip() for x in res.stdout.splitlines() if x.strip()]
            out[key] = (int(lines[0]) if lines else None) if key == "memory_used_mib" else len(lines)
        except (OSError, ValueError, subprocess.TimeoutExpired) as e:
            out[key] = f"unavailable: {e}"
    return out


def folder_size(path):
    total, files = 0, 0
    for root, _, names in os.walk(path):
        for n in names:
            try:
                total += os.path.getsize(os.path.join(root, n))
                files += 1
            except OSError:
                pass
    return dict(bytes=total, files=files)


def supervise(run_id):
    work = K.work_root() / run_id
    path = work / "ledger.json"
    rec = K.read_json(path)
    start_rec = dict(rec)
    role = rec["trial_role"]
    K.write_local(work / "supervisor.pid", f"{os.getpid()}\n")
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signals = []

    def on_term(signum, _frame):
        signals.append(dict(signal=signal.Signals(signum).name, at=K.iso()))
        if len(signals) == 1:
            raise ExternalStop(signal.Signals(signum).name)
    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGHUP, on_term)
    sampler = Sampler(work / "gpu_memory.csv", K.test_value("SMI_MEMCHECK_S" if role == "memcheck" else "SMI_RUN_S"))
    sync = DriveSync(work, rec["drive_dir"], K.test_value("DRIVE_SYNC_S"))
    proc, tool_error, stop = None, None, dict(kind=None)

    def save():
        K.write_local(path, K.json_text(rec))

    def stop_now(kind):
        stop.update(kind=kind, epoch=time.time(), at=K.iso(), exit_before=proc.poll())
        stop["smi_time"] = K.smi_time(stop["epoch"])
        print(f"{stop['at']} stopping ({kind})", flush=True)
        stop["tree"] = K.stop_tree(proc.pid, reap=proc.poll)
        stop["epoch"] = stop["tree"]["sigterm_epoch"]  # the moment SIGTERM was sent: the stop time of todo1.md 0.5
        stop["smi_time"] = K.smi_time(stop["epoch"])

    def requests(training):
        req = work / "stop_request.json"
        if not req.exists():
            return
        try:
            data = K.read_json(req)
        except (OSError, ValueError) as e:
            data = dict(unreadable=str(e))
        k = len(rec["stop_requests_accepted"]) + len(rec["stop_requests_ignored"]) + 1
        os.replace(req, work / f"stop_request_{k}.json")
        entry = dict(request=data, seen_at=K.iso(), seen_epoch=time.time(), file=f"stop_request_{k}.json")
        if training and stop["kind"] is None:
            rec["stop_requests_accepted"].append(entry)
            save()
            stop_now("user")
        else:
            rec["stop_requests_ignored"].append(entry)
            save()
        sync.request()

    try:
        sampler.start()
        sync.start()
        env = K.child_env()
        env.update(TORCHINDUCTOR_CACHE_DIR=str(work / "cache" / "inductor"),
                   TRITON_CACHE_DIR=str(work / "cache" / "triton"))
        cache_empty = {n: not any((work / "cache" / n).iterdir()) for n in ("inductor", "triton")}
        if K.fail_point("no_started"):
            time.sleep(3600)
        cmd = [rec["torchrun"], "--standalone", "--nproc_per_node=1", str(K.code_path())]
        # SIGTERM and SIGHUP wait until proc is bound, so that a stop from outside never leaves torchrun unseen
        signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM, signal.SIGHUP})
        try:
            with open(work / "torchrun.out", "ab") as out:
                proc = subprocess.Popen(cmd, cwd=work, env=env, stdin=subprocess.DEVNULL, stdout=out,
                                        stderr=subprocess.STDOUT, start_new_session=True)
        finally:
            signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGTERM, signal.SIGHUP})
        t0 = time.time()
        K.write_local(work / "started.json", K.plain_json_text(dict(
            supervisor_pid=os.getpid(), torchrun_pid=proc.pid, started_at=K.iso(), started_epoch=t0, command=cmd)))
        rec.update(torchrun_command=cmd, torchrun_pid=proc.pid, torchrun_start_epoch=t0, torchrun_start_time=K.iso(),
                   cache_empty_at_start=cache_empty)
        save()
        next_beat = t0
        while True:
            if K.fail_point("supervisor_exception") and time.time() - t0 > 0.5:
                raise RuntimeError("test: an exception in the supervisor")
            now = time.time()
            final = LED.final_line_seen(work, role)
            training = proc.poll() is None and not final
            if role == "memcheck" and final and stop["kind"] is None:
                stop["line_seen_at"] = K.iso()
                stop_now("memcheck")
            if stop["kind"] is None and training and now - t0 > K.test_value("CAP_S"):
                stop_now("cap")
            requests(proc.poll() is None and not LED.final_line_seen(work, role))
            if time.time() >= next_beat:
                steps = LED.eval_steps(work)
                rec["heartbeats"].append(dict(at=K.iso(), epoch=time.time(), last_eval_step=steps[-1][0] if steps else
                                              None, runtime_id=rec["runtime_id"], drive_failures=sync.failures))
                save()
                sync.request()
                next_beat += K.test_value("HEARTBEAT_S")
            if proc.poll() is not None:
                if role == "memcheck" and stop["kind"] is None and LED.final_line_seen(work, role):
                    stop["line_seen_at"] = K.iso()
                    stop_now("memcheck")
                break
            time.sleep(K.test_value("POLL_S"))
    except ExternalStop as e:
        tool_error = f"the supervisor received {e} (stopped from outside, todo1.md revision 6)"
    except BaseException as e:  # noqa: BLE001 - any failure of the tool closes the trial as tool_error
        tool_error = f"supervisor exception: {type(e).__name__}: {e}"
        traceback.print_exc()
    finally:
        signal.signal(signal.SIGTERM, lambda s, f: signals.append(dict(signal="SIGTERM", at=K.iso())))
        signal.signal(signal.SIGHUP, lambda s, f: signals.append(dict(signal="SIGHUP", at=K.iso())))
        if proc is not None and proc.poll() is None:
            rec["tree_stopped_in_finally"] = K.stop_tree(proc.pid, reap=proc.poll)
        exit_code = None
        if proc is not None:
            try:
                exit_code = proc.wait(timeout=K.test_value("KILL_GRACE_S") + 60)
            except subprocess.TimeoutExpired:
                tool_error = tool_error or "torchrun did not end after SIGKILL"
        errors = []
        for step in (lambda: requests(False), sampler.stop, sync.stop,
                     lambda: rec.update(gpu_after=gpu_after(), cache_after={
                         n: folder_size(work / "cache" / n) for n in ("inductor", "triton")})):
            try:  # none of these may keep the record open
                step()
            except Exception as e:  # noqa: BLE001
                errors.append(f"{type(e).__name__}: {e}")
        rec.update(stop={k: v for k, v in stop.items()}, stop_kind=stop["kind"], supervisor_signals=signals,
                   nvidia_smi_failures=sampler.failures, drive_sync_failures=sync.failures,
                   drive_sync_errors=sync.errors, finish_errors=errors)
        if stop["kind"] == "memcheck":
            rec.update(memcheck_stop_time_smi=stop["smi_time"], memcheck_stop_epoch=stop["epoch"],
                       memcheck_line_seen_at=stop.get("line_seen_at"), memcheck_exit_before_stop=stop["exit_before"])
        try:
            rec.update(LED.finish_fields(work, rec, exit_code=exit_code, tool_error=tool_error,
                                         stop_kind=stop["kind"]))
        except Exception as e:  # noqa: BLE001 - the record is closed whatever happens
            rec.update(status="tool_error", status_note=f"finish failed: {type(e).__name__}: {e}", end_time=K.iso(),
                       end_epoch=time.time(), torchrun_exit_code=exit_code)
        try:
            LED.check_required(rec, start_rec)
        except K.ToolError as e:
            rec.update({k: start_rec[k] for k in LED.REQUIRED_AT_START})
            rec.update(status="tool_error", status_note=f"{e} (restored)")
        ok, note = LED.close_local_and_drive(work, rec)
        print(f"{K.iso()} closed {rec['status']}; Drive {'ok' if ok else 'pending'}: {note}", flush=True)
    return 0


# ----------------------------------------------------------------------------- watch, stop

def hms(seconds):
    seconds = int(max(0, seconds))
    return f"{seconds // 3600}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


def train_step(work):
    """The last training step torchrun printed (its console lines; the val lines are never read here)."""
    path = Path(work) / "torchrun.out"
    try:
        with open(path, "rb") as f:
            f.seek(max(0, path.stat().st_size - 65536))
            data = LED.complete_part(f.read())
    except OSError:
        return None
    step = None
    for raw in data.splitlines():
        m = TRAIN_LINE.match(raw.decode("utf-8", errors="replace"))
        if m:
            step = int(m[1])
    return step


def watch_line(work, run_id):
    rec = K.read_json(work / "ledger.json") if (work / "ledger.json").exists() else {}
    started = K.read_json(work / "started.json") if (work / "started.json").exists() else {}
    status = rec.get("status", "?")
    sup = LED.supervisor_alive(work, run_id)
    tr = K.pid_alive(started.get("torchrun_pid")) if started else False
    steps = LED.eval_steps(work)
    elapsed = hms(time.time() - started["started_epoch"]) if started else "-"
    final = LED.final_step(K.parse_run_id(run_id)[0])
    line = (f"{time.strftime('%H:%M:%S')} {run_id}: {status}, elapsed {elapsed}, eval step "
            f"{steps[-1][0] if steps else '-'} (last eval {final}), train step {train_step(work) or '-'}/"
            f"{K.TRAIN_STEPS}, supervisor {'alive' if sup else 'gone'}, torchrun {'alive' if tr else 'gone'}")
    return line, status != "running" and not sup


def watch(run_id):
    work = K.work_root() / run_id
    if not work.is_dir():
        raise K.ToolError(f"{work} does not exist: this runtime did not start {run_id}")
    try:
        while True:
            line, done = watch_line(work, run_id)
            print(line, flush=True)
            if done:
                print("the trial has ended")
                return 0
            time.sleep(K.test_value("WATCH_S"))
    except KeyboardInterrupt:
        print("the display stopped; the run goes on")
        return 0


def stop_request(run_id, drive):
    work = K.work_root() / run_id
    if not work.is_dir():
        raise K.ToolError(f"{work} does not exist: this runtime did not start {run_id}")
    if not LED.supervisor_alive(work, run_id):
        raise K.ToolError(f"the supervisor of {run_id} does not run in this runtime; nothing is requested")
    req = dict(id=secrets.token_hex(6), requested_at=K.iso(), epoch=time.time(), runtime_id=K.runtime_id())
    path = work / "stop_request.json"
    try:
        with open(path, "x") as f:
            f.write(K.plain_json_text(req))
    except FileExistsError:
        raise K.ToolError(f"{path} is still waiting for the supervisor; nothing more is requested") from None
    ok, err = K.call_with_timeout(lambda: K.drive_copy(path, Path(drive) / run_id / "stop_requests" /
                                                       f"{req['id']}.json"))
    print(f"stop requested for {run_id} at {req['requested_at']} (id {req['id']})")
    if not ok:
        print(f"WARNING: the copy to Drive failed ({err}); the supervisor still sees the request", file=sys.stderr)
    print("If training is still running, this trial ends stopped_by_user and TODO1 has no verdict (todo1.md).")
    return 0


def parse(argv):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("start")
    s.add_argument("--role", required=True, choices=K.ROLES)
    s.add_argument("--units-before", required=True, type=S.units_arg)
    s.add_argument("--data")
    s.add_argument("--drive")
    s.add_argument("--torchrun")
    s.add_argument("--dry-run", action="store_true")
    for name in ("supervise", "watch", "stop"):
        p = sub.add_parser(name)
        p.add_argument("--run-id", required=True)
        p.add_argument("--drive")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse(sys.argv[1:] if argv is None else argv)
    try:
        if args.cmd == "supervise":
            return supervise(args.run_id)
        if args.cmd == "start":
            if K.test_mode() and not args.dry_run:
                raise K.ToolError("EXP04_TEST is set: start refuses (only --dry-run)")
            return start(args)
        if K.parse_run_id(args.run_id) is None:
            raise K.ToolError(f"{args.run_id!r} is not a TODO1 run id")
        drive = Path(args.drive) if args.drive else K.default_drive()
        if K.drive_mounted():
            LED.repush_pending()
        if args.cmd == "watch":
            return watch(args.run_id)
        return stop_request(args.run_id, drive)
    except (K.ToolError, OSError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
