"""Start, supervise, watch and stop one exp04 TODO3 trial on Colab; classify one left running (todo/todo3.md).
Standard library only.

    python -u todo3_run.py probe --out /content/exp04_tmp/<name>.json [--torchrun <path>]
    python -u todo3_run.py start --run base [--data <dir>] [--drive <dir>] [--torchrun <path>] [--dry-run]
    python -u todo3_run.py watch --run-id <run_id>
    python -u todo3_run.py stop --run-id <run_id>
    python -u todo3_run.py classify --run-id <run_id> [--drive <dir>]

The same tool as todo2_run.py (which is not changed), for the table of todo3_common.py. start checks the repository,
the data, the GPU and software (env_probe --expect-a100 as TODO1 and TODO2 run it, read by todo3.md revision 2: its GPU
findings are set aside, the GPU must be one of the four A100s of todo3_common.GPUS (SXM4 or PCIe, 40GB or 80GB), and
every other finding still refuses; a failure only refuses), and the earlier trials (todo3.md "止める規則とやり直し"):
none running, none ended oom, nonfinite, exception, tool_error, stopped_by_user, stopped_cap or diverged, this run
not complete yet, and the run its row names before it complete. It then makes the trial's folders and running
record and starts a supervisor detached from the notebook cell (its own session; it ignores SIGINT), and
returns once the supervisor has started `torchrun --standalone --nproc_per_node=1
<repo>/experiments/exp04_small_scale_colab/train_small37_cbs.py <the row's arguments> --cbs-out <work dir>` in the work
dir with empty compile caches. The arguments come from the table, never from the command line. The attempt number
follows every folder of the run; an earlier attempt can only be interrupted (retry_of names the last one). The
supervisor samples nvidia-smi every 5 s, writes a heartbeat and copies the files (the estimate records included) to
Drive every 60 s, stops the run at a non-finite val loss (nonfinite), at a val of step 125 or later 0.1 or more above
the val before it (diverged; at the last val nothing is left to stop and the trial still ends diverged), and when it
still trains 1 h after torchrun started (stopped_cap), and closes the record. A cell's stop button stops `watch` only;
`stop` is the only way for a person to stop a run (stopped_by_user). classify closes a Drive record left running: from
another runtime, interrupted once its last heartbeat is over 600 s old; in the runtime that started it, tool_error once
its supervisor and torchrun are gone. watch prints the step, the time and the number of estimate points done, never a
val loss or an estimate. probe is the notebook's environment cell: the same env_probe and the same reading as start;
it makes nothing but env_probe's files in the temporary folder. --dry-run prints the checks and the commands and makes
nothing; on a machine that is not Linux it skips the checks that need Colab. With EXP04_TEST set, start refuses unless
--dry-run: tests call start() with _test_overrides.
"""
import argparse
import os
import platform
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import exp04_common as K  # noqa: E402
import todo1_ledger as LED  # noqa: E402
import todo1_run as R1  # noqa: E402  (its generic parts: Checks, run_probe, take_lock, Sampler, DriveSync)
import todo3_common as T  # noqa: E402


# ----------------------------------------------------------------------------- the estimate records on Drive

def copy_cbs_files(work, drive_dir):
    """Copy the estimate records to Drive; raises on the first failure (callers run it with a time limit).
    todo1_ledger's list of the trial's files does not hold them, and it is not changed."""
    for n in T.CBS_FILES:
        if (Path(work) / n).exists():
            K.drive_copy(Path(work) / n, Path(drive_dir) / n)


def copy_cbs_files_tried(work, drive_dir):
    """copy_cbs_files with exp04_common's tries and time limit: (ok, errors)."""
    errors = []
    for _ in range(K.DRIVE_TRIES):
        ok, value = K.call_with_timeout(lambda: copy_cbs_files(work, drive_dir))
        if ok:
            return True, errors
        errors.append(f"{type(value).__name__}: {value}")
    return False, errors


class DriveSync(R1.DriveSync):
    """todo1_run's periodic copy, with the estimate records copied before the trial's files and record."""

    def once(self):
        copy_cbs_files(self.work, self.drive_dir)
        super().once()


def repush_pending():
    """LED.repush_pending, with the estimate records of a closed TODO3 record whose Drive copy failed copied first."""
    root = K.work_root()
    if root.is_dir() and K.drive_mounted():
        for path in sorted(root.glob("*/ledger.json")):
            try:
                rec = K.read_json(path)
            except (OSError, ValueError):
                continue
            if T.parse_run_id(rec.get("run_id")) and rec.get("drive_pending") and rec.get("status") != "running":
                copy_cbs_files_tried(path.parent, rec["drive_dir"])
    return LED.repush_pending()


# ----------------------------------------------------------------------------- the GPU and the software

PROBE_CHECK = "env_probe --expect-a100, GPU by todo3.md revision 2"
# What env_probe prints (its main's keys); probe prints them from env_probe's record
PROBE_KEYS = ("gpu_name", "gpu_memory_total_mib", "gpu_driver", "gpu_memory_used_mib", "gpu_processes", "python",
              "torch", "cuda", "cudnn", "nccl", "triton", "cuda_available", "torchrun", "pip_freeze_sha256")


def probe_command(out, torchrun):
    """The notebook's environment cell: env_probe as start runs it (TODO1's run_probe), read as start reads it.
    <out> must be in the temporary folder (as env_probe requires); an earlier output there is removed first, so that
    a failed env_probe is never read from it."""
    if not K.inside(Path(out).parent, K.tmp_dir()):
        raise K.ToolError(f"--out must be in {K.tmp_dir()} (env_probe writes only there)")
    Path(out).unlink(missing_ok=True)
    code, probe = R1.run_probe(out, torchrun)
    for k in PROBE_KEYS:
        print(f"{k}: {probe.get(k)}")
    if Path(out).exists():
        print(f"written: {out}")
    problems, aside = T.probe_problems(probe, code)
    for reason in aside:
        print(f"set aside (env_probe's GPU rule is TODO1's and TODO2's: the A100-SXM4-40GB only): {reason}")
    if problems:
        for p in problems:
            print(f"NOT MET {p}", file=sys.stderr)
        return 1
    print("all TODO3 conditions hold (todo3.md revision 2): "
          + T.gpu_text(probe.get("gpu_name"), probe.get("gpu_memory_total_mib")))
    return 0


# ----------------------------------------------------------------------------- start

def earlier_problems(by_name, run, allow_test):
    """The earlier trials that refuse this start (todo3.md "止める規則とやり直し")."""
    out = []
    for name, trials in by_name.items():
        for _, rid, rec in trials:
            if rec is None:
                continue
            if rec.get("status") == "running":
                out.append(f"{rid} is still running (if it is not, classify it first: todo3_run.py classify)")
            if rec.get("status") in T.STOP_ALL:
                out.append(f"{rid} ended {rec['status']}: no later TODO3 run starts (todo3.md)")
            if rec.get("test_mode") and not allow_test:
                out.append(f"{rid} is a test record (test_mode)")
    done = [rid for _, rid, rec in by_name[run.name] if rec and rec.get("status") == "complete"]
    if done:
        out.append(f"{run.name} already has {done}; it is not run again")
    if run.after is not None:
        before = [rid for _, rid, rec in by_name[run.after] if rec and rec.get("status") == "complete"]
        if not before:
            out.append(f"{run.name} starts only after {run.after} is complete")
    return out


def attempt_of(run, by_name):
    """(attempt, retry_of, failed starts): the number follows every folder of the run, failed starts included;
    retry_of is the last attempt with a record (it can only be interrupted once earlier_problems is empty)."""
    trials = by_name[run.name]
    number = max((a for a, _, _ in trials), default=0) + 1
    ledgered = [rid for _, rid, rec in trials if rec is not None]
    failed = [rid for _, rid, rec in trials if rec is None]
    return number, (ledgered[-1] if ledgered else None), failed


def start(args, *, _test_overrides=None):
    """The start command. _test_overrides (tests only): EXP04_* settings for this process and its children; every
    record then has test_mode: true. A real start takes start.lock before anything else."""
    if _test_overrides is not None:
        os.environ.update({k: str(v) for k, v in _test_overrides.items()})
        os.environ["EXP04_TEST"] = "1"
    elif K.test_mode() and not args.dry_run:
        raise K.ToolError("EXP04_TEST is set: start refuses (only --dry-run)")
    if args.dry_run:
        return checks_and_launch(args)
    lock = R1.take_lock()
    try:
        return checks_and_launch(args)
    finally:
        lock.unlink(missing_ok=True)


def checks_and_launch(args):
    test = K.test_mode()
    dry = args.dry_run
    run = T.BY_NAME[args.run]
    c = R1.Checks(dry)
    away = dry and platform.system() != "Linux" and not test
    colab = "needs Colab (dry run on " + platform.system() + ")"
    drive = Path(args.drive) if args.drive else T.default_drive()
    data = Path(args.data) if args.data else K.default_data()
    probe_dirs, made_tmp = [], []
    try:
        c.need(f"the row of {run.name}", run.problems(), " ".join(run.train_args(cbs_out="<work dir>")))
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
                repush_pending()
        c.need("git status --porcelain is empty, SHA256SUMS", K.repo_problems(), str(K.REPO))
        code_sha = K.sha256_file(T.code_path())
        c.ok("the code", f"{T.CODE_REL} {code_sha[:12]}, {T.CBS_REL} {K.sha256_file(K.REPO / T.CBS_REL)[:12]}")
        commit = K.commit()

        # 2. the data
        manifest_sha = None
        if away:
            c.skip("the data manifest", colab)
        else:
            manifest = K.manifest_of(data)
            manifest_sha = K.sha256_file(manifest) if manifest.exists() else None
            want = K.expected_manifest()
            c.need("the data manifest", [] if manifest_sha == want else
                   [f"{manifest} sha256 {manifest_sha}, {want} expected"], str(manifest))

        # 3. the GPU and the software: a failure only refuses (no trial was made)
        probe, probe_file = None, None
        if away:
            c.skip(PROBE_CHECK, colab)
        else:
            made_tmp.append(not K.tmp_dir().exists())
            K.tmp_dir().mkdir(parents=True, exist_ok=True)
            probe_dir = Path(tempfile.mkdtemp(prefix="todo3_probe_", dir=K.tmp_dir()))
            probe_dirs.append(probe_dir)
            probe_file = probe_dir / "env_probe.json"
            code, probe = R1.run_probe(probe_file, args.torchrun)
            problems, aside = T.probe_problems(probe, code)
            c.need(PROBE_CHECK, problems, T.probe_detail(probe, aside))

        # 4. the earlier trials and the attempt number
        attempt, retry_of, failed = None, None, []
        if away:
            c.skip("earlier trials and the attempt number", colab)
        else:
            by_name = T.trials_by_name(drive)
            problems = earlier_problems(by_name, run, allow_test=test)
            problems += [f"{p.name}: a closed record met a newer end (stop and ask)" for p in K.late_finishes(drive)]
            if not problems:
                attempt, retry_of, failed = attempt_of(run, by_name)
                if (drive / T.run_id(run.name, attempt)).exists():
                    problems.append(f"{drive / T.run_id(run.name, attempt)} exists")
            c.need("earlier trials and the attempt number", problems,
                   f"attempt a{attempt}" + (f", retry of {retry_of}" if retry_of else "")
                   + (f"; failed starts skipped: {failed}" if failed else ""))

        rid = T.run_id(run.name, attempt or 1) if attempt or away else None
        work = K.work_root() / (rid or "<run_id>")
        run_env = K.child_env()
        run_env.update(TORCHINDUCTOR_CACHE_DIR=str(work / "cache" / "inductor"),
                       TRITON_CACHE_DIR=str(work / "cache" / "triton"))
        torchrun = (probe or {}).get("torchrun") or args.torchrun or "torchrun"
        cmd = [torchrun, "--standalone", "--nproc_per_node=1", str(K.colab_repo() / T.CODE_REL),
               *run.train_args(cbs_out=work)]
        if dry:
            lines = ["dry run: nothing is made and nothing is started", *c.lines,
                     f"run id: {rid}" + (" (attempt not known: Drive was not read)" if away else ""),
                     f"would make: {work}/ with data/fineweb10B -> {data}, empty cache/inductor and cache/triton, "
                     f"ledger.json (running), and {drive / (rid or '<run_id>')}/ with ledger.json",
                     f"supervisor: {sys.executable} -u {Path(__file__).resolve()} supervise --run-id {rid} "
                     "(own session, SIGINT ignored, output to supervisor.out)",
                     f"torchrun (by the supervisor, in {work}): {' '.join(cmd)}",
                     f"  added to the environment: TORCHINDUCTOR_CACHE_DIR={run_env['TORCHINDUCTOR_CACHE_DIR']} "
                     f"TRITON_CACHE_DIR={run_env['TRITON_CACHE_DIR']}",
                     f"nvidia-smi every {T.SMI_S} s; stop at a non-finite val loss; stop at a val of step "
                     f"{T.DIVERGE_FROM_STEP} or later {T.DIVERGE_RISE} or more above the val before it (diverged); "
                     f"stop when still training {T.CAP_S} s after torchrun started",
                     f"result: {'checks failed: ' + ', '.join(c.failed) if c.failed else 'every check that ran holds'}"]
            if c.skipped:
                lines.append("skipped (not Linux): " + ", ".join(c.skipped))
            print("\n".join(lines))
            return 1 if c.failed else 0
    finally:
        if dry:  # the dry run leaves nothing behind
            for d in probe_dirs:
                shutil.rmtree(d, ignore_errors=True)
            if made_tmp and made_tmp[0] and K.tmp_dir().is_dir() and not any(K.tmp_dir().iterdir()):
                K.tmp_dir().rmdir()
    return launch(run, attempt, retry_of, failed, rid, work, data, drive, probe, probe_file, commit, manifest_sha,
                  run_env, cmd, test, c)


def launch(run, attempt, retry_of, failed, rid, work, data, drive, probe, probe_file, commit, manifest_sha, run_env,
           cmd, test, c):
    """Under start.lock: the folders, the record (local, then Drive with a read back), the supervisor and its
    started.json."""
    drive_dir = drive / rid
    if work.exists():
        raise K.ToolError(f"{work} exists")
    if drive_dir.exists():
        raise K.ToolError(f"{drive_dir} exists")
    K.ensure_runtime_id()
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
    rec = T.new_record(run=run, attempt=attempt, retry_of=retry_of, failed_starts=failed, commit=commit, probe=probe,
                       manifest_sha=manifest_sha, work_dir=work, drive_dir=drive_dir, run_env=run_env, command=cmd,
                       test_mode=test)
    rec["checks"] = c.lines
    K.write_local(work / "ledger.json", K.json_text(rec), create=True)
    try:
        K.drive_write(drive_dir / "ledger.json", K.json_text(rec), create=True)
    except K.DriveError as e:
        os.replace(work / "ledger.json", work / "ledger.start_failed.json")
        raise K.ToolError(f"the start record could not be written to Drive ({e}); torchrun was not started. "
                          f"{drive_dir} stays without ledger.json: the next start skips its number") from None
    K.write_local(T.current_file(), rid + "\n")
    out = open(work / "supervisor.out", "ab")
    sup = subprocess.Popen([sys.executable, "-u", str(Path(__file__).resolve()), "supervise", "--run-id", rid],
                           cwd=work, env=K.child_env(), stdin=subprocess.DEVNULL, stdout=out,
                           stderr=subprocess.STDOUT, start_new_session=True)
    out.close()
    started = work / "started.json"
    wait = T.tv("START_WAIT_S")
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
            local.update(T.finish_fields(work, local, exit_code=None, stop_kind=None,
                                         tool_error=f"started.json did not appear within {wait:g} s"))
            LED.close_local_and_drive(work, local)
        raise K.ToolError(f"the supervisor did not start torchrun within {wait:g} s; {rid} was closed as "
                          f"{K.read_json(work / 'ledger.json').get('status')}")
    print(f"run id: {rid}")
    print(f"started: {started.read_text().strip()}")
    print("the supervisor runs on its own; a cell's stop button stops only `watch`")
    return 0


# ----------------------------------------------------------------------------- supervisor

def supervise(run_id):
    work = K.work_root() / run_id
    path = work / "ledger.json"
    rec = K.read_json(path)
    start_rec = dict(rec)
    run = T.BY_NAME[rec["name"]]
    K.write_local(work / "supervisor.pid", f"{os.getpid()}\n")
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signals = []

    def on_term(signum, _frame):
        signals.append(dict(signal=signal.Signals(signum).name, at=K.iso()))
        if len(signals) == 1:
            raise R1.ExternalStop(signal.Signals(signum).name)
    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGHUP, on_term)
    sampler = R1.Sampler(work / "gpu_memory.csv", T.tv("SMI_S"))
    sync = DriveSync(work, rec["drive_dir"], T.tv("DRIVE_SYNC_S"))
    proc, tool_error, stop = None, None, dict(kind=None)

    def save():
        K.write_local(path, K.json_text(rec))

    def final_seen():
        return any(step == run.end_step for step, _, _ in T2_points(work))

    def stop_now(kind, **why):
        stop.update(kind=kind, at=K.iso(), exit_before=proc.poll(), **why)
        print(f"{stop['at']} stopping ({kind})", flush=True)
        stop["tree"] = K.stop_tree(proc.pid, reap=proc.poll)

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
        cmd = rec["command"]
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
        rec.update(torchrun_pid=proc.pid, torchrun_start_epoch=t0, torchrun_start_time=K.iso(),
                   cache_empty_at_start=cache_empty)
        save()
        next_beat = t0
        while True:
            if K.fail_point("supervisor_exception") and time.time() - t0 > 0.5:
                raise RuntimeError("test: an exception in the supervisor")
            points = T2_points(work)
            training = proc.poll() is None and not any(p[0] == run.end_step for p in points)
            bad = [p for p in points if not _finite(p[2])]
            if stop["kind"] is None and bad and proc.poll() is None:
                stop_now("nonfinite", step=bad[0][0], val_loss=str(bad[0][2]))
            jump = T.diverged_in(work)
            # at the last val the run has finished training: nothing is left to stop, and it ends diverged anyway
            if stop["kind"] is None and jump and jump["step"] < run.end_step and proc.poll() is None:
                stop_now("diverged", **jump)
            if stop["kind"] is None and training and time.time() - t0 > T.tv("CAP_S"):
                stop_now("cap")
            requests(proc.poll() is None and not final_seen())
            if time.time() >= next_beat:
                rec["heartbeats"].append(dict(at=K.iso(), epoch=time.time(),
                                              last_eval_step=points[-1][0] if points else None,
                                              runtime_id=rec["runtime_id"], drive_failures=sync.failures))
                save()
                sync.request()
                next_beat += T.tv("HEARTBEAT_S")
            if proc.poll() is not None:
                break
            time.sleep(T.tv("POLL_S"))
    except R1.ExternalStop as e:
        tool_error = f"the supervisor received {e} (stopped from outside)"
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
                     lambda: rec.update(gpu_after=R1.gpu_after(), cache_after={
                         n: R1.folder_size(work / "cache" / n) for n in ("inductor", "triton")})):
            try:  # none of these may keep the record open
                step()
            except Exception as e:  # noqa: BLE001
                errors.append(f"{type(e).__name__}: {e}")
        rec.update(stop=dict(stop), stop_kind=stop["kind"], supervisor_signals=signals,
                   nvidia_smi_failures=sampler.failures, drive_sync_failures=sync.failures,
                   drive_sync_errors=sync.errors, finish_errors=errors)
        try:
            rec.update(T.finish_fields(work, rec, exit_code=exit_code, tool_error=tool_error, stop_kind=stop["kind"]))
        except Exception as e:  # noqa: BLE001 - the record is closed whatever happens
            rec.update(status="tool_error", status_note=f"finish failed: {type(e).__name__}: {e}", end_time=K.iso(),
                       end_epoch=time.time(), torchrun_exit_code=exit_code)
        try:
            LED.check_required(rec, start_rec)
        except K.ToolError as e:
            rec.update({k: start_rec[k] for k in LED.REQUIRED_AT_START})
            rec.update(status="tool_error", status_note=f"{e} (restored)")
        cbs_ok, cbs_errors = copy_cbs_files_tried(work, rec["drive_dir"])
        rec["cbs_drive_copy"] = dict(ok=cbs_ok, errors=cbs_errors)
        ok, note = LED.close_local_and_drive(work, rec)
        print(f"{K.iso()} closed {rec['status']}; Drive {'ok' if ok else 'pending'}: {note}", flush=True)
    return 0


def T2_points(work):
    """[(step, total, val loss)] of the complete val lines (todo2_common's reader)."""
    return T.T2.val_points(work)


def _finite(x):
    return x == x and x not in (float("inf"), float("-inf"))


# ----------------------------------------------------------------------------- watch, stop, classify

def watch_line(work, run_id):
    rec = K.read_json(work / "ledger.json") if (work / "ledger.json").exists() else {}
    started = K.read_json(work / "started.json") if (work / "started.json").exists() else {}
    status = rec.get("status", "?")
    sup = LED.supervisor_alive(work, run_id)
    tr = K.pid_alive(started.get("torchrun_pid")) if started else False
    run = T.BY_NAME[T.parse_run_id(run_id)[0]]
    steps = [p[0] for p in T2_points(work)]
    train = T.T2.train_lines(work / "torchrun.out")
    rows, _ = T.read_jsonl(work / T.CBS_EVENTS)
    done = sum(1 for r in rows if r.get("kind") == "train_step")
    elapsed = R1.hms(time.time() - started["started_epoch"]) if started else "-"
    line = (f"{time.strftime('%H:%M:%S')} {run_id}: {status}, elapsed {elapsed}, train step "
            f"{train[-1][0] if train else '-'}/{run.end_step}, val step {steps[-1] if steps else '-'}, "
            f"estimate points {done}/{len(run.cbs_steps)}, supervisor {'alive' if sup else 'gone'}, "
            f"torchrun {'alive' if tr else 'gone'}")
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
            time.sleep(T.tv("WATCH_S"))
    except KeyboardInterrupt:
        print("the display stopped; the run goes on")
        return 0


def stop_request(run_id, drive):
    work = K.work_root() / run_id
    if not work.is_dir():
        raise K.ToolError(f"{work} does not exist: this runtime did not start {run_id}")
    if not LED.supervisor_alive(work, run_id):
        raise K.ToolError(f"the supervisor of {run_id} does not run in this runtime; nothing is requested")
    req = dict(id=os.urandom(6).hex(), requested_at=K.iso(), epoch=time.time(), runtime_id=K.runtime_id())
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
    print("If training is still running, this trial ends stopped_by_user and no later TODO3 run starts (todo3.md).")
    return 0


def classify(run_id, drive, now=None):
    """Close a Drive record left running; returns the new status, or raises ToolError to refuse."""
    now = time.time() if now is None else now
    folder = Path(drive) / run_id
    path = folder / "ledger.json"
    if not path.exists():
        raise K.ToolError(f"{path} does not exist")
    rec = K.read_json(path)
    if rec.get("status") != "running":
        raise K.ToolError(f"{run_id} has status {rec.get('status')}, not running; it is not changed")
    if rec.get("test_mode") and not K.test_mode():
        raise K.ToolError(f"{run_id} is a test record (test_mode); refused")
    current, _ = K.ensure_runtime_id()
    start_record = dict(rec)
    work = Path(rec.get("work_dir") or K.work_root() / run_id)
    beats = rec.get("heartbeats") or []
    age = now - (beats[-1]["epoch"] if beats else rec["start_epoch"])
    if current == rec.get("runtime_id"):
        if LED.supervisor_alive(work, run_id) or LED.torchrun_alive(work):
            raise K.ToolError(f"{run_id}: its supervisor or torchrun still runs in this runtime; nothing is changed")
        rec.update(status="tool_error", status_note="classified in the runtime that started it: the supervisor and "
                   "torchrun are gone and the record was never closed")
    else:
        if age <= T.STALE_S:
            raise K.ToolError(f"{run_id}: the last heartbeat is {age:.0f} s old, at most {T.STALE_S} s; it may still "
                              "run in another runtime; nothing is changed")
        if rec.get("stop_requests_accepted"):
            rec.update(status="stopped_by_user", status_note="classified from another runtime; a stop request had "
                       "been accepted")
        else:
            rec.update(status="interrupted", status_note=f"classified from another runtime; the last heartbeat was "
                       f"{age:.0f} s old")
    # What Drive holds of the trial: the check measures a partial trial from these copies
    logs = LED.log_files(folder)
    files = {}
    for name in ("gpu_memory.csv", "torchrun.out"):
        p = folder / name
        files[name] = dict(last_lines=LED.last_lines(p), mtime=p.stat().st_mtime if p.exists() else None)
    # the estimate records: their lines are long (every matrix), so only their size and number of rows
    for name in T.CBS_FILES:
        p = folder / name
        entry = dict(bytes=p.stat().st_size if p.exists() else None, mtime=p.stat().st_mtime if p.exists() else None)
        if name != T.CBS_SUMMARY and p.exists():
            entry["rows"] = len(T.read_jsonl(p)[0])
        files[name] = entry
    for p in logs:
        files[f"logs/{p.name}"] = dict(mtime=p.stat().st_mtime, sha256=K.sha256_file(p))
    points = T2_points(folder)
    train = T.T2.train_lines(folder / "torchrun.out")
    rec["classify_evidence"] = dict(last_heartbeat=beats[-1] if beats else None, heartbeat_age_s=age,
                                    last_eval_step=points[-1][0] if points else None,
                                    last_train_step=train[-1][0] if train else None, drive_files=files)
    if len(logs) == 1:
        rec["track3_log_sha256"] = K.sha256_file(logs[0])
        log, _, line = LED.read_trial_log(logs[0])
        if log is not None and log.trials:
            rec["val_points"] = [[p.step, p.val_loss, p.train_time] for p in log.trials[0].points]
        rec["running_pytorch"] = line
    rec.update(classified_at=K.iso(), classified_epoch=now, classified_by_runtime_id=current,
               classified_by_boot_id=K.boot_id())
    LED.check_required(rec, start_record)
    K.drive_write(path, K.json_text(rec))
    return rec["status"]


def parse(argv):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("start")
    s.add_argument("--run", required=True, choices=list(T.BY_NAME))
    s.add_argument("--data")
    s.add_argument("--drive")
    s.add_argument("--torchrun")
    s.add_argument("--dry-run", action="store_true")
    p = sub.add_parser("probe")
    p.add_argument("--out", required=True)
    p.add_argument("--torchrun")
    for name in ("supervise", "watch", "stop", "classify"):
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
        if args.cmd == "probe":
            return probe_command(Path(args.out), args.torchrun)
        if T.parse_run_id(args.run_id) is None:
            raise K.ToolError(f"{args.run_id!r} is not a TODO3 run id")
        drive = Path(args.drive) if args.drive else T.default_drive()
        if K.drive_mounted():
            repush_pending()
        if args.cmd == "watch":
            return watch(args.run_id)
        if args.cmd == "stop":
            return stop_request(args.run_id, drive)
        K.require_drive()
        status = classify(args.run_id, drive)
        print(f"{args.run_id}: {status}")
        return 0
    except (K.ToolError, OSError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
