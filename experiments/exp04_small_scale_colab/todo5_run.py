"""Plan, start, supervise, watch and stop exp04 TODO5 stage 1 runs (the LR search) on Colab; classify one left
running (todo/todo5.md). numpy only (no torch).

    python -u todo5_run.py probe --out /content/exp04_tmp/<name>.json [--torchrun <path>]
    python -u todo5_run.py plan [--drive <dir>] [--todo4-drive <dir>]
    python -u todo5_run.py start [--data <dir>] [--drive <dir>] [--todo4-drive <dir>] [--torchrun <path>] [--dry-run]
    python -u todo5_run.py session [--data <dir>] [--drive <dir>] [--todo4-drive <dir>] [--torchrun <path>]
                                   [--max-runs <n>]
    python -u todo5_run.py watch --run-id <run_id>
    python -u todo5_run.py stop --run-id <run_id>
    python -u todo5_run.py classify --run-id <run_id> [--drive <dir>]

TODO4's tool (todo4_run.py, not changed) for the runs todo5_lr.py gives. plan prints the plan from Drive and writes it
to <drive>/plan/. start checks the repository, the data, the GPU and software (env_probe --expect-a100 read by
todo3.md revision 2, as TODO3 and TODO4: one of the four A100s), that no TODO5 trial is running and no closed record
met a newer end; it then makes the plan from Drive (written to <drive>/plan/ before anything starts), and starts only
the plan's first run: beta, LR_ref, the batch, K, seed and aux rule come from the plan, never from the command line.
Once the plan is finished (both optima fixed) nothing more is started. The run must have TODO4's record's data
manifest and torch, and the training code of the stage 1 points (todo5_lr's premises), and the data must hold its K
batches by #37's loader. It makes the trial's folders and running record and starts a supervisor detached from the
notebook cell (its own session; it ignores SIGINT), and returns once the supervisor has started `torchrun --standalone
--nproc_per_node=1 <repo>/experiments/exp04_small_scale_colab/train_small37_mulr.py <the run's arguments>` in the work
dir with empty compile caches. The attempt number follows every folder of the run; an earlier attempt can only be
interrupted (retry_of names the last one); diverged and nonfinite are points of the plan, never run again. The
supervisor samples nvidia-smi every 5 s, writes a heartbeat and copies the files to Drive every 60 s, stops the run at a
non-finite val loss (nonfinite), at a val of step 125 or later 0.1 or more above the val before it (diverged), and when
it still trains after its cap (the larger of twice the estimate and 1 h: stopped_cap), and closes the record. session
repeats plan, start and watch until the plan has nothing to start (finished, stop and ask, or a run still running) or
--max-runs runs were started; a cell's stop button stops the session's loop and display only, never a run. `stop` is
the only way for a person to stop a run (stopped_by_user). classify closes a Drive record left running (TODO3's rule).
watch prints the step and the time, never a val loss.
--dry-run prints the checks, the plan and the command, and makes nothing (the plan is not written); on a machine that
is not Linux it skips the checks that need Colab. With EXP04_TEST set, start refuses unless --dry-run: tests call
start() with _test_overrides.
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
import todo5_common as C  # noqa: E402
import todo5_lr as PL  # noqa: E402
import track3_sweep_plan as SP  # noqa: E402  (the shard headers and #36's loader rule, which #37 keeps)

PROBE_CHECK = "env_probe --expect-a100, GPU by todo3.md revision 2 (todo5.md: TODO4's GPUs)"
PROBE_KEYS = ("gpu_name", "gpu_memory_total_mib", "gpu_driver", "gpu_memory_used_mib", "gpu_processes", "python",
              "torch", "cuda", "cudnn", "nccl", "triton", "cuda_available", "torchrun", "pip_freeze_sha256")


def probe_command(out, torchrun):
    """The notebook's environment cell: env_probe as start runs it, read as start reads it (TODO3's)."""
    if not K.inside(Path(out).parent, K.tmp_dir()):
        raise K.ToolError(f"--out must be in {K.tmp_dir()} (env_probe writes only there)")
    Path(out).unlink(missing_ok=True)
    code, probe = R1.run_probe(out, torchrun)
    for k in PROBE_KEYS:
        print(f"{k}: {probe.get(k)}")
    if Path(out).exists():
        print(f"written: {out}")
    problems, aside = C.T3.probe_problems(probe, code)
    for reason in aside:
        print(f"set aside (env_probe's GPU rule is TODO1's and TODO2's: the A100-SXM4-40GB only): {reason}")
    if problems:
        for p in problems:
            print(f"NOT MET {p}", file=sys.stderr)
        return 1
    print("all TODO5 conditions hold (todo3.md revision 2's GPUs): "
          + C.T3.gpu_text(probe.get("gpu_name"), probe.get("gpu_memory_total_mib")))
    return 0


# ----------------------------------------------------------------------------- start

def earlier_problems(trials, allow_test):
    """The TODO5 trials that refuse any start: one still running, or a test record."""
    out = []
    for run, items in trials.items():
        for _, rid, rec in items:
            if rec is None:
                continue
            if rec.get("status") == "running":
                out.append(f"{rid} is still running (if it is not, classify it first: todo5_run.py classify)")
            if rec.get("test_mode") and not allow_test:
                out.append(f"{rid} is a test record (test_mode)")
    return out


def attempt_of(run, trials):
    """(attempt, retry_of, failed starts) of the run: the number follows every folder of the run, failed starts
    included; an earlier attempt with a record must be interrupted (the plan gives no other run again)."""
    items = trials.get(run, [])
    number = max((a for a, _, _ in items), default=0) + 1
    ledgered = [(rid, rec) for _, rid, rec in items if rec is not None]
    failed = [rid for _, rid, rec in items if rec is None]
    wrong = [f"{rid} ended {rec.get('status')}" for rid, rec in ledgered if rec.get("status") != "interrupted"]
    if wrong:
        raise K.ToolError(f"{run.name}: only an interrupted trial is run again, but {wrong}")
    return number, (ledgered[-1][0] if ledgered else None), failed


def premise_problems(plan_premises, code_sha, manifest_sha, torch_version):
    now = dict(code_sha256=code_sha, data_manifest_hash=manifest_sha, torch=torch_version)
    return [f"{k}: this run would have {now[k]}, {WHERE[k]} has {v}" for k, v in plan_premises.items()
            if v != now[k]]


WHERE = dict(code_sha256="every stage 1 point", data_manifest_hash=f"TODO4's {C.TODO4_REF_ID}",
             torch=f"TODO4's {C.TODO4_REF_ID}")


def data_problems(data, run):
    """The data holds the run's K batches by #37's loader (the shard headers; track3_sweep_plan.fits)."""
    try:
        sizes = SP.shard_tokens(data)
    except (SP.PlanError, OSError) as e:
        return [str(e)]
    if not SP.fits(sizes, run.batch, run.K):
        return [f"{len(sizes)} train shards give fewer than {run.K} batches of {run.batch}"]
    return []


def start(args, *, _test_overrides=None):
    """The start command; returns (exit code, run id or None): (0, None) when the plan is finished, (3, None) when it
    says stop and ask or a run is still running. _test_overrides (tests only): EXP04_* settings for
    this process and its children; every record then has test_mode: true. A real start takes start.lock first."""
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
    c = R1.Checks(dry)
    away = dry and platform.system() != "Linux" and not test
    colab = "needs Colab (dry run on " + platform.system() + ")"
    drive = Path(args.drive) if args.drive else C.default_drive()
    todo4 = Path(args.todo4_drive) if args.todo4_drive else C.todo4_drive()
    data = Path(args.data) if args.data else K.default_data()
    probe_dirs, made_tmp = [], []
    run, plan, plan_path = None, None, None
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
        code_sha = K.sha256_file(C.code_path())
        c.ok("the code", f"{C.CODE_REL} {code_sha[:12]}")
        commit = K.commit()

        # 2. the data manifest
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
            probe_dir = Path(tempfile.mkdtemp(prefix="todo5_probe_", dir=K.tmp_dir()))
            probe_dirs.append(probe_dir)
            probe_file = probe_dir / "env_probe.json"
            code, probe = R1.run_probe(probe_file, args.torchrun)
            problems, aside = C.T3.probe_problems(probe, code)
            c.need(PROBE_CHECK, problems, C.T3.probe_detail(probe, aside))

        # 4. the earlier trials, the plan, its first run and the attempt number
        attempt, retry_of, failed = None, None, []
        if away:
            c.skip("earlier trials, the plan and the attempt number", colab)
        else:
            trials = C.trials_by_run(drive)
            problems = earlier_problems(trials, allow_test=test)
            problems += [f"{p.name}: a closed record met a newer end (stop and ask)" for p in K.late_finishes(drive)]
            c.need("no TODO5 trial running, no late finish", problems)
            try:
                plan, plan_path = PL.make(drive, todo4, write_out=not dry)
            except K.ToolError as e:
                c.fail("the plan (todo5_lr.py)", str(e))
            where = f"; written {plan_path}" if plan_path else " (dry run: not written)"
            if plan is not None and plan["state"] != "next":
                c.ok("the plan has a next run", f"no: the plan's state is {plan['state']}{where}")
                if not dry:  # nothing to start: the plan says why (finished, stop and ask, or a run running)
                    print("\n".join(c.lines))
                    print(PL.markdown(plan))
                    print(f"nothing started: the plan's state is {plan['state']}")
                    return (0 if plan["state"] == "finished" else 3), None
            if plan is not None and plan["state"] == "next":
                q = plan["next"][0]
                run = C.scan_run(q["mu1000"], q["lr"])
                bad = run.problems() + ([f"the plan names {q['name']}, its values give {run.name}"]
                                        if run.name != q["name"] else [])
                c.need("the plan has a next run", bad, f"{run.name} ({run.role}): {q['reason']}{where}")
                runs_view, _ = PL.read_runs(trials, allow_test=test)
                _, ref_rec = C.todo4_ref(todo4)
                torch_version = (probe or {}).get("torch")
                c.need("TODO4's data and torch, the code of the stage 1 points",
                       premise_problems(PL.premises(runs_view, ref_rec), code_sha, manifest_sha, torch_version))
                c.need(f"the data holds {run.K} batches of {run.batch}", data_problems(data, run), str(data))
                try:
                    attempt, retry_of, failed = attempt_of(run, trials)
                except K.ToolError as e:
                    c.fail("the attempt number", str(e))
                if attempt is not None and (drive / C.run_id(run, attempt)).exists():
                    c.fail("the attempt number", f"{drive / C.run_id(run, attempt)} exists")
                if attempt is not None:
                    c.ok("the attempt number", f"a{attempt}" + (f", retry of {retry_of}" if retry_of else "")
                         + (f"; failed starts skipped: {failed}" if failed else ""))

        rid = C.run_id(run, attempt) if run is not None and attempt else None
        work = K.work_root() / (rid or "<run_id>")
        run_env = K.child_env()
        run_env.update(TORCHINDUCTOR_CACHE_DIR=str(work / "cache" / "inductor"),
                       TRITON_CACHE_DIR=str(work / "cache" / "triton"))
        torchrun = (probe or {}).get("torchrun") or args.torchrun or "torchrun"
        cmd = [torchrun, "--standalone", "--nproc_per_node=1", str(K.colab_repo() / C.CODE_REL),
               *(run.train_args() if run is not None else ["<the plan's run>"])]
        if dry:
            lines = ["dry run: nothing is made and nothing is started", *c.lines,
                     f"run id: {rid}" + (" (not known: Drive was not read)" if away else "")]
            if plan is not None:
                lines += ["the plan:", PL.markdown(plan)]
            if run is not None:
                lines += [f"would make: {work}/ with data/fineweb10B -> {data}, empty cache/inductor and cache/triton, "
                          f"ledger.json (running), and {drive / (rid or '<run_id>')}/ with ledger.json",
                          f"supervisor: {sys.executable} -u {Path(__file__).resolve()} supervise --run-id {rid} "
                          "(own session, SIGINT ignored, output to supervisor.out)",
                          f"torchrun (by the supervisor, in {work}): {' '.join(cmd)}",
                          f"estimate {run.estimate_s():.0f} s, cap {run.cap_s():.0f} s (max(2 x estimate, 1 h)); "
                          f"nvidia-smi every {C.SMI_S} s; stop at a non-finite val loss; stop at a val of step "
                          f"{C.T3.DIVERGE_FROM_STEP} or later {C.T3.DIVERGE_RISE} or more above the val before it "
                          "(diverged)"]
            held = "checks failed: " + ", ".join(c.failed) if c.failed else "every check that ran holds"
            lines.append(f"result: {held}")
            if c.skipped:
                lines.append("skipped (not Linux): " + ", ".join(c.skipped))
            print("\n".join(lines))
            return (1 if c.failed else 0), None
    finally:
        if dry:  # the dry run leaves nothing behind
            for d in probe_dirs:
                shutil.rmtree(d, ignore_errors=True)
            if made_tmp and made_tmp[0] and K.tmp_dir().is_dir() and not any(K.tmp_dir().iterdir()):
                K.tmp_dir().rmdir()
    plan_ref = dict(file=str(plan_path), made_at=plan["made_at"], reason=plan["next"][0]["reason"],
                    order=plan["next"][0]["order"])
    code = launch(run, attempt, retry_of, failed, rid, work, data, drive, probe, probe_file, commit, manifest_sha,
                  run_env, cmd, plan_ref, test, c)
    return code, rid


def launch(run, attempt, retry_of, failed, rid, work, data, drive, probe, probe_file, commit, manifest_sha, run_env,
           cmd, plan_ref, test, c):
    """Under start.lock: the folders, the record (local, then Drive), the supervisor and its started.json."""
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
    rec = C.new_record(run=run, attempt=attempt, retry_of=retry_of, failed_starts=failed, commit=commit, probe=probe,
                       manifest_sha=manifest_sha, work_dir=work, drive_dir=drive_dir, run_env=run_env, command=cmd,
                       plan_ref=plan_ref, test_mode=test)
    rec["checks"] = c.lines
    K.write_local(work / "ledger.json", K.json_text(rec), create=True)
    try:
        K.drive_write(drive_dir / "ledger.json", K.json_text(rec), create=True)
    except K.DriveError as e:
        os.replace(work / "ledger.json", work / "ledger.start_failed.json")
        raise K.ToolError(f"the start record could not be written to Drive ({e}); torchrun was not started. "
                          f"{drive_dir} stays without ledger.json: the next start skips its number") from None
    K.write_local(C.current_file(), rid + "\n")
    out = open(work / "supervisor.out", "ab")
    sup = subprocess.Popen([sys.executable, "-u", str(Path(__file__).resolve()), "supervise", "--run-id", rid],
                           cwd=work, env=K.child_env(), stdin=subprocess.DEVNULL, stdout=out,
                           stderr=subprocess.STDOUT, start_new_session=True)
    out.close()
    started = work / "started.json"
    wait = C.tv("START_WAIT_S")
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
            local.update(C.finish_fields(work, local, exit_code=None, stop_kind=None,
                                         tool_error=f"started.json did not appear within {wait:g} s"))
            LED.close_local_and_drive(work, local)
        raise K.ToolError(f"the supervisor did not start torchrun within {wait:g} s; {rid} was closed as "
                          f"{K.read_json(work / 'ledger.json').get('status')}")
    print(f"run id: {rid}")
    print(f"run: beta {C.mu_text(run.mu1000)}, LR_ref {run.lr}, batch {run.batch}, K {run.K}, seed {run.seed}, aux "
          f"rule {run.aux} ({run.role}); cap {rec['cap_s']:.0f} s")
    print(f"started: {started.read_text().strip()}")
    print("the supervisor runs on its own; a cell's stop button stops only `watch` and `session`")
    return 0


# ----------------------------------------------------------------------------- supervisor

def val_points(work):
    """[(step, total, val loss)] of the complete val lines (todo2_common's reader)."""
    return C.T2.val_points(work)


def _finite(x):
    return x == x and x not in (float("inf"), float("-inf"))


def supervise(run_id):
    work = K.work_root() / run_id
    path = work / "ledger.json"
    rec = K.read_json(path)
    start_rec = dict(rec)
    run = C.parse_run_id(run_id)[0]
    cap = rec["cap_s"]
    K.write_local(work / "supervisor.pid", f"{os.getpid()}\n")
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signals = []

    def on_term(signum, _frame):
        signals.append(dict(signal=signal.Signals(signum).name, at=K.iso()))
        if len(signals) == 1:
            raise R1.ExternalStop(signal.Signals(signum).name)
    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGHUP, on_term)
    sampler = R1.Sampler(work / "gpu_memory.csv", C.tv("SMI_S"))
    sync = R1.DriveSync(work, rec["drive_dir"], C.tv("DRIVE_SYNC_S"))
    proc, tool_error, stop = None, None, dict(kind=None)

    def save():
        K.write_local(path, K.json_text(rec))

    def final_seen():
        return any(step == run.end_step for step, _, _ in val_points(work))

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
            points = val_points(work)
            training = proc.poll() is None and not any(p[0] == run.end_step for p in points)
            bad = [p for p in points if not _finite(p[2])]
            if stop["kind"] is None and bad and proc.poll() is None:
                stop_now("nonfinite", step=bad[0][0], val_loss=str(bad[0][2]))
            jump = C.T3.diverged_in(work)
            # at the last val the run has finished training: nothing is left to stop, and it ends diverged anyway
            if stop["kind"] is None and jump and jump["step"] < run.end_step and proc.poll() is None:
                stop_now("diverged", **jump)
            if stop["kind"] is None and training and time.time() - t0 > cap:
                stop_now("cap")
            requests(proc.poll() is None and not final_seen())
            if time.time() >= next_beat:
                rec["heartbeats"].append(dict(at=K.iso(), epoch=time.time(),
                                              last_eval_step=points[-1][0] if points else None,
                                              runtime_id=rec["runtime_id"], drive_failures=sync.failures))
                save()
                sync.request()
                next_beat += C.tv("HEARTBEAT_S")
            if proc.poll() is not None:
                break
            time.sleep(C.tv("POLL_S"))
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
            rec.update(C.finish_fields(work, rec, exit_code=exit_code, tool_error=tool_error, stop_kind=stop["kind"]))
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


# ----------------------------------------------------------------------------- watch, stop, classify

def watch_line(work, run_id):
    rec = K.read_json(work / "ledger.json") if (work / "ledger.json").exists() else {}
    started = K.read_json(work / "started.json") if (work / "started.json").exists() else {}
    status = rec.get("status", "?")
    sup = LED.supervisor_alive(work, run_id)
    tr = K.pid_alive(started.get("torchrun_pid")) if started else False
    run = C.parse_run_id(run_id)[0]
    steps = [p[0] for p in val_points(work)]
    train = C.T2.train_lines(work / "torchrun.out")
    elapsed = R1.hms(time.time() - started["started_epoch"]) if started else "-"
    line = (f"{time.strftime('%H:%M:%S')} {run_id}: {status}, elapsed {elapsed} (cap {R1.hms(rec.get('cap_s', 0))}), "
            f"train step {train[-1][0] if train else '-'}/{run.end_step}, val step {steps[-1] if steps else '-'}, "
            f"supervisor {'alive' if sup else 'gone'}, torchrun {'alive' if tr else 'gone'}")
    return line, status != "running" and not sup


def watch(run_id):
    work = K.work_root() / run_id
    if not work.is_dir():
        raise K.ToolError(f"{work} does not exist: this runtime did not start {run_id}")
    while True:
        line, done = watch_line(work, run_id)
        print(line, flush=True)
        if done:
            print("the trial has ended")
            return 0
        time.sleep(C.tv("WATCH_S"))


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
    print("If training is still running, this trial ends stopped_by_user and the plan stops and asks (todo5.md "
          "段階1の細かい規則).")
    return 0


def classify(run_id, drive, now=None):
    """Close a Drive record left running (TODO3's rule); returns the new status, or raises ToolError to refuse."""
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
        if age <= C.STALE_S:
            raise K.ToolError(f"{run_id}: the last heartbeat is {age:.0f} s old, at most {C.STALE_S} s; it may still "
                              "run in another runtime; nothing is changed")
        if rec.get("stop_requests_accepted"):
            rec.update(status="stopped_by_user", status_note="classified from another runtime; a stop request had "
                       "been accepted")
        else:
            rec.update(status="interrupted", status_note=f"classified from another runtime; the last heartbeat was "
                       f"{age:.0f} s old")
    logs = LED.log_files(folder)
    files = {}
    for name in ("gpu_memory.csv", "torchrun.out"):
        p = folder / name
        files[name] = dict(last_lines=LED.last_lines(p), mtime=p.stat().st_mtime if p.exists() else None)
    for p in logs:
        files[f"logs/{p.name}"] = dict(mtime=p.stat().st_mtime, sha256=K.sha256_file(p))
    points = val_points(folder)
    train = C.T2.train_lines(folder / "torchrun.out")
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


# ----------------------------------------------------------------------------- plan and session

def plan_command(drive, todo4):
    res, path = PL.make(drive, todo4, write_out=True)
    print(PL.markdown(res))
    print(f"written: {path} and .md")
    return 0 if res["state"] in ("next", "wait", "finished") else 3


def session(args):
    """plan, start and watch, again and again, until the plan has nothing to start or --max-runs runs started.
    0: finished or the limit; 3: stop and ask, or a run still running; 1: an error (printed). A cell's stop button
    (KeyboardInterrupt) ends the loop and its display only."""
    started = 0
    try:
        while args.max_runs is None or started < args.max_runs:
            try:
                code, rid = start(args)
            except K.ToolError as e:
                print(f"ERROR: {e}", file=sys.stderr)
                return 1
            if rid is None:
                print(f"session: nothing more to start after {started} runs")
                return code
            started += 1
            watch(rid)
            rec = K.read_json(K.work_root() / rid / "ledger.json")
            print(f"session: {rid} ended {rec.get('status')} ({rec.get('status_note') or 'no note'})", flush=True)
        print(f"session: {started} runs started (--max-runs); the plan goes on in the next session")
        return 0
    except KeyboardInterrupt:
        print("the session's loop and display stopped; a run that was started goes on (todo5_run.py watch / stop)")
        return 0


def parse(argv):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("start", "session"):
        s = sub.add_parser(name)
        s.add_argument("--data")
        s.add_argument("--drive")
        s.add_argument("--todo4-drive")
        s.add_argument("--torchrun")
        if name == "start":
            s.add_argument("--dry-run", action="store_true")
        else:
            s.add_argument("--max-runs", type=int)
            s.set_defaults(dry_run=False)
    p = sub.add_parser("plan")
    p.add_argument("--drive")
    p.add_argument("--todo4-drive")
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
        if args.cmd in ("start", "session"):
            if K.test_mode() and not getattr(args, "dry_run", False):
                raise K.ToolError(f"EXP04_TEST is set: {args.cmd} refuses (only start --dry-run)")
            if args.cmd == "session":
                return session(args)
            return start(args)[0]
        if args.cmd == "probe":
            return probe_command(Path(args.out), args.torchrun)
        drive = Path(args.drive) if args.drive else C.default_drive()
        if args.cmd == "plan":
            K.require_drive()
            LED.repush_pending()
            return plan_command(drive, Path(args.todo4_drive) if args.todo4_drive else C.todo4_drive())
        if C.parse_run_id(args.run_id) is None:
            raise K.ToolError(f"{args.run_id!r} is not a TODO5 run id")
        if K.drive_mounted():
            LED.repush_pending()
        if args.cmd == "watch":
            try:
                return watch(args.run_id)
            except KeyboardInterrupt:
                print("the display stopped; the run goes on")
                return 0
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
