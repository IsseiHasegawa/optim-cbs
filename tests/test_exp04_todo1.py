"""exp04 TODO1 tools on Colab (spec 17-1 sec. 13): CPU only, no network.

The Colab machine is replaced by a temporary folder (EXP04_TEST=1 with EXP04_CONTENT): /content/optim-cbs is a git
copy of the files the tools use, Drive is a folder with a mount marker, and nvidia-smi, torchrun and the Python that
looks at torch are small fakes. Starts that launch a supervisor run in a child process from the copy and call
todo1_run.start with _test_overrides (the user's decision of 2026-12-10); starts that are refused run in this process.
"""
import argparse
import datetime
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import types
from decimal import Decimal
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
EXP = REPO / "experiments" / "exp04_small_scale_colab"
sys.path.insert(0, str(EXP))
import exp04_common as K  # noqa: E402
import env_probe as EP  # noqa: E402
import fetch_data as FD  # noqa: E402
import session as S  # noqa: E402
import todo1_ledger as LED  # noqa: E402
import exp04_todo1_check as CHK  # noqa: E402
import todo1_run as R  # noqa: E402
import todo1_upload_wandb as UP  # noqa: E402

PY = sys.executable
TOOLS = ("exp04_common.py", "env_probe.py", "fetch_data.py", "session.py", "todo1_run.py", "todo1_ledger.py",
         "exp04_todo1_check.py", "todo1_upload_wandb.py")
COPIED = (".gitignore", "scripts/track3_log.py", "scripts/track3_ledger.py", "scripts/extract_track3_code.py",
          "scripts/track3_data_manifest.py", "experiments/exp03_track3_baseline/todo1_check.py",
          "experiments/exp03_track3_baseline/figures/todo1_curves.csv",
          *[f"experiments/exp04_small_scale_colab/{n}" for n in TOOLS])
RUNNING = "Running PyTorch 2.14.0+cu130 compiled for CUDA 13.0 on NVIDIA A100-SXM4-40GB with world_size 1"
SOFTWARE = dict(torch="2.14.0+cu130", cuda="13.0", cudnn=91900, nccl="2.27.7", triton="3.6.0", python="3.12.14",
                gpu_driver="580.82.07")
VAL_STEPS = [s for s in range(3251) if s == 3250 or s % (125 if s / 3250 < 0.9 else 25) == 0]
SECRETS = dict(GITHUB_PAT="ghp-fake-value-1111", MY_TOKEN="tok-fake-value-2222", WANDB_API_KEY="wb-fake-value-3333",
               TORCH_AUTH_TOKEN="torch-fake-value-4444", SOME_PRIVATE_THING="private-fake-value-5555")
GOOD = (3.27927, 3.27869, 3.27898)  # exp03 TODO1's three values (figures/todo1_curves.csv, step 3250)

FAKE_TORCHRUN = r'''#!{python}
import json, os, signal, subprocess, sys, time, uuid
conf = json.load(open(os.environ["FAKE_CONF"]))
pids = os.environ["FAKE_PIDS"]
with open(pids, "a") as f:
    f.write(f"torchrun {{os.getpid()}}\n")
if conf.get("env_out"):
    json.dump(dict(os.environ), open(conf["env_out"], "w"))
if conf.get("ignore_term"):
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
GRAND = os.environ["FAKE_GRANDCHILD"]
for kind in conf.get("grandchildren", []):
    subprocess.Popen([sys.executable, GRAND, kind, pids], start_new_session=True)
os.makedirs("logs", exist_ok=True)
log = f"logs/{{uuid.uuid4()}}.txt"
with open(log, "wb") as f:
    f.write(open(sys.argv[-1], "rb").read() + b"\n")
def logline(s):
    with open(log, "a") as f:
        f.write(s + "\n")
logline("=" * 100)
logline(conf.get("running", {running!r}))
logline("=" * 100)
steps = [s for s in range(3251) if s == 3250 or s % (125 if s / 3250 < 0.9 else 25) == 0]
for s in steps:
    if s > conf.get("stop_at", 3250):
        break
    v = float(conf.get("values", {{}}).get(str(s), 4.0 - s * 0.0002))
    line = f"step:{{s}}/3250 val_loss:{{v:.5f}} train_time:{{s * 0.1:.3f}}s step_avg:100.00ms"
    logline(line)
    print(line, flush=True)
    if s < 3250:
        print(f"step:{{s + 1}}/3250 train_time:{{s * 0.1 + 0.1:.3f}}s step_avg:100.00ms", flush=True)
    time.sleep(conf.get("step_sleep", 0))
if conf.get("oom"):
    print("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB", flush=True)
    sys.exit(1)
end = time.time() + conf.get("hang_after", 0)
while time.time() < end:
    time.sleep(0.05)
sys.exit(conf.get("exit", 0))
'''
FAKE_GRANDCHILD = r'''import os, signal, subprocess, sys, time
kind, pids = sys.argv[1], sys.argv[2]
with open(pids, "a") as f:
    f.write(f"{kind} {os.getpid()}\n")
if kind == "ignore":
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
else:  # forwards SIGTERM to its own child, then ends
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
    with open(pids, "a") as f:
        f.write(f"forwarded {child.pid}\n")
    def fwd(signum, frame):
        child.send_signal(signal.SIGTERM)
        sys.exit(0)
    signal.signal(signal.SIGTERM, fwd)
while True:
    time.sleep(0.1)
'''
FAKE_SMI = r'''#!{python}
import datetime, json, os, sys
conf = json.load(open(os.environ["FAKE_SMI_CONF"])) if os.environ.get("FAKE_SMI_CONF") else {{}}
args = " ".join(sys.argv[1:])
if os.environ.get("FAKE_ORDER"):
    with open(os.environ["FAKE_ORDER"], "a") as f:
        f.write("smi\n")
if conf.get("fail"):
    sys.exit(9)
if "--query-compute-apps" in args:
    for pid in conf.get("apps", []):
        print(pid)
elif "timestamp" in args:
    now = datetime.datetime.now().strftime("%Y/%m/%d %H:%M:%S.%f")[:-3]
    print(f"{{now}}, {{conf.get('used_run', 30000)}}, 40960, 99")
elif args.startswith("--query-gpu=memory.used"):
    print(conf.get("used", 0))
else:
    print(f"{{conf.get('name', 'NVIDIA A100-SXM4-40GB')}}, {{conf.get('total', 40960)}}, "
          f"{{conf.get('driver', '580.82.07')}}, {{conf.get('used', 0)}}")
'''
FAKE_PROBE = r'''#!{python}
import json, os
conf = json.load(open(os.environ["FAKE_PROBE_CONF"])) if os.environ.get("FAKE_PROBE_CONF") else {{}}
if os.environ.get("FAKE_ORDER"):
    with open(os.environ["FAKE_ORDER"], "a") as f:
        f.write("torch\n")
if conf.get("env_out"):
    json.dump(dict(os.environ), open(conf["env_out"], "w"))
v = dict(python="3.12.14", torch="2.14.0+cu130", cuda="13.0", cudnn=91900, nccl="2.27.7", triton="3.6.0",
         cuda_available=True)
v.update(conf.get("versions", {{}}))
print(json.dumps(v))
'''
START_HELPER = r'''import argparse, json, sys
repo, role, units, overrides = sys.argv[1], sys.argv[2], sys.argv[3], json.loads(sys.argv[4])
sys.path.insert(0, repo + "/experiments/exp04_small_scale_colab")
import exp04_common as K
import todo1_run as R
args = argparse.Namespace(role=role, units_before=float(units), data=None, drive=None, torchrun=None, dry_run=False)
try:
    code = R.start(args, _test_overrides=overrides)
except K.ToolError as e:
    print(f"ERROR: {e}", file=sys.stderr)
    code = 1
sys.exit(code)
'''


def write_exe(path, text):
    path.write_text(text)
    path.chmod(0o755)
    return path


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *args], check=True,
                          capture_output=True, text=True).stdout.strip()


def base_env(extra=None):
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("EXP04_", "FAKE_")) and k != "PYTORCH_CUDA_ALLOC_CONF"}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.update(extra or {})
    return env


def wait_for(cond, timeout=60, step=0.05):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        value = cond()
        if value:
            return value
        time.sleep(step)
    raise AssertionError(f"timed out after {timeout} s")


def track3_log_bytes(values=None, running=RUNNING, stop_at=3250, total=3250, extra=b"", code=None):
    code = (REPO / K.CODE_REL).read_bytes() if code is None else code
    out = [code + b"\n", b"=" * 100 + b"\n", running.encode() + b"\n", b"=" * 100 + b"\n"]
    for s in VAL_STEPS:
        if s > stop_at:
            break
        v = (values or {}).get(s, 4.0 - s * 0.0002)
        out.append(f"step:{s}/{total} val_loss:{v:.5f} train_time:{s * 0.1:.3f}s step_avg:100.00ms\n".encode())
    return b"".join(out) + extra


def smi_line(dt, used):
    return f"{dt.strftime('%Y/%m/%d %H:%M:%S.%f')[:-3]}, {used}, 40960, 99"


def required(role, attempt):
    return dict(run_id=K.run_id(role, attempt), protocol_revision="c" * 40,
                role="memcheck" if role == "memcheck" else "colab_repro", method="muon_track3_36",
                horizon_ot="track3_fixed", global_sequences=512, tokens_per_update=524288, seed_role="repro",
                seed="torch_default", model_parameters=162354816, planned_tokens=1703936000,
                gpu_model="NVIDIA A100-SXM4-40GB", gpu_count=1, estimated_gpu_hours=3.0, hard_gpu_hour_cap=6.0,
                data_manifest_hash=K.MANIFEST_SHA256, optimizer_config_hash=K.CODE_SHA256,
                lr_schedule_hash=K.CODE_SHA256, experiment="exp04")


def put_trial(drive, role, attempt, status, *, value=None, running=RUNNING, commit="c" * 40, software=None,
              code_ok=True, log=True, runtime="rt-old", test_mode=False, t0=None, **kw):
    """A trial on Drive as the tools would leave it (only the fields the checks read)."""
    t0 = time.time() - 5000 if t0 is None else t0
    rec = required(role, attempt)
    rec.update(protocol_revision=commit, trial_role=role, rep=0 if role == "memcheck" else int(role[1]),
               attempt=attempt, retry_of=K.run_id(role, attempt - 1) if attempt > 1 else None, status=status,
               runtime_id=runtime, session_id="s", test_mode=test_mode, start_epoch=t0, start_time=K.iso(),
               units_before=90.0, units_before_epoch=t0, end_epoch=t0 + 100, end_time=K.iso(), heartbeats=[],
               stop_requests_accepted=[], stop_requests_ignored=[], software=dict(software or SOFTWARE),
               code_sha256=K.CODE_SHA256, code_in_log_matches=code_ok, drive_dir=str(Path(drive) / rec["run_id"]))
    m = LED.RUNNING_LINE.match(running)
    rec["running_pytorch"] = dict(torch=m[1], cuda=m[2], gpu=m[3], world_size=int(m[4])) if m else None
    folder = Path(drive) / rec["run_id"]
    (folder / "logs").mkdir(parents=True)
    if log and role != "memcheck":
        v = GOOD[int(role[1]) - 1] if value is None else value
        data = track3_log_bytes({3250: v}, running=running)
        (folder / "logs" / "a.txt").write_bytes(data)
        rec.update(track3_log_sha256=K.sha256_bytes(data), compare_val_loss=float(f"{v:.5f}"))
    rec.update(kw)
    (folder / "ledger.json").write_text(K.json_text(rec))
    return rec


def put_memcheck_ok(drive, attempt=1, used=30000, **kw):
    stop = datetime.datetime(2026, 12, 10, 12, 0, 0)
    rows = [smi_line(stop - datetime.timedelta(seconds=400 - 5 * i), used if i == 2 else 20000) for i in range(80)]
    rec = put_trial(drive, "memcheck", attempt, "memcheck_stopped", memcheck_stop_time_smi=smi_line(stop, 0)[:23],
                    **kw)
    (Path(drive) / rec["run_id"] / "gpu_memory.csv").write_text("\n".join(rows) + "\n")
    return rec


class FakeWandb(types.ModuleType):
    def __init__(self):
        super().__init__("wandb")
        self.inits, self.logged, self.artifacts, self.summary = [], [], [], {}
        outer = self

        class Artifact:
            def __init__(self, name, type):
                self.name, self.type, self.files = name, type, []

            def add_file(self, path):
                self.files.append(path)

        class Run:
            step = 0
            url = "https://wandb.example/run"

            def __init__(self):
                self.summary = outer.summary

            def log(self, row, step):
                outer.logged.append((step, row))

            def log_artifact(self, art):
                outer.artifacts.append(art)

            def finish(self):
                pass

        self.Artifact = Artifact
        self._run = Run

    def init(self, **kw):
        self.inits.append(kw)
        return self._run()


# ----------------------------------------------------------------------------- fixtures

@pytest.fixture(scope="module")
def template(tmp_path_factory):
    """A git repository with the files the tools read, as /content/optim-cbs would hold them."""
    repo = tmp_path_factory.mktemp("template") / "optim-cbs"
    names = list(COPIED) + [str(p.relative_to(REPO)) for p in (REPO / "third_party" / "modded_nanogpt").iterdir()
                            if p.is_file()]
    for rel in names:
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(REPO / rel, repo / rel)
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "base")
    return repo


class Colab:
    def __init__(self, tmp, template, monkeypatch):
        self.tmp, self.mp = tmp, monkeypatch
        self.content = tmp / "content"
        self.repo = self.content / "optim-cbs"
        shutil.copytree(template, self.repo, symlinks=True)
        self.head = git(self.repo, "rev-parse", "HEAD")
        self.drive = self.content / "drive" / "MyDrive" / "optim-cbs" / "exp04" / "todo1"
        self.drive.mkdir(parents=True)
        (self.content / "drive" / ".exp04_test_mounted").write_text("")
        self.data = self.content / "track3data" / "fineweb10B"
        self.data.mkdir(parents=True)
        (self.data / "fineweb_val_000000.bin").write_bytes(b"x")
        manifest = self.data.parent / "manifest.json"
        manifest.write_text('{"fake": true}\n')
        self.boot = tmp / "boot_id"
        self.boot.write_text("boot-A\n")
        fakes = tmp / "fakes"
        fakes.mkdir()
        self.torchrun = write_exe(fakes / "torchrun", FAKE_TORCHRUN.format(python=PY, running=RUNNING))
        self.smi = write_exe(fakes / "nvidia-smi", FAKE_SMI.format(python=PY))
        self.probe = write_exe(fakes / "probe-python", FAKE_PROBE.format(python=PY))
        (fakes / "grandchild.py").write_text(FAKE_GRANDCHILD)
        (tmp / "start_helper.py").write_text(START_HELPER)
        self.pids = tmp / "pids.txt"
        self.confs = {n: tmp / f"{n}.json" for n in ("torchrun", "smi", "probe")}
        for p in self.confs.values():
            p.write_text("{}")
        self.env = dict(
            EXP04_TEST="1", EXP04_CONTENT=str(self.content), EXP04_BOOT_ID_FILE=str(self.boot),
            EXP04_TEST_MANIFEST_SHA256=K.sha256_file(manifest), EXP04_NVIDIA_SMI=str(self.smi),
            EXP04_PYTHON_FOR_PROBE=str(self.probe), EXP04_TORCHRUN=str(self.torchrun),
            FAKE_CONF=str(self.confs["torchrun"]), FAKE_SMI_CONF=str(self.confs["smi"]),
            FAKE_PROBE_CONF=str(self.confs["probe"]), FAKE_PIDS=str(self.pids),
            FAKE_GRANDCHILD=str(fakes / "grandchild.py"),
            EXP04_T_POLL_S="0.05", EXP04_T_HEARTBEAT_S="0.3", EXP04_T_SMI_MEMCHECK_S="0.05", EXP04_T_SMI_RUN_S="0.05",
            EXP04_T_DRIVE_SYNC_S="0.2", EXP04_T_KILL_GRACE_S="1", EXP04_T_START_WAIT_S="30",
            EXP04_T_DRIVE_TIMEOUT_S="5", EXP04_T_WATCH_S="0.1")
        for k, v in self.env.items():
            monkeypatch.setenv(k, v)
        for k in ("PYTORCH_CUDA_ALLOC_CONF", "EXP04_TEST_FAIL"):
            monkeypatch.delenv(k, raising=False)
        monkeypatch.setattr(K, "REPO", self.repo)

    def conf(self, which, **values):
        self.confs[which].write_text(json.dumps(values))

    def begin(self, units=100.0):
        return S.begin(self.drive, units, "2026-12-10T09:00-05:00")

    def start(self, role, units=100.0, extra=None, wait=True):
        overrides = dict(self.env)
        overrides.update(extra or {})
        cmd = [PY, str(self.tmp / "start_helper.py"), str(self.repo), role, str(units), json.dumps(overrides)]
        if not wait:
            return subprocess.Popen(cmd, env=base_env(), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                    start_new_session=True)
        return subprocess.run(cmd, env=base_env(), capture_output=True, text=True, timeout=180)

    def cli(self, tool, *args, extra=None, test=True):
        env = base_env(dict(self.env, **(extra or {})) if test else extra)
        return subprocess.run([PY, str(self.repo / "experiments" / "exp04_small_scale_colab" / tool), *args],
                              env=env, capture_output=True, text=True, timeout=180)

    def work(self, rid):
        return self.content / "exp04_runs" / rid

    def local(self, rid):
        return K.read_json(self.work(rid) / "ledger.json")

    def on_drive(self, rid):
        return K.read_json(self.drive / rid / "ledger.json")

    def started(self, rid):
        return wait_for(lambda: (self.work(rid) / "started.json").exists() and
                        K.read_json(self.work(rid) / "started.json"))

    def closed(self, rid, timeout=60):
        def done():
            path = self.work(rid) / "ledger.json"
            rec = K.read_json(path) if path.exists() else {}
            pid_file = self.work(rid) / "supervisor.pid"
            alive = pid_file.exists() and K.pid_alive(int(pid_file.read_text()))
            return rec if rec.get("status") not in (None, "running") and not alive else None
        return wait_for(done, timeout)

    def pid_lines(self):
        return [line.split() for line in self.pids.read_text().splitlines()] if self.pids.exists() else []

    def cleanup(self):
        pids = [int(p.read_text()) for p in (self.content / "exp04_runs").glob("*/supervisor.pid")]
        pids += [int(n) for _, n in self.pid_lines()]
        for pid in pids:
            if K.pid_alive(pid) and str(self.tmp) in K.command_line(pid):
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass


@pytest.fixture
def colab(tmp_path, template, monkeypatch):
    c = Colab(tmp_path, template, monkeypatch)
    yield c
    c.cleanup()


def ns(role, units=100.0, dry=False):
    return argparse.Namespace(role=role, units_before=units, data=None, drive=None, torchrun=None, dry_run=dry)


def refused(role, match, units=100.0):
    """A start in this process that must be refused; nothing is started."""
    with pytest.raises(K.ToolError, match=match):
        R.start(ns(role, units), _test_overrides={})


def r1_ready(colab, units_after=80.0, **kw):
    """memcheck said go on, r1 complete, and the units read after it (this runtime's session)."""
    put_memcheck_ok(colab.drive)
    r1 = put_trial(colab.drive, "r1", 1, "complete", commit=colab.head, units_before=95.0,
                   units_before_epoch=time.time() - 200, end_epoch=time.time() - 100, **kw)
    S.add_units(colab.drive, units_after)
    return r1


# ----------------------------------------------------------------------------- constants (spec sec. 2)

def test_the_numbers_of_todo1_are_fixed():
    assert (K.MEM_LIMIT_MIB, K.GPU_FREE_MIB, K.MEMCHECK_STEP, K.MEMCHECK_WINDOW_S, K.MEMCHECK_MAX_GAP_S) == \
        (39936, 100, 250, 300, 15)
    assert (K.HEARTBEAT_S, K.STALE_S, K.SMI_MEMCHECK_S, K.SMI_RUN_S, K.DRIVE_SYNC_S) == (300, 600, 5, 30, 300)
    assert (K.MAX_ATTEMPTS, K.COST_CAP_UNITS, K.COST_SESSIONS_LEFT, K.COST_PREP_UNITS) == (3, 95, 2, 1)
    assert K.UNITS_EXPECTED == {"memcheck": 3, "r1": 20}
    assert (K.CAP_S, K.START_WAIT_S, K.KILL_GRACE_S, K.DRIVE_TIMEOUT_S, K.DRIVE_TRIES) == (21600, 120, 120, 60, 3)
    assert K.REVISION == "889765ea1f903759787add96995d81171b632d0c"
    assert K.MANIFEST_SHA256 == "4dfef810a39025bc070b1d6dcd226f6b488334b5ac5779d36e35d803e607c8de"
    assert K.CODE_SHA256 == "d39470e5b0535baf9c6caf7dbcd15efa79d8eacc9badf6e7c45b536e8537deec"
    assert K.sha256_file(REPO / K.CODE_REL) == K.CODE_SHA256
    assert K.DATA_FILES == ["fineweb_val_000000.bin"] + [f"fineweb_train_{i:06d}.bin" for i in range(1, 21)]
    assert (K.EXPECT_GPU, K.EXPECT_GPU_MIB, K.EXPECT_TORCH, K.EXPECT_CUDA) == \
        ("NVIDIA A100-SXM4-40GB", 40960, "2.14.0+cu130", "13.0")
    assert (LED.TOKENS_PER_UPDATE, LED.GLOBAL_SEQUENCES, LED.MODEL_PARAMETERS) == (524288, 512, 162354816)
    assert (LED.ESTIMATED_GPU_HOURS, LED.HARD_GPU_HOUR_CAP) == (3.0, 6.0)


def test_test_mode_replaces_intervals_but_never_the_judgement_numbers(monkeypatch):
    monkeypatch.setenv("EXP04_T_HEARTBEAT_S", "0.5")
    monkeypatch.setenv("EXP04_T_STALE_S", "1")
    monkeypatch.delenv("EXP04_TEST", raising=False)
    assert K.test_value("HEARTBEAT_S") == 300
    monkeypatch.setenv("EXP04_TEST", "1")
    assert K.test_value("HEARTBEAT_S") == 0.5
    assert "STALE_S" not in K.TEST_TIMES and "MEMCHECK_WINDOW_S" not in K.TEST_TIMES
    assert K.STALE_S == 600


def test_run_ids_and_paths_are_outside_the_repository(monkeypatch):
    monkeypatch.delenv("EXP04_TEST", raising=False)
    assert K.run_id("r2", 3) == "exp04-colab-todo1_muon36_r2_a3"
    assert K.run_id("memcheck", 1) == "exp04-colab-todo1_memcheck_a1"
    assert K.parse_run_id("exp04-colab-todo1_muon36_r2_a3") == ("r2", 3)
    assert K.parse_run_id("exp04-colab-todo1_muon36_r4_a1") is None
    assert str(K.default_drive()) == "/content/drive/MyDrive/optim-cbs/exp04/todo1"
    assert str(K.work_root()) == "/content/exp04_runs" and str(K.wandb_dir()) == "/content/wandb"
    assert str(K.tmp_dir()) == "/content/exp04_tmp" and str(K.default_data()) == "/content/track3data/fineweb10B"
    assert str(K.colab_repo()) == "/content/optim-cbs"


# ----------------------------------------------------------------------------- environment (spec sec. 3)

def test_child_env_drops_secret_words_but_not_paths():
    env = dict(PATH="/bin", LD_LIBRARY_PATH="/usr/lib64-nvidia", PYTHONPATH="/x", CUDA_PATH="/cuda",
               PASSPORT="kept", COMPASS="kept", **SECRETS, my_password="x", AUTH="x", GH_CREDENTIALS="x",
               DB_CREDENTIAL_FILE="x", PASS="x", HF_KEY_ID="x")
    child = K.child_env(env)
    for k in ("PATH", "LD_LIBRARY_PATH", "PYTHONPATH", "CUDA_PATH", "PASSPORT", "COMPASS", "SOME_PRIVATE_THING"):
        assert k in child
    for k in ("GITHUB_PAT", "MY_TOKEN", "WANDB_API_KEY", "TORCH_AUTH_TOKEN", "my_password", "AUTH", "GH_CREDENTIALS",
              "DB_CREDENTIAL_FILE", "PASS", "HF_KEY_ID"):
        assert k not in child


def test_only_allowed_values_are_recorded():
    env = dict(PATH="/bin", TORCH_LOGS="x", PYTORCH_X="y", CUDA_VISIBLE_DEVICES="0", NCCL_DEBUG="INFO",
               TRITON_X="z", NVIDIA_TF32_OVERRIDE="0", OMP_NUM_THREADS="1", **SECRETS)
    rec = K.env_record(env)
    assert set(rec["values"]) == {"PATH", "TORCH_LOGS", "PYTORCH_X", "CUDA_VISIBLE_DEVICES", "NCCL_DEBUG", "TRITON_X",
                                  "NVIDIA_TF32_OVERRIDE", "OMP_NUM_THREADS"}
    text = json.dumps(rec)
    for v in SECRETS.values():
        assert v not in text
    assert "SOME_PRIVATE_THING" in rec["other_names"] and "TORCH_AUTH_TOKEN" in rec["other_names"]


# ----------------------------------------------------------------------------- fetch_data (spec sec. 4)

def fake_hub(monkeypatch):
    calls = []
    hub = types.ModuleType("huggingface_hub")

    def hf_hub_download(**kw):
        calls.append(kw)
        Path(kw["local_dir"], kw["filename"]).write_bytes(b"data")
    hub.hf_hub_download = hf_hub_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    return calls


def fake_manifest_tool(monkeypatch, text, code=0):
    seen = []

    def run(cmd, **kw):
        seen.append(cmd)
        Path(cmd[2]).parent.joinpath("manifest.json").write_text(text)
        return subprocess.CompletedProcess(cmd, code, "manifest written", "")
    monkeypatch.setattr(FD.subprocess, "run", run)
    return seen


def test_fetch_refuses_data_inside_the_repository(monkeypatch, capsys):
    calls = fake_hub(monkeypatch)
    assert FD.main(["--data", str(K.REPO / "data_here")]) == 1
    assert calls == [] and not (K.REPO / "data_here").exists()
    assert "inside the repository" in capsys.readouterr().err


def test_fetch_downloads_21_files_at_the_revision_and_checks_the_manifest(tmp_path, monkeypatch, capsys):
    calls = fake_hub(monkeypatch)
    data = tmp_path / "track3data" / "fineweb10B"
    data.mkdir(parents=True)
    (data / "fineweb_train_000005.bin").write_bytes(b"already")
    text = '{"m": 1}\n'
    seen = fake_manifest_tool(monkeypatch, text)
    monkeypatch.setenv("EXP04_TEST", "1")
    monkeypatch.setenv("EXP04_TEST_MANIFEST_SHA256", K.sha256_bytes(text.encode()))
    assert FD.main(["--data", str(data)]) == 0
    assert len(calls) == 20 and {c["filename"] for c in calls} == set(K.DATA_FILES) - {"fineweb_train_000005.bin"}
    assert all(c["revision"] == K.REVISION and c["repo_id"] == "kjj0/fineweb10B-gpt2" and
               c["repo_type"] == "dataset" and c["local_dir"] == str(data) for c in calls)
    assert seen[0][1:] == [str(FD.MANIFEST_TOOL), str(data), "--hf-revision", K.REVISION]


def test_fetch_exits_1_with_guidance_when_the_manifest_differs(tmp_path, monkeypatch, capsys):
    fake_hub(monkeypatch)
    fake_manifest_tool(monkeypatch, '{"other": 1}\n')
    monkeypatch.delenv("EXP04_TEST", raising=False)
    assert FD.main(["--data", str(tmp_path / "d" / "fineweb10B")]) == 1
    err = capsys.readouterr().err
    assert K.MANIFEST_SHA256 in err and "cut off" in err and "manifest_meta.json" in err


# ----------------------------------------------------------------------------- env_probe (spec sec. 5)

def probe_out(colab, *args):
    out = K.tmp_dir() / "p" / "probe.json"
    code = EP.main(["--out", str(out), *args])
    return code, K.read_json(out) if out.exists() else None


def test_env_probe_all_conditions_hold(colab):
    code, info = probe_out(colab, "--expect-a100")
    assert code == 0 and info["failures"] == []
    assert (info["gpu_name"], info["gpu_memory_total_mib"], info["gpu_driver"], info["gpu_processes"]) == \
        ("NVIDIA A100-SXM4-40GB", 40960, "580.82.07", 0)
    assert (K.tmp_dir() / "p" / "pip_freeze.txt").exists() and info["pip_freeze_sha256"]


@pytest.mark.parametrize("which,conf,kind", [
    ("smi", dict(name="Tesla T4"), "gpu"),
    ("smi", dict(total=40536), "gpu"),
    ("probe", dict(versions=dict(torch="2.14.1+cu130")), "torch"),
    ("probe", dict(versions=dict(cuda="12.8")), "cuda"),
    ("probe", dict(versions=dict(cuda_available=False)), "cuda"),
    ("smi", dict(apps=[4242]), "busy"),
    ("smi", dict(used=101), "busy"),
    ("smi", dict(fail=True), "gpu"),
])
def test_env_probe_each_condition(colab, which, conf, kind):
    colab.conf(which, **conf)
    code, info = probe_out(colab, "--expect-a100")
    assert code == 1 and kind in [f["kind"] for f in info["failures"]]


def test_env_probe_100_mib_is_allowed(colab):
    colab.conf("smi", used=100)
    assert probe_out(colab, "--expect-a100")[0] == 0


def test_env_probe_alloc_conf_and_shebang(colab, monkeypatch, tmp_path):
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    code, info = probe_out(colab, "--expect-a100")
    assert code == 1 and [f["kind"] for f in info["failures"]] == ["alloc_conf"]
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF")
    other = write_exe(tmp_path / "torchrun_other", "#!/usr/bin/false\n")
    code, info = probe_out(colab, "--expect-a100", "--torchrun", str(other))
    assert code == 1 and [f["kind"] for f in info["failures"]] == ["shebang"]


def test_env_probe_looks_at_torch_before_the_gpu_and_writes_only_in_the_temporary_folder(colab, monkeypatch,
                                                                                          tmp_path):
    order = tmp_path / "order.txt"
    monkeypatch.setenv("FAKE_ORDER", str(order))
    probe_out(colab)
    assert order.read_text().split() == ["torch", "smi", "smi"]
    assert EP.main(["--out", str(tmp_path / "elsewhere.json")]) == 1
    assert not (tmp_path / "elsewhere.json").exists()


def test_env_probe_never_shows_secret_values_and_gives_torch_the_run_environment(colab, monkeypatch, tmp_path):
    for k, v in SECRETS.items():
        monkeypatch.setenv(k, v)
    seen = tmp_path / "probe_env.json"
    colab.conf("probe", env_out=str(seen))
    probe_out(colab)
    text = (K.tmp_dir() / "p" / "probe.json").read_text()
    for v in SECRETS.values():
        assert v not in text
    env = K.read_json(seen)
    assert "PATH" in env and "GITHUB_PAT" not in env and "MY_TOKEN" not in env and "WANDB_API_KEY" not in env


# ----------------------------------------------------------------------------- session (spec sec. 6)

def test_session_begin_probe_units_purchase_end(colab):
    s = colab.begin(100)
    assert s["runtime_id"] == K.runtime_id() and s["boot_id"] == "boot-A" and s["test_mode"] is True
    with pytest.raises(K.ToolError, match="still open"):
        colab.begin(100)
    out = K.tmp_dir() / "probe.json"
    EP.main(["--out", str(out)])
    _, failures, note = S.add_probe(colab.drive, out)
    assert failures == [] and note is None
    S.add_units(colab.drive, 97.5)
    S.purchase(colab.drive, 10)
    S.add_run_id(colab.drive, "exp04-colab-todo1_memcheck_a1", 97.0)
    S.add_run_id(colab.drive, "exp04-colab-todo1_muon36_r1_a1", 96.0)
    s = S.end(colab.drive, 70)
    assert s["closed"] and s["run_ids"] == ["exp04-colab-todo1_memcheck_a1", "exp04-colab-todo1_muon36_r1_a1"]
    assert [r["units"] for r in s["readings"]] == [100, 97.5, 97.0, 96.0, 70]
    assert len(s["probes"]) == 1 and s["purchases"][0]["units_added"] == 10
    assert S.used_so_far(K.sessions(colab.drive)) == Decimal(40)


def test_session_probe_records_a_stop_and_ask_once_r1_has_begun(colab):
    colab.begin()
    colab.conf("smi", name="Tesla T4")
    out = K.tmp_dir() / "probe.json"
    EP.main(["--out", str(out)])
    assert S.add_probe(colab.drive, out)[2] is None and not (colab.drive / "stop_and_ask").exists()
    put_trial(colab.drive, "r1", 1, "interrupted")
    assert "stop_and_ask" in S.add_probe(colab.drive, out)[2]
    assert len(K.stop_and_ask_records(colab.drive)) == 1


def test_trial_consumption_counts_the_units_bought_in_between(colab):
    colab.begin(100)
    t = time.time()
    rec = dict(run_id="x", units_before=97.0, units_before_epoch=t - 10, end_epoch=t - 5, end_time="e")
    S.purchase(colab.drive, 10)
    S.add_units(colab.drive, 77)
    S.add_units(colab.drive, 70)
    value, after, bought = S.trial_consumption(K.sessions(colab.drive), rec)
    assert value == Decimal(30) and after["units"] == 77 and len(bought) == 1
    with pytest.raises(K.ToolError, match="no `session.py units` reading"):
        S.trial_consumption(K.sessions(colab.drive), dict(rec, end_epoch=time.time() + 100))


def test_end_from_other_runtime_needs_another_machine(colab):
    old = colab.begin()
    with pytest.raises(K.ToolError, match="boot id is that of"):
        S.end_other(colab.drive, 50, old["session_id"])
    colab.boot.write_text("boot-B\n")
    with pytest.raises(K.ToolError, match="runtime's id is that of"):
        S.end_other(colab.drive, 50, old["session_id"])
    (K.tmp_dir() / "runtime_id").unlink()
    colab.boot.unlink()
    with pytest.raises(K.ToolError, match="cannot be read"):
        S.end_other(colab.drive, 50, old["session_id"])
    colab.boot.write_text("boot-B\n")
    s = S.end_other(colab.drive, 50, old["session_id"])
    assert s["closed"] and s["closed_from_other_runtime"]["boot_id"] == "boot-B"
    assert s["readings"][-1]["from_other_runtime"] is True
    assert colab.begin()["runtime_id"] != old["runtime_id"]


# ----------------------------------------------------------------------------- ledger (spec sec. 8)

def test_the_19_required_fields(colab):
    colab.begin()
    probe = dict(gpu_name="NVIDIA A100-SXM4-40GB", torchrun="/x/torchrun", **SOFTWARE)
    for role in ("memcheck", "r2"):
        rec = LED.new_record(role=role, attempt=1, retry_of=None, commit="c" * 40, probe=probe,
                             manifest_sha=K.MANIFEST_SHA256, session_id="s", units_before=50.0,
                             units_before_epoch=1.0, work_dir="/w", drive_dir="/d", run_env={"PATH": "/bin"},
                             test_mode=True)
        assert set(LED.REQUIRED_AT_START) <= set(rec) and len(LED.REQUIRED_AT_START) == 19
        assert rec["seed_role"] == "repro" and rec["seed"] == "torch_default" and rec["experiment"] == "exp04"
        assert rec["role"] == ("memcheck" if role == "memcheck" else "colab_repro")
        assert rec["rep"] == (0 if role == "memcheck" else 2) and rec["planned_tokens"] == 1703936000
        assert rec["optimizer_config_hash"] == rec["lr_schedule_hash"] == K.CODE_SHA256
    with pytest.raises(K.ToolError, match="changed after the start"):
        LED.check_required(dict(rec, seed=1), rec)


def test_records_are_strict_json_with_nan_as_null():
    text = K.json_text(dict(a=float("nan"), b=[1.0, float("inf")], c=dict(d=-float("inf"))))
    assert json.loads(text) == dict(a=None, b=[1.0, None], c=dict(d=None), nonfinite_fields=["a", "b.1", "c.d"])


def work_with(tmp_path, logs=(), out="", role="r1"):
    work = tmp_path / "w"
    (work / "logs").mkdir(parents=True)
    for i, data in enumerate(logs):
        (work / "logs" / f"{i}.txt").write_bytes(data)
    (work / "torchrun.out").write_text(out)
    return work, dict(run_id=K.run_id(role, 1))


OOM = "torch.OutOfMemoryError: CUDA out of memory.\n"


@pytest.mark.parametrize("case,expect", [
    (dict(tool_error="boom", stop_kind="user", exit_code=0), "tool_error"),
    (dict(stop_kind="user", exit_code=-15), "stopped_by_user"),
    (dict(stop_kind="cap", exit_code=-15), "stopped_cap"),
    (dict(exit_code=0, values={3250: float("nan")}), "nonfinite"),
    (dict(role="memcheck", stop_kind="memcheck", exit_code=-15, stop_at=250, values={125: float("inf")}),
     "nonfinite"),
    (dict(role="memcheck", stop_kind="memcheck", exit_code=-15, stop_at=250), "memcheck_stopped"),
    (dict(exit_code=0), "complete"),
    (dict(exit_code=0, out=OOM), "complete"),
    (dict(exit_code=1, out=OOM, stop_at=500), "oom"),
    (dict(exit_code=1, stop_at=500), "exception"),
    (dict(exit_code=0, extra=b"step:3250/3250 val_loss:x train_time:1s\n"), "exception"),
    (dict(exit_code=0, total=3000), "exception"),
    (dict(exit_code=0, nlogs=2), "exception"),
    (dict(exit_code=0, nlogs=0), "exception"),
    (dict(exit_code=0, code=b"other code"), "exception"),
])
def test_status_rows(tmp_path, case, expect):
    data = track3_log_bytes(case.get("values"), stop_at=case.get("stop_at", 3250), total=case.get("total", 3250),
                            extra=case.get("extra", b""), code=case.get("code"))
    work, rec = work_with(tmp_path, [data] * case.get("nlogs", 1), case.get("out", ""), case.get("role", "r1"))
    f = LED.finish_fields(work, rec, exit_code=case["exit_code"], tool_error=case.get("tool_error"),
                          stop_kind=case.get("stop_kind"))
    assert f["status"] == expect, f["status_note"]
    if expect == "oom":
        assert "CUDA out of memory" in f["status_note"] and f["oom_lines"]


def test_finish_reads_the_running_pytorch_line_and_the_memory(tmp_path):
    work, rec = work_with(tmp_path, [track3_log_bytes({3250: 3.27927})])
    (work / "gpu_memory.csv").write_text("2026/12/10 10:00:00.000, 100, 40960, 0\n2026/12/10 10:00:05.000, 30000, "
                                         "40960, 99\n2026/12/10 10:00:10.000, 30000, 40960, 99\nbad line\n")
    f = LED.finish_fields(work, rec, exit_code=0, tool_error=None, stop_kind=None)
    assert f["running_pytorch"] == dict(torch="2.14.0+cu130", cuda="13.0", gpu="NVIDIA A100-SXM4-40GB", world_size=1)
    assert f["compare_val_loss"] == 3.27927 and f["code_in_log_matches"] is True and len(f["val_points"]) == 38
    assert f["gpu_memory_used_max_mib"] == 30000 and f["gpu_memory_max_first_at"] == "2026/12/10 10:00:05.000"
    assert len(f["gpu_memory_bad_lines"]) == 1


def test_a_closed_drive_record_is_never_overwritten(tmp_path):
    folder = tmp_path / "d"
    folder.mkdir()
    (folder / "ledger.json").write_text(json.dumps(dict(status="interrupted")))
    assert LED.push_ledger(dict(status="running"), folder, final=False) is None
    assert LED.push_ledger(dict(status="complete"), folder, final=True) == "ledger.late_finish.json"
    assert LED.push_ledger(dict(status="complete"), folder, final=True) == "ledger.late_finish.2.json"
    assert K.read_json(folder / "ledger.json")["status"] == "interrupted"
    (folder / "ledger.json").write_text(json.dumps(dict(status="running")))
    assert LED.push_ledger(dict(status="complete"), folder, final=True) == "ledger.json"


def test_memcheck_reacts_only_to_a_complete_step_250_line(tmp_path):
    work = tmp_path / "w"
    (work / "logs").mkdir(parents=True)
    log = work / "logs" / "a.txt"
    head = track3_log_bytes(stop_at=125)
    for tail, seen in [(b"step:250/3250 val_loss:3.9", False),
                       (b"step:250/3250 val_loss:3.90000 train_time:25.000s step_avg:100.00ms", False),
                       (b"step:251/3250 train_time:25.100s step_avg:100.00ms\n", False),
                       (b"step:2500/3250 val_loss:3.40000 train_time:250.000s step_avg:100.00ms\n", False),
                       (b"step:250/3250 val_loss:3.90000 train_time:25.000s step_avg:100.00ms\n", True)]:
        log.write_bytes(head + tail)
        assert LED.final_line_seen(work, "memcheck") is seen, tail
    assert LED.final_line_seen(work, "r1") is False


# ----------------------------------------------------------------------------- classify (spec sec. 8)

def running_rec(colab, runtime, beats=(), accepted=()):
    rec = put_trial(colab.drive, "r1", 1, "running", log=False, runtime=runtime, t0=1000.0,
                    heartbeats=[dict(epoch=e) for e in beats], stop_requests_accepted=list(accepted),
                    work_dir=str(colab.work(K.run_id("r1", 1))), test_mode=True)
    return rec["run_id"]


def test_classify_from_another_runtime_uses_600_s(colab):
    colab.begin()
    rid = running_rec(colab, "rt-old", beats=(2000.0,))
    with pytest.raises(K.ToolError, match="at most 600"):
        LED.classify(rid, colab.drive, now=2600.0)
    assert LED.classify(rid, colab.drive, now=2600.001) == "interrupted"
    rec = colab.on_drive(rid)
    assert rec["classify_evidence"]["last_heartbeat"]["epoch"] == 2000.0 and rec["classified_by_runtime_id"]
    with pytest.raises(K.ToolError, match="not running"):
        LED.classify(rid, colab.drive, now=9999.0)


def test_classify_without_heartbeat_uses_the_start(colab):
    colab.begin()
    rid = running_rec(colab, "rt-old")
    with pytest.raises(K.ToolError):
        LED.classify(rid, colab.drive, now=1600.0)
    assert LED.classify(rid, colab.drive, now=1600.5) == "interrupted"


def test_classify_with_an_accepted_stop_request_is_stopped_by_user(colab, tmp_path):
    colab.begin()
    rid = running_rec(colab, "rt-old", beats=(2000.0,), accepted=[dict(seen_at="t")])
    ev = tmp_path / "screen.txt"
    ev.write_text("disconnected")
    assert LED.classify(rid, colab.drive, evidence=ev, now=5000.0) == "stopped_by_user"
    rec = colab.on_drive(rid)
    assert (colab.drive / rec["classify_evidence_file"]["path"]).read_text() == "disconnected"


def test_classify_in_the_same_runtime(colab):
    colab.begin()
    rid = running_rec(colab, K.runtime_id(), beats=(1.0,))
    work = colab.work(rid)
    work.mkdir(parents=True)
    alive = subprocess.Popen([PY, "-c", "import time; time.sleep(60)", "supervise", "--run-id", rid])
    try:
        (work / "supervisor.pid").write_text(f"{alive.pid}\n")
        with pytest.raises(K.ToolError, match="still runs"):
            LED.classify(rid, colab.drive, now=1e10)
    finally:
        alive.kill()
        alive.wait()
    assert LED.classify(rid, colab.drive, now=2.0) == "tool_error"


FAKE_PS = r'''#!/bin/sh
# ps that cuts every line at 80 characters, as procps-ng 3.3.17 does without a terminal; in mode unless_ww, -ww
# gives the whole line
out=$(REAL_PS "$@")
st=$?
case " $* " in
  *" -ww "*) if [ "$FAKE_PS_MODE" = unless_ww ]; then printf '%s\n' "$out"; exit $st; fi ;;
esac
printf '%s\n' "$out" | cut -c1-80
exit $st
'''


def fake_ps(tmp_path, monkeypatch, mode):
    real = shutil.which("ps")
    folder = tmp_path / "fake_ps"
    folder.mkdir()
    write_exe(folder / "ps", FAKE_PS.replace("REAL_PS", real))
    monkeypatch.setenv("PATH", f"{folder}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_PS_MODE", mode)
    return real


def fake_proc(tmp_path, monkeypatch, pid, args, state="S"):
    """A /proc of our own, as Linux has it: self/stat, <pid>/stat and <pid>/cmdline (NUL after each argument)."""
    root = tmp_path / "proc"
    (root / "self").mkdir(parents=True, exist_ok=True)
    (root / "self" / "stat").write_text("1 (python3) S 0 1 1\n")
    (root / str(pid)).mkdir(exist_ok=True)
    (root / str(pid) / "stat").write_text(f"{pid} (python3) {state} 1 {pid} {pid}\n")
    (root / str(pid) / "cmdline").write_bytes(b"".join(a.encode() + b"\0" for a in args))
    monkeypatch.setattr(K, "PROC", root)


def long_supervisor(work, rid):
    """A process whose command line is a supervisor's (over 80 characters, the run id after the 80th)."""
    args = [PY, "-u", "-c", "import time; time.sleep(60)", str(EXP / "todo1_run.py"), "supervise", "--run-id", rid]
    line = " ".join(args)
    assert len(line) > 80 and line.index(rid) > 80
    proc = subprocess.Popen(args)
    Path(work).mkdir(parents=True, exist_ok=True)
    (Path(work) / "supervisor.pid").write_text(f"{proc.pid}\n")
    return proc, args


def test_a_live_supervisor_is_found_with_a_command_line_over_80_characters(tmp_path, monkeypatch):
    monkeypatch.setattr(K, "PROC", tmp_path / "no_proc")  # ps, as on macOS
    real = fake_ps(tmp_path, monkeypatch, "unless_ww")
    rid, work = K.run_id("r1", 1), tmp_path / "work"
    proc, args = long_supervisor(work, rid)
    try:
        wait_for(lambda: rid in subprocess.run([real, "-ww", "-o", "command=", "-p", str(proc.pid)],
                                               capture_output=True, text=True).stdout, timeout=10)
        cut = subprocess.run(["ps", "-o", "command=", "-p", str(proc.pid)], capture_output=True, text=True).stdout
        assert rid not in cut and len(cut.strip()) <= 80  # the fake cuts like procps-ng without -ww
        assert K.command_line(proc.pid).endswith(" ".join(args[1:]))  # macOS may show another python path
        assert LED.supervisor_alive(work, rid)
    finally:
        proc.kill()
        proc.wait()
    assert not LED.supervisor_alive(work, rid)


def test_on_linux_the_command_line_comes_from_proc_even_when_ps_cuts_it(colab, tmp_path, monkeypatch):
    real = fake_ps(tmp_path, monkeypatch, "always")
    colab.begin()
    rid = running_rec(colab, K.runtime_id(), beats=(1.0,))
    work = colab.work(rid)
    proc, args = long_supervisor(work, rid)
    try:
        wait_for(lambda: rid in subprocess.run([real, "-ww", "-o", "command=", "-p", str(proc.pid)],
                                               capture_output=True, text=True).stdout, timeout=10)
        monkeypatch.setattr(K, "PROC", tmp_path / "no_proc")
        assert not LED.supervisor_alive(work, rid)  # ps alone, cut at 80 characters: what Linux did before the fix
        fake_proc(tmp_path, monkeypatch, proc.pid, args)
        assert K.command_line(proc.pid) == " ".join(args) and K.pid_alive(proc.pid)
        assert LED.supervisor_alive(work, rid)
        with pytest.raises(K.ToolError, match="still runs"):
            LED.classify(rid, colab.drive, now=1e10)
        fake_proc(tmp_path, monkeypatch, proc.pid, [], state="Z")  # a zombie has an empty cmdline
        assert K.command_line(proc.pid) == "" and not LED.supervisor_alive(work, rid)
    finally:
        proc.kill()
        proc.wait()
        (work / "supervisor.pid").unlink()


def test_classify_refuses_a_test_record_in_real_mode(colab, monkeypatch):
    colab.begin()
    rid = running_rec(colab, "rt-old")
    monkeypatch.delenv("EXP04_TEST")
    with pytest.raises(K.ToolError, match="test record"):
        LED.classify(rid, colab.drive, now=1e10)


# ----------------------------------------------------------------------------- the checks of start (spec sec. 7)

def test_start_refuses_without_drive_or_session(colab):
    (colab.content / "drive" / ".exp04_test_mounted").unlink()
    refused("memcheck", "Drive is mounted")
    (colab.content / "drive" / ".exp04_test_mounted").write_text("")
    refused("memcheck", "no open session")
    assert not (colab.content / "exp04_runs").exists()


def test_start_refuses_a_dirty_tree_a_changed_code_or_manifest(colab):
    colab.begin()
    (colab.repo / "untracked.txt").write_text("x")
    refused("memcheck", "not clean")
    (colab.repo / "untracked.txt").unlink()
    code = colab.repo / K.CODE_REL
    code.write_bytes(code.read_bytes() + b"#")
    refused("memcheck", "SHA256SUMS|not clean")
    git(colab.repo, "checkout", "--", K.CODE_REL)
    (colab.data.parent / "manifest.json").write_text("{}")
    refused("memcheck", "manifest")


def test_start_refuses_the_units_at_the_estimate(colab):
    colab.begin()
    refused("memcheck", "buy units first", units=3.0)
    assert R.start(ns("memcheck", 3.01, dry=True), _test_overrides={}) == 0


@pytest.mark.parametrize("status", LED.STOP_AND_ASK)
def test_any_stop_and_ask_status_refuses_every_later_start(colab, status):
    colab.begin()
    put_memcheck_ok(colab.drive)
    put_trial(colab.drive, "r1", 1, status)
    refused("r1", f"ended {status}")


def test_cross_role_refusal_r2_stopped_cap_refuses_r3(colab):
    colab.begin()
    r1_ready(colab)
    put_trial(colab.drive, "r2", 1, "stopped_cap", commit=colab.head)
    refused("r3", "r2_a1 ended stopped_cap")


def test_running_and_late_finish_refuse(colab):
    colab.begin()
    put_trial(colab.drive, "memcheck", 1, "running")
    refused("memcheck", "still running")
    (colab.drive / K.run_id("memcheck", 1) / "ledger.json").write_text(
        K.json_text(dict(required("memcheck", 1), status="interrupted")))
    (colab.drive / K.run_id("memcheck", 1) / "ledger.late_finish.json").write_text("{}")
    refused("memcheck", "late_finish")


def test_attempt_numbers_retry_of_and_the_limit(colab, capsys):
    colab.begin()
    put_trial(colab.drive, "memcheck", 1, "interrupted")
    assert R.start(ns("memcheck", dry=True), _test_overrides={}) == 0
    out = capsys.readouterr().out
    assert "run id: exp04-colab-todo1_memcheck_a2" in out and "retry of exp04-colab-todo1_memcheck_a1" in out
    put_trial(colab.drive, "memcheck", 2, "interrupted")
    put_trial(colab.drive, "memcheck", 3, "interrupted")
    refused("memcheck", "exceeds the limit")
    by_role = {r: [] for r in K.ROLES}
    by_role["r1"] = [(i, K.run_id("r1", i), dict(status="interrupted")) for i in (1, 2, 3, 4)]
    assert any("4 attempts" in p for p in R.bad_trials(by_role, allow_test=True))


def test_failed_starts_are_skipped_and_are_not_attempts(colab, capsys):
    """A Drive folder without ledger.json is start_failed: its number is skipped, the limit of 3 does not count it,
    a real start records it in the session once, a dry run never (fix 1 of spec 17-1)."""
    colab.begin()
    put_trial(colab.drive, "memcheck", 1, "interrupted")
    (colab.drive / K.run_id("memcheck", 2)).mkdir()
    assert R.start(ns("memcheck", dry=True), _test_overrides={}) == 0
    out = capsys.readouterr().out
    assert f"run id: {K.run_id('memcheck', 3)}" in out and f"retry of {K.run_id('memcheck', 1)}" in out
    assert f"failed starts skipped: ['{K.run_id('memcheck', 2)}'] (would be recorded" in out
    put_trial(colab.drive, "memcheck", 3, "interrupted")
    assert R.start(ns("memcheck", dry=True), _test_overrides={}) == 0
    out = capsys.readouterr().out
    assert f"run id: {K.run_id('memcheck', 4)}" in out and f"retry of {K.run_id('memcheck', 3)}" in out
    assert "start_failed" not in S.current(colab.drive)
    put_trial(colab.drive, "memcheck", 4, "interrupted")
    assert R.bad_trials(LED.trials_by_role(colab.drive), allow_test=True) == []
    refused("memcheck", "3 interrupted attempts; one more exceeds the limit")
    [entry] = S.current(colab.drive)["start_failed"]  # the refused start still recorded what it found
    assert entry["name"] == K.run_id("memcheck", 2) and entry["files"] == [] and entry["found_at"]
    refused("memcheck", "exceeds the limit")
    assert len(S.current(colab.drive)["start_failed"]) == 1
    (colab.drive / K.run_id("r1", 1)).mkdir()
    assert not LED.r1_started(colab.drive)


def test_a_start_after_a_failed_start_runs_with_the_next_number(colab):
    colab.begin()
    failed = colab.drive / K.run_id("memcheck", 1)
    failed.mkdir()
    (failed / ".ledger.json.1a2b.tmp").write_text("")
    colab.conf("torchrun", stop_at=250, hang_after=30)
    res = colab.start("memcheck")
    assert res.returncode == 0, res.stderr
    rid = K.run_id("memcheck", 2)
    rec = colab.closed(rid)
    assert rec["status"] == "memcheck_stopped" and rec["attempt"] == 2 and rec["retry_of"] is None
    assert any(f"failed starts skipped: ['{failed.name}'], recorded now: ['{failed.name}']" in line
               for line in rec["checks"])
    assert [p.name for p in failed.iterdir()] == [".ledger.json.1a2b.tmp"]  # never removed
    sess = S.current(colab.drive)
    [entry] = sess["start_failed"]
    assert entry["name"] == failed.name and entry["files"] == [".ledger.json.1a2b.tmp"] and entry["found_at"]
    assert sess["run_ids"] == [rid]
    assert S.add_start_failed(colab.drive, [failed.name]) == (None, [])


def test_a_done_role_is_not_run_again(colab):
    colab.begin()
    put_memcheck_ok(colab.drive)
    refused("memcheck", "already has")


def test_r1_needs_the_memory_check_to_say_go_on(colab):
    colab.begin()
    refused("r1", "no memcheck trial ended memcheck_stopped")
    put_memcheck_ok(colab.drive, used=39937)
    refused("r1", "止めて諮る")


def test_r1_starts_after_a_good_memory_check(colab, capsys):
    colab.begin()
    put_memcheck_ok(colab.drive)
    refused("r1", "buy units first", units=20.0)
    assert R.start(ns("r1", 20.5, dry=True), _test_overrides={}) == 0
    assert "ok      the memory check says go on" in capsys.readouterr().out


def test_r2_needs_the_gate_and_the_cost_decision(colab):
    colab.begin()
    r1_ready(colab)
    refused("r2", "cost_decision.json does not exist")
    res = CHK.gate(colab.drive, write=True, allow_test=True)
    assert res["ok"] and Decimal(res["cost"]["estimate"]) == (100 - 80) + 2 * (95 - 80) + 2
    assert R.start(ns("r2", 15.5, dry=True), _test_overrides={}) == 0
    refused("r2", "buy units first", units=15.0)


def test_r2_is_refused_when_the_estimate_is_over_95(colab):
    colab.begin()
    r1_ready(colab, units_after=40.0)  # used 60, r1 55: 60 + 110 + 2
    assert not CHK.gate(colab.drive, write=True, allow_test=True)["ok"]
    refused("r2", "exceeds 95")


def test_r2_and_r3_need_r1_s_commit(colab):
    colab.begin()
    put_memcheck_ok(colab.drive)
    put_trial(colab.drive, "r1", 1, "complete", commit="d" * 40, units_before=95.0,
              units_before_epoch=time.time() - 200, end_epoch=time.time() - 100)
    S.add_units(colab.drive, 80.0)
    CHK.gate(colab.drive, write=True, allow_test=True)
    refused("r2", "r1 ran dddd")
    assert not (colab.drive / "stop_and_ask").exists()


def test_q1_before_r1_an_environment_failure_is_only_a_refusal(colab):
    colab.begin()
    colab.conf("smi", name="Tesla T4")
    refused("memcheck", "Tesla T4")
    put_memcheck_ok(colab.drive)
    refused("r1", "Tesla T4")
    assert not (colab.drive / "stop_and_ask").exists()


@pytest.mark.parametrize("which,conf", [("smi", dict(name="Tesla T4")), ("smi", dict(total=40536)),
                                        ("probe", dict(versions=dict(torch="2.14.1+cu130")))])
def test_q1_after_r1_began_a_gpu_or_torch_failure_is_recorded(colab, which, conf):
    colab.begin()
    put_memcheck_ok(colab.drive)
    put_trial(colab.drive, "r1", 1, "interrupted")
    colab.conf(which, **conf)
    refused("r1", "r1 has begun: recorded")
    rec = K.stop_and_ask_records(colab.drive)
    assert len(rec) == 1 and rec[0]["kind"] == "environment" and rec[0]["env_probe"]["failures"]
    colab.conf(which)
    refused("r1", "stop_and_ask/")


@pytest.mark.parametrize("which,conf,env", [("smi", dict(apps=[1]), None), ("smi", dict(used=500), None),
                                            ("smi", {}, "PYTORCH_CUDA_ALLOC_CONF")])
def test_q1_busy_gpu_alloc_conf_and_shebang_are_always_only_refusals(colab, monkeypatch, tmp_path, which, conf, env):
    colab.begin()
    put_memcheck_ok(colab.drive)
    put_trial(colab.drive, "r1", 1, "interrupted")
    colab.conf(which, **conf)
    if env:
        monkeypatch.setenv(env, "x")
    refused("r1", "env_probe")
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    monkeypatch.setenv("EXP04_TORCHRUN", str(write_exe(tmp_path / "tr", "#!/usr/bin/false\n")))
    colab.conf(which)
    refused("r1", "shebang")
    assert not (colab.drive / "stop_and_ask").exists()


def test_q1_r2_with_other_software_than_r1_is_recorded(colab):
    colab.begin()
    r1_ready(colab)
    CHK.gate(colab.drive, write=True, allow_test=True)
    colab.conf("probe", versions=dict(triton="3.5.0"))
    refused("r2", "triton")
    rec = K.stop_and_ask_records(colab.drive)
    assert rec[0]["kind"] == "versions" and rec[0]["role"] == "r2"
    colab.conf("probe")
    refused("r2", "stop_and_ask/")


def test_q1_r3_with_another_driver_than_r1_is_recorded(colab):
    colab.begin()
    r1_ready(colab)
    put_trial(colab.drive, "r2", 1, "complete", commit=colab.head)
    colab.conf("smi", driver="590.1")
    refused("r3", "gpu_driver")
    assert K.stop_and_ask_records(colab.drive)[0]["kind"] == "versions"


@pytest.mark.parametrize("kw,match", [(dict(running=RUNNING.replace("2.14.0+cu130", "2.14.1+cu130")), "torch"),
                                      (dict(running=RUNNING.replace("A100-SXM4-40GB", "A100-SXM4-80GB")), "gpu"),
                                      (dict(code_ok=False), "code_in_log_matches")])
def test_q2_r3_checks_r2_s_running_line_and_code(colab, kw, match):
    colab.begin()
    r1_ready(colab)
    put_trial(colab.drive, "r2", 1, "complete", commit=colab.head, **kw)
    refused("r3", match)
    rec = K.stop_and_ask_records(colab.drive)
    assert len(rec) == 1 and rec[0]["kind"] == "r2_running_line"


def test_r3_needs_a_complete_r2_but_no_cost_check(colab, capsys):
    colab.begin()
    r1_ready(colab, units_after=40.0)  # the estimate would be over 95: r3 does not look at it
    put_trial(colab.drive, "r2", 1, "interrupted", commit=colab.head)
    refused("r3", "no complete r2 trial")
    put_trial(colab.drive, "r2", 2, "complete", commit=colab.head)
    assert R.start(ns("r3", 60.0, dry=True), _test_overrides={}) == 0


def test_q4_real_mode_refuses_test_records(colab):
    by_role = {r: [] for r in K.ROLES}
    by_role["memcheck"] = [(1, "x", dict(status="memcheck_stopped", test_mode=True))]
    assert any("test record" in p for p in R.bad_trials(by_role, allow_test=False))
    assert not R.bad_trials(by_role, allow_test=True)


def test_q4_the_command_line_start_refuses_in_test_mode_except_dry_run(colab):
    colab.begin()
    res = colab.cli("todo1_run.py", "start", "--role", "memcheck", "--units-before", "100")
    assert res.returncode == 1 and "EXP04_TEST is set" in res.stderr
    assert not (colab.content / "exp04_runs").exists()
    assert R.main(["start", "--role", "memcheck", "--units-before", "100"]) == 1
    assert "_test_overrides" not in R.parse(["start", "--role", "r1", "--units-before", "1"])


def test_dry_run_makes_nothing_and_starts_nothing(colab):
    colab.begin()

    def snapshot():
        return sorted(str(p.relative_to(colab.tmp)) for p in colab.tmp.rglob("*") if "__pycache__" not in p.parts)
    before = snapshot()
    res = colab.cli("todo1_run.py", "start", "--role", "memcheck", "--units-before", "100", "--dry-run")
    assert res.returncode == 0, res.stdout + res.stderr
    assert snapshot() == before
    assert "dry run: nothing is made" in res.stdout and "torchrun --standalone --nproc_per_node=1" in res.stdout
    assert "run id: exp04-colab-todo1_memcheck_a1" in res.stdout and not colab.pid_lines()


# ----------------------------------------------------------------------------- runs (spec sec. 7, supervisor)

def test_a_memcheck_run_end_to_end(colab):
    colab.begin()
    colab.conf("torchrun", stop_at=250, hang_after=30)
    res = colab.start("memcheck")
    assert res.returncode == 0, res.stderr
    rid = K.run_id("memcheck", 1)
    rec = colab.closed(rid)
    # the memcheck stops at step 250; nothing after it is in the log
    assert rec["status"] == "memcheck_stopped" and rec["stop_kind"] == "memcheck"
    assert rec["memcheck_stop_time_smi"] and rec["memcheck_line_seen_at"] and rec["final_step"] == 250
    drive = colab.on_drive(rid)
    assert drive["status"] == "memcheck_stopped" and drive["drive_pending"] is False
    assert (colab.drive / rid / "gpu_memory.csv").exists() and (colab.drive / rid / "torchrun.out").exists()
    assert rec["test_mode"] is True and rec["cache_empty_at_start"] == dict(inductor=True, triton=True)
    assert rec["torchrun_command"][1:] == ["--standalone", "--nproc_per_node=1",
                                           str(colab.repo / K.CODE_REL)]
    sess = S.current(colab.drive)
    assert sess["run_ids"] == [rid] and sess["readings"][-1]["source"] == f"start {rid}"
    sup = K.read_json(colab.work(rid) / "started.json")["supervisor_pid"]
    assert not any(s.endswith(f"group {sup}") for s in rec["stop"]["tree"]["signals"])
    assert rec["memcheck_stop_epoch"] == rec["stop"]["tree"]["sigterm_epoch"]
    assert rec["memcheck_stop_time_smi"] == K.smi_time(rec["memcheck_stop_epoch"])


def test_r1_runs_to_complete_with_its_running_line(colab):
    colab.begin()
    put_memcheck_ok(colab.drive)
    res = colab.start("r1", units=50.0)
    assert res.returncode == 0, res.stderr
    rid = K.run_id("r1", 1)
    rec = colab.closed(rid)
    assert rec["status"] == "complete" and rec["code_in_log_matches"] is True and rec["torchrun_exit_code"] == 0
    assert rec["running_pytorch"]["torch"] == "2.14.0+cu130" and rec["compare_val_loss"] == 3.35
    assert rec["software"] == SOFTWARE and rec["env_probe"]["failures"] == []
    assert LED.drive_log(colab.drive, rec) is not None and rec["heartbeats"]


def test_the_start_after_an_interrupted_attempt_names_the_retry(colab):
    colab.begin()
    put_trial(colab.drive, "memcheck", 1, "interrupted")
    assert colab.start("memcheck").returncode == 0
    rec = colab.closed(K.run_id("memcheck", 2))
    assert rec["attempt"] == 2 and rec["retry_of"] == K.run_id("memcheck", 1)


def test_start_returns_and_the_supervisor_lives_on_its_own(colab):
    colab.begin()
    colab.conf("torchrun", stop_at=125, hang_after=60)
    t = time.monotonic()
    res = colab.start("memcheck")
    assert res.returncode == 0 and time.monotonic() - t < 30, res.stderr
    rid = K.run_id("memcheck", 1)
    st = colab.started(rid)
    sup, tr = st["supervisor_pid"], st["torchrun_pid"]
    assert K.pid_alive(sup) and K.pid_alive(tr) and os.getsid(sup) != os.getsid(0) and os.getsid(tr) != os.getsid(sup)
    assert "run id: " + rid in res.stdout
    os.kill(sup, signal.SIGINT)
    time.sleep(0.5)
    assert K.pid_alive(sup) and K.pid_alive(tr)
    res = colab.cli("todo1_run.py", "stop", "--run-id", rid)
    assert res.returncode == 0 and "TODO1 has no verdict" in res.stdout
    rec = colab.closed(rid)
    assert rec["status"] == "stopped_by_user" and len(rec["stop_requests_accepted"]) == 1
    assert not K.pid_alive(tr)
    assert colab.cli("todo1_run.py", "stop", "--run-id", rid).returncode == 1


def cell_stop(pid):
    """What Colab's stop button sends to a `!` command (spec 1.2): SIGINT, then SIGTERM and SIGKILL 0.5 s later."""
    try:
        pgid = os.getpgid(pid)
    except ProcessLookupError:
        return
    for sig, pause in ((signal.SIGINT, 0.3), (signal.SIGTERM, 0.5), (signal.SIGKILL, 0.1)):
        for f, target in ((os.kill, pid), (os.killpg, pgid)):
            try:
                f(target, sig)
            except (ProcessLookupError, PermissionError):  # macOS: a group of only a zombie gives EPERM
                pass
        time.sleep(pause)


def test_a_cell_stop_on_watch_or_start_leaves_the_run_alone(colab):
    colab.begin()
    colab.conf("torchrun", stop_at=125, hang_after=60)
    proc = colab.start("memcheck", wait=False)
    rid = K.run_id("memcheck", 1)
    st = colab.started(rid)
    cell_stop(proc.pid)
    proc.wait(timeout=30)
    watch = subprocess.Popen([PY, str(colab.repo / "experiments/exp04_small_scale_colab/todo1_run.py"), "watch",
                              "--run-id", rid], env=base_env(colab.env), stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, text=True, start_new_session=True)
    time.sleep(1.0)
    cell_stop(watch.pid)
    watch.wait(timeout=30)
    time.sleep(0.5)
    assert K.pid_alive(st["supervisor_pid"]) and K.pid_alive(st["torchrun_pid"])
    assert colab.local(rid)["status"] == "running"
    colab.cli("todo1_run.py", "stop", "--run-id", rid)
    assert colab.closed(rid)["status"] == "stopped_by_user"


def test_watch_shows_steps_but_never_a_val_loss(colab, capsys):
    rid = K.run_id("r1", 1)
    work = colab.work(rid)
    (work / "logs").mkdir(parents=True)
    (work / "logs" / "a.txt").write_bytes(track3_log_bytes({3250: 3.27927}))
    (work / "torchrun.out").write_text("step:3250/3250 val_loss:3.27927 train_time:325.000s step_avg:100.00ms\n"
                                       "step:3249/3250 train_time:324.900s step_avg:100.00ms\n")
    (work / "ledger.json").write_text(json.dumps(dict(status="complete")))
    (work / "started.json").write_text(json.dumps(dict(started_epoch=time.time() - 65, torchrun_pid=None)))
    assert R.watch(rid) == 0
    out = capsys.readouterr().out
    assert "eval step 3250" in out and "train step 3249/3250" in out and "0:01:0" in out
    assert "3.279" not in out and "val_loss" not in out and "3.35" not in out


def test_watch_and_stop_refuse_a_run_of_another_runtime(colab):
    assert colab.cli("todo1_run.py", "watch", "--run-id", K.run_id("r1", 1)).returncode == 1
    assert colab.cli("todo1_run.py", "stop", "--run-id", K.run_id("r1", 1)).returncode == 1


def test_stop_request_and_cap_after_the_last_eval_line_change_nothing(colab):
    colab.begin()
    put_memcheck_ok(colab.drive)
    colab.conf("torchrun", hang_after=4)
    res = colab.start("r1", units=50.0, extra=dict(EXP04_T_CAP_S="1.5"))
    assert res.returncode == 0, res.stderr
    rid = K.run_id("r1", 1)
    wait_for(lambda: LED.final_line_seen(colab.work(rid), "r1"))
    assert colab.cli("todo1_run.py", "stop", "--run-id", rid).returncode == 0
    rec = colab.closed(rid)
    assert rec["status"] == "complete" and rec["stop_kind"] is None and rec["torchrun_exit_code"] == 0
    assert len(rec["stop_requests_ignored"]) == 1 and not rec["stop_requests_accepted"]


def test_a_stop_request_after_the_memcheck_stop_began_is_only_recorded(colab):
    colab.begin()
    colab.conf("torchrun", stop_at=250, hang_after=60, ignore_term=True)
    res = colab.start("memcheck", extra=dict(EXP04_T_KILL_GRACE_S="3"))
    assert res.returncode == 0, res.stderr
    rid = K.run_id("memcheck", 1)
    wait_for(lambda: "stopping (memcheck)" in (colab.work(rid) / "supervisor.out").read_text())
    assert colab.cli("todo1_run.py", "stop", "--run-id", rid).returncode == 0
    rec = colab.closed(rid)
    assert rec["status"] == "memcheck_stopped" and len(rec["stop_requests_ignored"]) == 1
    assert any(s.startswith("SIGKILL") for s in rec["stop"]["tree"]["signals"])


def test_the_cap_stops_a_run_that_still_trains_and_a_later_request_is_only_recorded(colab):
    colab.begin()
    put_memcheck_ok(colab.drive)
    colab.conf("torchrun", stop_at=125, hang_after=60, ignore_term=True)
    res = colab.start("r1", units=50.0, extra=dict(EXP04_T_CAP_S="1", EXP04_T_KILL_GRACE_S="3"))
    assert res.returncode == 0, res.stderr
    rid = K.run_id("r1", 1)
    wait_for(lambda: "stopping (cap)" in (colab.work(rid) / "supervisor.out").read_text())
    assert colab.cli("todo1_run.py", "stop", "--run-id", rid).returncode == 0
    rec = colab.closed(rid)
    assert rec["status"] == "stopped_cap" and len(rec["stop_requests_ignored"]) == 1


def test_the_supervisor_s_exception_and_sigterm_stop_torchrun_as_tool_error(colab):
    colab.begin()
    colab.conf("torchrun", stop_at=125, hang_after=60)
    res = colab.start("memcheck", extra=dict(EXP04_TEST_FAIL="supervisor_exception"))
    assert res.returncode == 0, res.stderr
    rid = K.run_id("memcheck", 1)
    tr = colab.started(rid)["torchrun_pid"]
    rec = colab.closed(rid)
    assert rec["status"] == "tool_error" and "supervisor exception" in rec["status_note"]
    assert not K.pid_alive(tr)
    shutil.rmtree(colab.drive / rid)  # the next start would refuse after tool_error; this test looks at SIGTERM
    shutil.rmtree(colab.work(rid))
    assert colab.start("memcheck").returncode == 0
    st = colab.started(rid)
    os.kill(st["supervisor_pid"], signal.SIGTERM)
    rec = colab.closed(rid)
    assert rec["status"] == "tool_error" and "SIGTERM" in rec["status_note"]
    assert not K.pid_alive(st["torchrun_pid"]) and colab.on_drive(rid)["status"] == "tool_error"


def test_without_started_json_the_trial_is_closed_as_tool_error(colab):
    colab.begin()
    res = colab.start("memcheck", extra=dict(EXP04_TEST_FAIL="no_started", EXP04_T_START_WAIT_S="1"))
    assert res.returncode == 1 and "closed as tool_error" in res.stderr
    rid = K.run_id("memcheck", 1)
    assert colab.on_drive(rid)["status"] == "tool_error" and not colab.pid_lines()


@pytest.mark.parametrize("fail", ["drive_write@ledger.json", "drive_readback@ledger.json"])
def test_a_failed_start_record_starts_no_torchrun(colab, fail, capsys):
    colab.begin()
    res = colab.start("memcheck", extra=dict(EXP04_TEST_FAIL=fail))
    assert res.returncode == 1 and "could not be written to Drive" in res.stderr
    rid = K.run_id("memcheck", 1)
    assert not (colab.work(rid) / "started.json").exists() and not colab.pid_lines()
    assert (colab.work(rid) / "ledger.start_failed.json").exists()
    if fail.startswith("drive_readback"):  # the Drive ledger says running: the next start waits for classify
        refused("memcheck", "still running")
    else:  # no ledger.json on Drive: a failed start, skipped by the next start
        assert not (colab.drive / rid / "ledger.json").exists()
        assert R.start(ns("memcheck", dry=True), _test_overrides={}) == 0
        assert f"run id: {K.run_id('memcheck', 2)}" in capsys.readouterr().out


def test_two_starts_at_once_start_one_run(colab):
    colab.begin()
    colab.conf("torchrun", stop_at=125, hang_after=60)
    procs = [colab.start("memcheck", wait=False) for _ in range(2)]
    codes = sorted(p.wait(timeout=120) for p in procs)
    assert codes == [0, 1]
    errs = "".join(p.stderr.read() for p in procs)
    assert "start.lock exists" in errs and "start_failed" not in errs and "without ledger" not in errs
    rid = K.run_id("memcheck", 1)
    colab.cli("todo1_run.py", "stop", "--run-id", rid)
    colab.closed(rid)
    assert len([x for x in colab.pid_lines() if x[0] == "torchrun"]) == 1


def test_an_existing_lock_refuses(colab):
    colab.begin()
    (K.tmp_dir() / "start.lock").write_text("1\n")
    res = colab.start("memcheck")
    assert res.returncode == 1 and "start.lock exists" in res.stderr
    assert not colab.work(K.run_id("memcheck", 1)).exists()


def test_the_lock_comes_before_every_other_check(colab, capsys):
    """A start that finds start.lock refuses at once: it reads no Drive folder, runs no check and leaves the lock of
    the start that holds it (fix 1 of spec 17-1). The other start has just made its Drive folder, without a ledger."""
    (colab.drive / K.run_id("memcheck", 1)).mkdir()
    lock = K.tmp_dir() / "start.lock"
    lock.parent.mkdir(parents=True)
    lock.write_text("4242 2026-12-10T06:00:00Z\n")
    with pytest.raises(K.ToolError) as e:
        R.start(ns("memcheck"), _test_overrides={})
    assert str(e.value) == f"{lock} exists: another start runs (if none does, delete it and start again)"
    assert list(K.tmp_dir().iterdir()) == [lock] and lock.read_text() == "4242 2026-12-10T06:00:00Z\n"
    assert not (colab.drive / "sessions").exists()
    assert R.start(ns("memcheck", dry=True), _test_overrides={}) == 1
    assert f"FAILED  no start.lock: {lock} exists" in capsys.readouterr().out and lock.exists()


def test_drive_sync_failures_never_stop_the_run_and_a_pending_record_is_copied_later(colab):
    colab.begin()
    put_memcheck_ok(colab.drive)
    colab.conf("torchrun", step_sleep=0.03)
    res = colab.start("r1", units=50.0, extra=dict(EXP04_TEST_FAIL="drive_sync@gpu_memory.csv"))
    assert res.returncode == 0, res.stderr
    rid = K.run_id("r1", 1)
    rec = colab.closed(rid)
    assert rec["status"] == "complete" and rec["drive_sync_failures"] > 0 and rec["drive_pending"] is True
    assert colab.on_drive(rid)["status"] == "running"
    assert LED.repush_pending() == [rid]
    assert colab.on_drive(rid)["status"] == "complete" and colab.local(rid)["drive_pending"] is False


def test_a_hanging_drive_never_stops_the_run(colab):
    colab.begin()
    put_memcheck_ok(colab.drive)
    colab.conf("torchrun", step_sleep=0.03)
    res = colab.start("r1", units=50.0, extra=dict(EXP04_TEST_FAIL="drive_hang@gpu_memory.csv",
                                                   EXP04_T_DRIVE_TIMEOUT_S="0.3"))
    assert res.returncode == 0, res.stderr
    rec = colab.closed(K.run_id("r1", 1))
    assert rec["status"] == "complete" and any("no answer" in e or "hangs" in e for e in rec["drive_sync_errors"])


def test_oom_and_nonfinite_runs(colab):
    colab.begin()
    colab.conf("torchrun", stop_at=125, oom=True)
    assert colab.start("memcheck").returncode == 0
    assert colab.closed(K.run_id("memcheck", 1))["status"] == "oom"
    refused("memcheck", "ended oom")


def test_the_process_tree_is_stopped_across_sessions(colab):
    colab.conf("torchrun", stop_at=0, hang_after=60, ignore_term=True, grandchildren=["forward", "ignore"])
    root = subprocess.Popen([str(colab.torchrun), str(REPO / K.CODE_REL)], cwd=colab.tmp,
                            env=base_env(colab.env), start_new_session=True)
    wait_for(lambda: len(colab.pid_lines()) >= 4)
    pids = {kind: int(pid) for kind, pid in colab.pid_lines()}
    assert os.getsid(pids["ignore"]) != os.getsid(root.pid)
    summary = K.stop_tree(root.pid, grace=1, reap=root.poll)
    root.wait(timeout=10)
    time.sleep(0.3)
    for kind, pid in pids.items():
        assert not K.pid_alive(pid), kind
    assert any(s.startswith("SIGKILL") for s in summary["signals"])
    assert not any(s.endswith(f"group {os.getpgid(0)}") for s in summary["signals"])


def test_stop_tree_never_signals_its_own_group():
    child = subprocess.Popen([PY, "-c", "import time; time.sleep(60)"])
    summary = K.stop_tree(child.pid, grace=2, reap=child.poll)
    child.wait(timeout=10)
    assert summary["signals"] == [f"SIGTERM pid {child.pid}"]


def test_nvidia_smi_lines_are_flushed_one_by_one(tmp_path, monkeypatch):
    synced = []
    real = os.fsync
    monkeypatch.setattr(K.os, "fsync", lambda fd: (synced.append(fd), real(fd)))
    for i in range(3):
        K.append_line(tmp_path / "g.csv", f"line {i}")
    assert len(synced) == 3 and (tmp_path / "g.csv").read_text() == "line 0\nline 1\nline 2\n"


def test_no_secret_value_reaches_any_file_and_the_run_has_the_probe_s_environment(colab, tmp_path):
    colab.begin()
    probe_env, run_env = tmp_path / "probe_env.json", tmp_path / "run_env.json"
    colab.conf("probe", env_out=str(probe_env))
    colab.conf("torchrun", env_out=str(run_env), stop_at=250)
    assert colab.start("memcheck", extra=SECRETS).returncode == 0
    rid = K.run_id("memcheck", 1)
    colab.closed(rid)
    for path in colab.content.rglob("*"):
        if path.is_file() and ".git" not in path.parts:
            data = path.read_bytes()
            for v in SECRETS.values():
                assert v.encode() not in data, path
    a, b = K.read_json(probe_env), K.read_json(run_env)
    added = {"TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR"}
    assert {k: v for k, v in a.items() if k not in added} == {k: v for k, v in b.items() if k not in added}
    assert "PATH" in b and "SOME_PRIVATE_THING" in b and "GITHUB_PAT" not in b and "WANDB_API_KEY" not in b
    rec = colab.local(rid)
    assert "SOME_PRIVATE_THING" in rec["env"]["other_names"] and "PATH" in rec["env"]["values"]


# ----------------------------------------------------------------------------- the checks (spec sec. 9)

def memcheck_case(tmp_path, rows, stop, status="memcheck_stopped"):
    rid = K.run_id("memcheck", 1)
    (tmp_path / rid).mkdir(parents=True, exist_ok=True)
    (tmp_path / rid / "gpu_memory.csv").write_text("".join(smi_line(t, u) + "\n" for t, u in rows))
    rec = dict(run_id=rid, status=status, memcheck_stop_time_smi=stop.strftime("%Y/%m/%d %H:%M:%S.%f")[:-3])
    return CHK.memcheck_decision(rec, tmp_path)


STOP = datetime.datetime(2026, 12, 10, 12, 0, 0)


def every(seconds, start, end, used=20000, peak=None):
    t, out = start, []
    while t <= end:
        out.append((t, used))
        t += datetime.timedelta(seconds=seconds)
    if peak:
        out.append(peak)
    return sorted(out)


def sec(x):
    return datetime.timedelta(seconds=x)


def test_memcheck_go_on_and_the_memory_limit(tmp_path):
    rows = every(5, STOP - sec(400), STOP - sec(1), peak=(STOP - sec(350), 39936))
    assert memcheck_case(tmp_path, rows, STOP)["decision"] == CHK.GO_ON
    rows = every(5, STOP - sec(400), STOP - sec(1), peak=(STOP - sec(350), 39937))
    assert memcheck_case(tmp_path, rows, STOP)["decision"] == CHK.STOP_ASK


def test_memcheck_the_largest_value_must_be_reached_300_s_before_the_stop(tmp_path):
    base = every(5, STOP - sec(400), STOP - sec(1))
    assert memcheck_case(tmp_path, base + [(STOP - sec(300), 30000)], STOP)["decision"] == CHK.GO_ON
    d = memcheck_case(tmp_path, base + [(STOP - sec(299.999), 30000)], STOP)
    assert d["decision"] == CHK.STOP_ASK and d["conditions"]["max_first_reached"]["holds"] is False


def test_memcheck_rows_after_the_stop_are_not_used(tmp_path):
    rows = every(5, STOP - sec(400), STOP + sec(30), peak=(STOP + sec(0.001), 40000))
    d = memcheck_case(tmp_path, rows, STOP)
    assert d["decision"] == CHK.GO_ON and d["conditions"]["memory_used_max_mib"]["value"] == 20000


def test_memcheck_gaps(tmp_path):
    ok = every(15, STOP - sec(315), STOP)
    assert memcheck_case(tmp_path, ok, STOP)["decision"] == CHK.GO_ON
    inner = [r for r in ok if r[0] != STOP - sec(150)] + [(STOP - sec(150) + sec(0.001), 20000)]
    assert memcheck_case(tmp_path, sorted(inner), STOP)["decision"] == CHK.UNDECIDABLE
    # the edges: the row before the window to the first in it, the last row to the stop
    rows = [(STOP - sec(301), 20000)] + every(14, STOP - sec(285.999), STOP)
    assert memcheck_case(tmp_path, rows, STOP)["decision"] == CHK.UNDECIDABLE
    rows = [(STOP - sec(301), 20000)] + every(14, STOP - sec(286), STOP)
    assert memcheck_case(tmp_path, rows, STOP)["decision"] == CHK.GO_ON
    rows = every(15, STOP - sec(315.001), STOP - sec(15.001))
    assert memcheck_case(tmp_path, rows, STOP)["decision"] == CHK.UNDECIDABLE
    rows = every(15, STOP - sec(315), STOP - sec(15))
    assert memcheck_case(tmp_path, rows, STOP)["decision"] == CHK.GO_ON
    rows = every(5, STOP - sec(299), STOP)  # no row at or before the start of the window
    assert memcheck_case(tmp_path, rows, STOP)["decision"] == CHK.UNDECIDABLE


def test_memcheck_needs_the_memcheck_stopped_status(tmp_path):
    rows = every(5, STOP - sec(400), STOP)
    for status in ("oom", "nonfinite", "exception", "interrupted"):
        assert memcheck_case(tmp_path, rows, STOP, status)["decision"] == CHK.STOP_ASK


def test_memcheck_times_are_compared_without_a_time_zone():
    assert K.parse_smi_time("2026/12/10 12:00:00.250") == datetime.datetime(2026, 12, 10, 12, 0, 0, 250000)
    epoch = time.mktime(datetime.datetime(2026, 12, 10, 12, 0, 1).timetuple()) + 0.5
    assert K.smi_time(epoch) == "2026/12/10 12:00:01.500"


def test_exp03_s_check_is_loaded_by_path_and_sys_path_is_restored():
    before = list(sys.path)
    mod = CHK.exp03()
    assert sys.path == before and mod.__name__ == "exp03_todo1_check"
    assert Path(mod.__file__) == REPO / "experiments" / "exp03_track3_baseline" / "todo1_check.py"
    assert mod is not CHK and CHK.exp03() is mod and mod.THRESHOLD == 0.004 and mod.ORIGINAL["n"] == 10
    g = mod.gate_value(3.27927)
    assert round(g["statistic"], 6) == round(abs(3.27927 - 3.278659) / (1.1 ** 0.5), 6) and g["holds"]
    v = mod.verdict(list(GOOD))
    assert round(v["statistic"], 5) == 0.00049 and v["verdict"] == mod.PASS


def test_the_exp03_means_are_checked_to_6_decimals():
    mean, original = CHK.exp03_means(CHK.exp03_rows())
    assert mean.quantize(Decimal("0.000001")) == Decimal("3.278980") and CHK.round6(float(original)) == \
        Decimal("3.278659")


def cost_world(colab, before, after, bought=0):
    colab.begin(100)
    put_memcheck_ok(colab.drive)
    if bought:
        S.purchase(colab.drive, bought)
    r1 = put_trial(colab.drive, "r1", 1, "complete", units_before=before, units_before_epoch=time.time() - 200,
                   end_epoch=time.time() - 100)
    if bought:  # bought after r1 started
        s = S.current(colab.drive)
        s["purchases"][0]["epoch"] = time.time() - 150
        S.save(colab.drive, s)
    S.add_units(colab.drive, after)
    return r1


@pytest.mark.parametrize("before,after,bought,ok", [(97, 67, 0, True), (97, 66.995, 0, False),
                                                    (97, 77, 10, True), (97, 76.9, 10, False)])
def test_the_cost_estimate_and_its_cap(colab, before, after, bought, ok):
    cost_world(colab, before, after, bought)
    res = CHK.gate(colab.drive, write=True, allow_test=True)
    cost = K.read_json(colab.drive / "cost_decision.json")
    assert res["ok"] is ok and cost["within_cap"] is ok
    assert Decimal(cost["estimate"]) == Decimal(cost["used"]) + 2 * Decimal(cost["r1_consumption"]) + 2
    if ok:
        assert Decimal(cost["estimate"]) == 95


def test_the_cost_decision_is_made_once(colab):
    cost_world(colab, 97, 67)
    CHK.gate(colab.drive, write=True, allow_test=True)
    first = (colab.drive / "cost_decision.json").read_text()
    S.add_units(colab.drive, 10)
    res = CHK.gate(colab.drive, write=True, allow_test=True)
    assert res["ok"] and (colab.drive / "cost_decision.json").read_text() == first
    assert any("reused" in line for line in res["lines"])


def test_the_gate_needs_r1_s_line_code_and_value(colab):
    cost_world(colab, 97, 67)
    rid = K.run_id("r1", 1)
    rec = colab.on_drive(rid)
    for change, match in [(dict(running_pytorch=dict(rec["running_pytorch"], cuda="12.8")), "cuda"),
                          (dict(code_in_log_matches=False), "code_in_log_matches"),
                          (dict(compare_val_loss=3.0), "the log gives")]:
        (colab.drive / rid / "ledger.json").write_text(K.json_text(dict(rec, **change)))
        res = CHK.gate(colab.drive, write=False, allow_test=True)
        assert not res["ok"] and any(match in p for p in res["problems"]), res["problems"]
    shutil.rmtree(colab.drive / rid)
    put_trial(colab.drive, "r1", 1, "complete", value=3.2855, units_before=97.0,
              units_before_epoch=time.time() - 200, end_epoch=time.time() - 100)
    res = CHK.gate(colab.drive, write=False, allow_test=True)
    assert not res["ok"] and any("differs significantly" in p for p in res["problems"])


def test_the_gate_in_real_mode_refuses_test_records(colab, monkeypatch):
    cost_world(colab, 97, 67)
    monkeypatch.delenv("EXP04_TEST")
    res = CHK.gate(colab.drive, write=True, allow_test=False)
    assert not res["ok"] and "test records" in res["problems"][0]


def good_drive(drive):
    """A finished TODO1 on Drive, as the Mac copy would hold it (real records)."""
    t = time.time() - 10000
    ids = [K.run_id("memcheck", 1)] + [K.run_id(r, 1) for r in ("r1", "r2", "r3")]
    sess = dict(session_id="20261210T000000Z", runtime_id="rt", test_mode=False, closed=True, run_ids=ids,
                readings=[dict(kind="start", units=100, epoch=t), dict(kind="units", units=40, epoch=t + 9000)],
                purchases=[])
    (drive / "sessions").mkdir(parents=True)
    (drive / "sessions" / "20261210T000000Z.json").write_text(json.dumps(sess))
    put_memcheck_ok(drive)
    for i, r in enumerate(("r1", "r2", "r3")):
        put_trial(drive, r, 1, "complete")
    (drive / "cost_decision.json").write_text(json.dumps(dict(estimate="67", test_mode=False)))


@pytest.fixture
def mac(tmp_path, monkeypatch):
    for k in [k for k in os.environ if k.startswith("EXP04_")]:
        monkeypatch.delenv(k)
    drive, out = tmp_path / "drive_copy", tmp_path / "exp04"
    drive.mkdir()
    good_drive(drive)
    return drive, out


def test_the_verdict_of_three_good_runs(mac):
    drive, out = mac
    table, payload, curves = CHK.verdict_payload(drive)
    r = payload["result"]
    assert r["verdict"] == CHK.exp03().PASS and round(r["statistic"], 5) == 0.00049 and r["values"] == list(GOOD)
    assert payload["no_verdict_reasons"] == [] and payload["exp03_mean"] == "3.278980"
    assert payload["original_mean_checked"] == "3.278659" and abs(r["diff_from_exp03_mean"]) < 1e-12
    assert {row["run_id"] for row in table} == set(K.drive_trials(drive))
    paths = CHK.write_verdict(table, payload, curves, out)
    assert all(p.exists() for p in paths.values())
    with pytest.raises(CHK.CheckError, match="not replaced"):
        CHK.write_verdict(table, payload, curves, out)
    copied = CHK.collect(drive, out / "results" / "todo1_records")
    assert any(p.name == "cost_decision.json" for p in copied) and any("sessions" in p.parts for p in copied)
    with pytest.raises(CHK.CheckError, match="not replaced"):
        CHK.collect(drive, out / "results" / "todo1_records")


def test_a_failed_start_is_listed_in_the_verdict_and_is_no_reason(mac):
    drive, out = mac
    failed = K.run_id("r3", 1)  # then two interrupted attempts and a complete one: 3 attempts, within the limit
    shutil.rmtree(drive / failed)
    (drive / failed).mkdir()
    put_trial(drive, "r3", 2, "interrupted")
    put_trial(drive, "r3", 3, "interrupted")
    put_trial(drive, "r3", 4, "complete")
    path = drive / "sessions" / "20261210T000000Z.json"
    sess = json.loads(path.read_text())
    sess["run_ids"] = [r for r in sess["run_ids"] if r != failed] + [K.run_id("r3", a) for a in (2, 3, 4)]
    sess["start_failed"] = [dict(name=failed, found_at="2026-12-10T05:00:00Z", files=[])]
    path.write_text(json.dumps(sess))
    table, payload, curves = CHK.verdict_payload(drive)
    assert payload["result"]["verdict"] == CHK.exp03().PASS and payload["no_verdict_reasons"] == []
    assert payload["used"]["r3"] == K.run_id("r3", 4)
    assert payload["start_failed"] == [dict(name=failed, files_now=[], recorded=True, session_id="20261210T000000Z",
                                            found_at="2026-12-10T05:00:00Z", files_when_found=[])]
    [row] = [r for r in table if r["run_id"] == failed]
    assert row["status"] == "start_failed" and row["used"] == "no" and (row["role"], row["attempt"]) == ("r3", 1)
    assert "recorded in session 20261210T000000Z at 2026-12-10T05:00:00Z" in row["status_note"]
    paths = CHK.write_verdict(table, payload, curves, out)
    assert f"r3,1,{failed},,start_failed," in paths["runs"].read_text()
    sess.pop("start_failed")
    path.write_text(json.dumps(sess))
    _, payload, _ = CHK.verdict_payload(drive)
    assert payload["start_failed"][0]["recorded"] is False and payload["no_verdict_reasons"] == []


def test_curves_after_r1(mac, tmp_path):
    drive, _ = mac
    paths = CHK.curves(K.run_id("r1", 1), drive, tmp_path / "r1_check")
    assert all(p.exists() for p in paths)
    rows = (tmp_path / "r1_check" / f"{K.run_id('r1', 1)}_curves.csv").read_text().splitlines()
    assert sum(r.startswith(K.run_id("r1", 1)) for r in rows) == 38
    with pytest.raises(CHK.CheckError, match="not replaced"):
        CHK.curves(K.run_id("r1", 1), drive, tmp_path / "r1_check")


def test_the_memcheck_command_prints_the_conditions_but_no_val_loss(colab, capsys):
    rec = put_memcheck_ok(colab.drive, test_mode=True)
    assert CHK.main(["memcheck", "--run-id", rec["run_id"], "--drive", str(colab.drive)]) == 0
    out = capsys.readouterr().out
    assert "decision: 続ける" in out and "loss" not in out.lower()


def replace_trial(drive, role, attempt, status, **kw):
    shutil.rmtree(drive / K.run_id(role, attempt))
    return put_trial(drive, role, attempt, status, **kw)


@pytest.mark.parametrize("mutate,kind", [
    (lambda d: (shutil.rmtree(d / K.run_id("memcheck", 1)), put_memcheck_ok(d, used=39937)), "memcheck"),
    (lambda d: replace_trial(d, "r2", 1, "complete", software=dict(SOFTWARE, triton="3.5.0")), "versions"),
    (lambda d: replace_trial(d, "r3", 1, "complete", running=RUNNING.replace("13.0", "12.8")), "versions"),
    (lambda d: replace_trial(d, "r1", 1, "complete", value=3.2855), "r1_condition"),
    (lambda d: (d / "cost_decision.json").write_text(json.dumps(dict(estimate="95.5"))), "cost"),
    (lambda d: (replace_trial(d, "r2", 1, "oom"), put_trial(d, "r2", 2, "complete")), "status"),
    (lambda d: [replace_trial(d, "r3", 1, "interrupted")] + [put_trial(d, "r3", i, "interrupted") for i in (2, 3)],
     "attempts"),
    (lambda d: replace_trial(d, "r3", 1, "interrupted"), "incomplete"),
    (lambda d: shutil.rmtree(d / K.run_id("r3", 1)), "missing_folder"),
    (lambda d: (d / K.run_id("r2", 1) / "ledger.late_finish.json").write_text("{}"), "late_finish"),
    (lambda d: ((d / "stop_and_ask").mkdir(), (d / "stop_and_ask" / "x.json").write_text(json.dumps(
        dict(at="t", role="r2", kind="versions", reasons=["triton"])))), "stop_and_ask"),
    (lambda d: replace_trial(d, "r2", 1, "complete", commit="e" * 40), "commit"),
])
def test_each_reason_for_no_verdict(mac, mutate, kind):
    drive, _ = mac
    mutate(drive)
    _, payload, _ = CHK.verdict_payload(drive)
    assert payload["result"]["verdict"] == "判定なし"
    assert kind in [r["kind"] for r in payload["no_verdict_reasons"]], payload["no_verdict_reasons"]


def test_the_verdict_refuses_test_records(mac):
    drive, _ = mac
    rec = K.read_json(drive / K.run_id("r2", 1) / "ledger.json")
    (drive / K.run_id("r2", 1) / "ledger.json").write_text(K.json_text(dict(rec, test_mode=True)))
    with pytest.raises(CHK.CheckError, match="test records"):
        CHK.verdict_payload(drive)


def test_the_partial_curves_of_every_trial_are_drawn(mac):
    drive, out = mac
    put_trial(drive, "r3", 2, "interrupted", log=False, val_points=[[0, 10.8, 0.0], [125, 4.6, 12.0]])
    table, payload, curves = CHK.verdict_payload(drive)
    assert [(r["step"], r["val_loss"]) for r in curves if r["series"] == K.run_id("r3", 2)] == [(0, 10.8),
                                                                                                (125, 4.6)]
    assert any(r["run_id"] == K.run_id("r3", 2) and r["used"] == "no" for r in table)


# ----------------------------------------------------------------------------- W&B (spec sec. 10)

def test_upload_one_trial(colab, monkeypatch):
    monkeypatch.delenv("WANDB_DIR", raising=False)
    fake = FakeWandb()
    monkeypatch.setitem(sys.modules, "wandb", fake)
    rec = put_trial(colab.drive, "r1", 1, "complete", env=dict(values=dict(PATH="/bin", TORCH_X="1"),
                                                               other_names=["SOME_PRIVATE_THING"]),
                    env_probe=dict(gpu_name="NVIDIA A100-SXM4-40GB", **SOFTWARE), gpu_memory_used_max_mib=30000,
                    secret_like=SECRETS["SOME_PRIVATE_THING"])
    (colab.drive / rec["run_id"] / "gpu_memory.csv").write_text("x\n")
    path = colab.drive / rec["run_id"] / "ledger.json"
    assert UP.upload(path) == 0
    kw = fake.inits[0]
    assert (kw["entity"], kw["project"], kw["group"], kw["id"], kw["name"], kw["job_type"], kw["resume"]) == \
        ("hasegawa01-allegheny-college", "soap-cbs", "exp04-colab-todo1", rec["run_id"], rec["run_id"],
         "colab_repro", "allow")
    cfg = kw["config"]
    assert set(LED.REQUIRED_AT_START) <= set(cfg) and cfg["env"] == dict(PATH="/bin", TORCH_X="1")
    assert cfg["env_probe_torch"] == "2.14.0+cu130" and "secret_like" not in cfg
    for v in SECRETS.values():
        assert v not in json.dumps(cfg)
    assert len(fake.logged) == 38 and fake.logged[-1] == (3250, dict(val_loss=3.27927, train_time=325.0))
    assert fake.summary["status"] == "complete" and fake.summary["gpu_memory_used_max_mib"] == 30000
    assert len(fake.artifacts[0].files) == 2 and os.environ["WANDB_DIR"] == str(K.wandb_dir())
    assert K.read_json(path)["wandb_status"] == "ok"
    assert UP.upload(path) == 2 and len(fake.inits) == 1


def test_upload_waits_while_a_trial_runs(colab, monkeypatch):
    monkeypatch.setitem(sys.modules, "wandb", FakeWandb())
    rec = put_trial(colab.drive, "memcheck", 1, "memcheck_stopped")
    put_trial(colab.drive, "r1", 1, "running")
    assert UP.upload(colab.drive / rec["run_id"] / "ledger.json") == 2


# ----------------------------------------------------------------------------- notebook (spec sec. 11)

def test_the_notebook():
    nb = json.loads((EXP / "notebooks" / "todo1_colab.ipynb").read_text())
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    text = (EXP / "notebooks" / "todo1_colab.ipynb").read_text()
    assert "%env" not in text and not re.search(r"import\s+torch|from\s+torch", "\n".join(code))
    for cell in code:
        for line in cell.splitlines():
            if line.startswith("!"):
                assert not re.search(r"&&|;|\||(^|\s)cd\s", line), line
                assert line.startswith("!python -u /content/optim-cbs/") or line.startswith("!python -m pip install")
    assert "clone -c" not in text and "--config" not in text
    assert not re.search(r"ghp_|github_pat_|hf_[A-Za-z0-9]{20}|[0-9a-f]{40}", text)
    assert "GITHUB_TOKEN_OPTIMCBS" in text and "WANDB_API_KEY" in text and "del token" in text
    starts = [c for c in code if "todo1_run.py start" in c]
    assert [re.search(r"--role (\S+)", c)[1] for c in starts] == ["memcheck", "r1", "r2", "r3"]
    assert any("end --units {UNITS_NOW} --session {OLD_SESSION} --from-other-runtime" in c for c in code)
