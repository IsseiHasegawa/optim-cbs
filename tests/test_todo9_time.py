"""Spec 11-3a sec. 8 (exp03 stream M, the 1/2x setting dang_interp and the time job): the table's new row, the copy
built with it, the step times (5.1) on made-up consoles in the copy's own line formats, the probe's seconds (5.2) on
made-up cbs_events.jsonl, the time table and I_10 (5.3), the time job's ledger (and that the stage-0 tools never read
it), the W&B upload with W&B replaced, the job and submit scripts (DRY_RUN; whole jobs with stand-ins for torchrun,
squeue, sacct, sbatch, nvidia-smi and python, a cut console line and USR1), and the files that may change. CPU only,
no GPU, no network, no W&B. Revision 1 (its items 1-7) is tested by the tests whose names say rev1.

Marker values: every value put into a closed record (cbs_probe.jsonl) carries the digits MARK, and no output may hold
them."""
import hashlib
import json
import math
import os
import shlex
import shutil
import signal
import statistics
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parent.parent
EXP = REPO / "experiments" / "exp03_track3_baseline"
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_sweep37 as T37  # noqa: E402
import test_todo9_s0 as T9  # noqa: E402
import track3_cbs_probe as P  # noqa: E402
import track3_ledger as L  # noqa: E402
import track3_muonh_blind_check as BC  # noqa: E402
import track3_muonh_hparams as HP  # noqa: E402
import track3_muonh_ledger as ML  # noqa: E402
import track3_muonh_s0_verdict as V  # noqa: E402
import track3_muonh_time as TM  # noqa: E402
import track3_muonh_time_ledger as TL  # noqa: E402
import track3_sweep37_cbs as C  # noqa: E402
import track3_sweep_common as S  # noqa: E402
import track3_sweep_ledger as SL  # noqa: E402
import upload_track3_muonh_wandb as UP  # noqa: E402

B1, K = 524288, 240
HALF = 262144
MARK = T9.MARK
BASE = "29361ea"
PROBE = list(TL.PROBE_STEPS)
# the probe's seconds of stage 0's run 1 (the first with the compile), in milliseconds
PROBE_MS = [87476, 57057, 57474, 58100, 62004, 57200]
INTERP_ROW = (0.0127279, 0.95, 0.424264, 0.00441942, 0.0141421, 0.831821, 0.98738, 1e-10, 0.0, 0.4, 1.0, 6500, None,
              None)


def no_mark(*texts):
    return all(MARK not in t for t in texts)


# ----------------------------------------------------------------------------- 1. the table (sec. 2)

def test_1_the_rows_of_spec_11_1_are_unchanged():
    assert {(s, b): tuple(r) for s, rows in HP.TABLE.items() for b, r in rows.items()} == T37.EXPECTED
    assert list(HP.TABLE) == ["dang", "rec37"] and 262144 not in HP.TABLE["dang"]
    for (s, b), row in T37.EXPECTED.items():
        assert tuple(HP.hparams(s, b)) == row


def test_1_the_dang_interp_row():
    row = HP.hparams("dang_interp", HALF)
    assert tuple(row) == INTERP_ROW and row is HP.INTERP["dang_interp"][HALF]
    assert row.ref_val_loss is None and row.ref_val_loss_alt is None
    assert type(row.ref_steps) is int and row.ref_steps == -(-1_703_936_000 // HALF)
    assert all(type(v) is float for k, v in row._asdict().items() if k not in ("ref_steps", "ref_val_loss",
                                                                                 "ref_val_loss_alt"))
    assert list(HP.INTERP) == ["dang_interp"] and list(HP.INTERP["dang_interp"]) == [HALF]
    assert not set(HP.TABLE) & set(HP.INTERP)  # no setting in both
    for s, b in [("dang_interp", B1), ("dang", HALF), ("dang_interp", None), ("DANG_INTERP", HALF)]:
        with pytest.raises(SystemExit, match="not in the table"):
            HP.hparams(s, b)
    with pytest.raises(SystemExit, match=r"\(dang, rec37, dang_interp\)"):
        HP.hparams("muon", HALF)


def test_1_the_digits_are_the_closed_forms():
    row = HP.hparams("dang_interp", HALF)
    one, quarter = HP.TABLE["dang"][B1], HP.TABLE["dang"][131072]
    closed = dict(muon_lr=0.018 * math.sqrt(1 / 2), adam_lr_embed=0.6 * math.sqrt(1 / 2),
                  adam_lr_head=0.00625 * math.sqrt(1 / 2), adam_lr_scalar=0.02 * math.sqrt(1 / 2),
                  adam_beta1=1 - 0.2 * 2 ** (-1 / 4), adam_beta2=1 - math.sqrt(0.025 * (1 - 0.95 ** (1 / 4)) / 2))
    for k, v in closed.items():
        assert abs(getattr(row, k) - v) <= 5e-6 * v, k
    # decision 15: the log midpoint of 1/4x and 1x (of 1 - beta for the betas), within the digits shown
    for k in ("muon_lr", "adam_lr_embed", "adam_lr_head", "adam_lr_scalar"):
        assert abs(getattr(row, k) - math.sqrt(getattr(one, k) * getattr(quarter, k))) <= 5e-6 * getattr(row, k), k
    for k in ("adam_beta1", "adam_beta2"):
        mid = 1 - math.sqrt((1 - getattr(one, k)) * (1 - getattr(quarter, k)))
        assert abs(getattr(row, k) - mid) <= 5e-6, k
    assert (row.muon_mu, row.adam_eps, row.adam_wd, row.aux_cooldown_frac, row.matrix_cooldown_frac) == (
        one.muon_mu, one.adam_eps, one.adam_wd, one.aux_cooldown_frac, one.matrix_cooldown_frac)


# ----------------------------------------------------------------------------- 2. the copy with the dang_interp row

def test_2_the_copy_builds_the_dang_interp_row():
    row = HP.hparams("dang_interp", HALF)
    adam, muonh = T37.build(T37.COPY, T37.Tiny(), row)
    assert [g["lr"] for g in adam.param_groups] == [row.adam_lr_embed, row.adam_lr_head, row.adam_lr_scalar]
    for g in adam.param_groups:
        assert (g["betas"], g["eps"], g["weight_decay"], g["cooldown_frac"], g["fused"]) == (
            (row.adam_beta1, row.adam_beta2), row.adam_eps, row.adam_wd, row.aux_cooldown_frac, True)
    assert [(g["lr"], g["mu"], g["cooldown_frac"]) for g in muonh.param_groups] == [
        (row.muon_lr, row.muon_mu, row.matrix_cooldown_frac)]
    set_hparams = T37.set_hparams_of(T37.COPY, [adam, muonh], K)
    for step in range(K):
        set_hparams(step)
        for g in adam.param_groups + muonh.param_groups:
            progress = step / K
            eta = 1.0 if progress < 1 - g["cooldown_frac"] else (1 - progress) / g["cooldown_frac"]
            assert g["lr"] == g["initial_lr"] * eta
    # the probe's LR multipliers at the time job's steps are at least 0.1 (sec. 4)
    assert all(0.1 <= C.lr_mult(s, K, row.matrix_cooldown_frac) for s in PROBE)
    assert [round(C.lr_mult(s, K, 1.0), 3) for s in (PROBE[0], PROBE[-1])] == [0.875, 0.146]


def test_2_the_copys_hparams_json_holds_the_row(tmp_path):
    """hparams.json as the copy's rank-0 block writes it, with hp from hparams() (the copy's own call)."""
    row = HP.hparams("dang_interp", HALF)
    optimizers = T37.build(T37.COPY, T37.Tiny(), row)
    lines = []
    ccfg = C.Config("dang_interp", "off", "off", "off", (), "keep")
    ns = dict(dist=T37.FAKE_DIST, cfg=SimpleNamespace(batch_tokens=HALF, out=str(tmp_path)), ccfg=ccfg, hp=row,
              track3_muonh_hparams=HP, sweep=S, cbs=C, optimizers=optimizers, os=os, json=json, print0=lines.append)
    exec(T37.between(T37.COPY, "    if dist.get_rank() == 0:\n        groups", "    save_steps = sweep.save_steps"), ns)
    used = json.loads((tmp_path / "hparams.json").read_text())
    assert used["setting"] == "dang_interp" and used["batch_tokens"] == HALF and used["row"] == row._asdict()
    assert used["row"]["ref_val_loss"] is None
    assert used["table_sha256"] == S.sha256_file(REPO / "scripts" / "track3_muonh_hparams.py")
    assert C.load_config({"MUONH_SETTING": "dang_interp"}).setting == "dang_interp"


# ----------------------------------------------------------------------------- 3. the step times (sec. 5.1)

def train_line(step, train_steps, approx_training_time):
    """The copy's per-step console line (its lines 460-461)."""
    return (f"step:{step+1}/{train_steps} train_time:{approx_training_time:.3f}s"
            + f" step_avg:{1000*approx_training_time/(step + 1):.2f}ms")


def eval_line(step, train_steps, val_loss, training_time, step_avg):
    """The copy's eval line (its lines 418-419)."""
    return (f"step:{step}/{train_steps} val_loss:{val_loss:.5f} train_time:{training_time:.3f}s"
            + f" step_avg:{1000*step_avg:.2f}ms")


def probe_line(step, m, status, seconds):
    """The hooks' probe line (track3_sweep37_cbs.py line 397, through _say)."""
    return f"muonh_cbs: probe step {step} m {m} block {m - 1} {status} {seconds:.3f}s"


def test_3_the_console_formats_are_the_copys():
    copy, hooks = T37.COPY.read_text(), (REPO / "scripts" / "track3_sweep37_cbs.py").read_text()
    assert ('print0(f"step:{step+1}/{train_steps} train_time:{approx_training_time:.3f}s"\n'
            '               + f" step_avg:{1000*approx_training_time/(step + 1):.2f}ms", console=True, log=False)'
            in copy)
    assert ('print0(f"step:{step}/{train_steps} val_loss:{val_loss:.5f} train_time:{training_time:.3f}s"\n'
            '                   + f" step_avg:{1000*step_avg:.2f}ms", console=True)' in copy)
    assert 'self._say(f"probe step {step} m {m} block {m - 1} {row[\'status\']} {row[\'seconds\']:.3f}s")' in hooks
    assert 'self.print0(f"muonh_cbs: {text}", console=True)' in hooks


def console(K=K, probe=(), dt_ms=1108, compile_ms=40000, probe_ms=PROBE_MS, after_ms=50, eval_gap_ms=2,
            jitter=None, extra=True):
    """The console of a run of the copy, in its own formats: (lines, the clock T_n in ms). dt_ms per update, compile_ms
    in the first, a probe before update s + 1, after_ms more in the update after it; jitter(n) adds ms to update n.
    The clock is kept in whole ms, so every T_n is printed exactly."""
    lines = ["logs/0f0f.txt"]
    if extra:
        lines.append(f"muonh_cbs: points: probe {len(probe)}, train 0, ns 0; reserved shards 95..102, 83 blocks")
    lines.append(eval_line(0, K, 10.825, 0.0, float("nan")))
    ms, T = 0, {}
    for s in range(K):
        if s in probe:
            m = probe.index(s) + 1
            ms += probe_ms[m - 1]
            lines.append(probe_line(s, m, "ok" if m < 6 else "no_estimate", probe_ms[m - 1] / 1000))
        ms += compile_ms if s == 0 else dt_ms + (after_ms if s - 1 in probe else 0) + (jitter(s + 1) if jitter else 0)
        T[s + 1] = ms
        lines.append(train_line(s, K, ms / 1000))
        if extra and s == 100:
            lines.append("W1029 10:00:00.000 123 torch/_inductor/utils.py:1] a warning on stderr")
    lines.append(eval_line(K, K, 4.5, (ms + eval_gap_ms) / 1000, (ms + eval_gap_ms) / 1000 / K))
    if extra:
        lines += ["sweep: wrote /x/sweep", "muonh_cbs: wrote /x/sweep"]
    return lines, T


def steps_of(lines, K=K, probe=(), warmup=10):
    return TM.steps_table("\n".join(lines) + "\n", K, list(probe), warmup)


@pytest.mark.parametrize("probe", [PROBE, []])
def test_3_the_differences_kept_and_left_out(probe):
    lines, T = console(probe=probe, jitter=lambda n: n % 7)
    res = steps_of(lines, probe=probe)
    assert res["exit"] == 0 and res["reasons"] == []
    left = set(range(2, 11)) | {n for s in probe for n in (s + 1, s + 2)}
    kept = [n for n in range(2, K + 1) if n not in left]
    assert len(kept) == res["n_used"] == (218 if probe else 230) and res["usable"]
    assert res["excluded"]["warmup"] == list(range(2, 11))
    assert res["excluded"]["probe"] == sorted(n for s in probe for n in (s + 1, s + 2))
    d = [(T[n] - T[n - 1]) / 1000 for n in kept]
    assert res["t"] == pytest.approx(statistics.median(d), abs=1e-12)
    for q in (90, 99):
        assert res["quantiles"][str(q)] == pytest.approx(statistics.quantiles(d, n=100, method="inclusive")[q - 1],
                                                         abs=1e-12)
    assert res["max"] == pytest.approx(max(d), abs=1e-12)
    assert res["T_warmup"] == T[10] / 1000 and res["T_1"] == 40.0
    assert [p["step"] for p in res["probes"]] == list(probe)


def test_3_t_mean_uses_every_probe_and_the_eval_clock_at_K():
    lines, T = console(probe=PROBE, eval_gap_ms=2)
    res = steps_of(lines, probe=PROBE)
    T_eval = (T[K] + 2) / 1000
    assert res["T_K_eval"] == T_eval and res["T_K"] == T[K] / 1000
    want = (T_eval - T[10] / 1000 - sum(PROBE_MS) / 1000) / (K - 10)  # the first probe and the no_estimate one too
    assert res["t_mean"] == pytest.approx(want, abs=1e-12) and res["probe_seconds_sum"] == sum(PROBE_MS) / 1000
    assert res["t"] == 1.108 and abs(res["rel_diff"]) < 0.002 and not res["rel_diff_flag"]
    # 5 % more of the clock at K than the differences explain: marked, t unchanged
    lines, _ = console(probe=PROBE, eval_gap_ms=int(0.06 * 1108 * (K - 10)))
    res = steps_of(lines, probe=PROBE)
    assert res["exit"] == 0 and res["t"] == 1.108 and res["rel_diff"] > 0.05 and res["rel_diff_flag"]


def test_3_fewer_than_200_differences_are_not_usable():
    lines, _ = console(K=120, probe=[30, 65, 100])
    res = steps_of(lines, K=120, probe=[30, 65, 100])
    assert res["exit"] == 0 and res["n_used"] == 104 and not res["usable"]


def cut(lines, n):
    """The line of update n split in two, as an interleaved write would leave it."""
    i = next(i for i, x in enumerate(lines) if x.startswith(f"step:{n}/") and "val_loss" not in x)
    return lines[:i] + [lines[i][:20], lines[i][20:]] + lines[i + 1:]


def test_3_the_form_errors_are_exit_2():
    lines, _ = console(probe=PROBE)
    good = steps_of(lines, probe=PROBE)
    assert good["exit"] == 0
    missing = [x for x in lines if not x.startswith("step:157/")]
    res = steps_of(missing, probe=PROBE)
    assert res["exit"] == 2 and res["reasons"] == ["1 step lines missing, n = [157]"]
    res = steps_of(cut(lines, 157), probe=PROBE)
    assert res["exit"] == 2 and any("another form" in r for r in res["reasons"]) and any(
        "n = [157]" in r for r in res["reasons"])
    twice = lines + [next(x for x in lines if x.startswith("step:50/"))]
    assert steps_of(twice, probe=PROBE)["exit"] == 2
    mid = lines + [eval_line(120, K, 5.0, 130.0, 1.0)]
    res = steps_of(mid, probe=PROBE)
    assert res["exit"] == 2 and res["reasons"] == [f"eval lines at steps [0, 120, {K}], exactly 0 and {K} expected "
                                                   "(spec 11-3a sec. 5.1)"]
    no_end = [x for x in lines if not x.startswith(f"step:{K}/{K} val_loss")]
    assert steps_of(no_end, probe=PROBE)["exit"] == 2
    no_probe = [x for x in lines if not x.startswith("muonh_cbs: probe step 100 ")]
    res = steps_of(no_probe, probe=PROBE)
    assert res["exit"] == 2 and res["reasons"] == [f"probe lines at steps {[s for s in PROBE if s != 100]}, {PROBE} "
                                                   "expected"]
    assert steps_of(lines, probe=[])["exit"] == 2  # probe lines in a run said to have none
    other_k = lines + [train_line(5, 3250, 9.0)]
    assert steps_of(other_k, probe=PROBE)["exit"] == 2
    with pytest.raises(TM.FormError):
        steps_of(lines, probe=PROBE, warmup=K)


def glued(lines, n, text):
    """Another writer's text between the line of update n and its newline (revision 1 item 1)."""
    i = next(i for i, x in enumerate(lines) if x.startswith(f"step:{n}/") and "val_loss" not in x)
    return lines[:i] + [lines[i] + text, ""] + lines[i + 1:]


@pytest.mark.parametrize("text", ["W1029 10:00:00.000 123 torch/_inductor/utils.py:1] a warning on stderr",
                                  "[rank0]: x"])
def test_3_rev1_a_line_with_another_text_at_its_end_is_exit_2(text):
    lines, _ = console(probe=PROBE)
    res = steps_of(glued(lines, 150, text), probe=PROBE)
    assert res["exit"] == 2 and "1 step lines missing, n = [150]" in res["reasons"]
    assert any("another form" in r for r in res["reasons"])


def test_3_other_lines_do_not_matter():
    lines, _ = console(probe=PROBE, extra=False)
    plain = steps_of(lines, probe=PROBE)
    noisy, _ = console(probe=PROBE, extra=True)
    assert len(noisy) > len(lines) and steps_of(noisy, probe=PROBE) == plain


def test_3_the_command_line(tmp_path, capsys):
    lines, _ = console(probe=PROBE)
    (tmp_path / "console.txt").write_text("\n".join(lines) + "\n")
    out = tmp_path / "steps.json"
    args = ["steps", str(tmp_path / "console.txt"), "--K", str(K), "--warmup", "10", "--probe-steps",
            ",".join(map(str, PROBE)), "--out", str(out)]
    assert TM.main(args) == 0
    assert json.loads(out.read_text())["t"] == 1.108 and "steps exit 0: t 1.1080s from 218" in capsys.readouterr().out
    assert TM.main(args) == 2  # never replaced
    (tmp_path / "bad.txt").write_text("\n".join(cut(lines, 3)) + "\n")
    out2 = tmp_path / "steps2.json"
    assert TM.main(["steps", str(tmp_path / "bad.txt"), "--K", str(K), "--warmup", "10", "--out", str(out2)]) == 2
    assert json.loads(out2.read_text())["exit"] == 2


# ----------------------------------------------------------------------------- 4. the probe's seconds (sec. 5.2)

def probe_events(tmp, rows, median=57.4, closed=True):
    """A made-up SWEEP_OUT: cbs_events.jsonl (a radius row, other rows, the probe_step rows), cbs_summary.json, and a
    cbs_probe.jsonl with markers that cannot be read (mode 000)."""
    out = tmp / "sweep"
    out.mkdir(parents=True)
    events = [dict(kind="radius", step=0, w_frob=[1.0] * 72)]
    for r in rows:
        events += [r, dict(kind="train_batch", step=r.get("step"), seconds=9.0)]
    (out / "cbs_events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    (out / "cbs_summary.json").write_text(json.dumps(dict(finished=True, points={}, probe_seconds_median=median)))
    if closed:
        f = out / "cbs_probe.jsonl"
        f.write_text(json.dumps(dict(kind="cbs_probe", step=30, estimates=dict(N=float(f"1.{MARK}")))) + "\n")
        f.chmod(0)
    return out


def prow(step, seconds, status="ok", first=False, drop_first=False):
    row = dict(kind="probe_step", step=step, m=1, block=0, status=status, first_call=first, w_frob=[1.0] * 72,
               seconds=seconds)
    if drop_first:
        del row["first_call"]
    return row


def test_4_c_is_the_median_of_the_rows_kept(tmp_path, monkeypatch):
    opened = []
    real_open = open

    def spy(file, *a, **kw):
        opened.append(Path(file).name if isinstance(file, (str, os.PathLike)) else file)
        return real_open(file, *a, **kw)
    monkeypatch.setattr("builtins.open", spy)
    monkeypatch.setattr("io.open", spy)  # pathlib opens through io.open
    rows = [prow(30, 87.476, first=True), prow(65, 57.057), prow(100, 57.474), prow(135, 99.0, status="invalid"),
            prow(170, 98.0, status="error"), prow(205, 58.1, status="no_estimate"), prow(206, 97.0, drop_first=True),
            prow(207, 96.0, first=None)]
    out = probe_events(tmp_path, rows)
    opened.clear()  # the files made above
    res = TM.probe_seconds(out)
    assert opened == ["cbs_events.jsonl", "cbs_summary.json"]
    assert res["exit"] == 0 and res["decided"] and res["n_used"] == 3 and res["n_rows"] == 8
    assert res["c"] == statistics.median([57.057, 57.474, 58.1]) and res["summary_probe_seconds_median"] == 57.4
    assert [r["used"] for r in res["rows"]] == [False, True, True, False, False, True, False, False]
    assert "cbs_probe.jsonl" not in opened and no_mark(json.dumps(res))


def test_4_fewer_than_3_is_not_decided_and_the_form_errors(tmp_path, capsys):
    out = probe_events(tmp_path / "a", [prow(30, 87.0, first=True), prow(65, 57.0), prow(100, 58.0, status="invalid")])
    code = TM.main(["probe", str(out), "--out", str(tmp_path / "a.json")])
    res = json.loads((tmp_path / "a.json").read_text())
    assert code == 0 and res["c"] is None and not res["decided"] and res["n_used"] == 1
    assert "c not decided from 1 of 3 probes" in capsys.readouterr().out
    out = probe_events(tmp_path / "b", [prow(30, 87.0), prow(30, 57.0)])
    assert TM.main(["probe", str(out), "--out", str(tmp_path / "b.json")]) == 2
    out = probe_events(tmp_path / "c", [dict(kind="probe_step", step=30, status="ok")])
    assert TM.main(["probe", str(out), "--out", str(tmp_path / "c.json")]) == 2
    out = probe_events(tmp_path / "d", [prow(30, 57.0)])
    (out / "cbs_events.jsonl").write_text('{"kind": "probe_step", "seconds": 1.' + MARK + "\n")
    assert TM.main(["probe", str(out), "--out", str(tmp_path / "d.json")]) == 2
    assert no_mark((tmp_path / "d.json").read_text())
    out = probe_events(tmp_path / "e", [prow(30, 57.0)])
    (out / "cbs_summary.json").unlink()
    assert TM.main(["probe", str(out), "--out", str(tmp_path / "e.json")]) == 2
    assert json.loads((tmp_path / "e.json").read_text())["reasons"] == ["cbs_summary.json is missing"]


# ----------------------------------------------------------------------------- 5. the table (sec. 5.3)

T_MS = {131072: 290, 262144: 540, 524288: 1108, 1048576: 2130, 2097152: 4430}  # sec. 1's expectation, in ms


def made_run(root, B, job, t_ms=None, probe_rows=None):
    """A run directory of the time job with steps.json and probe_seconds.json made by sec. 5.1 and 5.2 themselves,
    gpu_memory.csv, gpu_clock.csv and sweep/summary.json."""
    run = root / f"exp03-todo9-time_j{job}" / TL.run_id(B, job)
    run.mkdir(parents=True)
    probe = PROBE if B in TL.PROBE_BATCHES else []
    lines, _ = console(probe=probe, dt_ms=t_ms or T_MS[B])
    TM.write_new(run / TM.STEPS_FILE, steps_of(lines, probe=probe))
    if probe:
        rows = probe_rows or [prow(s, ms / 1000, first=i == 0) for i, (s, ms) in enumerate(zip(PROBE, PROBE_MS))]
        sweep = probe_events(run, rows, closed=False)
        TM.write_new(run / TM.PROBE_FILE, TM.probe_seconds(sweep))
    (run / "sweep").mkdir(exist_ok=True)
    (run / "sweep" / "summary.json").write_text(json.dumps(dict(hostname="w002")))
    (run / "gpu_memory.csv").write_text("t, 1024, 81559, 0\nt, 40123, 81559, 97\n")
    (run / "gpu_clock.csv").write_text("t, 1980, 45, 310.25\nt, 1755, 61, [N/A]\nt, 1830, 58, 650.5\n")
    return run


def five_runs(root, job="77", per_batch=None):
    return [made_run(root, B, job, **(per_batch or {}).get(B, {})) for B in TL.ORDER]


def test_5_the_table_and_i_10(tmp_path, capsys):
    runs = five_runs(tmp_path)
    res = TM.time_table(runs)
    rows = {r["batch_tokens"]: r for r in res["runs"]}
    assert [r["batch_tokens"] for r in res["runs"]] == sorted(TL.ORDER)
    c = statistics.median(ms / 1000 for ms in PROBE_MS[1:])
    for B, r in rows.items():
        assert r["t"] == T_MS[B] / 1000 and r["r_tokens_per_s"] == B / r["t"] and r["n_used"] in (218, 230)
        assert r["c"] == (c if B in TL.PROBE_BATCHES else None) and r["hostname"] == "w002"
        assert r["gpu_memory_used_max_mib"] == 40123 and r["T_warmup"] == (40000 + 9 * T_MS[B]) / 1000
        assert r["gpu_clock"]["sm_mhz"] == dict(min=1755.0, median=1830.0, max=1980.0)
        assert r["gpu_clock"]["power_w"] == dict(min=310.25, median=480.375, max=650.5)
        assert r["gpu_clock"]["unread"] == 1
    cost = {B: (rows[B]["c"], rows[B]["r_tokens_per_s"]) for B in TL.PROBE_BATCHES}
    assert res["interval_10"] == P.choose_interval(cost, 5_439_488_000, lambda x: 1.0, 0)["interval_10"]
    worst = max(cost, key=lambda B: cost[B][0] * cost[B][1])
    over = cost[worst][0] * cost[worst][1]
    assert res["worst_batch"] == worst and res["overhead_at_interval_10"] == over / res["interval_10"]
    unit = P.EVAL_INTERVAL_TOKENS
    assert res["interval_10"] % unit == 0 and over / res["interval_10"] <= 0.10 < over / (res["interval_10"] - unit)
    assert not {"interval", "rule", "n_points", "overhead"} & set(res) and res["usable"]
    assert ML.closed_keys(res) == [] and res["hostnames"] == ["w002"]
    out = tmp_path / "time_table.json"
    assert TM.main(["table", "--runs", *map(str, runs), "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert f"time table {out} sha256 {hashlib.sha256(out.read_bytes()).hexdigest()}: I_10 {res['interval_10']}" in text


def test_5_no_i_10_without_every_c(tmp_path):
    rows = [prow(s, 57.0, status="invalid" if s > 30 else "ok", first=s == 30) for s in PROBE]
    runs = five_runs(tmp_path, per_batch={131072: dict(probe_rows=rows)})
    res = TM.time_table(runs)
    assert res["interval_10"] is None and res["overhead_at_interval_10"] is None and res["worst_batch"] is None
    assert res["interval_10_note"] == "B 131072: c not decided" and not res["usable"]
    assert res["conditions"]["c_decided"] == {"131072": False, "524288": True, "2097152": True}


def test_5_the_inputs_must_be_one_jobs_five(tmp_path, capsys):
    runs = five_runs(tmp_path / "a")
    for bad, msg in ((runs[:4], "the five of"), (runs + [runs[0]], "the five of"),
                     (runs[:4] + [made_run(tmp_path / "b", 1048576, "78")], "one job expected"),
                     ([tmp_path / "a"] + runs[1:], "not a run directory")):
        with pytest.raises(TM.FormError, match=msg):
            TM.time_table(bad)
    (runs[2] / TM.STEPS_FILE).unlink()
    out = tmp_path / "t.json"
    assert TM.main(["table", "--runs", *map(str, runs), "--out", str(out)]) == 2 and not out.exists()
    assert "steps.json is missing or not exit 0" in capsys.readouterr().err


# ----------------------------------------------------------------------------- 6. the ledger (sec. 6)

@pytest.fixture
def project(tmp_path, monkeypatch):
    """$PROJECT as test_todo9_s0's: 103 shard headers, the manifest, an empty ledger directory; W&B tags noted."""
    root = tmp_path / "project"
    data = root / "data" / "track3" / "fineweb10B"
    data.mkdir(parents=True)
    for k, n in enumerate(T37.REAL_COUNTS, 1):
        (data / f"fineweb_train_{k:06d}.bin").write_bytes(T9.header(n))
    manifest = root / "data" / "track3" / "manifest_103.json"
    manifest.write_text('{"files": []}\n')
    ledger = root / "ledger" / "runs"
    ledger.mkdir(parents=True)
    tags = []
    monkeypatch.setattr(SL, "add_wandb_tag", lambda ids, **kw: tags.extend(ids) or [])
    return SimpleNamespace(root=root, data=data, manifest=manifest, ledger=ledger, tags=tags)


def time_dir(p, B, job):
    rid = TL.run_id(B, job)
    work = p.root / "runs" / "exp03" / f"exp03-todo9-time_j{job}"
    run = work / rid
    (run / "data").mkdir(parents=True, exist_ok=True)
    if not (run / "data" / "fineweb10B").exists():
        (run / "data" / "fineweb10B").symlink_to(p.data)
    (work / "pip_freeze.txt").write_text("torch==2.14.0\n")
    return run, work / "pip_freeze.txt"


def time_env(B, run):
    return dict(TL.env_of(B), TORCHINDUCTOR_CACHE_DIR=str(run / "inductor_cache"),
                TRITON_CACHE_DIR=str(run / "triton_cache"))


def start_time(p, B, job, env=None, run=None, **kw):
    made, pip = time_dir(p, B, job)
    run = run or made
    rec = TL.start_record(p.ledger, B, job, "c0ffee", "NVIDIA H100 80GB HBM3", kw.pop("cap_h", TL.CAP_H), p.manifest,
                          {"torch": "2.14.0+cu130"}, pip, run, "node1",
                          env=env if env is not None else time_env(B, run), **kw)
    return TL.start(p.ledger, rec), rec


def write_outputs(rec, final=4.5, last=K, cut_at=None):
    """What a run of the copy writes in the time job: its Track 3 log, the console, metrics.jsonl (eval and lr),
    summary.json, hparams.json and the hooks' files (cbs_probe.jsonl with markers after a probe run)."""
    run, out, B = Path(rec["work_dir"]), Path(rec["sweep_out"]), rec["batch_tokens"]
    probe = PROBE if B in TL.PROBE_BATCHES else []
    evals = [0, K] if last == K else [0]
    T9.write_log(run, rec["code_file"], evals, total=K, final=final)
    lines, _ = console(probe=probe, dt_ms=round(1108 * B / B1))
    if last != K:
        lines = lines[:lines.index(next(x for x in lines if x.startswith(f"step:{last + 1}/")))]
    (run / "console.txt").write_text("\n".join(cut(lines, cut_at) if cut_at else lines) + "\n")
    out.mkdir(parents=True, exist_ok=True)
    rows = [dict(kind="eval", step=s, tokens=s * B, val_loss=final if s == K else 10.8, train_time_s=s / 10)
            for s in evals]
    rows += [dict(kind="lr", step=s, lr=[[0.6, 0.00625, 0.02], [0.018]]) for s in range(last)]
    (out / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (out / "summary.json").write_text(json.dumps(dict(
        finished=last == K, final_val_loss=final if last == K else None, group_names=[
            ["adamw_g0", "adamw_g1", "adamw_g2"], ["muonh_g0"]], batch_tokens=B, hostname="w002",
        shard_plan=dict(consumed_tokens=K * B, discarded_tokens=1000))))
    (out / "hparams.json").write_text(json.dumps(dict(
        setting=rec["setting"], batch_tokens=B, row=HP.hparams(rec["setting"], B)._asdict(), groups={},
        muonh_config=rec["muonh_config"], table_sha256="t", cbs_sha256="c")))
    events = [dict(kind="radius", step=0, w_frob=[1.0] * 72)]
    events += [prow(s, ms / 1000, first=i == 0) for i, (s, ms) in enumerate(zip(probe, PROBE_MS))]
    (out / "cbs_events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    (out / "cbs_summary.json").write_text(json.dumps(dict(
        finished=True, points={"probe": [[s, m] for m, s in enumerate(probe, 1)]} if probe else {},
        probe_seconds_median=57.474 if probe else None, errors=[])))
    if probe:
        (out / "cbs_probe.jsonl").write_text("".join(json.dumps(dict(
            kind="cbs_probe", step=s, tokens=s * B, m=m, block=dict(index=m - 1), status="ok", reason=None,
            lr_mult=1 - s / K, estimates=dict(N=float(f"1.{MARK}{m}")), seconds=dict(total=57.0),
            first_call=m == 1)) + "\n" for m, s in enumerate(probe, 1)))
    (run / "gpu_memory.csv").write_text("t, 1024, 81559, 0\nt, 40123, 81559, 97\n")
    (run / "gpu_clock.csv").write_text("t, 1980, 45, 310.25\n")


def after_run(p, rec, capsys=None):
    """finish, blind_check, close, 5.1, 5.2 and record, as the job does them after a run."""
    run, rid = Path(rec["work_dir"]), rec["run_id"]
    _, status = TL.finish(p.ledger, rid, torchrun_exit=0)
    bcode = BC.main([str(run / "sweep"), "--out", str(run / "blind_check.json")])
    TL.close(p.ledger, rid)
    probe = rec["batch_tokens"] in TL.PROBE_BATCHES
    scode = TM.main(["steps", str(run / "console.txt"), "--K", str(K), "--warmup", "10", "--out",
                     str(run / TM.STEPS_FILE)] + (["--probe-steps", ",".join(map(str, PROBE))] if probe else []))
    fields = dict(blind_exit=bcode, blind_path=str(run / "blind_check.json"), steps_exit=scode,
                  steps_path=str(run / TM.STEPS_FILE))
    if probe:
        fields.update(probe_seconds_exit=TM.main(["probe", str(run / "sweep"), "--out", str(run / TM.PROBE_FILE)]),
                      probe_seconds_path=str(run / TM.PROBE_FILE))
    TL.record(p.ledger, rid, **fields)
    if capsys is not None:
        capsys.readouterr()
    return status


def whole_job(p, job, table=True, upto=None, retry_of=None):
    """The five runs of a job, one after the other, as the job runs them, and (table) the table recorded."""
    recs = []
    for B in TL.ORDER[:upto]:
        _, rec = start_time(p, B, job, retry_of=retry_of)
        write_outputs(rec)
        assert after_run(p, rec) == "complete"
        recs.append(rec)
    if table and upto is None:
        work = Path(recs[0]["work_dir"]).parent
        assert TM.main(["table", "--runs", *(r["work_dir"] for r in recs), "--out", str(work / TM.TABLE_FILE)]) == 0
        for r in recs:
            TL.record(p.ledger, r["run_id"], time_table_path=str(work / TM.TABLE_FILE), tree_clean_at_end=True,
                      other_jobs=[])
    return recs


def test_6_run_ids_and_the_stage_0_tools(project):
    rids = [TL.run_id(B, "49999999") for B in TL.ORDER]
    assert rids[0] == "exp03-step5-muonh-time_timing_B524288_K240_j49999999" and max(map(len, rids)) == 53 <= 64
    for rid in rids:
        assert TL.RUN_ID.match(rid) and not ML.RUN_ID.match(rid)
        assert not Path(f"{rid}.json").match(f"{ML.GROUP_S0}_*.json")
        assert Path(f"{rid}.json").match(f"{TL.GROUP}_*.json")
    for bad in (65536, "524288", 4194304):
        with pytest.raises(L.LedgerError):
            TL.run_id(bad, "1")
    T9.start_run(project, "dang", "60")  # a stage-0 ledger in the same directory
    ML.finish(project.ledger, ML.run_id("dang", "60"), by_hand=True)
    s0 = ML.load_all(project.ledger)
    whole_job(project, "61")
    assert len(TL.load_all(project.ledger)) == 5 and ML.load_all(project.ledger) == s0
    assert ML.latest(project.ledger, "dang")["run_id"] == ML.run_id("dang", "60")
    assert all(ML.latest(project.ledger, r) is None for r in ML.ROLES if r != "dang")
    ver = V.verdicts(project.ledger)
    assert ver["ledgers"] == dict(dang=ML.run_id("dang", "60"), rec37=None, **{"det-orig": None, "det-copy": None},
                                  recheck=None)
    for name in ("finish", "record", "close", "add_note"):
        with pytest.raises(L.LedgerError, match="not a stage-0 run_id"):
            getattr(ML, name)(project.ledger, TL.run_id(B1, "61"), *(["x"] if name == "add_note" else []))


def test_6_start_writes_the_fields(project):
    path, rec = start_time(project, B1, "70")
    got = L.read_ledger(path)
    assert got == json.loads(json.dumps(rec | dict(nonfinite_fields=[])))
    assert (got["role"], got["role_name"], got["wandb_group"], got["method"], got["stage"], got["todo"]) == (
        "step5_muonh_time", "timing", "exp03-step5-muonh-time", "muonh_dang_tuned", "time", "todo9")
    assert (got["horizon_ot"], got["seed_role"], got["seed"], got["train_steps"], got["planned_tokens"]) == (
        "sweep_K240", "repro", "torch_default", 240, 240 * B1)
    assert got["estimated_gpu_hours"] == round(88 * 60 / 3600 / 5, 3) and got["hard_gpu_hour_cap"] == 3
    assert (got["probe_out"], got["probe_steps"], got["probe_stop_step"]) == (None, None, None)
    assert got["muonh_config"] == dict(setting="dang", probe="steps", train_cbs="off", ns="off", cbs_steps=PROBE,
                                       determinism="keep")
    assert got["sweep_config"]["record"] is False and got["sweep_config"]["eval_tokens"] == K * B1
    assert got["code_sha256"] == ML.code_files() and set(got["recorded_sha256"]) == set(ML.RECORDED_FILES) | {
        "scripts/track3_muonh_time.py", "scripts/track3_muonh_time_ledger.py",
        "experiments/exp03_track3_baseline/todo9_time.sbatch", "experiments/exp03_track3_baseline/todo9_time_submit.sh"}
    assert got["hparams_row"] == HP.hparams("dang", B1)._asdict() and len(got["reserved_shards"]) == 8
    run = Path(got["work_dir"])
    assert (got["console_path"], got["stderr_path"]) == (str(run / "console.txt"), str(run / "stderr.txt"))
    missing = [k for k in ("run_id", "wandb_group", "role", "role_name", "status", "batch_tokens", "sweep_out",
                           "final_step", "final_val_loss", "final_val_loss_full", "discarded_tokens", "closed_sha256",
                           "probe_out", "track3_log_path", "pip_freeze_path", "blind_path") if k not in got]
    assert missing == []  # the fields the W&B upload reads


def test_6_start_refuses_what_is_not_sec_4(project):
    run, _ = time_dir(project, B1, "71")
    good = time_env(B1, run)
    for env, msg in ((dict(good, SWEEP_RECORD="1"), "runs with"), (dict(good, SWEEP_SAVE_STEPS="240"), "runs with"),
                     ({k: v for k, v in good.items() if k != "SWEEP_EVAL_TOKENS"}, "runs with"),
                     (dict(good, MUONH_SETTING="dang_interp"), "runs with"),
                     (dict(good, TRITON_CACHE_DIR="/tmp/x"), "TRITON_CACHE_DIR")):
        with pytest.raises(L.LedgerError, match=msg):
            start_time(project, B1, "71", env=env)
    half_run, _ = time_dir(project, HALF, "71")
    half = time_env(HALF, half_run)
    assert "MUONH_CBS_STEPS" not in half and half["MUONH_PROBE"] == "off" and half["MUONH_SETTING"] == "dang_interp"
    with pytest.raises(L.LedgerError, match="runs with"):
        start_time(project, HALF, "71", env=dict(half, MUONH_CBS_STEPS="30"))
    with pytest.raises(L.LedgerError, match="decision 23"):
        start_time(project, B1, "71", cap_h=2)
    with pytest.raises(L.LedgerError, match="normal mode"):
        start_time(project, B1, "71", cublas=":4096:8")
    with pytest.raises(L.LedgerError, match="the run directory is"):
        start_time(project, B1, "71", run=run.parent / "elsewhere")
    with pytest.raises(L.LedgerError, match=r"run 2 \(B 131072\) of job 71 starts after B \[524288\]"):
        start_time(project, 131072, "71")  # the order of sec. 4
    assert list(project.ledger.iterdir()) == []


def test_6_a_later_run_needs_the_runs_before_it(project):
    _, rec = start_time(project, B1, "72")
    write_outputs(rec)
    TL.finish(project.ledger, rec["run_id"], torchrun_exit=0)
    TL.record(project.ledger, rec["run_id"], steps_exit=0)
    with pytest.raises(L.LedgerError, match="probe_seconds_exit None"):
        start_time(project, 131072, "72")
    TL.record(project.ledger, rec["run_id"], probe_seconds_exit=0)
    path, nxt = start_time(project, 131072, "72")
    assert nxt["order"] == 2 and nxt["precheck_lines"] == [
        "after B524288 of job 72: complete, steps_exit 0, probe_seconds_exit 0, hparams_match true, the same code"]


@pytest.mark.parametrize("row", ["another", "missing"])
def test_6_rev1_a_later_run_needs_hparams_match_true(project, row):
    _, rec = start_time(project, B1, "73")
    write_outputs(rec)
    used = Path(rec["sweep_out"]) / "hparams.json"
    if row == "missing":
        used.unlink()
    else:
        h = json.loads(used.read_text())
        h["row"]["muon_lr"] = 0.036
        used.write_text(json.dumps(h))
    assert after_run(project, rec) == "complete"
    got = L.read_ledger(project.ledger / f"{rec['run_id']}.json")
    want = False if row == "another" else None
    assert got["hparams_match"] is want and got["steps_exit"] == 0 and got["probe_seconds_exit"] == 0
    with pytest.raises(L.LedgerError, match=f"hparams_match {want!r}"):
        start_time(project, 131072, "73")
    assert not (project.ledger / f"{TL.run_id(131072, '73')}.json").exists()


def test_6_finish_of_the_five_runs(project, monkeypatch):
    monkeypatch.setattr(SL, "probe_status", lambda *a: pytest.fail("probe_status is stage 0's det runs'"))
    recs = whole_job(project, "80", table=False)
    for rec in recs:
        got = L.read_ledger(project.ledger / f"{rec['run_id']}.json")
        assert got["status"] == "complete" and got["hparams_match"] is True, rec["batch_tokens"]
        assert got["consumed_tokens"] == K * rec["batch_tokens"] and got["final_val_loss_full"] == 4.5
        assert got["gpu_memory_used_max_mib"] == 40123 and got["probe_out"] is None
        assert got["steps_exit"] == 0 and got["probe_seconds_exit"] == (0 if rec["batch_tokens"] in TL.PROBE_BATCHES
                                                                        else None)
    half = L.read_ledger(project.ledger / f"{TL.run_id(HALF, '80')}.json")
    assert half["method"] == "muonh_dang_interp" and half["hparams"]["row"]["ref_val_loss"] is None


def test_6_failed_stopped_and_by_hand(project):
    _, rec = start_time(project, B1, "81")
    write_outputs(rec, last=100)
    assert TL.finish(project.ledger, rec["run_id"], torchrun_exit=1) == (rec["run_id"], "failed")
    _, rec = start_time(project, B1, "82", retry_of="81")
    write_outputs(rec, last=100)
    assert TL.finish(project.ledger, rec["run_id"], torchrun_exit=0, stopped_cap=True)[1] == "stopped"
    _, rec = start_time(project, B1, "83", retry_of="82")
    assert TL.finish(project.ledger, rec["run_id"], by_hand=True)[1] == "stopped"
    got = L.read_ledger(project.ledger / f"{rec['run_id']}.json")
    assert got["stopped_by_hand"] and got["status_note"].startswith("ended without the job closing its ledger")
    assert got["retry_of"] == TL.run_id(B1, "82") and got["retry_of_job"] == "82"
    _, rec = start_time(project, B1, "84", retry_of="83")
    write_outputs(rec, final=float("nan"))
    assert TL.finish(project.ledger, rec["run_id"], torchrun_exit=0)[1] == "failed"  # a NaN val loss
    with pytest.raises(L.LedgerError, match="not running"):
        TL.finish(project.ledger, rec["run_id"], torchrun_exit=0)


def test_6_rev1_finish_of_a_run_whose_copy_was_not_started(project, capsys):
    _, rec = start_time(project, B1, "85")
    rid = rec["run_id"]
    for kw in (dict(torchrun_exit=0), dict(stopped_cap=True), dict(by_hand=True)):
        with pytest.raises(L.LedgerError, match="--not-started takes no"):
            TL.finish(project.ledger, rid, not_started=True, **kw)
    Path(rec["console_path"]).write_text("")  # the job made it: the copy was started
    with pytest.raises(L.LedgerError, match="the copy was started"):
        TL.finish(project.ledger, rid, not_started=True)
    Path(rec["console_path"]).unlink()
    assert TL.main(["finish", "--run-id", rid, "--ledger-dir", str(project.ledger), "--not-started"]) == 0
    assert capsys.readouterr().out == f"run {rid} stopped hparams_match null\n"
    got = L.read_ledger(project.ledger / f"{rid}.json")
    assert (got["status"], got["status_detail"], got["stopped_cap"], got["stopped_by_hand"]) == (
        "stopped", "not_started", True, False)
    assert got["status_note"] == TL.NOT_STARTED and got["torchrun_exit_code"] is None
    assert got["hparams_match"] is None and got["consumed_tokens"] is None and got["track3_log_path"] is None
    with pytest.raises(L.LedgerError, match="not running"):
        TL.finish(project.ledger, rid, not_started=True)
    with pytest.raises(L.LedgerError, match="--retry-of 85"):
        TL.precheck(project.ledger)


def test_6_rev1_finish_prints_hparams_match(project, capsys):
    _, rec = start_time(project, B1, "86")
    write_outputs(rec)
    assert TL.main(["finish", "--run-id", rec["run_id"], "--ledger-dir", str(project.ledger), "--torchrun-exit",
                    "0"]) == 0
    assert capsys.readouterr().out == f"run {rec['run_id']} complete hparams_match true\n"


def test_6_record_once_close_and_closed_keys(project, capsys):
    _, rec = start_time(project, B1, "90")
    write_outputs(rec)
    with pytest.raises(L.LedgerError, match="still running"):
        TL.record(project.ledger, rec["run_id"], steps_exit=0)
    after_run(project, rec, capsys)
    got = L.read_ledger(project.ledger / f"{rec['run_id']}.json")
    blind = json.loads((Path(rec["work_dir"]) / "blind_check.json").read_text())
    assert got["blind_gate_ok"] == blind["gate_ok"] and got["blind_exit"] == blind["exit"]
    with pytest.raises(L.LedgerError, match="written already"):
        TL.record(project.ledger, rec["run_id"], steps_exit=0)
    with pytest.raises(L.LedgerError, match="record takes"):
        TL.record(project.ledger, rec["run_id"], check_exit=0)
    with pytest.raises(L.LedgerError, match="computed from"):
        TL.record(project.ledger, rec["run_id"], time_table_sha256="0" * 64)
    with pytest.raises(L.LedgerError, match="closed fields"):  # the estimates' names never enter a ledger
        TL.record(project.ledger, rec["run_id"], other_jobs=[dict(job_id="1", note=f"x {MARK}")])
    table = Path(rec["work_dir"]).parent / "t.json"
    table.write_text("{}\n")
    TL.record(project.ledger, rec["run_id"], time_table_path=str(table), other_jobs=[])
    got = L.read_ledger(project.ledger / f"{rec['run_id']}.json")
    assert got["time_table_sha256"] == hashlib.sha256(b"{}\n").hexdigest() and got["other_jobs"] == []
    with tarfile.open(got["closed_path"]) as tar:
        assert sorted(tar.getnames()) == ["sweep/cbs_probe.jsonl", "sweep/metrics.jsonl"]
    with pytest.raises(L.LedgerError, match="closed already"):
        TL.close(project.ledger, rec["run_id"])
    assert no_mark(json.dumps(got))
    bad = dict(rec, run_id=TL.run_id(B1, "91"), hparams=dict(estimates=1.0))
    with pytest.raises(L.LedgerError, match="closed fields"):
        TL.start(project.ledger, bad)
    assert not (project.ledger / f"{TL.run_id(B1, '91')}.json").exists()


def test_6_close_of_a_run_without_the_probe(project):
    recs = whole_job(project, "92", table=False)
    half = L.read_ledger(project.ledger / f"{recs[3]['run_id']}.json")
    with tarfile.open(half["closed_path"]) as tar:
        assert tar.getnames() == ["sweep/metrics.jsonl"]


def test_6_sacct_rows():
    rows = TL.sacct_rows("5555|exp03-todo8-B1|COMPLETED|2026-10-29T10:00:00|2026-10-29T10:05:00|w003\n\n")
    assert rows == [dict(job_id="5555", job_name="exp03-todo8-B1", state="COMPLETED", start="2026-10-29T10:00:00",
                         end="2026-10-29T10:05:00", nodes="w003")]
    with pytest.raises(L.LedgerError, match="fields"):
        TL.sacct_rows("1|x|R")


def test_6_precheck(project):
    assert TL.precheck(project.ledger) == ["no running stage-0 or time ledger", "no time ledger yet"]
    with pytest.raises(L.LedgerError, match="nothing to rerun"):
        TL.precheck(project.ledger, "5")
    T9.start_run(project, "rec37", "95")  # stage 0, running
    with pytest.raises(L.LedgerError, match="stage-0 ledgers are running"):
        TL.precheck(project.ledger)
    ML.finish(project.ledger, ML.run_id("rec37", "95"), by_hand=True)
    _, rec = start_time(project, B1, "100")
    with pytest.raises(L.LedgerError, match="running time ledgers"):
        TL.precheck(project.ledger)
    write_outputs(rec, last=50)
    TL.finish(project.ledger, rec["run_id"], torchrun_exit=0, stopped_cap=True)
    with pytest.raises(L.LedgerError, match="--retry-of 100"):
        TL.precheck(project.ledger)
    with pytest.raises(L.LedgerError, match="the latest time job, 100, not 99"):
        TL.precheck(project.ledger, "99")
    assert TL.precheck(project.ledger, "100")[-1] == "rerun of job 100 (B524288=stopped)"
    recs = whole_job(project, "101", table=True, retry_of="100")
    with pytest.raises(L.LedgerError, match="job 101 has a table"):
        TL.precheck(project.ledger, "101")
    for r in recs:  # the user decided the table does not meet todo9.md's conditions
        TL.invalidate(project.ledger, r["run_id"], "c(B) of 1/4x not decided")
    assert project.tags == [r["run_id"] for r in recs]
    assert TL.precheck(project.ledger, "101")[-1].startswith("rerun of job 101 (B524288=complete (invalid)")


def test_6_rev1_one_ledger_with_the_table_is_enough(project):
    """Revision 1 item 5: the precheck refuses as soon as one ledger of a job (not invalid) has time_table_sha256."""
    recs = whole_job(project, "102", table=False, upto=2)
    table = Path(recs[0]["work_dir"]).parent / TM.TABLE_FILE
    table.write_text("{}\n")
    TL.record(project.ledger, recs[1]["run_id"], time_table_path=str(table))
    with pytest.raises(L.LedgerError, match="job 102 has a table"):
        TL.precheck(project.ledger, "102")
    TL.invalidate(project.ledger, recs[0]["run_id"], "the table's job is rerun")
    with pytest.raises(L.LedgerError, match="job 102 has a table"):  # the ledger with the table is not invalid yet
        TL.precheck(project.ledger, "102")
    TL.invalidate(project.ledger, recs[1]["run_id"], "the table's job is rerun")
    assert TL.precheck(project.ledger, "102")[-1].startswith("rerun of job 102")


def test_6_invalidate_and_add_note(project):
    _, rec = start_time(project, B1, "110")
    with pytest.raises(L.LedgerError, match="finish --run-id"):
        TL.invalidate(project.ledger, rec["run_id"], "x")
    TL.finish(project.ledger, rec["run_id"], by_hand=True)
    assert TL.add_note(project.ledger, rec["run_id"], "one").endswith("; one")
    TL.invalidate(project.ledger, rec["run_id"], "stopped by hand")
    with pytest.raises(L.LedgerError, match="marked already"):
        TL.invalidate(project.ledger, rec["run_id"], "again")


def test_6_cap_and_cost():
    assert TL.cap_hours() == TL.CAP_H == 3 and TL.formula_hours(TL.T_SECONDS) == 3
    assert TL.formula_hours(80 * 60) == 2  # sec. 7: 2 h holds only up to T of about 80.8 minutes
    assert TL.JOB_LIMIT_SU == 2 * TL.CAP_H and TL.LIMIT_SU == 2 * TL.JOB_LIMIT_SU


@pytest.mark.parametrize("module", ["track3_muonh_time_ledger", "track3_muonh_time"])
def test_6_login_node_parts_use_the_standard_library_only(module):
    code = f"import sys; sys.path.insert(0, 'scripts'); import {module}; print('torch' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, check=True).stdout
    assert out.strip() == "False"


@pytest.fixture
def fake_wandb(monkeypatch):
    runs = []
    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(
        init=lambda **kw: runs.append(T9.FakeRun(kw)) or runs[-1], Artifact=T9.FakeArtifact))
    return runs


def test_6_the_upload_of_a_time_ledger(project, fake_wandb):
    recs = whole_job(project, "120")
    work = Path(recs[0]["work_dir"]).parent
    for rec in recs:
        run = Path(rec["work_dir"])
        attach = [run / TM.STEPS_FILE, work / TM.TABLE_FILE] + ([run / TM.PROBE_FILE] if (run / TM.PROBE_FILE).exists()
                                                                else [])
        path = project.ledger / f"{rec['run_id']}.json"
        assert UP.upload(path, attach=[str(a) for a in attach]) == 0
        run_ = fake_wandb[-1]
        assert (run_.kw["group"], run_.kw["job_type"], run_.kw["id"]) == (
            "exp03-step5-muonh-time", "step5_muonh_time", rec["run_id"])
        keys = {k for _, row in run_.logged for k in row}
        assert keys == {"val_loss", "tokens", "train_time", "lr/adamw_g0", "lr/adamw_g1", "lr/adamw_g2", "lr/muonh_g0"}
        assert sorted(s for s, row in run_.logged if "val_loss" in row) == [0, K]
        names = sorted(f.name for f in run_.artifacts[0].files)
        want = ["0f0f.txt", "blind_check.json", "cbs_summary.json", "hparams.json", "metrics_open.jsonl",
                "pip_freeze.txt", "steps.json", "summary.json", "time_table.json"]
        assert names == sorted(want + (["probe_seconds.json"] if rec["batch_tokens"] in TL.PROBE_BATCHES else []))
        assert no_mark(json.dumps(run_.kw["config"]), json.dumps(run_.logged), json.dumps(run_.summary),
                       *(f.read_text() for f in run_.artifacts[0].files))
        assert run_.summary["consumed_tokens"] == K * rec["batch_tokens"] and run_.summary["status"] == "complete"
        assert L.read_ledger(path)["wandb_status"] == "ok"
    for bad in ("metrics.jsonl", "cbs_probe.jsonl", "cbs_events.jsonl"):
        assert UP.upload(project.ledger / f"{recs[0]['run_id']}.json",
                         attach=[str(Path(recs[0]["sweep_out"]) / bad)]) == 2


# ----------------------------------------------------------------------------- 7. the job and submit scripts (sec. 7)

TIME_SCRIPTS = ["todo9_time.sbatch", "todo9_time_submit.sh"]
JOB = T9.JOB
STDERR_LINE = "W1029 10:00:00.000 1 torch/_inductor/utils.py:1] a warning on stderr"
FAKE_PYTHON = """#!/bin/sh
case "$1" in
    -c) case "$2" in *triton_version*) echo '{"cuda": "13.0", "python": "3.12.14", "torch": "2.14.0+cu130"}'; exit 0 ;; esac ;;
    -m) echo "torch==2.14.0"; exit 0 ;;
    *upload_track3_muonh_wandb.py) echo "upload $*" >> "$PROJECT/upload_calls.txt"; exit 0 ;;
    *track3_muonh_time_ledger.py)
        # FAKE_SLOW_START=<B>: the ledger's start of that batch, then a marker and 3 s, a start that USR1 can meet
        if [ "$2" = start ] && [ "$4" = "${FAKE_SLOW_START:-none}" ]; then
            REALPY -B "$@"; code=$?; touch "$PROJECT/slow_start"; sleep 3; exit $code
        fi ;;
esac
exec REALPY -B "$@"
""".replace("REALPY", sys.executable)
# The samplers' queries (-l 1) write two lines and wait; the job's checks of revision 1 item 3 ask once without -l and
# get FAKE_SMI_MEMORY or FAKE_SMI_CLOCK when given.
FAKE_NVIDIA_SMI = """#!/bin/sh
case " $* " in
    *clocks.sm*" -l "*) printf 't, 1980, 45, 310.25\\nt, 1755, 61, [N/A]\\n'; exec sleep 600 ;;
    *memory.used*" -l "*) printf 't, 1024, 81559, 0\\nt, 40123, 81559, 97\\n'; exec sleep 600 ;;
    *clocks.sm*) printf '%s\\n' "${FAKE_SMI_CLOCK:-2026/10/29 10:00:00.000, 1980, 45, 310.25}" ;;
    *memory.used*) printf '%s\\n' "${FAKE_SMI_MEMORY:-2026/10/29 10:00:00.000, 1024, 81559, 0}" ;;
    *) echo 'NVIDIA H100 80GB HBM3, 81559 MiB, 570.86.15' ;;
esac
"""
# torchrun --standalone --nproc_per_node=1 <copy>: what a run of the copy writes in its directory, on its console and
# (a warning) on stderr, with markers in cbs_probe.jsonl. FAKE_CUT=<B> cuts update 157's console line in two;
# FAKE_HANG=<B> waits on a child (as torchrun on its worker) after the eval at step 0, until a signal ends the child;
# FAKE_HANG_ALONE=<B> waits there with no child; FAKE_BAD_ROW=<B> writes hparams.json with another muon_lr.
FAKE_TORCHRUN = r'''#!REALPY
import json, os, subprocess, sys, time
from pathlib import Path
for name in ("gpu_memory.csv", "gpu_clock.csv"):  # the samplers start just before; let them write their lines
    for _ in range(100):
        if Path(name).exists() and Path(name).stat().st_size:
            break
        time.sleep(0.05)
args = sys.argv[1:]
project = Path(os.environ["PROJECT"])
keep = ("SWEEP_", "MUONH_", "PROBE_", "CUBLAS_", "TORCHINDUCTOR_", "TRITON_")
with open(project / "torchrun_calls.txt", "a") as f:
    f.write(json.dumps(dict(argv=args, cwd=os.getcwd(),
                            env={k: v for k, v in sorted(os.environ.items()) if k.startswith(keep)})) + "\n")
script = Path(args[2])
sys.path.insert(0, str(script.parent))
import track3_muonh_hparams as HP
B, K = int(os.environ["SWEEP_BATCH_TOKENS"]), int(os.environ["SWEEP_TRAIN_STEPS"])
setting = os.environ["MUONH_SETTING"]
steps = [int(x) for x in os.environ["MUONH_CBS_STEPS"].split(",")] if os.environ.get("MUONH_PROBE") == "steps" else []
MARK = "321012"
PROBE_MS = [87476, 57057, 57474, 58100, 62004, 57200]
out = Path("sweep")
out.mkdir()
Path("logs").mkdir()
log = open("logs/0f0f.txt", "wb")
log.write(script.read_bytes() + b"\n" + ("=" * 100 + "\nRunning PyTorch fake\n" + "=" * 100 + "\n").encode())
def val(step, loss, ms):
    avg = float("nan") if step == 0 else ms / step
    line = f"step:{step}/{K} val_loss:{loss:.5f} train_time:{ms / 1000:.3f}s step_avg:{avg:.2f}ms"
    log.write((line + "\n").encode())
    log.flush()
    return line
metrics = open(out / "metrics.jsonl", "w")
metrics.write(json.dumps(dict(kind="eval", step=0, tokens=0, val_loss=10.825, train_time_s=0.0)) + "\n")
metrics.flush()
events = open(out / "cbs_events.jsonl", "w")
events.write(json.dumps(dict(kind="radius", step=0, w_frob=[1.0] * 72)) + "\n")
events.flush()
print("logs/0f0f.txt")
print(val(0, 10.825, 0), flush=True)
print(STDERR_LINE, file=sys.stderr, flush=True)
if os.environ.get("FAKE_HANG") == str(B):
    print("hang", flush=True)
    subprocess.Popen(["sleep", "600"]).wait()
    sys.exit(1)
if os.environ.get("FAKE_HANG_ALONE") == str(B):
    print("hang", flush=True)
    time.sleep(600)
    sys.exit(1)
dt = round(1108 * B / 524288)
ms, lines, probe = 0, [], []
for s in range(K):
    if s in steps:
        m = steps.index(s) + 1
        ms += PROBE_MS[m - 1]
        lines.append(f"muonh_cbs: probe step {s} m {m} block {m - 1} ok {PROBE_MS[m - 1] / 1000:.3f}s")
        events.write(json.dumps(dict(kind="probe_step", step=s, m=m, block=m - 1, status="ok", first_call=m == 1,
                                     w_frob=[1.0] * 72, seconds=PROBE_MS[m - 1] / 1000)) + "\n")
        probe.append(dict(kind="cbs_probe", step=s, tokens=s * B, m=m, block=dict(index=m - 1), status="ok",
                          reason=None, lr_mult=1 - s / K, estimates=dict(N=float(f"1.{MARK}{m}")),
                          seconds=dict(total=57.0), first_call=m == 1))
    ms += 40000 if s == 0 else dt
    lines.append(f"step:{s + 1}/{K} train_time:{ms / 1000:.3f}s step_avg:{ms / (s + 1):.2f}ms")
    metrics.write(json.dumps(dict(kind="lr", step=s, lr=[[0.6, 0.00625, 0.02], [0.018]])) + "\n")
if os.environ.get("FAKE_CUT") == str(B):
    i = next(i for i, x in enumerate(lines) if x.startswith("step:157/"))
    lines[i:i + 1] = [lines[i][:20], lines[i][20:]]
print("\n".join(lines))
print(val(K, 4.5, ms + 2))
metrics.write(json.dumps(dict(kind="eval", step=K, tokens=K * B, val_loss=4.5, train_time_s=(ms + 2) / 1000)) + "\n")
metrics.close()
events.close()
(out / "summary.json").write_text(json.dumps(dict(
    finished=True, final_val_loss=4.5, group_names=[["adamw_g0", "adamw_g1", "adamw_g2"], ["muonh_g0"]],
    batch_tokens=B, hostname="fake-node", shard_plan=dict(consumed_tokens=K * B, discarded_tokens=1000))))
muonh = dict(setting=setting, probe=os.environ["MUONH_PROBE"], train_cbs="off", ns="off", cbs_steps=steps,
             determinism="keep")
row = HP.hparams(setting, B)._asdict()
if os.environ.get("FAKE_BAD_ROW") == str(B):
    row["muon_lr"] *= 2
(out / "hparams.json").write_text(json.dumps(dict(setting=setting, batch_tokens=B, row=row, groups={},
                                                  muonh_config=muonh, table_sha256="t", cbs_sha256="c")))
(out / "cbs_summary.json").write_text(json.dumps(dict(
    finished=True, points={"probe": [[s, m] for m, s in enumerate(steps, 1)]} if steps else {},
    probe_seconds_median=57.474 if steps else None, errors=[])))
if steps:
    (out / "cbs_probe.jsonl").write_text("".join(json.dumps(r) + "\n" for r in probe))
print(f"sweep: wrote {out.resolve()}")
print(f"muonh_cbs: wrote {out.resolve()}")
'''.replace("REALPY", sys.executable).replace("STDERR_LINE", repr(STDERR_LINE))


class TimeTree(T9.Tree):
    """test_todo9_s0's tree with the time job's scripts and TODO7's table (blind_check reads it), and stand-ins for
    torchrun, nvidia-smi and python (W&B uploads are noted, never sent)."""

    def __init__(self, tmp):
        super().__init__(tmp)
        for name in TIME_SCRIPTS:
            shutil.copy(EXP / name, self.repo / "experiments" / "exp03_track3_baseline" / name)
        (self.repo / "experiments" / "exp03_track3_baseline" / "results").mkdir()
        shutil.copy(EXP / "results" / "todo7_points.csv", self.repo / "experiments" / "exp03_track3_baseline" /
                    "results" / "todo7_points.csv")
        git = ["git", "-C", str(self.repo), "-c", "user.name=t", "-c", "user.email=t@t"]
        subprocess.run(git + ["add", "-A"], check=True)
        subprocess.run(git + ["commit", "-q", "-m", "time"], check=True)
        envbin = self.project / "envs" / "soap" / "bin"
        for path, body in ((envbin / "python", FAKE_PYTHON), (envbin / "torchrun", FAKE_TORCHRUN),
                           (self.bin / "nvidia-smi", FAKE_NVIDIA_SMI)):
            path.write_text(body)
            path.chmod(0o755)

    def lines(self, name):
        path = self.project / name
        return path.read_text().splitlines() if path.exists() else []


@pytest.fixture
def tree(tmp_path):
    return TimeTree(tmp_path)


def tree_project(tree, monkeypatch):
    return T9.tree_project(tree, monkeypatch)


RUN_ARGS = dict(CAP_H="3", FAKE_LIMIT="3:00:00", SLURM_JOB_NAME="exp03-todo9-time")


def env_dict(words):
    return dict(w.split("=", 1) for w in words if "=" in w and not w.startswith("--"))


@pytest.mark.parametrize("name", TIME_SCRIPTS)
def test_7_bash_syntax_and_the_tree_check(name):
    assert subprocess.run(["/bin/bash", "-n", str(EXP / name)]).returncode == 0
    text = (EXP / name).read_text()
    assert 'WANT=$(cd "$HOME/soap-cbs-muonh" 2> /dev/null && pwd -P || true)' in text
    assert "TOP=$(git rev-parse --show-toplevel)" in text
    assert "sha256sum -c third_party/modded_nanogpt/SHA256SUMS" in text
    if name.endswith(".sbatch"):
        lines = text.splitlines()
        for line in ["#SBATCH --partition=GPU-shared", "#SBATCH --gpus=h100-80:1", "#SBATCH --no-requeue",
                     "#SBATCH --signal=B:USR1@300", "#SBATCH --output=logs/%x-%j.out"]:
            assert line in lines, line
        assert not any(x.startswith(("#SBATCH --time", "#SBATCH --job-name")) for x in lines)
        assert 'case "$v" in SWEEP_* | PROBE_* | MUONH_*) unset "$v" ;; esac' in text
        assert "unset CUBLAS_WORKSPACE_CONFIG" in lines


def test_7_rev1_the_copy_is_started_without_tee_and_usr1_reaches_torchrun():
    lines = (EXP / "todo9_time.sbatch").read_text().splitlines()
    code = [x for x in lines if not x.lstrip().startswith("#")]
    i = code.index('    (cd "$RUN" && exec env "${ENV[@]}" "${CMD[@]}") > "$RUN/console.txt" 2> "$RUN/stderr.txt" &')
    assert code[i + 1] == "    PID=$!"
    assert code[i + 2] == '    [ "$STOPPED" = 0 ] || send_term'  # a USR1 during the line above found no PID
    assert not any("tee" in x or "<(" in x or ">(" in x or "2>&1 &" in x for x in code)
    # item 2: the children (the worker), or torchrun itself while it has none, and nothing without a PID
    body = code[next(k for k, x in enumerate(code) if x.startswith("send_term() {")):code.index("on_usr1() {")]
    assert body[1:9] == ['    if [ -z "$PID" ]; then', '        echo "USR1: no copy is running; nothing is sent"',
                         '    elif pkill -TERM -P "$PID"; then',
                         '        echo "USR1: SIGTERM sent to the children of torchrun ($PID)"', "    else",
                         '        echo "USR1: torchrun ($PID) has no child; SIGTERM sent to torchrun"',
                         '        kill -TERM "$PID" 2> /dev/null || true', "    fi"]
    assert code[code.index("on_usr1() {") + 3] == "    send_term"
    # item 1: both files into the log after torchrun, console.txt first, each after a heading
    j = code.index('    cat "$RUN/console.txt"')
    assert code[j - 1:j + 3] == ['    echo "----- B $b: $RUN/console.txt"', '    cat "$RUN/console.txt"',
                                 '    echo "----- B $b: $RUN/stderr.txt"', '    cat "$RUN/stderr.txt"']
    assert j > i and code.count('    cat "$RUN/stderr.txt"') == 1


def test_7_gpu_memory_has_the_four_fields_the_ledger_reads(tree, tmp_path):
    res = tree.run("todo9_time.sbatch", **RUN_ARGS)
    assert res.returncode == 0, res.stderr
    gpu = [x for x in res.stdout.splitlines() if x.startswith("DRY_RUN: gpu ")]
    assert len(gpu) == 5
    query = gpu[0].split("--query-gpu=", 1)[1].split()[0]
    assert query == "timestamp,memory.used,memory.total,utilization.gpu" and "-l 1 > " in gpu[0]
    assert "--query-gpu=timestamp,clocks.sm,temperature.gpu,power.draw" in gpu[0] and gpu[0].count("-l 1") == 2
    (tmp_path / "gpu_memory.csv").write_text("t, 1024, 81559, 0\nt, 40123, 81559, 97\n")
    assert L.gpu_memory(tmp_path) == (40123, 2, None)


def test_7_sbatch_dry_run_the_five_runs_in_order(tree):
    res = tree.run("todo9_time.sbatch", **RUN_ARGS, SWEEP_RECORD="1", MUONH_NS="grid", PROBE_SEED="9",
                   CUBLAS_WORKSPACE_CONFIG=":4096:8")
    assert res.returncode == 0, res.stderr
    print(res.stdout)
    work = tree.project / "runs" / "exp03" / f"exp03-todo9-time_j{JOB}"
    runs = T9.dry(res.stdout, "DRY_RUN: run ")
    assert [int(x.split()[2].rstrip(":")) for x in runs] == list(TL.ORDER)
    ledgers = T9.dry(res.stdout, "DRY_RUN: ledger ")
    for B, line, led in zip(TL.ORDER, runs, ledgers):
        rid = TL.run_id(B, JOB)
        head, cmd = line.split(" && env ", 1)
        words = shlex.split(cmd)
        assert head == f"DRY_RUN: run {B}: cd {work}/{rid}"
        assert env_dict(words) == time_env(B, work / rid)
        assert words[-6:] == [f"{tree.repo}/scripts/track3_sweep37_tuned.py", ">", f"{work}/{rid}/console.txt",
                              "2>", f"{work}/{rid}/stderr.txt", "&"]
        lw = T9.ledger_cmd(led)
        assert [lw[i + 1] for i, w in enumerate(lw) if w == "--env"] == [f"{k}={v}" for k, v in env_dict(words).items()]
        assert lw[lw.index("--batch") + 1] == str(B) and lw[lw.index("--cap-h") + 1] == "3"
    assert "DRY_RUN: CUBLAS_WORKSPACE_CONFIG is not set" in res.stdout and not work.exists()
    steps = T9.dry(res.stdout, "DRY_RUN: steps (sec. 5.1) ")
    probes = T9.dry(res.stdout, "DRY_RUN: probe (sec. 5.2) ")
    assert len(steps) == 5 and [x.split()[4].rstrip(":") for x in probes] == ["524288", "131072", "2097152"]
    for B, line in zip(TL.ORDER, steps):
        words = shlex.split(line.split(":", 2)[2])
        rid = TL.run_id(B, JOB)
        want = ["steps", f"{work}/{rid}/console.txt", "--K", "240", "--warmup", "10"]
        if B in TL.PROBE_BATCHES:
            want += ["--probe-steps", "30,65,100,135,170,205"]
        assert words[2:] == want + ["--out", f"{work}/{rid}/steps.json"]
    (table,) = T9.dry(res.stdout, "DRY_RUN: table (sec. 5.3):")
    assert f"--out {work}/time_table.json --runs" in table
    (table_rec,) = T9.dry(res.stdout, "DRY_RUN: table record:")
    assert f"record --run-id <run_id> --ledger-dir {tree.ledger} --time-table-path {work}/time_table.json" in table_rec
    assert len(T9.dry(res.stdout, "DRY_RUN: record ")) == 5 and all(
        "hparams_match true" in x for x in T9.dry(res.stdout, "DRY_RUN: record "))
    assert "DRY_RUN: nvidia-smi is not asked; the job asks --query-gpu=timestamp,memory.used,memory.total," \
        "utilization.gpu and --query-gpu=timestamp,clocks.sm,temperature.gpu,power.draw once each" in res.stdout
    (sacct,) = T9.dry(res.stdout, "DRY_RUN: other jobs:")
    words = shlex.split(sacct.split(":", 2)[2])
    assert words[:7] == ["sacct", "-X", "-P", "-n", "-u", "u", "-s"] and words[7] == "R" and words[10:] == [
        "-E", "now", "--format=JobID,JobName,State,Start,End,NodeList"]  # the fields of TL.SACCT_FIELDS
    assert "no other job of u in the queue" in res.stdout and "no time ledger yet" in res.stdout


def test_7_the_ledgers_start_from_the_jobs_own_commands(tree, monkeypatch):
    """Each run's start, run as the job prints it under DRY_RUN, in the order of the job."""
    p = tree_project(tree, monkeypatch)
    res = tree.run("todo9_time.sbatch", **RUN_ARGS)
    led = {}
    for line in T9.dry(res.stdout, "DRY_RUN: ledger "):
        words = T9.ledger_cmd(line)
        led[int(words[words.index("--batch") + 1])] = words
    assert sorted(led) == sorted(TL.ORDER)
    for B in TL.ORDER:
        words = led[B]
        run = Path(words[words.index("--work-dir") + 1])
        (run / "data").mkdir(parents=True)
        (run / "data" / "fineweb10B").symlink_to(p.data)
        Path(words[words.index("--pip-freeze") + 1]).write_text("torch==2.14.0\n")
        r = subprocess.run(words, capture_output=True, text=True, env=tree.env(False, {}), cwd=tree.repo)
        assert r.returncode == 0, (B, r.stdout, r.stderr)
        rec = L.read_ledger(tree.ledger / f"{TL.run_id(B, JOB)}.json")
        write_outputs(rec)
        after_run(p, rec)


def test_7_sbatch_refusals(tree, monkeypatch):
    for kw, err in ((dict(CAP_H="2"), "decision 23 gives 3"), (dict(FAKE_LIMIT="2:00:00"), "time limit is '2:00:00'"),
                    (dict(HOME=str(tree.home / "x")), "not $HOME/soap-cbs-muonh"),
                    (dict(RETRY_OF="x"), "RETRY_OF must be"),
                    (dict(FAKE_QUEUE=f"{JOB} exp03-todo9-time RUNNING\n9 exp03-todo8-B1 PENDING"),
                     "other jobs of u are in the queue")):
        r = tree.run("todo9_time.sbatch", **dict(RUN_ARGS, **kw))
        assert r.returncode == 1 and err in r.stderr, (kw, r.stderr)
    r = tree.run("todo9_time.sbatch", **RUN_ARGS, FAKE_QUEUE=f"{JOB} exp03-todo9-time RUNNING")
    assert r.returncode == 0, r.stderr  # its own job only
    p = tree_project(tree, monkeypatch)
    T9.start_run(p, "rec37", "95")
    r = tree.run("todo9_time.sbatch", **RUN_ARGS)
    assert r.returncode == 1 and "stage-0 ledgers are running" in r.stderr
    ML.finish(p.ledger, ML.run_id("rec37", "95"), by_hand=True)
    _, rec = start_time(p, B1, "100")
    r = tree.run("todo9_time.sbatch", **RUN_ARGS)
    assert r.returncode == 1 and "running time ledgers" in r.stderr
    write_outputs(rec)
    after_run(p, rec)
    r = tree.run("todo9_time.sbatch", **RUN_ARGS)
    assert r.returncode == 1 and "--retry-of 100" in r.stderr
    assert tree.run("todo9_time.sbatch", **RUN_ARGS, RETRY_OF="100").returncode == 0
    for B in TL.ORDER[1:]:
        _, r_ = start_time(p, B, "100")
        write_outputs(r_)
        after_run(p, r_)
    work = p.root / "runs" / "exp03" / "exp03-todo9-time_j100"
    TM.main(["table", "--runs", *(str(work / TL.run_id(B, "100")) for B in TL.ORDER), "--out",
             str(work / TM.TABLE_FILE)])
    for B in TL.ORDER:
        TL.record(p.ledger, TL.run_id(B, "100"), time_table_path=str(work / TM.TABLE_FILE))
    r = tree.run("todo9_time.sbatch", **RUN_ARGS, RETRY_OF="100")
    assert r.returncode == 1 and "job 100 has a table" in r.stderr


def test_7_submit_dry_run(tree):
    sacct = ("100|exp03-todo9-time|00:30:00|billing=2,gres/gpu:h100-80=1,gres/gpu=1\n"
             "101|exp03-todo9-s0-dang|09:00:00|gres/gpu:h100-80=1")
    res = tree.run("todo9_time_submit.sh", FAKE_SACCT=sacct)
    assert res.returncode == 0, res.stderr
    print(res.stdout)  # the DRY_RUN display of the report (pytest -s)
    want = ("DRY_RUN: sbatch --job-name=exp03-todo9-time --time=03:00:00 --export=ALL,CAP_H=3,RETRY_OF= "
            "experiments/exp03_track3_baseline/todo9_time.sbatch")
    assert T9.dry(res.stdout, "DRY_RUN: sbatch") == [want] and tree.calls() == []
    assert ("cost: spent 1.00 SU (sacct, JobName exp03-todo9-time*) + this job 6 SU = 7.00 SU (limit 12; a job at "
            "most 6)") in res.stdout
    assert "T about 80-88 minutes, about 2.7-2.9 SU" in res.stdout and "CLAUDE.md 4.4 item 3" in res.stdout
    assert "exp03-todo9-s0-dang" not in res.stdout and "no time ledger yet" in res.stdout


def test_7_submit_refusals_and_the_limits(tree, monkeypatch):
    res = tree.run("todo9_time_submit.sh", HOME=str(tree.home / "elsewhere"))
    assert res.returncode == 1 and "not $HOME/soap-cbs-muonh" in res.stderr
    res = tree.run("todo9_time_submit.sh", FAKE_QUEUE="9 exp03-todo8-B524288 PENDING 0:00 2:00:00")
    assert res.returncode == 1 and "jobs of u are in the queue" in res.stderr
    spent = "1|exp03-todo9-time|03:00:00|gres/gpu:h100-80=1"
    res = tree.run("todo9_time_submit.sh", FAKE_SACCT=spent)  # 6 SU spent + 6 = 12: allowed
    assert res.returncode == 0 and "= 12.00 SU (limit 12" in res.stdout
    res = tree.run("todo9_time_submit.sh", FAKE_SACCT=spent + "\n2|exp03-todo9-time|00:01:00|gres/gpu:h100-80=1")
    assert res.returncode == 1 and "12.03 SU is above the limit of 12 SU" in res.stderr
    for args in (("retry",), ("retry", "x"), ("x",), ("retry", "1", "2")):
        res = tree.run("todo9_time_submit.sh", *args)
        assert res.returncode == 1 and "usage:" in res.stderr, args
    res = tree.run("todo9_time_submit.sh", "retry", "5")
    assert res.returncode == 1 and "nothing to rerun" in res.stderr
    p = tree_project(tree, monkeypatch)
    T9.start_run(p, "dang", "54")  # stage 0, running
    res = tree.run("todo9_time_submit.sh")
    assert res.returncode == 1 and "stage-0 ledgers are running" in res.stderr
    ML.finish(p.ledger, ML.run_id("dang", "54"), by_hand=True)
    _, rec = start_time(p, B1, "55")
    write_outputs(rec, last=50)
    TL.finish(p.ledger, rec["run_id"], torchrun_exit=0, stopped_cap=True)
    res = tree.run("todo9_time_submit.sh")
    assert res.returncode == 1 and "todo9_time_submit.sh retry 55" in res.stderr
    res = tree.run("todo9_time_submit.sh", "retry", "55")
    assert res.returncode == 0, res.stderr
    assert T9.dry(res.stdout, "DRY_RUN: sbatch") == [
        "DRY_RUN: sbatch --job-name=exp03-todo9-time --time=03:00:00 --export=ALL,CAP_H=3,RETRY_OF=55 "
        "experiments/exp03_track3_baseline/todo9_time.sbatch"]
    assert "rerun of job 55 (B524288=stopped)" in res.stdout and "never because of its values" in res.stdout
    (tree.repo / "new.txt").write_text("x")
    res = tree.run("todo9_time_submit.sh", "retry", "55")
    assert res.returncode == 1 and "not clean" in res.stderr


def test_7_submit_asks_before_it_submits(tree):
    res = tree.run("todo9_time_submit.sh", dry=False, stdin="no\n")
    assert res.returncode == 1 and tree.calls() == []
    res = tree.run("todo9_time_submit.sh", dry=False, stdin="yes\n")
    assert res.returncode == 0 and res.stdout.splitlines()[-1] == "exp03-todo9-time 9001"
    assert tree.calls() == ["--job-name=exp03-todo9-time --time=03:00:00 --export=ALL,CAP_H=3,RETRY_OF= "
                            "experiments/exp03_track3_baseline/todo9_time.sbatch"]


SACCT_END = (f"{JOB}|exp03-todo9-time|RUNNING|2026-10-29T10:00:00|Unknown|w002\n"
             "5555|exp03-todo8-B1|COMPLETED|2026-10-29T10:01:00|2026-10-29T10:05:00|w003")


def ledgers_of(tree, job=JOB):
    return {B: L.read_ledger(tree.ledger / f"{TL.run_id(B, job)}.json") for B in TL.ORDER
            if (tree.ledger / f"{TL.run_id(B, job)}.json").exists()}


def test_7_a_whole_job(tree, monkeypatch, fake_wandb):
    tree_project(tree, monkeypatch)
    res = tree.run("todo9_time.sbatch", dry=False, **RUN_ARGS, FAKE_SACCT=SACCT_END,
                   FAKE_QUEUE=f"{JOB} exp03-todo9-time RUNNING")
    assert res.returncode == 0, res.stdout + res.stderr
    work = tree.project / "runs" / "exp03" / f"exp03-todo9-time_j{JOB}"
    calls = [json.loads(x) for x in tree.lines("torchrun_calls.txt")]
    assert [int(c["env"]["SWEEP_BATCH_TOKENS"]) for c in calls] == list(TL.ORDER)
    for B, c in zip(TL.ORDER, calls):
        rid = TL.run_id(B, JOB)
        assert c["cwd"] == str(work / rid) and c["env"] == time_env(B, work / rid)
        assert c["argv"] == ["--standalone", "--nproc_per_node=1", f"{tree.repo}/scripts/track3_sweep37_tuned.py"]
    led = ledgers_of(tree)
    table = work / TM.TABLE_FILE
    sha = hashlib.sha256(table.read_bytes()).hexdigest()
    for B, rec in led.items():
        run = work / rec["run_id"]
        assert rec["status"] == "complete" and rec["hparams_match"] and rec["torchrun_exit_code"] == 0, B
        assert (rec["steps_exit"], rec["probe_seconds_exit"]) == (0, 0 if B in TL.PROBE_BATCHES else None)
        assert rec["time_table_sha256"] == sha and rec["tree_clean_at_end"] is True
        assert rec["other_jobs"] == [dict(job_id="5555", job_name="exp03-todo8-B1", state="COMPLETED",
                                          start="2026-10-29T10:01:00", end="2026-10-29T10:05:00", nodes="w003")]
        assert rec["gpu_memory_used_max_mib"] == 40123 and rec["closed_sha256"] and isinstance(rec["blind_exit"], int)
        assert (run / "console.txt").read_text().splitlines()[-1].startswith("muonh_cbs: wrote")
        assert len((run / "gpu_clock.csv").read_text().splitlines()) == 2
        # revision 1 item 1: stderr apart from console.txt, both in the log, console.txt first
        assert STDERR_LINE not in (run / "console.txt").read_text()
        assert (run / "stderr.txt").read_text() == STDERR_LINE + "\n" and rec["stderr_path"] == str(run / "stderr.txt")
        head = res.stdout.index(f"----- B {B}: {run}/console.txt\nlogs/0f0f.txt\n")
        assert head < res.stdout.index(f"----- B {B}: {run}/stderr.txt\n{STDERR_LINE}\n----- B {B}: torchrun exit 0")
    got = json.loads(table.read_text())
    assert {r["batch_tokens"]: r["t"] for r in got["runs"]} == {B: round(1108 * B / B1) / 1000 for B in TL.ORDER}
    assert got["interval_10"] and got["usable"] and got["hostnames"] == ["fake-node"]
    assert got["runs"][0]["gpu_clock"]["sm_mhz"] == dict(min=1755.0, median=1867.5, max=1980.0)
    uploads = tree.lines("upload_calls.txt")
    assert len(uploads) == 5
    for B, line in zip(TL.ORDER, uploads):
        run = work / TL.run_id(B, JOB)
        want = [f"--attach {run}/steps.json"] + ([f"--attach {run}/probe_seconds.json"] if B in TL.PROBE_BATCHES
                                                 else []) + [f"--attach {table}"]
        assert line == f"upload scripts/upload_track3_muonh_wandb.py {tree.ledger}/{TL.run_id(B, JOB)}.json " + \
            " ".join(want)
    texts = [res.stdout, res.stderr, table.read_text()] + [p.read_text() for p in tree.ledger.iterdir()]
    texts += [p.read_text() for p in work.glob("*/*.json")] + [p.read_text() for p in work.glob("*/sweep/*_open.jsonl")]
    assert no_mark(*texts) and any(MARK in p.read_text() for p in work.glob("*/sweep/cbs_probe.jsonl"))
    assert "----- B 524288: torchrun exit 0" in res.stdout and "step:240/240 val_loss:4.50000" in res.stdout
    for query, answer in (("timestamp,memory.used,memory.total,utilization.gpu", "1024, 81559, 0"),
                          ("timestamp,clocks.sm,temperature.gpu,power.draw", "1980, 45, 310.25")):
        assert f"nvidia-smi --query-gpu={query}: 2026/10/29 10:00:00.000, {answer}\n" in res.stdout  # item 3
    # the stage-0 W&B upload sends these ledgers as they are
    assert UP.upload(tree.ledger / f"{TL.run_id(HALF, JOB)}.json", attach=[str(table)]) == 0
    assert fake_wandb[-1].kw["group"] == "exp03-step5-muonh-time"


def test_7_a_cut_console_line_stops_the_later_runs(tree, monkeypatch):
    tree_project(tree, monkeypatch)
    res = tree.run("todo9_time.sbatch", dry=False, **RUN_ARGS, FAKE_SACCT=SACCT_END, FAKE_CUT="131072")
    assert res.returncode == 1
    led = ledgers_of(tree)
    assert sorted(led) == sorted([B1, 131072])
    second = led[131072]
    assert second["status"] == "complete" and second["steps_exit"] == 2 and second["probe_seconds_exit"] == 0
    assert "the condition to go on (spec 11-3a sec. 6) is not met: status complete, steps exit 2, probe exit 0" in \
        second["status_note"]
    work = tree.project / "runs" / "exp03" / f"exp03-todo9-time_j{JOB}"
    assert not (work / TM.TABLE_FILE).exists() and all(r["time_table_path"] is None for r in led.values())
    assert all(r["tree_clean_at_end"] is True and r["other_jobs"] for r in led.values())
    assert "1 of 5 runs went on; no table is made" in res.stderr and len(tree.lines("upload_calls.txt")) == 2


def test_7_usr1_stops_torchrun_and_the_later_runs(tree, monkeypatch):
    tree_project(tree, monkeypatch)
    env = tree.env(False, dict(RUN_ARGS, FAKE_SACCT=SACCT_END, FAKE_HANG=str(B1)))
    proc = subprocess.Popen(["/bin/bash", "experiments/exp03_track3_baseline/todo9_time.sbatch"], cwd=tree.repo,
                            env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    console_ = tree.project / "runs" / "exp03" / f"exp03-todo9-time_j{JOB}" / TL.run_id(B1, JOB) / "console.txt"
    t0 = time.monotonic()
    while not (console_.exists() and "hang" in console_.read_text()):
        assert proc.poll() is None and time.monotonic() - t0 < 60, "the run did not start"
        time.sleep(0.1)
    proc.send_signal(signal.SIGUSR1)
    out, err = proc.communicate(timeout=120)
    assert time.monotonic() - t0 < 120 and proc.returncode == 1, out + err
    assert "USR1: the time limit is 300 s away\nUSR1: SIGTERM sent to the children of torchrun (" in out
    led = ledgers_of(tree)
    assert list(led) == [B1] and led[B1]["status"] == "stopped" and led[B1]["stopped_cap"] is True
    assert led[B1]["torchrun_exit_code"] == 1 and "no later run is started" in led[B1]["status_note"]
    assert "0 of 5 runs went on" in err


def usr1_when(tree, env, ready, timeout=60):
    """Runs the job, sends USR1 once ready() is true, and returns (stdout, stderr, exit code)."""
    proc = subprocess.Popen(["/bin/bash", "experiments/exp03_track3_baseline/todo9_time.sbatch"], cwd=tree.repo,
                            env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    t0 = time.monotonic()
    while not ready():
        assert proc.poll() is None and time.monotonic() - t0 < timeout, "the job did not get there"
        time.sleep(0.05)
    proc.send_signal(signal.SIGUSR1)
    out, err = proc.communicate(timeout=120)
    return out, err, proc.returncode


def test_7_rev1_usr1_reaches_torchrun_itself_when_it_has_no_child(tree, monkeypatch):
    tree_project(tree, monkeypatch)
    env = tree.env(False, dict(RUN_ARGS, FAKE_SACCT=SACCT_END, FAKE_HANG_ALONE=str(B1)))
    console_ = tree.project / "runs" / "exp03" / f"exp03-todo9-time_j{JOB}" / TL.run_id(B1, JOB) / "console.txt"
    out, err, code = usr1_when(tree, env, lambda: console_.exists() and "hang" in console_.read_text())
    assert code == 1 and "USR1: torchrun (" in out and ") has no child; SIGTERM sent to torchrun" in out, out + err
    led = ledgers_of(tree)
    assert list(led) == [B1] and led[B1]["status"] == "stopped" and led[B1]["torchrun_exit_code"] == 143
    assert len(tree.lines("torchrun_calls.txt")) == 1


def test_7_rev1_usr1_between_runs_starts_no_copy(tree, monkeypatch):
    """USR1 while the ledger of run 2 starts: its copy is never started and its ledger is closed as stopped."""
    tree_project(tree, monkeypatch)
    env = tree.env(False, dict(RUN_ARGS, FAKE_SACCT=SACCT_END, FAKE_SLOW_START="131072"))
    out, err, code = usr1_when(tree, env, lambda: (tree.project / "slow_start").exists())
    assert code == 1, out + err
    assert "USR1: the time limit is 300 s away\nUSR1: no copy is running; nothing is sent" in out
    assert "the copy of B 131072 is not started, its ledger is closed as stopped" in err
    assert [json.loads(x)["env"]["SWEEP_BATCH_TOKENS"] for x in tree.lines("torchrun_calls.txt")] == [str(B1)]
    led = ledgers_of(tree)
    assert sorted(led) == sorted([B1, 131072]) and led[B1]["status"] == "complete"
    second = led[131072]
    assert (second["status"], second["status_detail"], second["stopped_cap"], second["torchrun_exit_code"]) == (
        "stopped", "not_started", True, None)
    assert second["status_note"].startswith(TL.NOT_STARTED) and second["tree_clean_at_end"] is True
    run = tree.project / "runs" / "exp03" / f"exp03-todo9-time_j{JOB}" / second["run_id"]
    assert not (run / "console.txt").exists() and not (run / "gpu_memory.csv").exists()
    assert "0 of 5 runs went on" not in err and "1 of 5 runs went on; no table is made" in err
    assert len(tree.lines("upload_calls.txt")) == 2  # every run that has a ledger


def test_7_rev1_nvidia_smi_fields_that_cannot_be_read_stop_the_job(tree, monkeypatch):
    p = tree_project(tree, monkeypatch)
    work = tree.project / "runs" / "exp03" / f"exp03-todo9-time_j{JOB}"
    for kw, line in ((dict(FAKE_SMI_CLOCK="2026/10/29 10:00:00.000, 1980, 45, [N/A]"),
                      "2026/10/29 10:00:00.000, 1980, 45, [N/A]"),
                     (dict(FAKE_SMI_MEMORY="2026/10/29 10:00:00.000, 1024, 81559"),
                      "2026/10/29 10:00:00.000, 1024, 81559"),
                     (dict(FAKE_SMI_MEMORY="No devices were found"), "No devices were found")):
        res = tree.run("todo9_time.sbatch", dry=False, **RUN_ARGS, **kw)
        assert res.returncode == 1 and "with numbers after the timestamp; nothing is made. It gave:\n" + line in \
            res.stderr, (kw, res.stderr)
        assert not work.exists() and list(p.ledger.iterdir()) == [] and tree.lines("torchrun_calls.txt") == []
    res = tree.run("todo9_time.sbatch", **RUN_ARGS, FAKE_SMI_CLOCK="t, 1980, 45, [N/A]")  # DRY_RUN asks nothing
    assert res.returncode == 0 and "DRY_RUN: nvidia-smi is not asked" in res.stdout


def test_7_rev1_the_table_is_recorded_apart_from_the_other_jobs(tree, monkeypatch):
    """A sacct row of another form keeps other_jobs and tree_clean_at_end out, never the table's SHA-256."""
    tree_project(tree, monkeypatch)
    res = tree.run("todo9_time.sbatch", dry=False, **RUN_ARGS, FAKE_SACCT="5555|exp03-todo8-B1|COMPLETED")
    assert res.returncode == 0, res.stdout + res.stderr
    table = tree.project / "runs" / "exp03" / f"exp03-todo9-time_j{JOB}" / TM.TABLE_FILE
    sha = hashlib.sha256(table.read_bytes()).hexdigest()
    led = ledgers_of(tree)
    assert len(led) == 5 and all(r["time_table_sha256"] == sha and r["time_table_path"] == str(table)
                                 for r in led.values())
    assert all(r["other_jobs"] is None and r["tree_clean_at_end"] is None for r in led.values())
    assert res.stderr.count("WARNING: the end of the job could not be written") == 5
    with pytest.raises(L.LedgerError, match=f"job {JOB} has a table"):
        TL.precheck(tree.ledger, JOB)
    code = [x for x in (EXP / "todo9_time.sbatch").read_text().splitlines() if not x.lstrip().startswith("#")]
    assert [x for x in code if '--time-table-path "' in x] == [
        '            if ! led record --run-id "$rid" --ledger-dir "$LEDGER_DIR" --time-table-path "$TABLE"; then']
    assert code.index('    "${TABLE_CMD[@]}" "${RUNS[@]}" || tcode=$?') < code.index(
        '            if ! led record --run-id "$rid" --ledger-dir "$LEDGER_DIR" --time-table-path "$TABLE"; then') < \
        code.index('END_STATUS=$(git --no-optional-locks status --porcelain)')


def test_7_rev1_hparams_match_false_stops_the_later_runs(tree, monkeypatch):
    tree_project(tree, monkeypatch)
    res = tree.run("todo9_time.sbatch", dry=False, **RUN_ARGS, FAKE_SACCT=SACCT_END, FAKE_BAD_ROW=str(B1))
    assert res.returncode == 1
    led = ledgers_of(tree)
    assert list(led) == [B1] and led[B1]["status"] == "complete" and led[B1]["hparams_match"] is False
    assert (led[B1]["steps_exit"], led[B1]["probe_seconds_exit"]) == (0, 0)
    assert "status complete, steps exit 0, probe exit 0, hparams_match false; no later run is started" in \
        led[B1]["status_note"]
    assert len(tree.lines("torchrun_calls.txt")) == 1 and "0 of 5 runs went on; no table is made" in res.stderr
    assert not (tree.project / "runs" / "exp03" / f"exp03-todo9-time_j{JOB}" / TM.TABLE_FILE).exists()


def path_without(tree, *names):
    """A bin directory of every command on PATH (the stand-ins first) but names: links, so nothing is copied."""
    out = tree.tmp / f"path_without_{'_'.join(names)}"
    out.mkdir()
    for d in [str(tree.bin)] + os.environ["PATH"].split(os.pathsep):
        if not os.path.isdir(d):
            continue
        for f in os.listdir(d):
            src = os.path.join(d, f)
            if f not in names and not (out / f).exists() and os.path.isfile(src) and os.access(src, os.X_OK):
                (out / f).symlink_to(src)
    return str(out)


def test_7_rev1_the_job_name_and_pkill(tree, monkeypatch):
    p = tree_project(tree, monkeypatch)
    work = tree.project / "runs" / "exp03" / f"exp03-todo9-time_j{JOB}"
    for name in (None, "exp03-todo9-s0-dang"):
        res = tree.run("todo9_time.sbatch", dry=False, **dict(RUN_ARGS, SLURM_JOB_NAME=name))
        assert res.returncode == 1 and f"the job name is '{name or ''}', not exp03-todo9-time" in res.stderr
        assert not work.exists() and list(p.ledger.iterdir()) == []
    assert tree.run("todo9_time.sbatch", **dict(RUN_ARGS, SLURM_JOB_NAME="x")).returncode == 0  # not under DRY_RUN
    no_pkill = path_without(tree, "pkill")
    for dry in (True, False):
        res = tree.run("todo9_time.sbatch", dry=dry, **RUN_ARGS, PATH=no_pkill)
        assert res.returncode == 1 and "pkill is not found; USR1 could not stop torchrun" in res.stderr, res.stderr
        assert not work.exists() and list(p.ledger.iterdir()) == []


def test_7_rev1_without_sacct_the_job_warns_and_notes_it(tree, monkeypatch):
    tree_project(tree, monkeypatch)
    res = tree.run("todo9_time.sbatch", dry=False, **RUN_ARGS, FAKE_CUT=str(B1), PATH=path_without(tree, "sacct"))
    assert res.returncode == 1 and "WARNING: sacct is not found; the jobs that ran meanwhile (other_jobs) will not be " \
        "recorded\n" in res.stderr, res.stderr
    assert res.stderr.index("WARNING: sacct is not found") < res.stderr.index("ERROR: B 524288:")  # at the start
    (rec,) = ledgers_of(tree).values()
    assert rec["status"] == "complete" and rec["steps_exit"] == 2  # the cut line ended the job after run 1
    assert rec["other_jobs"] is None and rec["tree_clean_at_end"] is True
    assert rec["status_note"].endswith("; sacct is not found: other_jobs not recorded")


# ----------------------------------------------------------------------------- 8. the files that may change

SHA_KEPT = {  # spec 11-1's and 11-2's files at main 29361ea, except the four of sec. 0
    "scripts/track3_sweep37_tuned.py": "82e25267bf0fc4a1d329c8a9a28bd7eeb9d28a30be5065c1204fd099b964acc2",
    "scripts/track3_sweep37_cbs.py": "0eb59aa2ade88ad720efbfd07b7548fde7fea85fe5dd16a4e50de212a9136003",
    "third_party/modded_nanogpt/track3_37_muonh.py": "0e6bec478444692ce83f3c94f98f3ea1b09a899310bd38360f0637d0f7958403",
    "tests/test_sweep37.py": "aaf6211152256edafa1ac1c5c9df73f6ecf2736b260f0e990a54316fe43d9d67",
    "scripts/track3_muonh_ledger.py": "1f2f15f8ffe7d53db001baa73760de98c974954708abfb3eb1c0d00e038d6fde",
    "scripts/track3_muonh_check.py": "140ce909a761893a0ae9a4462c426801b78f32c890af4fb9430df6ed994c96c3",
    "scripts/track3_muonh_blind_check.py": "613c811a37b0ca6c30aed677f5d619ea5fa6ad5eeebf26b483e19f6eec311cc0",
    "scripts/track3_muonh_recheck.py": "32ab7129fe57c85728dd1b8318548de6a9b0b99d5e9f36c6b9ea7726fc4b8009",
    "scripts/track3_muonh_s0_verdict.py": "fec574a423d4f3fbbd478ecc0f481c9b3769792d273d4e6fb7642b45656f742b",
    "scripts/upload_track3_muonh_wandb.py": "0425ccb457c2f0db3882ab5297a988f913ee0bd52f110432a879ca9fc0322148",
    "experiments/exp03_track3_baseline/todo9_s0_train.sbatch":
        "4dacca2e0ca5bcd08c9d565023b63f5cb3b7f0a8d17835b8af93c64ca4740a1f",
    "experiments/exp03_track3_baseline/todo9_s0_det.sbatch":
        "d6d40543e20678406457a5495ea2c0d369a12c862382d987012b3130243c4ee2",
    "experiments/exp03_track3_baseline/todo9_s0_recheck.sbatch":
        "b30397f6abbf49f25f2d75017d831fe00ca24a70d5c040deb5ee70d6030bb451",
    "experiments/exp03_track3_baseline/todo9_submit.sh":
        "7d45af1929c9fc9afed71c3a832009e22d62ced9bcb19217a0e334037629feb8",
}
CLAUDE_LINE = ("Stream M's time job (decided 2026-10-28, spec 11-3a) has the W&B group `exp03-step5-muonh-time`; its "
               "runs are named `exp03-step5-muonh-time_timing_B<batch tokens>_K240_j<jobid>`, and `job_type` and the "
               "ledger role are `step5_muonh_time`. The stage 0 role `timing` runs in this group, not in the stage 0 "
               "group. Ledger `method` may also be `muonh_dang_interp` (decision 15's 1/2x row, not Dang et al.'s "
               "values).")


def at_base(rel):
    return subprocess.run(["git", "-C", str(REPO), "show", f"{BASE}:{rel}"], capture_output=True,
                          check=True).stdout.decode()


def test_8_claude_md_only_gains_one_line():
    """Against 29361ea no line is removed or moved (other streams may add theirs: spec 11-3b revision 5), and 11-3a's
    line follows the stream M exception (line 115 of 29361ea), then, by spec 11-3b sec. 5 (decision 46-2), 11-3b's;
    each is there once."""
    old, new = at_base("CLAUDE.md").splitlines(), (REPO / "CLAUDE.md").read_text().splitlines()
    rest = iter(new)
    assert all(line in rest for line in old), "a line of 29361ea's CLAUDE.md is gone or moved"
    assert len(old[114].encode()) + 1 == 630 and old[114].startswith("Exception for stream M (MuonH, todo9")
    s2 = "Stream M's stage 2 (decided 2026-10-29, spec 11-3b) "
    assert new.count(CLAUDE_LINE) == 1 and sum(line.startswith(s2) for line in new) == 1
    i = new.index(CLAUDE_LINE)
    assert new[i - 1] == old[114] and new[i + 1].startswith(s2)


def test_8_todo9_md_only_gains_its_end():
    old, new = at_base("experiments/exp03_track3_baseline/todo/todo9.md"), (EXP / "todo" / "todo9.md").read_text()
    assert len(old.splitlines()) == 165 and new.startswith(old) and len(new) > len(old)
    assert "## 段階2の準備：時間の専用job（事前登録、2026-10-28）" in new[len(old):]


def test_8_spec_11_1s_and_11_2s_other_files_are_unchanged():
    assert {rel: hashlib.sha256((REPO / rel).read_bytes()).hexdigest() for rel in SHA_KEPT} == SHA_KEPT
    for rel in SHA_KEPT:
        assert (REPO / rel).read_text() == at_base(rel), rel
