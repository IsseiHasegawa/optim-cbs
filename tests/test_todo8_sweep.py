"""Spec 10-5 sec. 10 (exp03 TODO8): the settings table, the training copy's difference from #36's code, the TODO8
ledger, the check with --ref todo8, the plan and the fit with --todo todo8, the job and submit scripts with stand-ins
for nvidia-smi, squeue, sacct, sbatch, df, python and torchrun, and the W&B upload (wandb mocked). CPU only, no
network. The helpers shared with TODO3 come from tests/test_todo3_sweep.py."""
import csv
import difflib
import json
import math
import os
import shlex
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.optim import AdamW

REPO = Path(__file__).resolve().parent.parent
EXP = REPO / "experiments" / "exp03_track3_baseline"
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(EXP))
import test_todo3_sweep as T3  # noqa: E402
import track3_ledger as TL  # noqa: E402
import track3_log  # noqa: E402
import track3_sweep_check as SC  # noqa: E402
import track3_sweep_common as S  # noqa: E402
import track3_sweep_fit as FT  # noqa: E402
import track3_sweep_ledger as SL  # noqa: E402
import track3_sweep_plan as PL  # noqa: E402
import track3_tuned_hparams as HP  # noqa: E402
import upload_track3_sweep_wandb as W  # noqa: E402
import todo8_plot as FIG8  # noqa: E402

B1 = 524288
T = 3.28
EVAL, RECORD = T3.EVAL, T3.RECORD
BATCHES = (131072, 262144, 524288, 1048576, 2097152)
BETA1 = -0.151338259857905
ORIG, COPY = REPO / "scripts" / "track3_sweep36.py", REPO / "scripts" / "track3_sweep36_tuned.py"


# ----------------------------------------------------------------------------- 1. the table

# todo8.md's table, in the order of HP.Hparams: muon_lr, muon_wd, muon_mu, adam_lr_embed, adam_lr_head, adam_lr_scalar,
# adam_beta1, adam_beta2, adam_eps, adam_wd, cooldown_frac, dang_steps, dang_val_loss
EXPECTED = {
    131072: (0.0176777, 0.025, 0.95, 0.494974, 0.00282842, 0.0106066, 0.8, 0.993629, 1e-10, 0.001, 0.8, 13000, 3.2656),
    262144: (0.0210224, 0.05, 0.95, 0.588627, 0.00336358, 0.0126134, 0.8, 0.984992, 1e-10, 0.001, 0.8, 6500, 3.2678),
    524288: (0.025, 0.05, 0.95, 0.7, 0.004, 0.015, 0.8, 0.964645, 1e-10, 0.001, 0.7, 3250, 3.2774),
    1048576: (0.025, 0.1, 0.95, 0.989949, 0.00565685, 0.0212132, 0.8, 0.930539, 1e-10, 0.001, 0.8, 1625, 3.3108),
    2097152: (0.025, 0.1, 0.95, 0.7, 0.004, 0.015, 0.858579, 0.907, 1e-10, 0.001, 0.4, 813, 3.3659),
}
SAVES = {
    131072: [1625, 3250, 4875, 6500, 8125, 9750, 11375, 13000],
    262144: [813, 1625, 2438, 3250, 4063, 4875, 5688, 6500],
    524288: [407, 813, 1219, 1625, 2032, 2438, 2844, 3250],
    1048576: [204, 407, 610, 813, 1016, 1219, 1422, 1625],
    2097152: [102, 204, 305, 407, 509, 610, 712, 813],
}


def test_table_is_todo8s():
    assert list(HP.TABLE) == list(BATCHES)
    assert HP.TABLE == {b: HP.Hparams(*v) for b, v in EXPECTED.items()}
    for row in HP.TABLE.values():
        assert type(row.dang_steps) is int
        assert all(type(v) is float for k, v in row._asdict().items() if k != "dang_steps")
    assert {b: HP.save_steps(r.dang_steps) for b, r in HP.TABLE.items()} == SAVES
    assert tuple(SAVES[B1]) == SL.FULL_SAVE  # TODO2's B_full saved at the same 8 steps of 3,250
    assert HP.hparams(2097152) is HP.TABLE[2097152]
    for b in (65536, 4194304, 524289, None):
        with pytest.raises(SystemExit, match="not in the table"):
            HP.hparams(b)
    with pytest.raises(ValueError):
        HP.save_steps(0)


def test_table_reads_no_torch():
    code = "import sys; sys.path.insert(0, 'scripts'); import track3_tuned_hparams; print('torch' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, check=True).stdout
    assert out.strip() == "False"


# ----------------------------------------------------------------------------- 2. the training copy

REMOVED = [
    "    optimizer1 = AdamW([dict(params=[model.embed.weight], lr=0.7),",
    "                        dict(params=[model.proj.weight], lr=0.004),",
    "                        dict(params=[p for p in model.parameters() if p.ndim < 2], lr=0.015)],",
    "                       betas=(0.8, 0.95), eps=1e-10, weight_decay=0.001, fused=True)",
    "                      lr=0.025, weight_decay=0.05)",
    "    def set_hparams(step, cooldown_frac=0.7):",
]
ADDED = [
    "import json",  # 4: hparams.json
    "import track3_tuned_hparams",  # 1
    "hp = track3_tuned_hparams.hparams(cfg.batch_tokens)",  # 1
    "    optimizer1 = AdamW([dict(params=[model.embed.weight], lr=hp.adam_lr_embed),",  # 2
    "                        dict(params=[model.proj.weight], lr=hp.adam_lr_head),",
    "                        dict(params=[p for p in model.parameters() if p.ndim < 2], lr=hp.adam_lr_scalar)],",
    "                       betas=(hp.adam_beta1, hp.adam_beta2), eps=hp.adam_eps, weight_decay=hp.adam_wd, fused=True)",
    "                      lr=hp.muon_lr, weight_decay=hp.muon_wd, mu=hp.muon_mu)",
    "    def set_hparams(step, cooldown_frac=hp.cooldown_frac):",  # 3
    "    if dist.get_rank() == 0:",  # 4
    '        groups = {name: {k: group.get(k) for k in ("lr", "initial_lr", "weight_decay", "betas", "eps", "mu")}',
    "                  for names, opt in zip(sweep.group_names(optimizers), optimizers)",
    "                  for name, group in zip(names, opt.param_groups)}",
    "        hp_used = dict(batch_tokens=cfg.batch_tokens, row=hp._asdict(),",
    "                       table_file=os.path.abspath(track3_tuned_hparams.__file__),",
    "                       table_sha256=sweep.sha256_file(track3_tuned_hparams.__file__), groups=groups)",
    '        with open(os.path.join(cfg.out, "hparams.json"), "x") as f:',
    '            f.write(json.dumps(hp_used, indent=1) + "\\n")',
    '        print0("tuned_hparams: " + json.dumps(hp_used, sort_keys=True))',
]


def test_the_copy_differs_from_36_only_by_sec_4():
    a, b = ORIG.read_text().splitlines(), COPY.read_text().splitlines()
    removed, added = [], []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op != "equal":
            removed += a[i1:i2]
            added += b[j1:j2]
    assert removed == REMOVED
    assert added == ADDED
    assert len(b) - len(a) == len(ADDED) - len(REMOVED) == 13


def block(path, start, end):
    """The source of path from the line that starts with `start` up to the one that starts with `end`, dedented."""
    text = path.read_text()
    i = text.index(start)
    return textwrap.dedent(text[i:text.index(end, i)])


def muon_class(path):
    ns = dict(torch=torch)
    exec(block(path, "class Muon(", "########################################\n#                Setup"), ns)
    return ns["Muon"]


class Tiny(nn.Module):
    """The parameter kinds #36's optimizer code sorts: embed, blocks (matrices and biases), proj (head and bias)."""

    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(11, 6)
        self.blocks = nn.ModuleList([nn.Linear(6, 6), nn.Linear(6, 12), nn.Linear(12, 6)])
        self.proj = nn.Linear(6, 11)
        self.gains = nn.Parameter(torch.ones(6))


def build(path, model, hp=None):
    ns = dict(model=model, AdamW=AdamW, Muon=muon_class(path), hp=hp)
    exec(block(path, "    # create the optimizer(s)", "    # learning rate schedule"), ns)
    return ns["optimizers"]


def groups(optimizers):
    return [[(type(o).__name__, [id(p) for p in g["params"]], {k: v for k, v in g.items() if k != "params"})
             for g in o.param_groups] for o in optimizers]


def test_the_1x_row_with_beta2_095_builds_36s_optimizers():
    model = Tiny()
    one = HP.TABLE[B1]._replace(adam_beta2=0.95)  # #36's value; the rest of the 1x row is #36's already
    assert groups(build(COPY, model, one)) == groups(build(ORIG, model))
    tuned = groups(build(COPY, model, HP.TABLE[B1]))
    for o36, o8 in zip(groups(build(ORIG, model)), tuned):
        for (_, ids36, g36), (_, ids8, g8) in zip(o36, o8):
            assert ids36 == ids8
            assert {k for k in g36 if g36[k] != g8.get(k)} <= {"betas"}  # 1x: only beta2 differs
    adam, muon = build(COPY, model, HP.TABLE[2097152])
    assert [g["lr"] for g in adam.param_groups] == [0.7, 0.004, 0.015]
    assert {g["betas"] for g in adam.param_groups} == {(0.858579, 0.907)}
    assert [(g["lr"], g["weight_decay"], g["mu"]) for g in muon.param_groups] == [(0.025, 0.1, 0.95)]


def test_the_1x_row_gives_36s_lr_schedule():
    model = Tiny()
    K = 3250
    runs = {}
    for path, hp in ((ORIG, None), (COPY, HP.TABLE[B1])):
        ns = dict(optimizers=build(path, model, hp), train_steps=K, hp=hp)
        exec(block(path, "    def set_hparams", "    eval_steps = "), ns)
        lrs = []
        for step in range(K):
            ns["set_hparams"](step)
            lrs.append([g["lr"] for o in ns["optimizers"] for g in o.param_groups])
        runs[path] = lrs
    assert runs[ORIG] == runs[COPY]
    # 4x: cooldown 0.4, the same formula as the check's
    ns = dict(optimizers=build(COPY, model, HP.TABLE[2097152]), train_steps=813, hp=HP.TABLE[2097152])
    exec(block(COPY, "    def set_hparams", "    eval_steps = "), ns)
    for step in (0, 487, 488, 600, 812):
        ns["set_hparams"](step)
        assert ns["optimizers"][1].param_groups[0]["lr"] == SC.ref_lr(0.025, step, 813, 0.4)


def copy_hparams_json(out, B, hp=None):
    """hparams.json as the copy's rank-0 block writes it (run here on Tiny's optimizers)."""
    hp = hp or HP.TABLE[B]
    optimizers = build(COPY, Tiny(), hp)
    Path(out).mkdir(parents=True, exist_ok=True)
    lines = []
    ns = dict(dist=SimpleNamespace(get_rank=lambda: 0), cfg=SimpleNamespace(batch_tokens=B, out=str(out)), hp=hp,
              track3_tuned_hparams=HP, sweep=S, optimizers=optimizers, os=os, json=json, print0=lines.append)
    exec(block(COPY, "    if dist.get_rank() == 0:\n        groups", "    save_steps = sweep.save_steps"), ns)
    return json.loads((Path(out) / "hparams.json").read_text()), lines


@pytest.mark.parametrize("B", BATCHES)
def test_the_copys_hparams_json_agrees_with_the_table(tmp_path, B):
    used, lines = copy_hparams_json(tmp_path, B)
    assert SC.hparams_mismatches(used, B) == []
    assert used["table_sha256"] == SL.sha256_file(REPO / SL.TABLE) and used["row"] == HP.TABLE[B]._asdict()
    assert sorted(used["groups"]) == ["adamw_g0", "adamw_g1", "adamw_g2", "muon_g0"]
    assert len(lines) == 1 and json.loads(lines[0].split(": ", 1)[1]) == used
    other = BATCHES[(BATCHES.index(B) + 1) % len(BATCHES)]
    assert SC.hparams_mismatches(used, other)  # another batch's row does not match


# ----------------------------------------------------------------------------- 3. the ledger

def make8(root, B, K, job, **kw):
    manifest, pip = T3.ledger_inputs(root)
    work = root / "runs" / f"exp03-todo8-B{B}_j{job}" / "sweep_prod"
    saves = SL.save_steps8(B, K)
    args = dict(save_steps=saves, save_dir=root / "checkpoints" / SL.run_id8(B, K, job)) if saves else {}
    args.update(kw)
    return SL.start_record8(B, K, job, T3.COMMIT, "NVIDIA H100 80GB HBM3", SL.cap_hours8(B, K), manifest,
                            {"torch": "2.14.0"}, pip, work, "host", eval_tokens=EVAL, record_tokens=RECORD,
                            record_enabled=1, **args)


def put_run8(ledger, root, B, K, job, L=None, status="complete", verdict="pass", hparams_match=True, **fields):
    """A TODO8 ledger as finish and the job's check leave it (written directly)."""
    rec = make8(root, B, K, job)
    rec.update(status=status, final_val_loss_full=L, final_val_loss=None if L is None else round(L, 5),
               hparams_match=hparams_match, discarded_tokens=1000, **fields)
    ledger.mkdir(parents=True, exist_ok=True)
    path = ledger / f"{rec['run_id']}.json"
    TL.write_ledger(path, rec, create=True)
    work = Path(rec["work_dir"]).parent
    work.mkdir(parents=True, exist_ok=True)
    if verdict is not None:
        (work / "sweep_check.json").write_text(json.dumps(dict(verdict=verdict)) + "\n")
    return path


def test_ledger_todo8_names_and_fields(tmp_path):
    rec = make8(tmp_path, 2097152, 813, "99999999")
    rid = "exp03-step4-todo8_muonw_B2097152_K813_j99999999"
    assert rec["run_id"] == rid and SL.RUN_ID8.match(rid)
    assert not SL.RUN_ID3.match(rid) and not SL.RUN_ID.match(rid)
    assert len(SL.run_id8(2097152, 9_999_999, "99999999")) <= 64 and len(SL.run_id8(131072, 78125, "99999999")) <= 64
    assert all(rec[k] not in (None, "") for k in SL.REQUIRED_AT_START)
    assert (rec["experiment"], rec["role"], rec["method"], rec["wandb_group"], rec["seed_role"], rec["seed"],
            rec["code_file"], rec["todo"]) == ("exp03", "step4_sweep", "muonw_dang_tuned", "exp03-step4-todo8",
                                               "sweep", "torch_default", "scripts/track3_sweep36_tuned.py", "todo8")
    assert (rec["code_sha256"], rec["common_sha256"], rec["table_sha256"]) == (
        SL.sha256_file(COPY), SL.sha256_file(REPO / "scripts/track3_sweep_common.py"),
        SL.sha256_file(REPO / "scripts/track3_tuned_hparams.py"))
    assert (rec["dang_steps"], rec["dang_val_loss"], rec["is_round1"]) == (813, 3.3659, True)
    assert rec["save_steps"] == SAVES[2097152] and rec["save_dir"] == str(tmp_path / "checkpoints" / rid)
    assert (rec["hparams"], rec["hparams_match"], rec["cap_h"]) == (None, None, 3)
    later = make8(tmp_path, 2097152, 1475, "5")
    assert (later["is_round1"], later["save_steps"], later["save_dir"]) == (False, None, None)


@pytest.mark.parametrize("kw, message", [
    (dict(batch=4194304), "not in scripts/track3_tuned_hparams.py"), (dict(steps=24), "at least 25"),
    (dict(save_steps=None, save_dir=None), r"saves at \[102, 204"), (dict(save_steps=(102, 204)), "saves at"),
    (dict(save_dir=None), "save directory is required"), (dict(steps=1475), "saves nothing"),
    (dict(eval_tokens=13_107_200), "eval tokens"), (dict(record_enabled=0), "record enabled"),
    (dict(probe_seed=1), "no probe seed"), (dict(mode="det"), "check sweep")])
def test_ledger_todo8_settings(kw, message):
    args = dict(check="sweep", mode="prod", batch=2097152, steps=813, eval_tokens=EVAL, record_tokens=RECORD,
                record_enabled=1, save_steps=tuple(SAVES[2097152]), save_dir="/p/checkpoints/x")
    args.update(kw)
    with pytest.raises(SL.LedgerError, match=message):
        SL.check_settings8(args.pop("check"), args.pop("mode"), args.pop("batch"), args.pop("steps"),
                           args.pop("eval_tokens"), args.pop("record_tokens"), args.pop("record_enabled"), **args)


def test_ledger_todo8_save_dir(tmp_path):
    with pytest.raises(SL.LedgerError, match="saves to <\\$PROJECT>/checkpoints/"):
        make8(tmp_path, 131072, 13000, "1", save_dir=tmp_path / "elsewhere" / SL.run_id8(131072, 13000, "1"))
    with pytest.raises(SL.LedgerError, match="saves to"):
        make8(tmp_path, 131072, 13000, "1", save_dir=tmp_path / "checkpoints" / "other")


def test_cap_hours8():
    assert [SL.cap_hours8(b, r.dang_steps) for b, r in HP.TABLE.items()] == [3, 3, 3, 3, 3]
    for b, k in ((131072, 13000), (2097152, 813), (2097152, 1475), (524288, 19475)):
        s = 960 if k == HP.TABLE[b].dang_steps else 0
        assert SL.cap_hours8(b, k) == math.ceil((1.3 * float(SL.run_seconds(b, k)) + 900 + s) / 3600)
    assert SL.cap_hours8(2097152, 1475) == SL.cap_hours(2097152, 1475)  # no save: TODO3's formula


def test_todo2_and_todo3_names_do_not_change(tmp_path):
    assert SL.run_id3(131072, 12900, "1") == "exp03-step4-todo3_muon36_B131072_K12900_j1"
    assert SL.run_id("full", "prod", B1, 3250, "1") == "exp03-step4-todo2_muon36_full_prod_B524288_K3250_j1"
    led = tmp_path / "ledger"
    put_run8(led, tmp_path, B1, 3250, "1", 3.28)
    T3.put_run(led, tmp_path, B1, 3000, "2", 3.29)
    assert [r["run_id"] for r in SL.valid3(led)] == ["exp03-step4-todo3_muon36_B524288_K3000_j2"]
    assert [r["run_id"] for r in SL.valid8(led)] == ["exp03-step4-todo8_muonw_B524288_K3250_j1"]
    assert SL.load_all(led) == []


def finished_run8(tmp_path, B=2097152, K=1475, job="7", final=3.2791234567, hparams=True, ledger=None):
    ledger = ledger or tmp_path / "ledger"
    rec = make8(tmp_path, B, K, job)
    path = SL.start(ledger, rec)
    run = Path(rec["work_dir"])
    (run / "logs").mkdir(parents=True)
    vals = [(s, "4.00000" if s < K else f"{final:.5f}") for s in S.eval_steps(B, K, EVAL)]
    (run / "logs" / "abc.txt").write_bytes(COPY.read_bytes() + b"\n" + b"=" * 100 + b"\n" + "".join(
        f"step:{s}/{K} val_loss:{v} train_time:{s / 10:.3f}s step_avg:1.00ms\n" for s, v in vals).encode())
    (run / "gpu_memory.csv").write_text("t, 100, 81559, 0\n")
    (run / "sweep").mkdir()
    (run / "sweep" / "metrics.jsonl").write_text("")
    (run / "sweep" / "summary.json").write_text(json.dumps(dict(final_val_loss=final, shard_plan=dict(
        discarded_tokens=4321, consumed_tokens=K * B))))
    if hparams:
        used, _ = copy_hparams_json(tmp_path / "hp", B)
        if hparams == "bad":
            used["groups"]["muon_g0"]["weight_decay"] = 0.05
        (run / "sweep" / "hparams.json").write_text(json.dumps(used))
    return path, ledger


@pytest.mark.parametrize("hparams, match", [(True, True), ("bad", False), (False, None)])
def test_ledger_todo8_finish_reads_hparams(tmp_path, hparams, match):
    path, ledger = finished_run8(tmp_path, hparams=hparams)
    assert SL.finish8(ledger, 2097152, 1475, "7", 0, False) == (SL.run_id8(2097152, 1475, "7"), "complete")
    out = TL.read_ledger(path)
    assert out["hparams_match"] is match and (out["hparams"] is None) == (hparams is False)
    assert (out["final_val_loss"], out["final_val_loss_full"], out["discarded_tokens"]) == (3.27912, 3.2791234567,
                                                                                         4321)
    assert out["code_in_log_matches"] is True


def test_ledger_todo8_cli(tmp_path, monkeypatch, capsys):
    led = tmp_path / "ledger"
    assert SL.main(["latest", "--todo", "todo8", "--ledger-dir", str(led)]) == 2
    assert "no valid TODO8 ledger" in capsys.readouterr().out
    assert SL.main(["cap-h", "--todo", "todo8", "--batch-tokens", "2097152", "--train-steps", "813"]) == 0
    assert SL.main(["save-steps", "--batch-tokens", "2097152", "--train-steps", "813"]) == 0
    assert SL.main(["save-steps", "--batch-tokens", "2097152", "--train-steps", "1475"]) == 0
    assert capsys.readouterr().out.splitlines() == ["3", "102,204,305,407,509,610,712,813", ""]
    assert SL.main(["cap-h", "--todo", "todo8", "--batch-tokens", "4194304", "--train-steps", "400"]) == 1
    assert SL.main(["cap-h", "--batch-tokens", "131072", "--train-steps", "12900"]) == 0  # TODO3's default
    assert capsys.readouterr().out.strip() == "3"
    put_run8(led, tmp_path, 131072, 13000, "70", status="stopped_cap", verdict=None, hparams_match=None)
    pre = ["precheck", "--todo", "todo8", "--batch-tokens", "131072", "--train-steps", "13000", "--ledger-dir",
           str(led)]
    assert SL.main(pre) == 1 and "valid ledgers of B 131072 K 13000 exist" in capsys.readouterr().err
    assert SL.main(pre + ["--retry-of-job", "70"]) == 0
    assert "retry of exp03-step4-todo8_muonw_B131072_K13000_j70" in capsys.readouterr().out
    assert SL.main(["precheck", "--batch-tokens", "131072", "--train-steps", "13000", "--ledger-dir", str(led)]) == 0
    capsys.readouterr()  # TODO3's precheck does not see the TODO8 ledger
    put_run8(led, tmp_path, 262144, 6500, "65", 3.27, table_sha256="0" * 64)  # now the first valid ledger
    assert SL.main(["precheck", "--todo", "todo8", "--batch-tokens", "524288", "--train-steps", "3250",
                    "--ledger-dir", str(led)]) == 1
    assert "table_sha256" in capsys.readouterr().err
    assert SL.main(["latest", "--todo", "todo8", "--batch-tokens", "131072", "--train-steps", "13000",
                    "--ledger-dir", str(led)]) == 0
    assert capsys.readouterr().out.split() == ["70", "exp03-step4-todo8_muonw_B131072_K13000_j70", "stopped_cap"]
    monkeypatch.setattr(SL, "add_wandb_tag", lambda ids: [])
    SL.invalidate(led, "65", "a test")
    assert TL.read_ledger(led / f"{SL.run_id8(262144, 6500, '65')}.json")["invalid"] is True
    assert SL.main(pre + ["--retry-of-job", "70"]) == 0


# ----------------------------------------------------------------------------- 4. the check, --ref todo8

def sweep_dir(root, B, K, cooldown=None, hparams="good"):
    """What a run of the copy writes in <SWEEP_OUT>, with the lr of the table's row (or of another cooldown)."""
    row = HP.TABLE.get(B) or HP.TABLE[B1]
    initial = [[row.adam_lr_embed, row.adam_lr_head, row.adam_lr_scalar], [row.muon_lr]]
    cooldown = row.cooldown_frac if cooldown is None else cooldown
    out = root / f"sweep_{B}_{K}_{cooldown}_{hparams}"
    out.mkdir(parents=True)
    steps = S.eval_steps(B, K, EVAL)
    rows = []
    for s in range(K + 1):
        if s in steps:
            rows.append(dict(kind="eval", step=s, tokens=s * B, val_loss=3.3, train_time_s=s / 10))
        if s < K:
            rows.append(dict(kind="lr", step=s, lr=[[SC.ref_lr(v, s, K, cooldown) for v in g] for g in initial]))
    (out / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (out / "summary.json").write_text(json.dumps(dict(finished=True, config=dict(
        batch_tokens=B, train_steps=K, eval_tokens=EVAL, save_steps=[]), shard_plan=dict(consumed_tokens=K * B))))
    if hparams is not None and B in HP.TABLE:
        used, _ = copy_hparams_json(root / f"hp_{out.name}", B)
        if hparams == "mu":
            used["groups"]["muon_g0"]["mu"] = 0.9
        if hparams == "betas":
            used["groups"]["adamw_g1"]["betas"] = [0.8, 0.95]
        (out / "hparams.json").write_text(json.dumps(used))
    return out


@pytest.mark.parametrize("B", BATCHES)
def test_check_todo8_lr_with_the_rows_cooldown(tmp_path, B):
    K = 813 if B == 2097152 else 400
    got = SC.check(sweep_dir(tmp_path, B, K), "todo8")
    assert got["verdict"] == "pass", got["reasons"]
    assert got["cooldown_frac"] == HP.TABLE[B].cooldown_frac and got["lr_mismatches"] == 0
    assert got["hparams_mismatches"] == []
    if HP.TABLE[B].cooldown_frac != 0.7:  # TODO3's cooldown is not this row's
        bad = SC.check(sweep_dir(tmp_path, B, K, cooldown=0.7), "todo8")
        assert bad["verdict"] == "fail" and bad["lr_mismatches"] > 0
        assert any("the schedule of the table" in r for r in bad["reasons"])


@pytest.mark.parametrize("hparams, message", [("mu", "muon_g0 mu 0.9"), ("betas", "adamw_g1 betas"),
                                              (None, "hparams.json cannot be read")])
def test_check_todo8_fails_on_hparams_json(tmp_path, hparams, message):
    got = SC.check(sweep_dir(tmp_path, 2097152, 813, hparams=hparams), "todo8")
    assert got["verdict"] == "fail" and any(message in r for r in got["reasons"]), got["reasons"]
    assert got["lr_mismatches"] == 0


def test_check_todo8_cli_and_the_default(tmp_path, capsys):
    d = sweep_dir(tmp_path, 2097152, 813)
    assert SC.main([str(d), "--ref", "todo8"]) == 0
    assert SC.main([str(d), "--ref-lr", "todo8"]) == 0
    assert SC.main([str(d)]) == 1  # the default is #36's lr: 4x's row is not #36's
    assert "differ from the #36 schedule" in capsys.readouterr().err
    d36 = sweep_dir(tmp_path, B1, 400, hparams=None)  # 1x: the table's lrs and cooldown are #36's
    assert SC.check(d36)["verdict"] == "pass"
    other = sweep_dir(tmp_path, 65536, 100, cooldown=0.7, hparams=None)
    assert "not in scripts/track3_tuned_hparams.py" in SC.check(other, "todo8")["reasons"][0]


# ----------------------------------------------------------------------------- 5. the plan, --todo todo8

@pytest.fixture
def data103(tmp_path):
    return T3.shard_dir(tmp_path / "d103", [100_000_000] * 103)


def ref25(x):
    lo = 25 * math.floor(x / 25)
    return max(25, lo if x - lo < lo + 25 - x else lo + 25)


def expect_next(k_ref, l_ref, l_aim, beta, kmax):
    k = k_ref * math.exp((l_ref - l_aim) / abs(beta))
    return ref25(min(min(max(k, k_ref / 2), 2 * k_ref), kmax))


def rows8(led, data, queue=None):
    return {r["batch_tokens"]: r for r in PL.evaluate8(led, data, queue)["batches"]}


def test_plan_first_runs(tmp_path, data103):
    plan = PL.evaluate8(tmp_path / "none", data103)
    assert [(s["batch_tokens"], s["train_steps"], s["cap_h"]) for s in plan["submit"]] == [
        (131072, 13000, 3), (262144, 6500, 3), (524288, 3250, 3), (1048576, 1625, 3), (2097152, 813, 3)]
    assert [r["batch_tokens"] for r in plan["batches"]] == list(BATCHES)  # no 8x, no 1/8x
    assert plan["extras"] == [] and plan["repro"] == []
    assert plan["beta1"]["value"] == BETA1 == PL.BETA1_TODO8
    assert {r["k_max"] for r in plan["batches"]} == {78475, 39225, 19550, 9775, 4825}


def test_plan_beta1_is_the_constant_and_no_3000_run(tmp_path, data103):
    led = tmp_path / "ledger"
    put_run8(led, tmp_path, B1, 3250, "1", 3.2774)  # at or below T
    put_run8(led, tmp_path, 2097152, 813, "2", 3.3659)
    rows = rows8(led, data103)
    assert rows[B1]["state"] == "next" and rows[B1]["beta"] == BETA1
    assert rows[B1]["next_k"] == expect_next(3250, 3.2774, T + 0.005, BETA1, 19550) != 3000
    assert rows[2097152]["next_k"] == expect_next(813, 3.3659, T - 0.005, BETA1, 4825) == 1475
    assert rows[131072]["next_k"] == 13000  # no batch waits for a 1x run
    put_run8(led, tmp_path, 2097152, 1475, "3", 3.2900)
    r = rows8(led, data103)[2097152]
    bb = PL.ols(T3.pts((813, 3.3659), (1475, 3.29))).beta
    assert r["beta"] == bb and r["beta_reason"].startswith("beta_b")
    assert r["next_k"] == expect_next(1475, 3.29, T - 0.005, bb, 4825)


def test_plan_rules_are_todo3s():
    b1 = PL.beta_one8()
    r = PL.decide8(131072, T3.pts((13000, 3.40)), 78475)
    assert (r["state"], r["next_k"]) == ("next", 26000)  # at most x 2
    r = PL.decide8(131072, T3.pts((13000, 3.15)), 78475)
    assert (r["l_aim"], r["next_k"]) == (T + 0.005, 6500)  # at least / 2
    assert PL.decide8(131072, T3.pts((13000, 3.2850), (26000, 3.2700)), 78475)["state"] == "identified"
    up = T3.pts((813, 3.40), (1475, 3.35), (2900, 3.31), (4000, 3.29))
    assert PL.decide8(2097152, up, 4825)["next_k"] == 4825  # K_max after 4 runs above
    assert PL.decide8(2097152, up + T3.pts((4825, 3.285)), 4825)["state"] == "censored_above"
    assert PL.decide8(2097152, T3.pts((813, 3.40), (4825, 3.30)), 4825)["state"] == "censored_above"
    down = T3.pts((813, 3.25), (406, 3.26), (200, 3.27), (100, 3.275))
    assert PL.decide8(2097152, down, 4825)["next_k"] == 50  # half the smallest K
    assert PL.decide8(2097152, T3.pts((813, 3.40)), 4825) == PL.decide(2097152, T3.pts((813, 3.40)), 4825, b1)
    k, _, _ = PL.next_k(813, 3.29, 3.275, BETA1, 4825, [813, 900])
    assert k == 925  # 25 steps from every K


@pytest.mark.parametrize("diff, verdict", [(0.0056, "pass"), (-0.0056, "pass"), (0.0057, "fail"), (-0.0057, "fail")])
def test_reproduction_check(tmp_path, data103, capsys, diff, verdict):
    assert PL.repro_check(3.2656 + diff, 3.2656)[2] == (verdict == "pass")
    led = tmp_path / "ledger"
    L = round(3.2656 + diff, 10)
    put_run8(led, tmp_path, 131072, 13000, "1", L)
    put_run8(led, tmp_path, 262144, 6500, "2", status="running", verdict=None, hparams_match=None)
    (row,) = PL.evaluate8(led, data103)["repro"]
    assert (row["b"], row["train_steps"], row["final_val_loss"], row["dang_val_loss"], row["verdict"]) == (
        "1/4", 13000, L, 3.2656, verdict)
    assert row["abs_diff_over_sqrt2"] == pytest.approx(abs(diff) / math.sqrt(2), abs=1e-12)
    out = tmp_path / "plan.json"
    assert PL.main(["--todo", "todo8", "--ledger-dir", str(led), "--data-dir", str(data103), "--out", str(out)]) == 0
    text = capsys.readouterr().out
    lines = [x for x in text.splitlines() if x.startswith("reproduction ")]
    assert len(lines) == 1 and lines[0].startswith(f"reproduction 1/4x K 13000: ours {L!r}, Dang et al. 3.2656")
    assert lines[0].endswith(f": {verdict}")
    assert text.splitlines()[0] == f"beta_1: {BETA1} (TODO3's beta_1, a constant (spec 10-5 sec. 8))"


@pytest.mark.parametrize("match, status", [(False, "complete"), (None, "complete"), (False, "failed")])
def test_hparams_match_not_true_stops_the_plan(tmp_path, data103, capsys, match, status):
    led = tmp_path / "ledger"
    put_run8(led, tmp_path, 131072, 13000, "1", 3.27, status=status, hparams_match=match)
    out = tmp_path / "plan.json"
    assert PL.main(["--todo", "todo8", "--ledger-dir", str(led), "--data-dir", str(data103), "--out", str(out)]) == 1
    assert "hparams_match is not true" in capsys.readouterr().err and not out.exists()


def test_plan_waits_premises_and_the_queue(tmp_path, data103):
    led = tmp_path / "ledger"
    put_run8(led, tmp_path, 131072, 13000, "1", 3.27)
    put_run8(led, tmp_path, 262144, 6500, "2", status="stopped_cap", verdict=None, hparams_match=None)
    put_run8(led, tmp_path, B1, 3250, "3", 3.28, verdict="fail")
    rows = rows8(led, data103)
    assert "retry it with todo8_submit.sh retry 2" in rows[262144]["reason"]
    assert "sweep_check.json says fail" in rows[B1]["reason"]
    q = tmp_path / "queue.txt"
    q.write_text("900 exp03-todo8-B131072 PENDING 0:00 3:00:00\n901 exp03-todo3-B2097152 RUNNING 0:01 2:00:00\n")
    rows = rows8(led, data103, q)
    assert rows[131072]["state"] == "wait" and "exp03-todo8-B131072 is in the queue" in rows[131072]["reason"]
    assert rows[2097152]["state"] == "next"  # a TODO3 job is not a TODO8 job
    put_run8(led, tmp_path, 1048576, 1625, "4", 3.31, table_sha256="0" * 64)
    with pytest.raises(PL.PlanError, match="differ in table_sha256"):
        PL.evaluate8(led, data103)
    # the TODO3 plan does not read TODO8 ledgers
    assert [s["train_steps"] for s in PL.evaluate(led, data103)["submit"]] == [12900, 6450, 3000, 1600, 800]


# ----------------------------------------------------------------------------- 6. the fit, --todo todo8

def on_curve8(led, root, kstars, jobs=None):
    """Two runs per batch at K* e^(+-0.2) on L = 3.28 - 0.145 ln(K / K*)."""
    jobs = jobs if jobs is not None else iter(range(100, 1000))
    for B, ks in kstars.items():
        for e in (-0.2, 0.2):
            k = round(ks * math.exp(e))
            put_run8(led, root, B, k, str(next(jobs)), T - 0.145 * math.log(k / ks))


# r = 0.35 (E4), 0.55 (above 0.5), 0.595 (spans 0.6), 0.70 (above 0.6)
KSTARS = {131072: 20000.0, 262144: 7000.0, 524288: 3850.0, 1048576: 2290.75, 2097152: 1603.525}


def test_fit_primary_secondary_e4_and_recorded_only(tmp_path, data103):
    led = tmp_path / "ledger"
    on_curve8(led, tmp_path, KSTARS)
    runs, kst, border, repro = FT.analyse8(led, data103, n_boot=1000)
    pr = border["primary"]
    assert pr["status"] == "done" and border["states"] == {PL.b_text(b): "identified" for b in BATCHES}
    got = {r["batch_tokens"]: r for r in pr["kstar"]}
    for b, ks in KSTARS.items():
        assert got[b]["kstar_steps"] == pytest.approx(ks, rel=1e-9)
        assert got[b]["kstar_over_dang_steps"] == pytest.approx(ks / HP.TABLE[b].dang_steps, rel=1e-9)
    rs = {x["pair"]: x for x in pr["r"]}
    for b, want in ((131072, 0.35), (262144, 0.55), (524288, 0.595), (1048576, 0.70)):
        assert rs[f"r({PL.b_text(b)})"]["r"] == pytest.approx(want, rel=1e-9)
        lo, hi = rs[f"r({PL.b_text(b)})"]["interval"]
        assert lo < want < hi
    assert pr["first_above_0_6"] == "r(2)"
    assert pr["not_determined_within_error"] is True and len(pr["not_determined_flags"]) == 1
    assert "r(1) interval" in pr["not_determined_flags"][0]
    assert border["secondary"]["above_0_5"] == ["r(1/2)", "r(1)", "r(2)"]
    (e4,) = border["e4"]
    assert e4["pair"] == "r(1/4)" and e4["interval"][1] < 0.5
    assert [x["b"] for x in e4["batches"]] == ["1/4", "1/2"]
    side = e4["batches"][0]
    assert side["kstar_over_dang_steps"] == pytest.approx(20000 / 13000)
    assert set(side["hparams_match"].values()) == {True} and len(side["hparams_match"]) == 2
    assert all(v == pytest.approx(1000 / (int(rid.split("_K")[1].split("_")[0]) * 131072))
               for rid, v in side["discarded_fraction_of_consumed"].items())
    assert side["kstar_interval_width_steps"] > 0 and e4["r_interval_width"] > 0
    rec = border["recorded_only"]
    assert "bcrit_tokens" in rec and "bstar_tokens" in rec and rec["bootstrap"]["seed"] == 20261025
    assert rec["bootstrap"]["n"] == 1000 and rec["status"] in ("identified", "not_summarized", "unidentified")
    flat = json.dumps(pr) + json.dumps(border["secondary"]) + json.dumps(border["e4"])
    assert "bcrit" not in flat.lower() and "bstar" not in flat.lower()  # Bcrit is recorded only
    assert len(runs) == 10 and repro == []
    assert "existing_1x" not in border and all(not r["name"] for r in runs)


def test_fit_is_in_progress_while_a_batch_is_open(tmp_path, data103):
    led = tmp_path / "ledger"
    on_curve8(led, tmp_path, {b: k for b, k in KSTARS.items() if b != 131072})
    border = FT.analyse8(led, data103, n_boot=100)[2]
    assert border["primary"]["status"] == "in_progress"
    assert border["primary"]["reasons"][0].startswith("batches still in progress: 1/4x next")


def test_fit_writes_the_four_files_and_the_repro_csv(tmp_path, data103, capsys):
    led = tmp_path / "ledger"
    for job, (b, d) in enumerate(((131072, 0.0056), (262144, -0.0057), (524288, 0.001)), 1):
        put_run8(led, tmp_path, b, HP.TABLE[b].dang_steps, str(job), round(HP.TABLE[b].dang_val_loss + d, 10))
    out = tmp_path / "o"
    assert FT.main(["--todo", "todo8", "--ledger-dir", str(led), "--data-dir", str(data103), "--out-dir",
                    str(out)]) == 0
    assert sorted(p.name for p in out.iterdir()) == ["todo8_border.json", "todo8_kstar.csv", "todo8_repro.csv",
                                                     "todo8_runs.csv"]
    with open(out / "todo8_repro.csv") as f:
        rows = list(csv.DictReader(f))
    assert [(r["b"], r["train_steps"], r["dang_val_loss"], r["verdict"]) for r in rows] == [
        ("1/4", "13000", "3.2656", "pass"), ("1/2", "6500", "3.2678", "fail"), ("1", "3250", "3.2774", "pass")]
    assert float(rows[0]["diff"]) == pytest.approx(0.0056) and float(rows[1]["diff"]) == pytest.approx(-0.0057)
    head = (out / "todo8_kstar.csv").read_text().splitlines()[0]
    assert head.endswith("dang_steps,kstar_over_dang_steps") and "kstar_steps" in head
    border = json.loads((out / "todo8_border.json").read_text())
    assert border["primary"]["status"] == "in_progress" and border["todo"] == "todo8"
    assert "primary: in_progress" in capsys.readouterr().out


# ----------------------------------------------------------------------------- spec 10-5 revision 1: missing pairs

PAIRS = ["r(1/4)", "r(1/2)", "r(1)", "r(2)"]
NEAR_T = (3.2804, 3.2797, 3.2803, 3.2798)  # both sides of T, too close for a bounded interval: unidentified


def unidentified(led, root, B, jobs):
    for k, L in zip(range(HP.TABLE[B].dang_steps, 10**9, 25), NEAR_T):
        put_run8(led, root, B, k, str(next(jobs)), L)


def censored_above_4x(led, root, jobs):
    for k, L in ((813, 3.40), (4825, 3.30)):  # still above T at K_max 4,825 (the 103 shards of data103)
        put_run8(led, root, 2097152, k, str(next(jobs)), L)


def primary_of(tmp_path, data103, kstars, unident=(), censor4=False):
    led, jobs = tmp_path / "ledger", iter(range(100, 1000))
    on_curve8(led, tmp_path, kstars, jobs)
    for B in unident:
        unidentified(led, tmp_path, B, jobs)
    if censor4:
        censored_above_4x(led, tmp_path, jobs)
    return FT.analyse8(led, data103, n_boot=200)[2]["primary"]


def test_a_all_identified_gives_the_first_pair_as_before(tmp_path, data103):
    pr = primary_of(tmp_path, data103, KSTARS)
    assert [e["pair"] for e in pr["expected_pairs"]] == PAIRS and pr["missing_pairs"] == []
    assert pr["expected_pairs"][0]["batches"] == ["1/4", "1/2"]
    # before revision 1: the first r above 0.6 among the pairs there are, r(2) here
    assert next(x["pair"] for x in pr["r"] if x["r"] > 0.6) == "r(2)"
    assert (pr["first_above_0_6"], pr["first_above_0_6_status"], pr["first_above_0_6_among_available"]) == (
        "r(2)", "determined", "r(2)")


def test_b_a_missing_pair_before_the_one_above_leaves_it_undetermined(tmp_path, data103):
    kstars = {131072: 20000.0, 524288: 3850.0, 1048576: 2500.0, 2097152: 1750.0}  # r(1) = 0.649
    pr = primary_of(tmp_path, data103, kstars, unident=(262144,))
    assert pr["status"] == "done"
    assert (pr["first_above_0_6"], pr["first_above_0_6_status"], pr["first_above_0_6_among_available"]) == (
        None, "undetermined: missing pairs", "r(1)")
    assert [(m["pair"], m["reason"]) for m in pr["missing_pairs"]] == [
        ("r(1/4)", "1/2x unidentified"), ("r(1/2)", "1/2x unidentified")]
    assert pr["missing_pairs"][0]["not_identified"] == {"1/2": "unidentified"}


def test_c_a_missing_last_pair_is_not_none_above(tmp_path, data103):
    kstars = {131072: 20000.0, 262144: 10000.0, 524288: 5500.0, 1048576: 3000.0}  # r 0.5, 0.55, 0.545
    pr = primary_of(tmp_path, data103, kstars, censor4=True)
    assert [x["pair"] for x in pr["r"]] == PAIRS[:3] and all(x["r"] <= 0.6 for x in pr["r"])
    assert (pr["first_above_0_6"], pr["first_above_0_6_status"], pr["first_above_0_6_among_available"]) == (
        None, "undetermined: missing pairs", None)
    assert [(m["pair"], m["reason"]) for m in pr["missing_pairs"]] == [("r(2)", "4x censored_above")]


def test_d_all_present_and_none_above(tmp_path, data103):
    kstars = {131072: 20000.0, 262144: 10000.0, 524288: 5500.0, 1048576: 3000.0, 2097152: 1650.0}
    pr = primary_of(tmp_path, data103, kstars)
    assert pr["missing_pairs"] == [] and all(x["r"] <= 0.6 for x in pr["r"])
    assert (pr["first_above_0_6"], pr["first_above_0_6_status"], pr["first_above_0_6_among_available"]) == (
        None, "none_above", None)


def test_e_a_pair_above_before_any_missing_one_is_determined(tmp_path, data103, capsys):
    kstars = {131072: 10000.0, 262144: 7000.0, 1048576: 2000.0, 2097152: 1500.0}  # r(1/4) = 0.7
    pr = primary_of(tmp_path, data103, kstars, unident=(524288,))
    assert [m["pair"] for m in pr["missing_pairs"]] == ["r(1/2)", "r(1)"]
    assert (pr["first_above_0_6"], pr["first_above_0_6_status"], pr["first_above_0_6_among_available"]) == (
        "r(1/4)", "determined", "r(1/4)")
    out = tmp_path / "o"
    assert FT.main(["--todo", "todo8", "--ledger-dir", str(tmp_path / "ledger"), "--data-dir", str(data103),
                    "--out-dir", str(out)]) == 0
    line = next(x for x in capsys.readouterr().out.splitlines() if x.startswith("primary:"))
    assert "r(1/4) (determined; among the pairs there are: r(1/4))" in line
    assert "missing pairs: r(1/2) (1x unidentified); r(1) (1x unidentified)" in line


# ----------------------------------------------------------------------------- spec 10-5 revision 2: the log, recheck8

def tuned_log(code, tuned_line, B, K, final, before=()):
    """A Track 3 log as the copy writes it: the code, the header, sweep_config, tuned_hparams, then the val lines."""
    head = code + b"\n" + ("=" * 100 + "\nRunning PyTorch fake\n" + "=" * 100 + "\n").encode()
    lines = ["sweep_config: {}", *before, tuned_line]
    lines += [f"step:{s}/{K} val_loss:{(final if s == K else 4.0):.5f} train_time:{s / 10:.3f}s step_avg:1.00ms"
              for s in S.eval_steps(B, K, EVAL)]
    return head + "".join(x + "\n" for x in lines).encode()


def test_a_the_tuned_hparams_line_is_not_a_val_loss_line(tmp_path):
    _, (line,) = copy_hparams_json(tmp_path, 1048576)
    assert line.startswith("tuned_hparams: ") and '"dang_val_loss": 3.3108' in line
    log = track3_log.parse(tuned_log(COPY.read_bytes(), line, 1048576, 1625, 3.3109123))
    (trial,) = log.trials
    assert [p.step for p in trial.points] == S.eval_steps(1048576, 1625, EVAL) and trial.malformed == []
    assert trial.last().val_loss == 3.31091 and trial.points[0].val_loss == 4.0
    assert log.code == COPY.read_bytes() + b"\n"


@pytest.mark.parametrize("before", [
    ["x val_loss: 3.31"],  # a line in another form, as before
    [' tuned_hparams: {"dang_val_loss": 3.31}'],  # not at the start of the line
    ['tuned_hparams {"dang_val_loss": 3.31}'],  # not the exact prefix
])
def test_b_other_val_loss_lines_before_step_0_still_fail(tmp_path, before):
    _, (line,) = copy_hparams_json(tmp_path, 1048576)
    with pytest.raises(track3_log.LogError, match="a val_loss line before the first step:0 line"):
        track3_log.parse(tuned_log(COPY.read_bytes(), line, 1048576, 1625, 3.31, before=before))
    data = tuned_log(COPY.read_bytes(), line, 1048576, 1625, 3.31) + b"step:1625/1625 val_loss:3.3 (cut)\n"
    assert track3_log.parse(data).trials[0].malformed == [(data.count(b"\n"), "step:1625/1625 val_loss:3.3 (cut)")]


def failed_run8(tmp_path, monkeypatch, job="49883653", B=1048576, final=3.3109123456):
    """A TODO8 run as job 49883650-49883653 left it: training, saves and check fine, finish failed on the
    tuned_hparams line (finish run here with the parser as it was, without the skipped prefix)."""
    K = HP.TABLE[B].dang_steps
    led = tmp_path / "ledger"
    rec = make8(tmp_path, B, K, job)
    path = SL.start(led, rec)
    run = Path(rec["work_dir"])
    (run / "logs").mkdir(parents=True)
    _, (line,) = copy_hparams_json(run / "sweep", B)
    (run / "logs" / "0f0f.txt").write_bytes(tuned_log(COPY.read_bytes(), line, B, K, final))
    (run / "gpu_memory.csv").write_text("t, 100, 81559, 0\nt, 40123, 81559, 97\n")
    (run / "sweep" / "metrics.jsonl").write_text("".join(json.dumps(dict(
        kind="save", step=s, path=f"{rec['save_dir']}/step{s:06d}.pt", bytes=1380000000, sha256=f"{s:064x}",
        seconds=20.0)) + "\n" for s in SAVES[B]))
    (run / "sweep" / "summary.json").write_text(json.dumps(dict(final_val_loss=final, shard_plan=dict(
        discarded_tokens=4321, consumed_tokens=K * B))))
    (run.parent / "sweep_check.json").write_text(json.dumps(dict(verdict="pass")) + "\n")
    with monkeypatch.context() as m:
        m.setattr(track3_log, "SKIPPED_PREFIXES", ())
        assert SL.finish8(led, B, K, job, 0, False)[1] == "failed"
    rec = TL.read_ledger(path)
    assert rec["status_note"].startswith("the log cannot be read: line ")
    assert rec["status_note"].endswith(": a val_loss line before the first step:0 line")
    return path, led


@pytest.fixture
def wandb_tags(monkeypatch):
    calls = []
    monkeypatch.setattr(SL, "add_wandb_tag", lambda ids, tag=SL.INVALID_TAG: calls.append((ids, tag)) or [])
    return calls


KEPT = ("start_time", "start_epoch", "end_time", "elapsed_s", "torchrun_exit_code", "stopped_cap", "saves",
        "save_steps", "save_dir", "gpu_memory_used_max_mib", "gpu_memory_samples", "gpu_memory_note", "job_id",
        "run_id", "protocol_revision", "code_sha256", "common_sha256", "table_sha256", "hparams")


def test_c_recheck8_judges_the_run_again_and_keeps_the_values_before(tmp_path, monkeypatch, wandb_tags, capsys):
    path, led = failed_run8(tmp_path, monkeypatch)
    old = TL.read_ledger(path)
    assert (old["final_step"], old["final_val_loss"], old["code_in_log_matches"], old["final_val_loss_full"],
            old["hparams_match"]) == (None, None, None, 3.3109123456, True)
    reason = "spec 10-5 revision 2: track3_log.py read the tuned_hparams line as a val_loss line"
    assert SL.main(["recheck8", "--ledger-dir", str(led), "--job", "49883653", "--reason", reason]) == 0
    new = TL.read_ledger(path)
    assert (new["status"], new["status_note"], new["final_step"], new["final_val_loss"], new["n_val_points"],
            new["code_in_log_matches"], new["trials_in_log"]) == ("complete", None, 1625, 3.31091,
                                                                   len(S.eval_steps(1048576, 1625, EVAL)), True, 1)
    assert {k: new[k] for k in KEPT} == {k: old[k] for k in KEPT}
    assert [s["step"] for s in new["saves"]] == SAVES[1048576]
    (c,) = new["corrections"]
    assert c["reason"] == reason and c["commit"] == SL.repo_head() and c["time"]
    assert c["before"] == {k: old[k] for k in SL.RECHECK_FIELDS}
    assert c["after"] == {k: new[k] for k in SL.RECHECK_FIELDS}
    assert c["before"]["status"] == "failed" and c["after"]["status"] == "complete"
    assert wandb_tags == [([new["run_id"]], "ledger_corrected")]
    out = capsys.readouterr().out
    assert "* status: 'failed' -> 'complete'" in out and "  hparams_match: True -> True" in out


def test_d_recheck8_refuses_other_ledgers_and_writes_nothing(tmp_path, monkeypatch, wandb_tags, capsys):
    path, led = failed_run8(tmp_path, monkeypatch)
    reason = "the parser"

    def refused(job, message, reason=reason):
        before = {p: p.read_bytes() for p in led.glob("*.json")}
        assert SL.main(["recheck8", "--ledger-dir", str(led), "--job", job, "--reason", reason]) == 1
        assert message in capsys.readouterr().err
        assert {p: p.read_bytes() for p in led.glob("*.json")} == before and wandb_tags == []

    rec = TL.read_ledger(path)
    for change, message in ((dict(status="complete"), "status 'complete', not failed"),
                            (dict(status_note="the log ends at step 900 of 1625"), "does not start with"),
                            (dict(torchrun_exit_code=1), "torchrun_exit_code 1, not 0"),
                            (dict(stopped_cap=True), "stopped by the time limit"),
                            (dict(wandb_group="exp03-step4-todo3"), "wandb_group"),
                            (dict(corrections=[dict(reason=reason)]), "an entry with the reason")):
        TL.write_ledger(path, dict(rec, **change))
        refused("49883653", message)
    TL.write_ledger(path, rec)
    T3.put_run(led, tmp_path, 131072, 12900, "777", status="failed", verdict=None,
               status_note="the log cannot be read: x", torchrun_exit_code=0, stopped_cap=False)
    refused("777", "0 TODO8 ledgers of job 777")  # a TODO3 ledger
    refused("49883653", "--reason must say", reason=" ")
    assert SL.main(["recheck8", "--ledger-dir", str(led), "--job", "49883653", "--reason", reason]) == 0
    wandb_tags.clear()
    capsys.readouterr()
    refused("49883653", "status 'complete', not failed")  # a second time
    refused("49883653", "status 'complete', not failed", reason="another reason")


def test_e_recheck8_dry_run_writes_nothing(tmp_path, monkeypatch, wandb_tags, capsys):
    path, led = failed_run8(tmp_path, monkeypatch)
    before = path.read_bytes()
    assert SL.main(["recheck8", "--ledger-dir", str(led), "--job", "49883653", "--reason", "the parser",
                    "--dry-run"]) == 0
    out = capsys.readouterr().out
    print(out)  # the --dry-run display of the report (pytest -s)
    assert path.read_bytes() == before and wandb_tags == [] and not list(led.glob("*.tmp"))
    assert out.splitlines()[0] == f"DRY_RUN: {path}" and out.splitlines()[-1] == "DRY_RUN: nothing was written"
    assert "* status: 'failed' -> 'complete'" in out and "* final_val_loss: None -> 3.31091" in out


def test_f_the_plan_uses_the_rechecked_run_as_a_point(tmp_path, monkeypatch, wandb_tags, data103):
    path, led = failed_run8(tmp_path, monkeypatch)
    row = rows8(led, data103)[1048576]
    assert row["state"] == "wait" and "has status failed" in row["reason"] and row["n_points"] == 0
    assert SL.recheck8(led, "49883653", "the parser")[0] == path
    row = rows8(led, data103)[1048576]
    assert row["n_points"] == 1 and row["points"][0]["L"] == 3.3109123456 and row["state"] == "next"
    rec = TL.read_ledger(path)
    assert abs(rec["final_val_loss_full"] - rec["final_val_loss"]) <= PL.LOG_MATCH
    assert PL.evaluate8(led, data103)["repro"][0]["final_val_loss"] == 3.3109123456


# ----------------------------------------------------------------------------- 7. the job and submit scripts

SCRIPTS = ["todo8_run.sbatch", "todo8_submit.sh"]
COPIED = T3.COPIED + ["track3_sweep36_tuned.py", "track3_tuned_hparams.py"]
# torchrun --standalone --nproc_per_node=1 <script>: writes what a run of the copy would write in its directory
FAKE_TORCHRUN8 = """#!REALPY
import hashlib, json, os, sys, time
from pathlib import Path
args = sys.argv[1:]
project = Path(os.environ["PROJECT"])
keep = ("SWEEP_", "PROBE_", "CUBLAS_", "TORCHINDUCTOR_", "TRITON_")
with open(project / "torchrun_calls.txt", "a") as f:
    f.write(json.dumps(dict(argv=args, cwd=os.getcwd(),
                            env={k: v for k, v in sorted(os.environ.items()) if k.startswith(keep)})) + "\\n")
script = args[2]
sys.path.insert(0, str(Path(script).parent))
import track3_sweep_check as SC
import track3_tuned_hparams as HP
B, K = int(os.environ["SWEEP_BATCH_TOKENS"]), int(os.environ["SWEEP_TRAIN_STEPS"])
row = HP.TABLE[B]
final = float(os.environ.get("FAKE_FINAL", "3.2791234567"))
steps = SC.eval_steps(B, K, 65536000)
vals = {s: (final if s == K else 4.0) for s in steps}
Path("logs").mkdir()
with open("logs/0f0f.txt", "wb") as f:
    f.write(Path(script).read_bytes() + b"\\n" + ("=" * 100 + "\\nRunning PyTorch fake\\n" + "=" * 100 + "\\n").encode())
    for s in steps:
        f.write(f"step:{s}/{K} val_loss:{vals[s]:.5f} train_time:{s / 10:.3f}s step_avg:1.00ms\\n".encode())
out = Path("sweep")
out.mkdir()
groups = {n: dict(v, lr=v["initial_lr"]) for n, v in SC.tuned_expected(row).items()}
(out / "hparams.json").write_text(json.dumps(dict(batch_tokens=B, row=row._asdict(), groups=groups)))
initial = [[row.adam_lr_embed, row.adam_lr_head, row.adam_lr_scalar], [row.muon_lr]]
save = [int(x) for x in os.environ.get("SWEEP_SAVE_STEPS", "").split(",") if x]
rows = []
for s in range(K + 1):
    if s in steps:
        rows.append(dict(kind="eval", step=s, tokens=s * B, val_loss=vals[s], train_time_s=s / 10))
    if s in save:
        d = Path(os.environ["SWEEP_SAVE_DIR"])
        d.mkdir(parents=True, exist_ok=True)
        p = d / f"step{s:06d}.pt"
        p.write_bytes(b"save %d" % s)
        rows.append(dict(kind="save", step=s, path=str(p), bytes=p.stat().st_size,
                         sha256=hashlib.sha256(p.read_bytes()).hexdigest(), seconds=0.1))
    if s < K:
        rows.append(dict(kind="lr", step=s, lr=[[SC.ref_lr(v, s, K, row.cooldown_frac) for v in g] for g in initial]))
(out / "metrics.jsonl").write_text("".join(json.dumps(r) + "\\n" for r in rows))
(out / "summary.json").write_text(json.dumps(dict(finished=True, final_val_loss=final, config=dict(
    batch_tokens=B, train_steps=K, eval_tokens=65536000, save_steps=save),
    shard_plan=dict(consumed_tokens=K * B, discarded_tokens=385280))))
gpu = Path("gpu_memory.csv")
for _ in range(100):
    if gpu.exists() and gpu.stat().st_size:
        break
    time.sleep(0.05)
sys.exit(int(os.environ.get("FAKE_EXIT", "0")))
""".replace("REALPY", sys.executable)
FAKE_DF = """#!/bin/sh
echo "Filesystem 1024-blocks Used Available Capacity Mounted on"
echo "ocean 900000000000 1 ${FAKE_DF_KB:-100000000} 1% /ocean"
"""
JOB = "4321"


class Tree:
    """A git repository with the TODO8 files, a $PROJECT (103 train shard headers) and a bin/ of stand-ins."""

    def __init__(self, tmp):
        self.tmp, self.repo, self.bin, self.project = tmp, tmp / "repo", tmp / "bin", tmp / "project"
        for rel in [f"scripts/{n}" for n in COPIED] + [f"experiments/exp03_track3_baseline/{n}" for n in SCRIPTS]:
            (self.repo / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(REPO / rel, self.repo / rel)
        shutil.copytree(REPO / "third_party" / "modded_nanogpt", self.repo / "third_party" / "modded_nanogpt")
        (self.repo / ".gitignore").write_text("logs/\n__pycache__/\n")
        (self.repo / "logs").mkdir()
        git = ["git", "-C", str(self.repo), "-c", "user.name=t", "-c", "user.email=t@t"]
        subprocess.run(["git", "init", "-q", str(self.repo)], check=True)
        subprocess.run(git + ["add", "-A"], check=True)
        subprocess.run(git + ["commit", "-q", "-m", "x"], check=True)
        envbin = self.project / "envs" / "soap" / "bin"
        envbin.mkdir(parents=True)
        self.data = T3.shard_dir(None, [100_000_000] * 103, d=self.project / "data" / "track3" / "fineweb10B")
        (self.project / "data" / "track3" / "manifest_103.json").write_text('{"files": []}\n')
        self.bin.mkdir()
        for path, body in ((envbin / "python", T3.FAKE_PYTHON), (envbin / "torchrun", FAKE_TORCHRUN8),
                           (self.bin / "nvidia-smi", T3.FAKE_NVIDIA_SMI), (self.bin / "squeue", T3.FAKE_SQUEUE),
                           (self.bin / "sbatch", T3.FAKE_SBATCH), (self.bin / "sacct", T3.FAKE_SACCT),
                           (self.bin / "df", FAKE_DF)):
            path.write_text(body)
            path.chmod(0o755)
        self.ledger = self.project / "ledger" / "runs"

    def env(self, dry, extra):
        env = {k: v for k, v in os.environ.items() if not k.startswith(("SLURM", "DRY_RUN", "CAP_H", "RETRY_OF",
                                                                         "FAKE_", "SWEEP_", "PROBE_", "CUBLAS_",
                                                                         "TODO3_", "TODO8_"))}
        env.update(SLURM_SUBMIT_DIR=str(self.repo), SLURM_JOB_ID=JOB, PROJECT=str(self.project), USER="u",
                   PATH=f"{self.bin}:{os.environ['PATH']}", CALLS=str(self.tmp / "sbatch_calls.txt"))
        if dry:
            env["DRY_RUN"] = "1"
        env.update(extra)
        return {k: v for k, v in env.items() if v is not None}

    def run(self, script, *args, dry=True, stdin="", **extra):
        return subprocess.run(["/bin/bash", f"experiments/exp03_track3_baseline/{script}", *args], input=stdin,
                              capture_output=True, text=True, env=self.env(dry, extra), cwd=self.repo, timeout=300)

    def lines(self, name):
        path = self.project / name
        return path.read_text().splitlines() if path.exists() else []

    def sbatch_calls(self):
        path = self.tmp / "sbatch_calls.txt"
        return path.read_text().splitlines() if path.exists() else []

    def put(self, B, K, job, L=None, **kw):
        """A finished TODO8 run in this $PROJECT (its ledger and sweep_check.json)."""
        path = put_run8(self.ledger, self.tmp / "inputs", B, K, job, L, **kw)
        rec = TL.read_ledger(path)
        work = self.project / "runs" / "exp03" / f"exp03-todo8-B{B}_j{job}"
        work.mkdir(parents=True, exist_ok=True)
        if kw.get("verdict", "pass") is not None:
            shutil.copy(Path(rec["work_dir"]).parent / "sweep_check.json", work)
        rec["work_dir"] = str(work / "sweep_prod")
        TL.write_ledger(path, rec)
        return path


@pytest.fixture
def tree(tmp_path):
    return Tree(tmp_path)


ROUND1 = [(b, HP.TABLE[b].dang_steps, 3) for b in BATCHES]


def sbatch_line(B, K, h, retry=""):
    return (f"DRY_RUN: sbatch --job-name=exp03-todo8-B{B} --time={h:02d}:00:00 --export=ALL,TODO8_B={B},TODO8_K={K},"
            f"CAP_H={h},RETRY_OF={retry} experiments/exp03_track3_baseline/todo8_run.sbatch")


@pytest.mark.parametrize("name", SCRIPTS)
def test_scripts_bash_syntax(name):
    assert subprocess.run(["/bin/bash", "-n", str(EXP / name)]).returncode == 0


def test_sbatch_header():
    text = (EXP / "todo8_run.sbatch").read_text().splitlines()
    for line in ["#SBATCH --partition=GPU-shared", "#SBATCH --gpus=h100-80:1", "#SBATCH --no-requeue",
                 "#SBATCH --signal=B:USR1@300", "#SBATCH --output=logs/%x-%j.out"]:
        assert line in text, line
    assert not any(x.startswith(("#SBATCH --time", "#SBATCH --job-name")) for x in text)  # given by todo8_submit.sh


def test_submit_round1_dry_run(tree):
    sacct = "\n".join(["100|exp03-todo8-B131072|01:30:00|billing=2,gres/gpu:h100-80=1,gres/gpu=1",
                       "101|exp03-todo3-B131072|01:00:00|gres/gpu:h100-80=1"])
    res = tree.run("todo8_submit.sh", "round1", FAKE_SACCT=sacct)
    assert res.returncode == 0, res.stderr
    print(res.stdout)  # the round1 display of the report (pytest -s)
    assert T3.dry_lines(res.stdout, "DRY_RUN: sbatch") == [sbatch_line(*r) for r in ROUND1]
    for b, k, h in ROUND1:
        assert f"B {b} K {k}: saves {','.join(map(str, SAVES[b]))} (CAP_H {h} h)" in res.stdout
    assert "caps of the jobs to submit now: 30 SU" in res.stdout and "  spent: 3.00 SU" in res.stdout
    assert "exp03-todo3-B131072" not in res.stdout and "ledger check: no TODO8 ledger" in res.stdout
    assert "do not pull in ~/soap-cbs until every TODO8 job" in res.stdout and tree.sbatch_calls() == []
    res = tree.run("todo8_submit.sh", "round1", FAKE_QUEUE="555 exp03-todo8-B524288 PENDING 0:00 3:00:00")
    assert res.returncode == 1 and "a TODO8 job is in the queue" in res.stderr
    res = tree.run("todo8_submit.sh", "round1", FAKE_QUEUE="555 exp03-todo3-B524288 PENDING 0:00 3:00:00")
    assert res.returncode == 0  # a TODO3 job does not block TODO8
    path = tree.put(B1, 3250, "60", 3.2774)
    res = tree.run("todo8_submit.sh", "round1")
    assert res.returncode == 1 and "1 TODO8 ledgers exist" in res.stderr
    rec = TL.read_ledger(path)
    rec["invalid"] = True
    TL.write_ledger(path, rec)
    res = tree.run("todo8_submit.sh", "round1")
    assert res.returncode == 1 and "1 TODO8 ledgers exist" in res.stderr  # an invalid ledger counts too
    for args in (("retry",), ("retry", "x"), ("round2",), ("next", "1"), ()):
        res = tree.run("todo8_submit.sh", *args)
        assert res.returncode == 1 and "usage:" in res.stderr, args


@pytest.mark.parametrize("B", BATCHES)
def test_run_dry_run_of_a_first_run_saves(tree, B):
    K = HP.TABLE[B].dang_steps
    res = tree.run("todo8_run.sbatch", TODO8_B=str(B), TODO8_K=str(K), CAP_H="3", FAKE_LIMIT="3:00:00",
                   CUBLAS_WORKSPACE_CONFIG=":4096:8", SWEEP_EVAL_TOKENS="1", PROBE_SEED="1", SWEEP_SAVE_STEPS="5")
    assert res.returncode == 0, res.stderr
    if B == 2097152:
        print(res.stdout)
    (line,) = T3.dry_lines(res.stdout, "DRY_RUN: run sweep:")
    cwd, env, argv = T3.run_line(line)
    work = tree.project / "runs" / "exp03" / f"exp03-todo8-B{B}_j{JOB}"
    rid = SL.run_id8(B, K, JOB)
    save = ",".join(map(str, SAVES[B]))
    assert cwd == f"{work}/sweep_prod"
    assert argv[1:] == ["--standalone", "--nproc_per_node=1", f"{tree.repo}/scripts/track3_sweep36_tuned.py"]
    assert env == dict(SWEEP_BATCH_TOKENS=str(B), SWEEP_TRAIN_STEPS=str(K), SWEEP_RECORD="1",
                       TORCHINDUCTOR_CACHE_DIR=f"{cwd}/inductor_cache", TRITON_CACHE_DIR=f"{cwd}/triton_cache",
                       SWEEP_SAVE_STEPS=save, SWEEP_SAVE_DIR=f"{tree.project}/checkpoints/{rid}")
    (ledger,) = T3.dry_lines(res.stdout, "DRY_RUN: ledger:")
    words = shlex.split(ledger.split(":", 1)[1])
    assert words[words.index("--todo") + 1] == "todo8" and words[words.index("--cap-h") + 1] == "3"
    assert words[words.index("--save-steps") + 1] == save
    assert words[words.index("--save-dir") + 1] == f"{tree.project}/checkpoints/{rid}"
    assert f"check: {tree.project}/envs/soap/bin/python scripts/track3_sweep_check.py --ref todo8 {cwd}/sweep" in \
        res.stdout
    assert "DRY_RUN: CUBLAS_WORKSPACE_CONFIG is not set" in res.stdout and f"saves: {save}" in res.stdout
    assert "no valid TODO8 ledger yet" in res.stdout and not tree.ledger.exists() and not work.exists()
    assert not (tree.project / "checkpoints").exists()


def test_run_dry_run_of_a_later_run_does_not_save(tree):
    h = SL.cap_hours8(2097152, 1475)
    res = tree.run("todo8_run.sbatch", TODO8_B="2097152", TODO8_K="1475", CAP_H=str(h), FAKE_LIMIT=f"{h}:00:00")
    assert res.returncode == 0, res.stderr
    (line,) = T3.dry_lines(res.stdout, "DRY_RUN: run sweep:")
    _, env, _ = T3.run_line(line)
    assert not any(k.startswith("SWEEP_SAVE") for k in env)
    (ledger,) = T3.dry_lines(res.stdout, "DRY_RUN: ledger:")
    assert "--save-steps" not in ledger and "saves: none" in res.stdout and "free under" not in res.stdout


def test_run_refusals(tree):
    ok = dict(TODO8_B="2097152", TODO8_K="813", CAP_H="3", FAKE_LIMIT="3:00:00")
    for kw, err in ((dict(CAP_H="2"), "the rule gives 3"), (dict(TODO8_B="4194304"), "not in scripts/track3_tuned"),
                    (dict(TODO8_K="24"), "at least 25"), (dict(FAKE_LIMIT="2:00:00"), "time limit is '2:00:00'"),
                    (dict(RETRY_OF="x"), "RETRY_OF must be"), (dict(FAKE_DF_KB="10781250"), "saves need more than"),
                    (dict(FAKE_DF_KB="x"), "gave no free space")):
        args = dict(ok)
        args.update(kw)
        res = tree.run("todo8_run.sbatch", **args)
        assert res.returncode == 1 and err in res.stderr, (kw, res.stderr)
    res = tree.run("todo8_run.sbatch", **dict(ok, FAKE_DF_KB="10781251"))  # 1 KB more than 8 x 1.38 GB
    assert res.returncode == 0, res.stderr
    save_dir = tree.project / "checkpoints" / SL.run_id8(2097152, 813, JOB)
    save_dir.mkdir(parents=True)
    res = tree.run("todo8_run.sbatch", **ok)
    assert res.returncode == 1 and f"{save_dir} exists" in res.stderr
    shutil.rmtree(tree.project / "checkpoints")
    tree.put(B1, 3250, "60", 3.2774, table_sha256="0" * 64)  # the first valid ledger has another table
    res = tree.run("todo8_run.sbatch", **ok)
    assert res.returncode == 1 and "differs from the first valid TODO8 ledger" in res.stderr
    shutil.rmtree(tree.ledger)
    tree.put(2097152, 813, "61", 3.3659)
    res = tree.run("todo8_run.sbatch", **ok)
    assert res.returncode == 1 and "valid ledgers of B 2097152 K 813 exist" in res.stderr


def test_submit_next_and_retry_dry_run(tree):
    for job, (B, K, L) in enumerate([(131072, 13000, 3.2700), (262144, 6500, 3.2850), (B1, 3250, 3.2774),
                                     (1048576, 1625, 3.3108)], 61):
        tree.put(B, K, str(job), L)
    tree.put(2097152, 813, "65", status="stopped_cap", verdict=None, hparams_match=None)
    res = tree.run("todo8_submit.sh", "next", FAKE_QUEUE="555 exp03-todo8-B262144 RUNNING 0:10 3:00:00")
    assert res.returncode == 0, res.stderr
    plan = PL.evaluate8(tree.ledger, tree.data, None)
    want = [(s["batch_tokens"], s["train_steps"], s["cap_h"]) for s in plan["submit"] if s["batch_tokens"] != 262144]
    got = T3.dry_lines(res.stdout, "DRY_RUN: sbatch")
    assert got == [sbatch_line(*w) for w in want] and len(got) == 3  # 1/4x, 1x, 2x
    for b, k, h in want:
        assert f"B {b} K {k}: saves none (CAP_H {h} h)" in res.stdout
    assert "1/2x B 262144: wait" in res.stdout and "retry it with todo8_submit.sh retry 65" in res.stdout
    repro = [x for x in res.stdout.splitlines() if x.startswith("reproduction ")]
    assert len(repro) == 4 and any(x.startswith("reproduction 2x K 1625: ours 3.3108") for x in repro)
    assert not (tree.project / "runs" / "exp03" / "todo8_plans").exists()
    res = tree.run("todo8_submit.sh", "retry", "65")
    assert res.returncode == 0, res.stderr
    assert T3.dry_lines(res.stdout, "DRY_RUN: sbatch") == [sbatch_line(2097152, 813, 3, "65")]
    assert f"B 2097152 K 813: saves {','.join(map(str, SAVES[2097152]))} (CAP_H 3 h)" in res.stdout
    assert "never because of its values" in res.stdout
    for job, err in (("61", "is complete"), ("99", "0 TODO8 ledgers of job 99")):
        res = tree.run("todo8_submit.sh", "retry", job)
        assert res.returncode == 1 and err in res.stdout + res.stderr, job
    res = tree.run("todo8_submit.sh", "retry", "65", FAKE_QUEUE="9 exp03-todo8-B2097152 PENDING 0:00 3:00:00")
    assert res.returncode == 1 and "is in the queue" in res.stderr
    tree.put(B1, 4000, "70", 3.27, code_sha256="0" * 64)
    res = tree.run("todo8_submit.sh", "next")
    assert res.returncode == 1 and "differ in code_sha256" in res.stderr


def test_submit_next_keeps_the_plan(tree):
    (tree.bin / "date").write_text('#!/bin/sh\necho 20261027T120000Z\n')
    (tree.bin / "date").chmod(0o755)
    for job, b in enumerate(BATCHES, 61):
        tree.put(b, HP.TABLE[b].dang_steps, str(job), HP.TABLE[b].dang_val_loss)
    res = tree.run("todo8_submit.sh", "next", dry=False, stdin="yes\n")
    assert res.returncode == 0, res.stderr
    keep = next((tree.project / "runs" / "exp03" / "todo8_plans").glob("plan_20261027T120000Z_*.json"))
    assert f"plan kept: {keep}" in res.stdout
    plan = json.loads(keep.read_text())
    assert plan["todo"] == "todo8" and len(plan["submit"]) == len(tree.sbatch_calls()) == 5
    assert all("TODO8_B=" in c and "todo8_run.sbatch" in c for c in tree.sbatch_calls())


def test_run_real_runs(tree):
    res = tree.run("todo8_run.sbatch", dry=False, TODO8_B="2097152", TODO8_K="813", CAP_H="3", FAKE_LIMIT="3:00:00",
                   CUBLAS_WORKSPACE_CONFIG=":4096:8", FAKE_FINAL="3.3659123")
    assert res.returncode == 0, res.stdout + res.stderr
    (call,) = [json.loads(x) for x in tree.lines("torchrun_calls.txt")]
    assert "CUBLAS_WORKSPACE_CONFIG" not in call["env"] and call["env"]["SWEEP_SAVE_STEPS"] == "102,204,305,407,509," \
        "610,712,813"
    rid = SL.run_id8(2097152, 813, JOB)
    rec = TL.read_ledger(tree.ledger / f"{rid}.json")
    assert (rec["status"], rec["final_val_loss_full"], rec["hparams_match"], rec["is_round1"]) == (
        "complete", 3.3659123, True, True)
    assert [s["step"] for s in rec["saves"]] == SAVES[2097152]
    assert rec["save_dir"] == str(tree.project / "checkpoints" / rid)
    work = tree.project / "runs" / "exp03" / f"exp03-todo8-B2097152_j{JOB}"
    check = json.loads((work / "sweep_check.json").read_text())
    assert check["verdict"] == "pass" and check["cooldown_frac"] == 0.4 and len(check["saves"]) == 8
    assert len(tree.lines("upload_calls.txt")) == 1
    plan = PL.evaluate8(tree.ledger, tree.data)
    assert plan["repro"][0]["verdict"] == "pass" and plan["repro"][0]["final_val_loss"] == 3.3659123
    # a later run of the same batch: no saves
    h = SL.cap_hours8(2097152, 1475)
    res = tree.run("todo8_run.sbatch", dry=False, TODO8_B="2097152", TODO8_K="1475", CAP_H=str(h),
                   FAKE_LIMIT=f"{h}:00:00", SLURM_JOB_ID="4322")
    assert res.returncode == 0, res.stdout + res.stderr
    rec = TL.read_ledger(tree.ledger / f"{SL.run_id8(2097152, 1475, '4322')}.json")
    assert (rec["status"], rec["save_steps"], rec["saves"], rec["hparams_match"]) == ("complete", None, None, True)


# ----------------------------------------------------------------------------- 8. W&B

def test_wandb_names_of_a_todo8_run(tmp_path, monkeypatch):
    path, ledger = finished_run8(tmp_path)
    SL.finish8(ledger, 2097152, 1475, "7", 0, False)
    fake = T3.FakeWandb()
    monkeypatch.setitem(sys.modules, "wandb", fake)
    assert W.upload(path) == 0
    kw = fake.calls[0]
    rid = "exp03-step4-todo8_muonw_B2097152_K1475_j7"
    assert (kw["id"], kw["name"], kw["group"], kw["job_type"], kw["entity"], kw["project"]) == (
        rid, rid, "exp03-step4-todo8", "step4_sweep", "hasegawa01-allegheny-college", "soap-cbs")
    assert kw["config"]["method"] == "muonw_dang_tuned" and kw["config"]["hparams_match"] is True
    assert TL.read_ledger(path)["wandb_status"] == "ok"


# ----------------------------------------------------------------------------- spec 10-5 revision 3: the figure

def test_figure8_writes_png_and_pdf(tmp_path, capsys):
    out = tmp_path / "fig" / "todo8_kstar.png"
    assert FIG8.main(["--kstar", str(EXP / "results" / "todo8_kstar.csv"), "--border",
                      str(EXP / "results" / "todo8_border.json"), "--kstar3", str(EXP / "results" / "todo3_kstar.csv"),
                      "--out", str(out)]) == 0
    assert capsys.readouterr().out.split() == [str(out), str(out.with_suffix(".pdf"))]
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" and out.with_suffix(".pdf").read_bytes()[:5] == b"%PDF-"


def identified(path):
    with open(path, newline="") as f:
        return [r for r in csv.DictReader(f) if r["state"] == "identified"]


def test_figure8_labels_come_from_the_result_files():
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_hex
    tuned, pairs, border, before = FIG8.load(FIG8.KSTAR, FIG8.BORDER, FIG8.KSTAR3)
    fig = FIG8.draw(tuned, pairs, border, before)
    ax, bx = fig.axes
    drawn = [(t.get_text(), to_hex(t.get_color()), t.get_fontweight()) for t in ax.texts
             if t.get_text().startswith("\u00d7") and "\n" not in t.get_text()]
    values = [t.get_text() for t in ax.texts if t.get_text()[0].isdigit()]
    tokens = [t.get_text() for t in bx.texts]
    foot = fig._supxlabel.get_text()
    plt.close(fig)
    # (b) the ratios of primary.r, orange where above 0.6, a dagger where the interval spans 0.6
    assert [d[0] for d in drawn] == ["\u00d70.50", "\u00d70.54", "\u00d70.61\u2020", "\u00d70.66"]
    assert [d[0] for d in drawn if d[1] == FIG8.ORANGE and d[2] == "bold"] == ["\u00d70.61\u2020", "\u00d70.66"]
    assert all(d[1] == FIG8.INK and d[2] == "normal" for d in drawn[:2])
    assert [d[0] for d in drawn if "\u2020" in d[0]] == ["\u00d70.61\u2020"]
    assert [e["r"] for e in border["primary"]["r"]] == [r for _, _, r, _ in pairs]
    # the values on the tuned points only, from todo8_kstar.csv
    rows8 = identified(EXP / "results" / "todo8_kstar.csv")
    assert values == [f"{round(float(r['kstar_steps'])):,}" for r in rows8]
    assert tokens == [f"{float(r['kstar_steps']) * int(r['batch_tokens']) / 1e9:.2f}B" for r in rows8]
    assert values == ["11,882", "5,976", "3,202", "1,953", "1,280"]
    rows3 = identified(EXP / "results" / "todo3_kstar.csv")
    assert [p["k"] for p in before] == [float(r["kstar_steps"]) for r in rows3]
    assert "(tuned: 2 runs per batch; 2026-10-27)." in foot
    assert foot.count("\n") <= 1 and (foot.count("\n") == 0 or "\nThe settings changed" in foot)


def copy_results(tmp_path):
    for name in ("todo8_kstar.csv", "todo8_border.json", "todo3_kstar.csv"):
        shutil.copy(EXP / "results" / name, tmp_path / name)
    return tmp_path / "todo8_kstar.csv", tmp_path / "todo8_border.json", tmp_path / "todo3_kstar.csv"


def edit_csv(path, change):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    fields = list(rows[0])
    for r in rows:
        r.update(change(r) or {})
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def edit_border(path, change):
    border = json.loads(path.read_text())
    change(border)
    path.write_text(json.dumps(border))


@pytest.mark.parametrize("case, message", [
    ("status", "primary.status 'not_done', not done"),
    ("b8", "b 2 and batch_tokens 1048577 disagree"),
    ("b3", "b 2 and batch_tokens 1048577 disagree"),
    ("no_1x_8", "no identified 1x row"),
    ("no_1x_3", "no identified 1x row"),
    ("pair", "r\\(2\\): 2x or 4x is not an identified tuned point"),
    ("above", "r\\(1/2\\): r 0.5358721536095515 and above_0_6 True disagree"),
])
def test_figure8_stops(tmp_path, capsys, case, message):
    k8, border, k3 = copy_results(tmp_path)
    if case == "status":
        edit_border(border, lambda d: d["primary"].update(status="not_done"))
    elif case in ("b8", "b3"):
        edit_csv(k8 if case == "b8" else k3, lambda r: {"batch_tokens": "1048577"} if r["b"] == "2" else None)
    elif case in ("no_1x_8", "no_1x_3"):
        edit_csv(k8 if case == "no_1x_8" else k3, lambda r: {"state": "not_added"} if r["b"] == "1" else None)
    elif case == "pair":
        edit_csv(k8, lambda r: {"state": "not_added"} if r["b"] == "4" else None)
    elif case == "above":
        edit_border(border, lambda d: d["primary"]["r"][1].update(above_0_6=True))
    with pytest.raises(FIG8.PlotError, match=message):
        FIG8.load(k8, border, k3)
    out = tmp_path / "out.png"
    assert FIG8.main(["--kstar", str(k8), "--border", str(border), "--kstar3", str(k3), "--out", str(out)]) == 1
    assert capsys.readouterr().err.startswith("STOP: ") and not out.exists()


def test_figure8_legends_and_moved_labels():
    """Spec 10-5 revision 3, addendum: the legends' order and words, and the labels moved off the curve before the
    tuning."""
    import matplotlib.pyplot as plt
    tuned, pairs, border, before = FIG8.load(FIG8.KSTAR, FIG8.BORDER, FIG8.KSTAR3)
    fig = FIG8.draw(tuned, pairs, border, before)
    ax, bx = fig.axes
    legends = [[t.get_text() for t in a.get_legend().get_texts()] for a in (ax, bx)]
    place = {t.get_text(): (t.xyann, t.get_ha(), t.get_va()) for a in (ax, bx) for t in a.texts
             if "\n" not in t.get_text()}
    note = next(t.get_text() for t in ax.texts if "\n" in t.get_text())
    plt.close(fig)
    assert legends == [["After: per-batch tuned settings (Dang et al.)",
                        "Before: Track 3 public settings at every batch",
                        "Perfect scaling (2× batch → ½ steps), through tuned 1×"],
                       ["After (per-batch tuned), 95% CI", "Before (one setting for all), 95% CI",
                        "Same tokens as tuned 1×"]]
    # addendum 5: the error bars on a fourth, last line of the note; the first line as before the addendum
    lines = note.splitlines()
    assert len(lines) == 4 and lines[3] == "Error bars: 95% CI." and lines[0].endswith("perfect scaling = ×0.50.")
    assert place["11,882"] == ((-8, -6), "right", "top") and place["5,976"] == ((8, 6), "left", "bottom")
    assert place["×0.50"] == ((-4, -10), "right", "top") and place["×0.54"] == ((4, 10), "left", "bottom")
    assert place["1.56B"] == place["1.57B"] == ((0, -12), "center", "top")
    assert place["2.68B"] == ((0, 24), "center", "bottom") and place["2.05B"] == ((0, 20), "center", "bottom")


def test_figure8_has_no_todo_or_record_number():
    """Spec 10-5 revision 3, addendum 6: no TODO and no record number anywhere in the figure's text (title, axis
    titles and labels, ticks, legends, notes, value and ratio labels, footnote); the footnote names no file."""
    import matplotlib.pyplot as plt
    from matplotlib.text import Text
    tuned, pairs, border, before = FIG8.load(FIG8.KSTAR, FIG8.BORDER, FIG8.KSTAR3)
    fig = FIG8.draw(tuned, pairs, border, before)
    fig.canvas.draw()  # the tick labels are made when drawn
    texts = [t.get_text() for t in fig.findobj(Text) if t.get_text()]
    plt.close(fig)
    assert FIG8.TITLE in texts and any(t.startswith("(a) ") for t in texts) and "1.56B" in texts
    assert any(t.startswith("K* from least squares") for t in texts) and any("Batch size" in t for t in texts)
    assert any(t.startswith("Steps to reach") for t in texts) and any(t.startswith("After: ") for t in texts)
    assert [t for t in texts if "TODO" in t or "todo" in t or "#36" in t] == []
    assert not any(".csv" in t or ".json" in t or "results/" in t for t in texts)
