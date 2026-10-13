"""Tests for spec 1-4 (specs/exp01/1-4_p1_figures.md sec. 4): experiments/exp01_pilot/p1_figures.py on synthetic
inputs.

CPU only, no network. The inputs are the synthetic P1 directory of tests/test_p1_check.py with r2 made to differ from
r1; the verdict is written by p1_check.py itself from those inputs (fake W&B), so that the consistency check of sec. 3.3
compares the figures with a verdict in the real format. The figures read a fake W&B that also returns rows without
train/loss (steps 0, 21, 41, 62, 82), as the real API did on 2026-10-13.
"""
import csv
import importlib.util
import json
import types
from pathlib import Path

import matplotlib.pyplot as plt
import pytest
import torch

REPO = Path(__file__).resolve().parents[1]


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


F = load_module(REPO / "experiments" / "exp01_pilot" / "p1_figures.py", "p1_figures")
INPUTS = load_module(REPO / "tests" / "test_p1_check.py", "p1_check_test_inputs")  # make_inputs, J1, J2, COMMIT
J1, J2, COMMIT = INPUTS.J1, INPUTS.J2, INPUTS.COMMIT
NOT_LOGGED = (0, 21, 41, 62, 82)  # steps whose W&B rows carry other keys only
# Final weights of r1; r2 = r1 + SHIFT x (method index + 1). float64, so that the differences are not rounded away.
R1 = {"embed.weight": [[1.0, -2.0], [0.5, 4.0]], "blocks.0.norm1.weight": [1.0, 1.0],
      "blocks.0.qkv.weight": [[0.02, -0.01], [0.03, 0.04]], "blocks.1.qkv.weight": [[0.5, 0.25], [-0.125, 1.0]],
      "norm.weight": [2.0, 2.0]}
SHIFT = {"embed.weight": 2.0 ** -6, "blocks.0.norm1.weight": 0.0, "blocks.0.qkv.weight": 2.0 ** -10,
         "blocks.1.qkv.weight": 2.0 ** -8, "norm.weight": 2.0 ** -9}
FIGS = F.FIGURES


def rid(method, tag):
    return F.PC.run_id(method, tag, J2)


def r2_model(k):
    return {n: torch.tensor(v, dtype=torch.float64) + SHIFT[n] * (k + 1) for n, v in R1.items()}


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """Synthetic inputs with r2 != r1, the verdict p1_check.py writes for them, and the two fake W&B answers."""
    root = tmp_path_factory.mktemp("p1") / "in"
    wandb = INPUTS.make_inputs(F.PC, root)
    for k, m in enumerate(F.PC.OPTIMIZERS):
        torch.save(dict(model={n: torch.tensor(v, dtype=torch.float64) for n, v in R1.items()}),
                   root / "ckpt" / rid(m, "r1") / "final.pt")
        torch.save(dict(model=r2_model(k)), root / "ckpt" / rid(m, "r2") / "final.pt")
        wandb[rid(m, "r2")] = [{s: v + (k + 1) * 2.0 ** -7 * (s % 3) for s, v in wandb[rid(m, "r2")][0].items()}]
        path = root / "ckpt" / rid(m, "r2") / "eval_curve.jsonl"
        lines = INPUTS.read_jsonl(path)
        for i, x in enumerate(lines):
            x["val/loss"] += (k + 1) * 2.0 ** -8 * i
        INPUTS.write_jsonl(path, lines)
    verdict = root.parent / "p1_verdict.json"
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(F.PC, "read_wandb", lambda entity, project, group: wandb)
        assert F.PC.main(["--in-dir", str(root), "--j1-job", str(J1), "--j2-job", str(J2), "--commit", COMMIT,
                          "--out", str(verdict)]) == 0
    api = {name: [{**h, **{s: None for s in NOT_LOGGED}} if h else h for h in hs] for name, hs in wandb.items()}
    return types.SimpleNamespace(root=root, verdict=verdict, wandb=wandb, api=api)


def run(world, out, *extra, verdict=None, wandb=True):
    """(exit code, check JSON) of one in-process call of p1_figures.main."""
    def read_wandb(entity, project, group):
        assert wandb, "W&B read with --no-wandb"
        assert (entity, project, group) == ("hasegawa01-allegheny-college", "soap-cbs", "exp01-pilot-P1-r1")
        return world.api

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(F, "read_wandb", read_wandb)
        code = F.main(["--in-dir", str(world.root), "--j2-job", str(J2), "--commit", COMMIT, "--out-dir", str(out),
                       "--verdict", str(verdict or world.verdict), *extra])
    return code, json.loads((out / "p1_figures_check.json").read_text())


@pytest.fixture(scope="module")
def made(world, tmp_path_factory):
    out = tmp_path_factory.mktemp("figures")
    code, check = run(world, out)
    return types.SimpleNamespace(out=out, code=code, check=check)


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


@pytest.fixture(scope="module")
def figures(world):
    """The five Figure objects built from the synthetic inputs, as main() builds them."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(F, "read_wandb", lambda entity, project, group: world.api)
        data = F.load(world.root, J2, COMMIT, True)
    built = {name: maker(data)[0] for name, maker in zip(FIGS, (F.fig1, F.fig1d, F.fig2, F.fig3, F.fig4))}
    yield built
    for fig in built.values():
        plt.close(fig)


# ----------------------------------------------------------------------------- T1: files and CSV values

def test_t1_files_and_csv_values(world, made):
    assert made.code == 0 and made.check["layout_ok"] and made.check["values_ok"]
    for name in FIGS:
        assert (made.out / f"{name}.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
        assert (made.out / f"{name}.csv").stat().st_size > 0
    led = lambda m, t: json.loads((world.root / "ledger" / f"{rid(m, t)}.json").read_text())

    rows = read_csv(made.out / "p1_fig1_train_loss.csv")
    assert len(rows) == 4 * 2 * 11  # the rows without train/loss are left out
    assert all(float(r["train_loss"]) == world.wandb[r["run_id"]][0][int(r["step"])] for r in rows)
    assert made.check["wandb_steps_without_train_loss"] == {rid(m, t): list(NOT_LOGGED) for m in F.PC.OPTIMIZERS
                                                            for t in ("r1", "r2")}
    for r in read_csv(made.out / "p1_fig1d_train_loss_diff.csv"):
        a, b = (world.wandb[rid(r["method"], t)][0][int(r["step"])] for t in ("r1", "r2"))
        assert (float(r["train_loss_r1"]), float(r["train_loss_r2"]), float(r["abs_diff"])) == (a, b, abs(a - b))

    rows = read_csv(made.out / "p1_fig2_val_loss.csv")
    assert len(rows) == 4 * 2 * 5
    for r in rows:
        (line,) = [x for x in INPUTS.read_jsonl(world.root / "ckpt" / r["run_id"] / "eval_curve.jsonl")
                   if x["kind"] == r["kind"] and x["step"] == int(r["step"])]
        assert r["kind"] in ("point", "final_subset") and float(r["val_loss"]) == line["val/loss"]

    rows = read_csv(made.out / "p1_fig3_step_time.csv")
    assert [(r["method"], r["run"]) for r in rows] == [(m, t) for m in ("adamw", "klsoap")
                                                       for t in ("r1", "r2", "nodiag")]
    for r in rows:
        med = {t: led(r["method"], t)["throughput"]["step_time_median_s"] for t in ("r1", "r2", "nodiag")}
        assert float(r["step_time_median_s"]) == med[r["run"]]
        assert float(r["step_time_median_ms"]) == med[r["run"]] * 1000
        assert float(r["overhead"]) == F.PC.overhead(med["r1"], med["r2"], med["nodiag"])


# ----------------------------------------------------------------------------- T2: titles, labels, source line

def test_t2_titles_labels_source(figures):
    for name, fig in figures.items():
        assert fig.get_suptitle().strip(), name
        for ax in fig.axes:
            assert ax.get_title().strip() and ax.get_xlabel().strip() and ax.get_ylabel().strip(), name
        sources = [t.get_text() for t in fig.texts if t.get_text().startswith("exp01 P1, ")]
        assert len(sources) == 1 and sources[0].startswith(f"exp01 P1, J2 job {J2}, commit {COMMIT[:7]}, "), name


# ----------------------------------------------------------------------------- T3: text layout check

def test_t3_layout_check(figures):
    fig, ax = plt.subplots(figsize=(4, 3), dpi=F.DPI)
    ax.set_title("a title")
    ax.text(0.5, 0.5, "one text", transform=ax.transAxes)
    ax.text(0.5, 0.5, "another text", transform=ax.transAxes)
    fig.text(0.97, 0.5, "beyond the right edge")
    problems = F.text_problems(fig)
    plt.close(fig)
    assert "overlap: 'one text' and 'another text'" in problems
    assert "clipped by the figure edge: 'beyond the right edge'" in problems
    assert {name: F.text_problems(fig) for name, fig in figures.items()} == {name: [] for name in FIGS}


# ----------------------------------------------------------------------------- T4: Figure 4 = per_tensor_diff

def test_t4_weight_diff_is_per_tensor_diff(made):
    rows = read_csv(made.out / "p1_fig4_weight_diff.csv")
    assert len(rows) == 4 * len(R1)
    for k, m in enumerate(F.PC.OPTIMIZERS):
        mine = [r for r in rows if r["method"] == m]
        assert [r["tensor"] for r in mine] == ["model." + n for n in R1]
        assert [r["group"] for r in mine] == ["embedding", "block 0", "block 0", "block 1", "final norm"]
        for r, (n, v) in zip(mine, R1.items()):
            a = torch.tensor(v, dtype=torch.float64)
            d, _ = F.per_tensor_diff([("model." + n, a)], [("model." + n, r2_model(k)[n])])
            assert float(r["rel_diff"]) == d
        assert float(mine[1]["rel_diff"]) == 0.0  # not shown on the log scale; the panel says so


# ----------------------------------------------------------------------------- T5: consistency with the verdict

def test_t5_consistent(made):
    checks = [c for c in made.check["consistency"] if c["ok"] is not None]
    assert made.check["values_ok"] and checks and all(c["ok"] for c in checks)
    assert len(checks) == 1 + 4 * 4 + 2


@pytest.mark.parametrize("change, item", [
    (lambda v: v["1-D"]["methods"]["adamw"].update(overhead=v["1-D"]["methods"]["adamw"]["overhead"] * (1 + 1e-9)),
     ("adamw", "Figure 3 overhead")),
    (lambda v: v["1-C"]["methods"][1]["recorded"]["final_weights_max_rel_diff"].update(tensor="model.norm.weight"),
     ("soap", "Figure 4 max tensor")),
], ids=["overhead", "tensor"])
def test_t5_changed_verdict_value(world, tmp_path, change, item):
    verdict = json.loads(world.verdict.read_text())
    change(verdict)
    path = tmp_path / "changed_verdict.json"
    path.write_text(json.dumps(verdict))
    code, check = run(world, tmp_path / "out", verdict=path)
    assert code == 1 and check["layout_ok"] and not check["values_ok"]
    assert [(c["method"], c["quantity"]) for c in check["consistency"] if c["ok"] is False] == [item]


# ----------------------------------------------------------------------------- T6: --no-wandb

def test_t6_no_wandb(world, tmp_path, capsys):
    code, check = run(world, tmp_path, "--no-wandb", wandb=False)
    stdout = capsys.readouterr().out
    assert code == 0
    for name in F.WANDB_FIGURES:
        assert f"{name}: not made (--no-wandb" in stdout
        assert not (tmp_path / f"{name}.png").exists() and not (tmp_path / f"{name}.csv").exists()
    for name in set(FIGS) - set(F.WANDB_FIGURES):
        assert (tmp_path / f"{name}.png").exists() and (tmp_path / f"{name}.csv").exists()
    skipped = [c for c in check["consistency"] if c["quantity"] == "Figure 1d max"]
    assert len(skipped) == 4 and all(c["ok"] is None for c in skipped) and check["values_ok"]
