"""Log the Mac reproduction check to W&B.

Compares experiments/results (original, from the shared Overleaf project)
with experiments/results_rerun_mac (local re-run), logs a comparison table,
and uploads the re-run JSON files as an artifact.
Run from the paper/ directory.
"""
import json
import platform
from pathlib import Path

import numpy
import torch
import wandb

ORIG = Path("experiments/results")
RERUN = Path("experiments/results_rerun_mac")
FILES = ["general_curvature.json", "hyperball_state_probe.json", "soap_joint_memory.json",
         "soap_main_default.json", "soap_epsilon_control.json", "soap_basis_frozen_control.json"]
SKIP = ("elapsed", "sha", "python", "numpy", "torch", "platform", "environment", "time", "mantissa")
REL, ABS = 1e-4, 1e-9  # differences below these are treated as floating-point noise


def leaves(x, path=""):
    if isinstance(x, dict):
        for k, v in x.items():
            if not any(s in k.lower() for s in SKIP):
                yield from leaves(v, f"{path}.{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from leaves(v, f"{path}[{i}]")
    elif isinstance(x, (int, float)) and not isinstance(x, bool):
        yield path, float(x)


def compare(name):
    a = dict(leaves(json.loads((ORIG / name).read_text())))
    b = dict(leaves(json.loads((RERUN / name).read_text())))
    common = a.keys() & b.keys()
    bad = [k for k in common if abs(a[k] - b[k]) > ABS and abs(a[k] - b[k]) > REL * abs(a[k])]
    missing = len(a.keys() ^ b.keys())
    verdict = "MATCH" if not bad and missing == 0 else "CHECK"
    return [name, verdict, len(common), len(bad), missing, ", ".join(sorted(bad)[:3])]


run = wandb.init(
    entity="hasegawa01-allegheny-college", project="soap-cbs",
    group="reproduction", name="mac_rerun_2026-09-22", job_type="reproduction",
    config=dict(machine=platform.platform(), python=platform.python_version(),
                numpy=numpy.__version__, torch=torch.__version__,
                source="Shared Overleaf snapshot 2026-09-22"),
)

rows = [compare(f) for f in FILES]
run.log({"comparison": wandb.Table(
    columns=["file", "verdict", "values_compared", "mismatches", "keys_only_in_one", "example_mismatches"],
    data=rows)})

# Key number from the paper: scaled deficit B(1-R) at B=16384 (theory 2.128).
joint = json.loads((RERUN / "soap_joint_memory.json").read_text())
for curve in joint["curves"]:
    if curve.get("batch") == 16384:
        run.summary["joint_B16384_scaled_deficit"] = curve["scaled_deficit_mean"]
        run.summary["joint_B16384_seed_sd"] = curve["scaled_deficit_seed_sd"]
run.summary["joint_theory_finite_history"] = 2.128
run.summary["joint_paper_value"] = 2.1463
run.summary["files_matched"] = sum(r[1] == "MATCH" for r in rows)

artifact = wandb.Artifact("mac_rerun_results", type="results",
                          description="Re-run of paper experiments on macOS (2026-09-22)")
artifact.add_dir(str(RERUN))
note = Path("notes/reproduction_2026-09-22.md")
if note.exists():
    artifact.add_file(str(note))
run.log_artifact(artifact)

for r in rows:
    print(f"{r[0]}: {r[1]} (mismatches {r[3]})")
run.finish()
