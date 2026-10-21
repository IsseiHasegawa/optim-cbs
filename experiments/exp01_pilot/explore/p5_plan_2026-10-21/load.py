# Exploratory projections for the P5 plan review (2026-10-21), not a pre-registered analysis.
# Reads the P3 point-evaluation curves (Mac copies in logs/exp01_P3_r2/ckpt/) and checks each file against the SHA-256
# recorded in results/p4_stage1.json. On 2026-10-21 the scripts ran on a staged copy of the same files (30 of 30 equal).
# Override the curve folder with the environment variable P3_CKPT.
import json, hashlib, os, glob
from pathlib import Path
REPO = Path(__file__).resolve().parents[4]
BASE = os.environ.get("P3_CKPT", str(REPO / "logs" / "exp01_P3_r2" / "ckpt"))
ST = json.load(open(REPO / "experiments" / "exp01_pilot" / "results" / "p4_stage1.json"))
SHA = ST["inputs"]["p3_sha256"]
# The 30 centre-LR runs whose curves P4 stage 1 read (the Mac folder also holds the other P3 runs, which are not used).
RUNS = sorted(k.split("/")[1] for k in SHA if k.startswith("ckpt/") and k.endswith("/eval_curve.jsonl"))
assert len(RUNS) == 30, len(RUNS)
def load(run):
    p = f"{BASE}/{run}/eval_curve.jsonl"
    b = open(p, "rb").read()  # a missing file raises
    if hashlib.sha256(b).hexdigest() != SHA[f"ckpt/{run}/eval_curve.jsonl"]:
        raise SystemExit(f"SHA-256 mismatch: {p}")
    pts = []
    for line in b.decode().splitlines():
        r = json.loads(line)
        if r.get("kind") == "point":
            pts.append((r["step"], r["val/loss"], r["k_first"], r["k_last"]))
    return pts, True
def parse(run):
    m = run.split("P3-r1_")[1].split("_")[0]; B = int(run.split("_B")[1].split("_")[0])
    return m, B
