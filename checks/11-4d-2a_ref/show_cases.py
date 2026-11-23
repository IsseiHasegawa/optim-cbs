"""Local helper: the reference's summary and the causes of every compare case (made-up data only)."""
import json, sys
from pathlib import Path
cases, scripts = Path(sys.argv[1]), sys.argv[2]
sys.path.insert(0, scripts); sys.path.insert(0, str(Path(__file__).resolve().parent))
import track3_muonh_s3_judge_ref as R
only = set(sys.argv[3:])
for c in json.loads((cases / "index.json").read_text())["cases"]:
    if c["kind"] != "compare" or (only and c["name"] not in only):
        continue
    s, d = R.compute(cases / c["name"], cases / c["name"] / "fake_repo", c["s2_plan_sha256"])
    print(f"== {c['name']}: {s['main_conclusion']} | sigma {s['sigma_hat'] is not None} | env {s['env_check']['verdict']} {s['env_check']['n_pairs']}")
    for k, v in s["configs"].items():
        det = d["configs"][k]
        ex = c["expect"]["configs"][k]
        mark = "" if (ex["outcome"], ex["word"]) == (v["outcome"], v["word"]) else "  <-- differs"
        top = sorted((det.get("causes") or {}).items(), key=lambda x: -x[1])[:3]
        D = "null" if v["D"] is None else f"{v['D']:+.4f}"
        u = "" if v["n_undetermined"] is None else f"und {v['n_undetermined']} mo {v['n_missing_only']}"
        print(f"   {k:16s} {v['state'][:11]:11s} {v['case']} {v['outcome']} {str(v['word']):22s} D {D} {u} {top} {det.get('point_causes', '')}{mark}")
    odd = {u: (v['state'], v['class']) for u, v in s['fixed'].items() if v['class'] != 'curve'}
    if odd:
        print("   fixed:", odd)
