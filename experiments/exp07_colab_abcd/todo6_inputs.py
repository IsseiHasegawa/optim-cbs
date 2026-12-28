"""exp07 TODO6's inputs (todo/todo6.md "入力"; the part 18 request of 2026-12-27, sec. 2): todo5's outputs that Figure C
reads, chosen through todo5's passed summary and checked against their manifests, and the val records of the fixed
line-3 runs that Figure C's main figure draws. Reads only; writes no file.

Read by todo6_rules (gate) and todo6_analysis (analyze); not a command of its own.

  - The summary: <root>/todo5/check/todo5_*.json by name; the last with all_passed true. A summary after it (passed or
    not), or an analysis folder under todo5/figA or todo5/figB named at or after its time (or not named by a time),
    stops the reading: Figure C does not read outputs the summary did not check.
  - The folders: criteria 6 and 8's Figure A folder, criteria 7 and 8's Figure B folder (scope all); each pair must
    name the same folder, and todo5_run.analysis_ok must accept it.
  - The files: each read file's SHA-256 is its out/manifest.json's (figA_ratios.json and figB_P.json too, which
    todo5_items.check_for_cd opens); the FOR_CD items are found (criterion 8's check); the keys todo6 marks with a
    dagger are there with their types.
  - The val records (analyze only): <root>/todo4/<run_id>/val.jsonl of each line-3 group's seed-2 run, whose SHA-256
    must be the one in Figure A's manifest inputs.

Production's run_ids are kept in memory under the keys starting with "_" and in the val records' paths only; the
outputs of todo6_rules and todo6_analysis name a run l3_b<batch>_s<seed>. No exception's text holds a value or a
run_id.
"""
import datetime
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def _load(name, alias):
    if alias in sys.modules:
        return sys.modules[alias]
    spec = importlib.util.spec_from_file_location(alias, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


T = _load("train_exp07", "exp07_train")
C = _load("exp07_common", "exp07_common")
FE = _load("figb_estimate", "exp07_figb_estimate")
I4 = _load("todo4_items", "exp07_todo4_items")
I5 = _load("todo5_items", "exp07_todo5_items")
FA = _load("todo5_figa", "exp07_todo5_figa")
FB = _load("todo5_figb", "exp07_todo5_figb")
R5 = _load("todo5_run", "exp07_todo5_run_tool")
R5.SHA_CACHE_ON = False  # every file is read again (as exp07_todo5_check.summarize does)

LINE = 3
B_SMALL = I5.LINE3_SMALL  # 65,536
B_MAIN = I5.MAIN_BATCH  # 262,144
FIGA_FILES = ("figA_groups.json", "figA_lines.json", "figA_seed2_refit.json", "figA_seed2_refit.npz",
              "figA_ratios.json")
FIGB_FILES = ("figB_points.json", "figB_windows.json", "figB_divergence.json", "figB_P.json")
POINT_VALUES = ("main_A_U", "ceiling", "main_A_L", "B_U", "naganuma_U")
WINDOW_FIELDS = ("status", "mean", "T_start", "T_end", "n_used", "n_excluded_nonfinite", "marks")
TOOL_FILES = ("todo6_inputs.py", "todo6_rules.py", "todo6_analysis.py", "todo5_figa.py", "todo5_figb.py",
              "todo5_items.py", "todo5_run.py", "todo4_items.py", "train_exp07.py", "figb_estimate.py",
              "exp07_common.py")


class StopAndAsk(Exception):
    """The reading or a rule cannot go on: stop and consult. The text names keys, files and shapes, never a value."""


# ----------------------------------------------------------------------------- small helpers

def is_int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def finite(x):
    return x is not None and math.isfinite(x)


def finite_pos(x):
    return finite(x) and x > 0


def jnum(x, what, allow_none=True):
    """A number of todo5's JSON (jsonable's +inf, -inf and nan forms included) as a float; None stays None."""
    if x is None:
        if allow_none:
            return None
        raise StopAndAsk(f"{what} is null")
    try:
        return FB.num(x)
    except ValueError:
        raise StopAndAsk(f"{what} is not a number") from None


def lookup1(doc, path, file):
    try:
        found = I5.cd_lookup(doc, path)
    except KeyError:
        raise StopAndAsk(f"{file}: {path} is not there") from None
    if len(found) != 1:
        raise StopAndAsk(f"{file}: {path} gives {len(found)} values, not 1")
    return found[0]


def rel_path(root, path):
    return Path(path).relative_to(Path(root)).as_posix()


def name_time(name):
    """The UTC time at the start of a name made by exp07_common.compact (<UTC>[_k]); None for another form."""
    try:
        return datetime.datetime.strptime(name[:16], "%Y%m%dT%H%M%SZ")
    except ValueError:
        return None


def tool_record():
    """The SHA-256 of Figure C's tools and of the modules they use, and the versions (request sec. 1)."""
    import platform
    import matplotlib
    import torch
    out = {f: C.sha256_file(HERE / f) for f in TOOL_FILES}
    return dict(sha256=out, numpy=np.__version__, matplotlib=matplotlib.__version__, torch=torch.__version__,
                machine=platform.machine(), processor=platform.processor(), python=platform.python_version())


# ----------------------------------------------------------------------------- sec. 2.2: the summary and folders

def choose_summary(root):
    """The passed summary todo6 reads: (path, document). StopAndAsk for none passed, a later summary, or a summary
    that does not parse."""
    check = Path(root) / "todo5" / "check"
    files = sorted((p for p in check.glob("todo5_*.json") if p.is_file()), key=lambda p: p.name) if check.is_dir() \
        else []
    chosen = None
    for p in reversed(files):
        try:
            doc = json.loads(p.read_text())
        except ValueError:
            raise StopAndAsk(f"todo5/check/{p.name} does not parse as JSON") from None
        if isinstance(doc, dict) and doc.get("all_passed") is True:
            chosen = (p, doc)
            break
    if chosen is None:
        raise StopAndAsk("todo5/check/ has no todo5_*.json with all_passed true")
    if chosen[0] != files[-1]:
        raise StopAndAsk(f"todo5/check/ has a summary after {chosen[0].name}: consult before reading")
    return chosen


def summary_folders(doc, name):
    """Criteria 6, 7 and 8's folder names, each pair the same."""
    crit = doc.get("criteria")
    try:
        a6, a8 = crit["6"]["folder"], crit["8"]["figA"]["folder"]
        b7, b8 = crit["7"]["folder"], crit["8"]["figB_all"]["folder"]
    except (KeyError, TypeError):
        raise StopAndAsk(f"todo5/check/{name}: criteria 6, 7 or 8 has no folder") from None
    if not (isinstance(a6, str) and isinstance(b7, str)):
        raise StopAndAsk(f"todo5/check/{name}: a folder name is not a string")
    if a6 != a8:
        raise StopAndAsk(f"todo5/check/{name}: criteria 6 and 8 name different Figure A folders")
    if b7 != b8:
        raise StopAndAsk(f"todo5/check/{name}: criteria 7 and 8 name different Figure B folders")
    return a6, b7


def check_no_later_folders(root, summary_name):
    """An analysis folder of Figure A or B named at or after the summary's time (or with a name that is not a time)
    stops the reading."""
    t_sum = name_time(summary_name[len("todo5_"):])
    if t_sum is None:
        raise StopAndAsk(f"todo5/check/{summary_name}: the name does not carry a time")
    t5 = Path(root) / "todo5"
    for kind in ("figA", "figB"):
        for folder in R5.analysis_folders(t5, kind):
            t = name_time(folder.name)
            if t is None:
                raise StopAndAsk(f"todo5/{kind}/{folder.name}: the name is not a time; consult before reading")
            if t >= t_sum:
                raise StopAndAsk(f"todo5/{kind}/{folder.name} is not older than {summary_name}: consult before "
                                 "reading")


def choose_folders(root):
    """sec. 2.2: the summary, its two folders (checked by todo5_run.analysis_ok) and their records."""
    path, doc = choose_summary(root)
    check_no_later_folders(root, path.stem)
    a, b = summary_folders(doc, path.name)
    t5 = Path(root) / "todo5"
    fa, fb = t5 / "figA" / a, t5 / "figB" / b
    if not fa.is_dir() or not R5.analysis_ok(fa):
        raise StopAndAsk(f"todo5/figA/{a}: todo5_run.analysis_ok does not accept it")
    if not fb.is_dir() or not R5.analysis_ok(fb, "all"):
        raise StopAndAsk(f"todo5/figB/{b}: todo5_run.analysis_ok(scope all) does not accept it")
    return dict(summary=path, summary_name=path.name, summary_sha256=C.sha256_file(path), figA=fa, figB=fb,
                figA_name=a, figB_name=b)


# ----------------------------------------------------------------------------- sec. 2.3: files and manifests

def read_out(root, folder, names, kind):
    """The files of folder/out/ checked against out/manifest.json; returns (docs, manifest, inputs)."""
    out = Path(folder) / "out"
    man_path = out / "manifest.json"
    try:
        man = json.loads(man_path.read_text())
    except (OSError, ValueError):
        raise StopAndAsk(f"{kind}: out/manifest.json is not there or does not parse") from None
    outputs = man.get("outputs") if isinstance(man, dict) else None
    if not isinstance(outputs, dict):
        raise StopAndAsk(f"{kind}: out/manifest.json has no outputs")
    docs, inputs = {}, []
    for name in names:
        f = out / name
        if not f.is_file():
            raise StopAndAsk(f"{kind}: out/{name} is not there")
        sha = C.sha256_file(f)
        if outputs.get(name) != sha:
            raise StopAndAsk(f"{kind}: out/{name}'s SHA-256 is not out/manifest.json's")
        inputs.append(dict(path=rel_path(root, f), sha256=sha))
        if name.endswith(".npz"):
            with np.load(f, allow_pickle=False) as z:
                docs[name] = {k: z[k].copy() for k in z.files}
        else:
            docs[name] = json.loads(f.read_text())
    inputs.append(dict(path=rel_path(root, man_path), sha256=C.sha256_file(man_path)))
    return docs, man, inputs


# ----------------------------------------------------------------------------- sec. 2.4: the keys

def need_type(ok, file, path):
    if not ok:
        raise StopAndAsk(f"{file}: {path} is not there or not of its type")


def read_groups(groups_doc):
    """Line 3's groups (all of them), ascending batch."""
    file = "figA_groups.json"
    gs = groups_doc.get("groups")
    need_type(isinstance(gs, list), file, "groups")
    out = []
    for g in gs:
        if not isinstance(g, dict) or g.get("line") != LINE:
            continue
        B = g.get("batch")
        need_type(is_int(B), file, "groups/[line=3]/batch")
        where = f"groups/[line=3,batch={B}]"
        main = g.get("main")
        need_type(isinstance(main, dict), file, f"{where}/main")
        need_type("E2_reason" in main and (main["E2_reason"] is None or isinstance(main["E2_reason"], str)), file,
                  f"{where}/main/E2_reason")
        lr = g.get("lr_ref")
        rec = dict(batch=B, lr_ref=jnum(lr, f"{file}: {where}/lr_ref"), version=g.get("version"),
                   _run_id_seed2=g.get("run_id_seed2"),
                   S1=jnum(main.get("S1"), f"{file}: {where}/main/S1"),
                   S2=jnum(main.get("S2"), f"{file}: {where}/main/S2"),
                   E1=jnum(main.get("E1"), f"{file}: {where}/main/E1"),
                   E2=jnum(main.get("E2"), f"{file}: {where}/main/E2"),
                   marks=main.get("marks"), E2_reason=main["E2_reason"], sub=[])
        need_type(isinstance(rec["marks"], dict), file, f"{where}/main/marks")
        need_type(rec["version"] is None or isinstance(rec["version"], str), file, f"{where}/version")
        need_type(rec["_run_id_seed2"] is None or isinstance(rec["_run_id_seed2"], str), file,
                  f"{where}/run_id_seed2")
        subs = g.get("sub_targets")
        need_type(isinstance(subs, list), file, f"{where}/sub_targets")
        for st in subs:
            need_type(isinstance(st, dict), file, f"{where}/sub_targets/*")
            rec["sub"].append(dict(k=st.get("k"), delta=jnum(st.get("delta"), f"{file}: {where}/sub_targets/*/delta"),
                                   S1=jnum(st.get("S1"), f"{file}: {where}/sub_targets/*/S1"),
                                   S2=jnum(st.get("S2"), f"{file}: {where}/sub_targets/*/S2")))
        out.append(rec)
    out.sort(key=lambda r: r["batch"])
    if len({r["batch"] for r in out}) != len(out):
        raise StopAndAsk(f"{file}: line 3 has two groups at one batch")
    if not out:
        raise StopAndAsk(f"{file}: line 3 has no group")
    return out


def read_fit(lines_doc):
    file = "figA_lines.json"
    sig = lookup1(lines_doc, "sigma/[k=0]/main", file)
    need_type(isinstance(sig, dict) and "sigma" in sig and "m" in sig, file, "sigma/[k=0]/main")
    fit = lookup1(lines_doc, "lines/[line=3]/targets/[k=0]/fits/main", file)
    need_type(isinstance(fit, dict), file, "lines/[line=3]/targets/[k=0]/fits/main")
    where = "lines/[line=3]/targets/[k=0]/fits/main"
    for key in ("status", "S_min", "E_min", "B_crit", "interval", "statement", "marks"):
        need_type(key in fit, file, f"{where}/{key}")
    need_type(fit["status"] in ("fitted", "undetermined"), file, f"{where}/status")
    st = fit["statement"]
    need_type(st is None or (isinstance(st, dict) and isinstance(st.get("kind"), str)), file, f"{where}/statement")
    need_type(fit["marks"] is None or isinstance(fit["marks"], dict), file, f"{where}/marks")
    return dict(sigma=jnum(sig["sigma"], f"{file}: sigma/[k=0]/main/sigma"), sigma_m=sig["m"],
                fit=dict(status=fit["status"], S_min=jnum(fit["S_min"], f"{file}: {where}/S_min"),
                         E_min=jnum(fit["E_min"], f"{file}: {where}/E_min"),
                         B_crit=jnum(fit["B_crit"], f"{file}: {where}/B_crit"),
                         interval=fit["interval"], statement=st, marks=fit["marks"]))


def read_refit(refit_doc, npz):
    file = "figA_seed2_refit.json"
    where = "lines/[line=3]/fits/main"
    f = lookup1(refit_doc, where, file)
    need_type(isinstance(f, dict), file, where)
    for key in ("status", "batches", "S_min_2", "E_min_2", "B_crit", "solved_by", "rng"):
        need_type(key in f, file, f"{where}/{key}")
    need_type(f["status"] in ("fitted", "undetermined"), file, f"{where}/status")
    need_type(isinstance(f["batches"], list) and all(is_int(b) for b in f["batches"]), file, f"{where}/batches")
    for key in ("S_min_2", "E_min_2"):
        need_type(f[key] is None or (is_num(f[key]) and math.isfinite(f[key])), file, f"{where}/{key}")
    rng = f["rng"]
    need_type(isinstance(rng, dict) and all(k in rng for k in ("seed", "sd", "columns")), file, f"{where}/rng")
    need_type(isinstance(rng["columns"], list) and all(is_int(b) for b in rng["columns"]), file,
              f"{where}/rng/columns")
    nfile = "figA_seed2_refit.npz"
    need_type("l3_seed" in npz and npz["l3_seed"].shape == () and int(npz["l3_seed"]) == FA.SEED_SEED2 + LINE,
              nfile, "l3_seed")
    arrays = {}
    for key in ("S_min", "E_min"):
        a = npz.get(f"l3_main_{key}")
        if a is not None:
            need_type(a.dtype == np.float64 and a.shape == (I5.N_RESAMPLE,), nfile, f"l3_main_{key}")
        arrays[key] = a
    return dict(status=f["status"], batches=list(f["batches"]), S_min_2=f["S_min_2"], E_min_2=f["E_min_2"],
                B_crit=jnum(f["B_crit"], f"{file}: {where}/B_crit"), solved_by=f["solved_by"],
                rng=dict(seed=rng["seed"], sd=jnum(rng["sd"], f"{file}: {where}/rng/sd"), columns=list(rng["columns"])),
                arrays=arrays)


def read_window(win_doc):
    file = "figB_windows.json"
    w = lookup1(win_doc, "lines/[line=3]", file)
    need_type(isinstance(w, dict) and "T_a" in w and isinstance(w.get("main"), dict), file, "lines/[line=3]")
    out = dict(T_a=w["T_a"], status=w["main"].get("status"))
    need_type(w["T_a"] is None or is_int(w["T_a"]), file, "lines/[line=3]/T_a")
    for v in ("main_A_U", "naganuma_U"):
        rec = lookup1(win_doc, f"lines/[line=3]/main/versions/{v}", file)
        need_type(isinstance(rec, dict) and all(k in rec for k in WINDOW_FIELDS), file,
                  f"lines/[line=3]/main/versions/{v}")
        out[v] = dict(status=rec["status"], mean=jnum(rec["mean"], f"{file}: {v}/mean"),
                      T_start=jnum(rec["T_start"], f"{file}: {v}/T_start"),
                      T_end=jnum(rec["T_end"], f"{file}: {v}/T_end"), n_used=rec["n_used"],
                      n_excluded_nonfinite=rec["n_excluded_nonfinite"], marks=list(rec["marks"] or []))
        need_type(is_int(rec["n_used"]) and is_int(rec["n_excluded_nonfinite"]), file,
                  f"lines/[line=3]/main/versions/{v}/n_used")
    return out


def read_points(points_doc, batch):
    """Every point of line 3's seed-2 run at batch (not only the estimated ones): step, tokens, kinds, status, the
    five values as floats (None for a point that is not estimated) and value (main_A_U, None when non-finite)."""
    file = "figB_points.json"
    where = f"runs/[line=3,batch={batch},seed=2]"
    run = lookup1(points_doc, where, file)
    need_type(isinstance(run, dict) and isinstance(run.get("points"), list), file, f"{where}/points")
    out = []
    for p in run["points"]:
        need_type(isinstance(p, dict), file, f"{where}/points/*")
        need_type(is_int(p.get("step")), file, f"{where}/points/*/step")
        need_type(is_int(p.get("tokens")), file, f"{where}/points/*/tokens")
        need_type(isinstance(p.get("kinds"), list) and all(isinstance(k, str) for k in p["kinds"]), file,
                  f"{where}/points/*/kinds")
        need_type(isinstance(p.get("status"), str), file, f"{where}/points/*/status")
        rec = dict(step=p["step"], tokens=p["tokens"], kinds=list(p["kinds"]), status=p["status"], values=None,
                   value=None)
        if p["status"] == "estimated":
            vals = p.get("values")
            need_type(isinstance(vals, dict), file, f"{where}/points/*/values")
            rec["values"] = {}
            for name in POINT_VALUES:
                e = vals.get(name)
                need_type(isinstance(e, dict) and "token" in e, file, f"{where}/points/*/values/{name}/token")
                rec["values"][name] = {"token": jnum(e["token"], f"{file}: {where}/points/*/values/{name}/token",
                                                     allow_none=False)}
            u = rec["values"]["main_A_U"]["token"]
            rec["value"] = None if FB.nonfinite(u) else u
        out.append(rec)
    out.sort(key=lambda r: r["step"])
    return out


def read_divergence(div_doc):
    runs = div_doc.get("runs")
    need_type(isinstance(runs, list), "figB_divergence.json", "runs")
    out = []
    for d in runs:
        need_type(isinstance(d, dict) and all(k in d for k in ("line", "batch", "seed", "s_d")), "figB_divergence.json",
                  "runs/*")
        out.append(dict(line=d["line"], batch=d["batch"], seed=d["seed"], s_d=d["s_d"]))
    return out


# ----------------------------------------------------------------------------- sec. 2.5: the val records

def read_vals(root, groups, figa_manifest):
    """Each line-3 group's seed-2 val.jsonl (a group without a seed-2 run has none), checked against Figure A's
    manifest inputs. Returns ({batch: rows}, inputs)."""
    listed = {i.get("path"): i.get("sha256") for i in figa_manifest.get("inputs") or [] if isinstance(i, dict)}
    vals, inputs = {}, []
    for g in groups:
        rid = g["_run_id_seed2"]
        if rid is None:
            continue
        rel = f"{I5.TODO4}/{rid}/val.jsonl"
        f = Path(root) / rel
        if not f.is_file():
            raise StopAndAsk(f"the val.jsonl of l3_b{g['batch']}_s2 is not there")
        sha = C.sha256_file(f)
        if listed.get(rel) != sha:
            raise StopAndAsk(f"the val.jsonl of l3_b{g['batch']}_s2 is not in Figure A's manifest inputs with its "
                             "SHA-256")
        vals[g["batch"]] = C.read_jsonl(f)
        inputs.append(dict(path=rel, sha256=sha))
    return vals, inputs


# ----------------------------------------------------------------------------- the whole reading

def read_inputs(root, *, with_vals=False):
    """sec. 2: everything Figure C reads from todo5's outputs, as one dict (see the module's docstring)."""
    R5.SHA_CACHE_ON = False
    root = Path(root)
    ch = choose_folders(root)
    a_docs, a_man, a_in = read_out(root, ch["figA"], FIGA_FILES, "figA")
    b_docs, b_man, b_in = read_out(root, ch["figB"], FIGB_FILES, "figB")
    try:
        I5.check_for_cd(ch["figA"] / "out", FA.FOR_CD)
        I5.check_for_cd(ch["figB"] / "out", FB.FOR_CD_ALL)
    except KeyError:
        raise StopAndAsk("an item of FOR_CD is not found in Figure A's or Figure B's outputs") from None
    L_star = jnum(lookup1(a_docs["figA_groups.json"], "target/L_star", "figA_groups.json"), "target/L_star",
                  allow_none=False)
    groups = read_groups(a_docs["figA_groups.json"])
    fit = read_fit(a_docs["figA_lines.json"])
    refit = read_refit(a_docs["figA_seed2_refit.json"], a_docs["figA_seed2_refit.npz"])
    out = dict(
        root=str(root), summary=dict(name=ch["summary_name"], sha256=ch["summary_sha256"]),
        folders=dict(figA=ch["figA_name"], figB=ch["figB_name"]),
        tools=dict(figA=a_man.get("tool"), figB=b_man.get("tool")),
        for_cd=dict(figA=a_man.get("FOR_CD"), figB=b_man.get("FOR_CD")),
        inputs=[dict(path=rel_path(root, ch["summary"]), sha256=ch["summary_sha256"])] + a_in + b_in,
        L_star=L_star, sigma=fit["sigma"], sigma_m=fit["sigma_m"], groups=groups,
        B_cap=max(g["batch"] for g in groups), fit=fit["fit"], refit=refit,
        window=read_window(b_docs["figB_windows.json"]),
        points={B_SMALL: read_points(b_docs["figB_points.json"], B_SMALL),
                B_MAIN: read_points(b_docs["figB_points.json"], B_MAIN)},
        divergence=read_divergence(b_docs["figB_divergence.json"]), vals=None, val_inputs=[])
    if with_vals:
        out["vals"], out["val_inputs"] = read_vals(root, groups, a_man)
    return out
