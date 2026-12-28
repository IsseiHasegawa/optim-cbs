"""exp07 part 19a (the request of 2026-12-27, sec. 8.1 items 5, 7 and 8): todo6_train's stop and resume (t3's CPU
version). An unbroken adaptive run with fake estimates and four runs ended by --die-at (after_state at j = 1,
after_ckpt and after_decision at j = 2, after_ckpt at j = 3), each resumed from its slots under the same run_id: the
same checkpoint tensors, decisions, val losses and training rows bit for bit; the files set aside; a slot whose
decisions disagree stops the resume with exit code 8 and changes nothing; select's answers. The runs are child
processes (--die-at ends a process with os._exit). CPU only, compile off, made-up values. Tests that train are SLOW.
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp07_full_float32 import (exp07_full_float32_module, exp07_full_float32_test,  # noqa: E402,F401
                               exp07_process_state_module, exp07_process_state_test)
import test_exp07_part19a_world as W  # noqa: E402

T, TR = W.T, W.TR
GT = W._load("todo6_gputest", "exp07_todo6_gputest")
SLOW = W.SLOW
FAKE = {"1": 128.0, "2": 192.0, "3": 192.0}
STEPS = (9, 11, 13)  # the decision steps at the batches 64, 128, 192
CUTS = (("cut1", "after_state", 9), ("cut2", "after_ckpt", 11), ("cut3", "after_decision", 11),
        ("cut4", "after_ckpt", 13))
RESUMED_AT = dict(cut1=9, cut2=9, cut3=9, cut4=11)  # the newest state written before each cut (states at 9 and 11)


def files_and_shas(d):
    d = Path(d)
    return {str(p.relative_to(d)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(d.rglob("*"))
            if p.is_file()}


@pytest.fixture(scope="module")
def cuts(tmp_path_factory):
    root = tmp_path_factory.mktemp("p19a_resume")
    data = W.make_data(root / "data")
    specs, procs = {}, {}
    for label in ("whole",) + tuple(c[0] for c in CUTS):
        specs[label] = W.spec(data, run_id=f"exp07-todo6-l3_adapt_s1_{label}_a1",
                              test=dict(fake_estimates=dict(FAKE), stop_after_decision=3))
        W.write_spec(root / f"{label}.json", specs[label])

    def go(label, extra, tag=""):
        p = W.run_child(W.run_args(root / f"{label}.json", root / "out", root / "mirror",
                                   root / "plog" / f"{label}{tag}.jsonl", "--deterministic", "--state-at-steps",
                                   "9,11", *extra))
        procs[label + tag] = p
        return p.returncode
    assert go("whole", []) == 0
    for label, event, step in CUTS:
        assert go(label, ["--die-at", f"{event}:{step}"]) == TR.EXIT_DIE, procs[label].stdout
    # a copy of cut4 as it was left (slots a at step 9 and b at step 11; decisions j = 1, 2), for the mismatch tests
    sand = root / "sandbox"
    rid = specs["cut4"]["run_id"]
    shutil.copytree(root / "out" / rid, sand / "out" / rid)
    shutil.copytree(root / "mirror" / rid, sand / "mirror" / rid)
    left = {label: files_and_shas(root / "out" / specs[label]["run_id"]) for label, _, _ in CUTS}
    for label, _, _ in CUTS:
        slots = root / "mirror" / specs[label]["run_id"] / "resume"
        assert go(label, ["--resume-from-slots", str(slots)], "_resume") == 0, procs[label + "_resume"].stdout
    yield dict(root=root, data=data, specs=specs, procs=procs, sand=sand, left=left)
    W.drop_pt(root)


def rd(cuts, label):
    return cuts["root"] / "out" / cuts["specs"][label]["run_id"]


@SLOW
@pytest.mark.parametrize("label", [c[0] for c in CUTS])
def test_5_a_a_resumed_run_is_the_unbroken_one_bit_for_bit(cuts, label):
    ref, d = rd(cuts, "whole"), rd(cuts, label)
    for step in STEPS:
        a = torch.load(ref / "ckpt" / T.ckpt_name(step), map_location="cpu", weights_only=False)
        b = torch.load(d / "ckpt" / T.ckpt_name(step), map_location="cpu", weights_only=False)
        W.same(a["params"], b["params"])
        W.same(a["momentum"], b["momentum"])
    assert GT.decision_view(W.rows(ref / "decisions.jsonl")) == GT.decision_view(W.rows(d / "decisions.jsonl"))
    assert len(W.rows(d / "decisions.jsonl")) == 3
    assert GT.val_losses(W.rows(ref / "val.jsonl")) == GT.val_losses(W.rows(d / "val.jsonl"))

    def loss(x):
        return [(r["step"], r["train_loss"], r["tokens"], r["batch"]) for r in W.rows(x / "train_loss.jsonl")]
    assert loss(ref) == loss(d) and len(loss(d)) == 13
    end = json.loads((d / "end.json").read_text())
    assert (end["status"], end["stop_reason"], end["resume"]["n"]) == ("complete", "test_stop", 1)
    assert end["resume"]["step"] == RESUMED_AT[label]


@SLOW
def test_5_b_the_files_set_aside(cuts):
    d = rd(cuts, "cut2")
    left = cuts["left"]["cut2"]
    assert "ckpt/step0000011.pt" in left and "end.json" not in left  # as the cut left it
    assert (d / "ckpt" / "pre_resume1" / "step0000011.pt").is_file()
    aside = W.rows(d / "decisions.jsonl.pre_resume1")
    assert [r["j"] for r in aside] == [1]  # after_ckpt: j = 2's row was not written yet
    d3 = rd(cuts, "cut3")
    assert [r["j"] for r in W.rows(d3 / "decisions.jsonl.pre_resume1")] == [1, 2]
    assert (d3 / "ckpt" / "pre_resume1" / "step0000011.pt").is_file()
    for x in (d, d3):
        assert (x / "config.resume1.json").is_file() and (x / "train_loss.jsonl.pre_resume1").is_file()
        cfg = json.loads((x / "config.resume1.json").read_text())
        assert cfg["resume"]["n"] == 1 and cfg["resume"]["step"] == 9
    m3 = cuts["root"] / "mirror" / cuts["specs"]["cut3"]["run_id"]
    assert (m3 / "decisions.jsonl.pre_resume1").is_file()  # the mirror's side too


def test_5_c_set_aside_moves_the_estimates_after_the_step(tmp_path):
    d = tmp_path / "run"
    (d / "estimates").mkdir(parents=True)
    (d / "ckpt").mkdir()
    for s in (9, 11, 13):
        for ext in (".pt", ".json", ".sha256.json"):
            (d / "estimates" / f"step{s:07d}{ext}").write_text("x")
        (d / "ckpt" / T.ckpt_name(s)).write_text("x")
    (d / "decisions.jsonl").write_text("".join(json.dumps(dict(j=j, step=s)) + "\n" for j, s in
                                               ((1, 9), (2, 11), (3, 13))))
    (d / "end.json").write_text("{}")
    moved = TR.set_aside(d, 11, 2, rewrite=True)
    assert sorted(p.name for p in (d / "estimates").glob("step*")) == [f"step0000009{e}" for e in
                                                                       (".json", ".pt", ".sha256.json")] + \
        [f"step0000011{e}" for e in (".json", ".pt", ".sha256.json")]
    assert sorted(p.name for p in (d / "estimates" / "pre_resume2").iterdir()) == [
        "step0000013.json", "step0000013.pt", "step0000013.sha256.json"]
    assert [r["j"] for r in W.rows(d / "decisions.jsonl")] == [1, 2]
    assert [r["j"] for r in W.rows(d / "decisions.jsonl.pre_resume2")] == [1, 2, 3]
    assert (d / "ckpt" / "pre_resume2" / T.ckpt_name(13)).is_file() and (d / "end.pre_resume2.json").is_file()
    assert "estimates/pre_resume2/step0000013.pt" in moved
    assert 2 in TR.resume_numbers(d)


def select(sand, spec):
    sp = W.write_spec(sand / "spec.json", spec)
    with W.small_sizes():
        code, out = W.screen_of(TR.main, ["select", "--spec", str(sp), "--out-dir", str(sand / "out"), "--slots",
                                          str(sand / "mirror" / spec["run_id"] / "resume")],
                                seq_len=W.SEQ, val_class_seqs=W.VCS)
    lines = out.strip().splitlines()
    assert len(lines) == 1
    return code, json.loads(lines[0])


@SLOW
def test_5_d_select_and_a_decisions_mismatch(cuts):
    sand, spec = cuts["sand"], cuts["specs"]["cut4"]
    rid = spec["run_id"]
    code, ans = select(sand, spec)
    assert code == 0 and ans["result"] == "chosen" and ans["chosen"] == "b"
    assert [(s["slot"], s["usable"], s["decisions"]) for s in ans["slots"]] == [("a", True, "match"),
                                                                                ("b", True, "match")]
    # j = 2's row changed in the local decisions.jsonl: slot b (step 11) disagrees, slot a (step 9) still agrees
    f = sand / "out" / rid / "decisions.jsonl"
    rows = W.rows(f)
    rows[1]["x"] = rows[1]["x"] + 1.0
    f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    before = files_and_shas(sand)
    code, ans = select(sand, spec)
    assert code == TR.EXIT_MISMATCH and (ans["result"], ans["chosen"]) == ("resume_mismatch", None)
    assert [(s["slot"], s["decisions"]) for s in ans["slots"]] == [("a", "match"), ("b", "mismatch")]
    sp = W.write_spec(sand / "spec.json", spec)
    args = W.run_args(sp, sand / "out", sand / "mirror", sand / "plog" / "m.jsonl", "--resume-from-slots",
                      str(sand / "mirror" / rid / "resume"))
    code, screen = W.screen_of(W.run_here, args)
    assert code == TR.EXIT_MISMATCH
    assert screen.strip().splitlines()[-1] == "todo6_train run: resume_mismatch (nothing changed)"
    after = files_and_shas(sand)
    assert {k: v for k, v in after.items() if not k.startswith(("plog/", "spec.json"))} == \
        {k: v for k, v in before.items() if not k.startswith(("plog/", "spec.json"))}
    rows = W.plog_rows(sand / "plog" / "m.jsonl")
    assert [r["kind"] for r in rows if r["kind"] != "alive"] == ["process_start", "resume_mismatch", "process_end"]
    assert rows[1]["slots"] == ["b"] and (rows[-1]["exit_code"], rows[-1]["ended_by"]) == (8, "resume_mismatch")
    # blank slots: no usable slot (exit code 7), nothing changed
    for slot in ("a", "b"):
        (sand / "mirror" / rid / "resume" / f"state_{slot}.pt").write_bytes(T.SLOT_BLANK)
    code, ans = select(sand, spec)
    assert code == TR.EXIT_NO_SLOT and ans["result"] == "no_usable_slot"
    assert [s["reason"] for s in ans["slots"]] == ["blank", "blank"]
    code, _ = W.screen_of(W.run_here, args)
    assert code == TR.EXIT_NO_SLOT


@SLOW
def test_7_e_die_at_leaves_no_process_end(cuts):
    for label, _, _ in CUTS:
        rows = W.plog_rows(cuts["root"] / "plog" / f"{label}.jsonl")
        assert rows[0]["kind"] == "process_start" and all(r["kind"] != "process_end" for r in rows)
        rows = W.plog_rows(cuts["root"] / "plog" / f"{label}_resume.jsonl")
        assert rows[-1]["kind"] == "process_end" and rows[-1]["exit_code"] == 0


@SLOW
def test_8_c_the_screens_of_the_children_have_no_value(cuts):
    for name, p in cuts["procs"].items():
        for line in p.stdout.strip().splitlines():
            assert line.startswith(("todo6_train run: ", "decision j=")), (name, line)
        rid = cuts["specs"][name.replace("_resume", "")]["run_id"]
        assert rid not in p.stdout
        for v in list(FAKE.values()) + [128, 192, 576, 832, 1216]:
            assert str(v) not in p.stdout
