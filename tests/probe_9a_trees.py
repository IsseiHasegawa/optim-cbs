"""The stand-in Slurm tree of test_probe_9a_jobs.py (not a test module), extended for the c-hat scan and the
deterministic-probe check (spec 9-1 sec. 18.2, 19.2): their scripts, a git that can report probe_core.py as changed
(FAKE_CORE_DIFF) and a python whose processes D and N exit with FAKE_PD_EXIT and FAKE_PN_EXIT."""
import shutil

import probe_9a_helpers as H
import test_probe_9a_jobs as J

FAKE_GIT = J.FAKE_GIT.replace(
    '    *" diff --quiet 5aa8058 -- experiments/exp01_pilot/p3c7_runs.py "*) exit ${FAKE_P3C7_DIFF:-0} ;;\n',
    '    *" diff --quiet 5aa8058 -- experiments/exp01_pilot/p3c7_runs.py "*) exit ${FAKE_P3C7_DIFF:-0} ;;\n'
    '    *" diff --quiet f1f4884 -- experiments/exp02_probe/probe_core.py "*) exit ${FAKE_CORE_DIFF:-0} ;;\n')
FAKE_PYTHON = J.FAKE_PYTHON.replace(
    '        [ "$p" = 2 ] && exit ${FAKE_P2_EXIT:-0}\n',
    '        [ "$p" = 2 ] && exit ${FAKE_P2_EXIT:-0}\n'
    '        [ "$p" = D ] && exit ${FAKE_PD_EXIT:-0}\n'
    '        [ "$p" = N ] && exit ${FAKE_PN_EXIT:-0}\n')
assert FAKE_GIT != J.FAKE_GIT and FAKE_PYTHON != J.FAKE_PYTHON
SCRIPTS = ("probe_9a_scan.sbatch", "probe_9a_scan_submit.sh", "probe_9a_det.sbatch", "probe_9a_det_submit.sh")


class Tree(J.Tree):
    """J.Tree with the scan and check scripts and the extended stand-ins; out is the job's output directory."""

    def __init__(self, tmp, job):
        super().__init__(tmp)
        exp = self.repo / "experiments" / "exp02_probe"
        for name in SCRIPTS:
            shutil.copy(H.EXP / name, exp)
        (self.bin / "git").write_text(FAKE_GIT)
        (self.project / "envs" / "soap" / "bin" / "python").write_text(FAKE_PYTHON)
        self.job = job
        self.out = self.project / "exp02" / f"probe9A_{job}" / J.JOB_ID
        self.sbatch = f"experiments/exp02_probe/probe_9a_{job}.sbatch"
        self.submit = f"experiments/exp02_probe/probe_9a_{job}_submit.sh"
