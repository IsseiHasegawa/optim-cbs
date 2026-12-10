# optim-cbs

Experiment code for the senior thesis *Critical Batch Sizes of Stateful
Optimizers in Language-Model Training* (Issei Hasegawa, Allegheny College,
CMPSC 600/610, 2026–27) and for a paper in preparation on the same research.

The critical batch size (CBS) is the batch size beyond which a larger batch no
longer reduces the number of optimizer steps in proportion to its size. This
repository measures how the CBS of Muon-type optimizers changes with momentum,
weight decay, and a constraint on the norm of each weight matrix (Hyperball),
and checks estimators of the CBS against the measurement. All experiments use
the optimization track (Track 3) of the
[Modded-NanoGPT](https://github.com/KellerJordan/modded-nanogpt) benchmark: a
12-layer GPT with a width of 768, trained on FineWeb 10B, with a target
validation loss of 3.28.

The repository was called `soap-cbs` until December 8, 2026. Some paths, the
W&B project (`soap-cbs`) and the folder names on the clusters still use the old
name.

## What the code does

| Part of the study | Main entry points |
|:--|:--|
| Train four versions of Muon at five batch sizes (131,072 to 2,097,152 tokens) and three momentum coefficients, and find the steps needed to reach the target loss | `scripts/track3_cmp_w.py` (MuonW and `muon1`, MuonW without weight decay), `scripts/track3_cmp_h.py` (MuonH and `muon2`, MuonH without Hyperball), settings in `scripts/track3_cmp_hparams.py`, analysis in `scripts/track3_cmp_t12s33_fit.py` |
| Compute the stateless and state-aware estimators of the CBS from checkpoints saved during training | `scripts/track3_cmp_q2_probe.py` (probe driver), `scripts/track3_cbs_estimators.py` and `scripts/track3_cbs_probe.py` (estimators), `scripts/track3_cmp_q2_aggregate.py` |
| Train MuonH with a batch size set during training by an estimator, a simple increasing schedule, or a fixed batch | `scripts/track3_sweep37_adapt.py`, `scripts/track3_muonh_s3*.py` |
| Draw the figures and tables | `scripts/track3_cmp_t12_figures.py`, `scripts/track3_figc_figures.py` |

Each training script is a copy of a Track 3 record's training code with only
the changes listed in its docstring. The tests check that the copies differ from
the record code only in those lines.

## Repository layout

| Path | Contents |
|:--|:--|
| `scripts/` | Training copies, probes, analysis, ledger and W&B tools |
| `tests/` | `pytest` tests (CPU only) |
| `experiments/expNN_name/` | One folder per experiment: pre-registration (`README.md`, `todo/todoN.md`), Slurm job and submit scripts, `results/`, `figures/` |
| `specs/` | The implementation spec of each work item |
| `notebook/` | Dated research notes (`YYYY-MM-DD.md`) |
| `third_party/` | Code taken from other projects (see [Third-party code](#third-party-code)) |
| `checks/` | Records of the cluster and environment checks, including the pinned environment |
| `paper/` | Planning documents and drafts shared with collaborators; not part of the artifact |
| `CLAUDE.md` | Working rules for this repository (recording, naming, review before running) |

## Requirements

- **Training and probes:** one NVIDIA GPU with 80 GB or more of memory per run
  (H100 80GB on Bridges-2 and Anvil AI; GH200 on DeltaAI), Linux, and a Slurm
  cluster for the job scripts. Batches larger than fit in memory are formed by
  gradient accumulation, so one GPU covers every batch size.
- **Data:** about 21 GB for the 103 training shards and the validation shard
  of FineWeb 10B in GPT-2 tokens. Each checkpoint takes about 1.4 GB.
- **Tests and analysis:** any machine with Python; no GPU is needed.

## Installation

### GPU machine (training and probes)

The pinned environment is recorded in `checks/anvil_2026-11-07/`: Python
3.12.14, torch 2.14.0+cu130, numpy 2.5.3, wandb 0.30.0, tiktoken 0.14.0, and
Muon from `KellerJordan/Muon@f98f1ca`. On Linux x86-64 with conda:

```bash
git clone git@github.com:IsseiHasegawa/optim-cbs.git
cd optim-cbs
conda create -n optim-cbs --file checks/anvil_2026-11-07/soap_conda_explicit.txt
conda activate optim-cbs
pip install --no-deps -r checks/anvil_2026-11-07/pip_requirements_anvil.txt
python -m pip freeze | sha256sum   # the job scripts compare this with WANT_PIP_SHA
```

Then check the GPU node:

```bash
python scripts/gpu_smoke_test.py   # CUDA, a BF16 matmul, and one W&B log entry
```

### Laptop or CPU machine (tests and analysis)

The tests were run on macOS with Python 3.14 and these packages:

```bash
python3 -m venv .venv
.venv/bin/pip install torch==2.14.0 numpy==2.5.3 scipy==1.18.1 matplotlib==3.11.2 \
    pytest==9.1.1 tiktoken==0.14.0 wandb==0.30.0 huggingface_hub==1.33.0 datasets==5.0.1 \
    "muon-optimizer @ git+https://github.com/KellerJordan/Muon@f98f1cacc0263b04290753e32be8d498c1efc806"
```

## Data

The data are the GPT-2 tokens of FineWeb 10B published as `kjj0/fineweb10B-gpt2`
on Hugging Face, fetched with the benchmark's own script. The script writes the
files next to itself, so copy it to the data folder first:

```bash
DATA=/path/to/data/track3           # outside the repository
mkdir -p "$DATA"
cp third_party/modded_nanogpt/cached_fineweb10B.py "$DATA"/
(cd "$DATA" && python cached_fineweb10B.py 103)
REV=$(python -c 'import huggingface_hub; print(huggingface_hub.HfApi().dataset_info("kjj0/fineweb10B-gpt2").sha)')
python scripts/track3_data_manifest.py "$DATA/fineweb10B" --hf-revision "$REV" \
    --train-files 103 --out "$DATA/manifest_103.json"
```

The thesis runs used revision `889765ea1f903759787add96995d81171b632d0c` of the
data set.

The manifest records the name, size, SHA-256, and header of every file. The job
scripts compare its SHA-256 with `WANT_MANIFEST_SHA` before they train. All 103
training shards are needed: the last 8 are reserved for the estimator probes,
and the training code checks before it starts that it will never read them.

## Running the tests

```bash
.venv/bin/python -m pytest -q
```

`pytest.ini` limits collection to `tests/`: 85 files. They check the settings
tables, the rules of each analysis, the job and submit scripts, and that each
training copy differs from the record code only in the documented lines. They
need no GPU.

The tests that use KL-SOAP need `third_party/kl_opt.py`; fetch it first with
`python scripts/fetch_kl_opt.py`. Without it, about 150 more tests are skipped
and about 20 fail.

On 2026-12-09 (commit `fafe48f`, macOS, Python 3.14), a full run collected 6,377
tests in about 40 minutes: 6,368 passed and 9 were skipped. The 9 skipped tests
are 8 that need the environment variable `TRACK3_REPO` and one that needs
`torch.compile`, which is not available on the Mac. Until that commit, 29 tests
of two submit scripts failed on any day after the scripts' deadlines
(2026-11-07 and 2026-11-25), because they read the real clock; they now fix the
clock at a time before each deadline (spec 14-10).

## Running one training run

The thesis runs were started through the job scripts described in the next
section, which add many checks. To try a single run by hand on a GPU machine,
for example MuonW with the settings of Track 3 record #36 at the benchmark's
batch of 524,288 tokens and 3,250 steps:

```bash
REPO=/path/to/optim-cbs
mkdir -p ~/runs/example/data && cd ~/runs/example
ln -s "$DATA/fineweb10B" data/fineweb10B
SWEEP_BATCH_TOKENS=524288 SWEEP_TRAIN_STEPS=3250 \
CMP_METHOD=muonw CMP_SETTING=rec CMP_SEED=1 \
torchrun --standalone --nproc_per_node=1 "$REPO/scripts/track3_cmp_w.py"
python "$REPO/scripts/track3_cmp_run_check.py" sweep
```

The settings are read from environment variables only:

| Variable | Meaning |
|:--|:--|
| `SWEEP_BATCH_TOKENS` | Batch size in tokens, a multiple of 65,536 (required) |
| `SWEEP_TRAIN_STEPS` | Number of optimizer steps K (required) |
| `CMP_METHOD` | `muonw` or `muon1` for `track3_cmp_w.py`; `muonh` or `muon2` for `track3_cmp_h.py` |
| `CMP_SETTING` | `rec` (the Track 3 record's settings, 524,288 tokens only) or `dang` (the per-batch settings of Dang et al.) |
| `CMP_SEED` | Seed, an integer 0 or larger |
| `CMP_MU` | Momentum coefficient of the matrices, in [0, 1) (default: the value in the settings table) |
| `SWEEP_SAVE_STEPS`, `SWEEP_SAVE_DIR` | Steps at which to save checkpoints, and where (default: no saves) |

The run writes the Track 3 log to `logs/`, and the evaluations and records to
`sweep/metrics.jsonl` and `sweep/summary.json`. An unknown variable, a
combination that is not in the settings table, or a missing data shard stops
the run before the model is built.

## Running the experiments as they were run

Each experiment of the thesis is pre-registered in
`experiments/exp03_track3_baseline/todo/todoN.md`, and its Slurm job and submit
scripts are in the same folder (`todo12_*` for the comparison of the four
versions, `todo9_*` for the adaptive batch size of MuonH, `todo13_*` and
`todo14_*` for the experiments still in progress). The submit scripts refuse to
run unless the working tree is clean and at the commit given to the job, check
the environment, the data manifest, and the SHA-256 of the training code, and
write one ledger record per run. Most of them accept `DRY_RUN=1`, which prints
the commands without submitting anything.

These scripts are a record of how each run was started rather than portable
tools. Their `#SBATCH` lines, accounts, and `$PROJECT` paths are those of my
allocations on Bridges-2, Anvil AI, and DeltaAI, and many of them refuse to run
on another cluster or from another working-tree path, even with `DRY_RUN=1`.

## How results are recorded

- **Pre-registration:** the purpose, conditions, and pass criteria of each
  experiment are committed before its runs (`experiments/.../todo/todoN.md`).
- **Ledger:** one JSON record per run, with the commit, the job id, the
  settings, and the SHA-256 of the code and the data.
- **Weights & Biases:** entity `hasegawa01-allegheny-college`, project
  `soap-cbs` (some experiments use their own project).
- **Notebook:** `notebook/YYYY-MM-DD.md` records what was done and why.

Large files (data, checkpoints, ledgers, logs) are kept on the clusters, not in
git.

## Third-party code

| Path | Source | License |
|:--|:--|:--|
| `third_party/modded_nanogpt/` | Track 3 record code taken unchanged from [KellerJordan/modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt) at commit `4ea6b93`; the source and SHA-256 of each file are in `SOURCE.md` and `SHA256SUMS` | MIT (`third_party/modded_nanogpt/LICENSE`) |
| `third_party/soap.py` | [nikhilvyas/SOAP](https://github.com/nikhilvyas/SOAP) at commit `a1e5535` | MIT (`third_party/SOAP_LICENSE`) |
| `third_party/kl_opt.py` | KL-SOAP, shared by its authors | No license. It is not committed as a file; `scripts/fetch_kl_opt.py` fetches it onto the machines that run it. Its source is also stored in the two `soap_sources.json` records under `paper/experiments/`. |

## Status and limitations

- The comparison of the four versions, the estimator probes, and the adaptive
  batch size of MuonH are complete. A wider range of momentum for MuonH (TODO13)
  and repeated runs of the adaptive batch size with several seeds (TODO14) are
  in progress. The SOAP-type experiments (KL-SOAP-H) are paused.
- Every result comes from one model size and one data set.
- GitHub Actions runs the CPU tests (`.github/workflows/tests.yml`) on each push
  to `main` that changes the code, the tests or the job scripts. The training
  runs and the probes need the clusters and are not run there. It skips the 70
  tests listed in `.github/ci_deselect.txt`, which need a GPU's pinned memory,
  the macOS environment of the figures' baseline, or more free disk than the
  runner has, or whose result depends on the last digits of a CPU computation
  or on measured times; each of them passed on the Mac on 2026-12-09.
- No license has been chosen for the code written in this repository.
