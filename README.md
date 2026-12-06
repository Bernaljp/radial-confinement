# radial-confinement

Code for "A Unifying Radial Confinement Principle for Learning Nonlinear Dynamics": the Python package
`radconf`, which trains neural ordinary differential equations with and without radial-dominance penalties and
evaluates them, the configuration of every training campaign in the paper, and the scripts that rebuild every
figure and table from the per-run records.

**Start with the notebook**
[`notebooks/factorial_results_and_tutorial.ipynb`](notebooks/factorial_results_and_tutorial.ipynb). It is stored
with its outputs, so it can be read on GitHub without running anything. It walks through the 540 factorial runs of
the Hopf normal form and then shows how to use `radconf` on a system of your own.

## Contents

```
src/radconf/         the package: systems and reference data, vector-field models, penalties, training, metrics
tests/               pytest suite
configs/             one YAML file per campaign of the paper (factorial, sweeps, capacity, ablation6)
scripts/             run_one.py (one training run), run_grid.py (a whole campaign, one process per run)
reproducibility/     verify_run.py, export_records.py, and figures/: the scripts for every figure and table (below)
notebooks/           a worked example: the factorial results for one system, and radconf on a new system
```

## Installation

Python 3.12 and [uv](https://docs.astral.sh/uv/):

```bash
./setup_env.sh                      # creates .venv with the exact versions used for the paper (requirements-lock.txt)
.venv/bin/python -m pytest -q tests # 25 tests, a few minutes
```

The lock file pins PyTorch 2.5.1 (CUDA 12.1 build), torchdiffeq 0.2.5, NumPy 2.5.1, SciPy 1.18.0, pandas 3.0.3 and
matplotlib 3.11.1. No GPU is needed: every run in the paper used the CPU, one thread per run.

## Worked example

`notebooks/factorial_results_and_tutorial.ipynb` (stored with its outputs, so it can be read on GitHub) walks
through all 540 factorial runs of the Hopf normal form (paired comparisons with vanilla, the learned fields far
from the data, the dynamics, the limit cycle and the certificates), then shows how to add a new system to the
package, train vanilla and RD data-derived models on it, and use the penalty in your own PyTorch training loop.
To run it, add Jupyter to the environment (`uv pip install --python .venv/bin/python jupyter`) and set
`RADCONF_RECORDS` (below).

## Systems and models

| id | system | | id | model (paper name) |
|---|---|---|---|---|
| S1 | linear spiral | | `unc` | vanilla (unregularized) |
| S2 | Van der Pol oscillator | | `rdo` | RD as specified |
| S3 | Hopf normal form | | `rdo_sh` | RD + shell |
| S4 | double well | | `rdo_shn` | RD + shell, normalized |
| S5 | Lorenz system | | `rdf` | RD data-derived |
| S7 | 64-unit random network | | `l1` | plain inward hinge |
| | | | `lcol` | weak inward-growth penalty |
| | | | `l3a` | bounded drift |
| | | | `l3b` | Lipschitz contraction |
| | | | `sabl_*` | six-term penalty and its leave-one-out variants (ablation) |

Training data are not downloaded: `radconf.systems` integrates every system from its known field with seeded
initial states, so each run regenerates its own data.

## One run

```bash
.venv/bin/python scripts/run_one.py --system S3 --model rdf --seed 0 --config configs/factorial.yaml \
    --regime factorial --window 2 --hidden 64 --teacher-mode clean --teacher-weight 1.0 \
    --device cpu --out results/demo
```

trains RD data-derived on the Hopf normal form (single-step training with clean derivatives, width 64, seed 0),
the factorial run `S3__rdf__ss_cleanT__h64__seed0`, and writes `results/demo/metrics.json` (every metric of
the paper for this run) and `results/demo/rollouts.npz` (the stored trajectories and field samples the figures
use). `scripts/run_grid.py --dry-run` prints the size of a campaign and the arguments of its first 20 runs.

## The four campaigns

| campaign | runs | training time | command |
|---|---:|---:|---|
| factorial | 1,980 | 196 core-hours | `scripts/run_grid.py --config configs/factorial.yaml --only factorial --runs-dir results/factorial` |
| sweeps | 760 | 48 core-hours | `scripts/run_grid.py --config configs/sweeps.yaml --only sweeps --runs-dir results/sweeps` |
| capacity | 480 | 20 core-hours | `scripts/run_grid.py --config configs/capacity.yaml --only netsize --runs-dir results/capacity` |
| ablation6 | 420 | 20 core-hours | `scripts/run_grid.py --config configs/ablation6.yaml --only netsize --runs-dir results/ablation6` |

Add `--device cpu --workers N` (one single-threaded process per worker). Training the 3,640 runs takes about
284 core-hours; with 116 workers on a 128-core workstation the four campaigns took about two hours of wall time.
A run whose folder already holds a `metrics.json` is skipped, so an interrupted campaign resumes where it
stopped.

## Per-run records and exact reproduction

Each run writes its record (`metrics.json` and `rollouts.npz`; 2.7 GB for all 3,640 runs) to its own folder, so
the four campaign commands above produce the records of the paper under `results/`. Point the environment
variable `RADCONF_RECORDS` to the folder that holds `factorial/`, `sweeps/`, `capacity/` and `ablation6/` (one
subfolder per run); the notebook and the figure scripts read the records from there (the notebook's part A needs
only `factorial/`).

Training is deterministic. Any single run can be retrained and compared with an existing record:

```bash
export RADCONF_RECORDS=results
.venv/bin/python reproducibility/verify_run.py factorial S3__rdf__ss_cleanT__h64__seed0
```

On the same software stack every metric and every stored rollout is identical (the script compares them bit
for bit, leaving out only the wall-clock time and the device name). Across machines, results agree to about
1e-8 relative, with occasional larger differences.

## Figures and tables

`reproducibility/figures/` holds the scripts that draw every figure and write every table of the paper from the
records; `make_figures.sh` runs them in order:

```bash
export RADCONF_RECORDS=/path/to/records                       # factorial/, sweeps/, capacity/, ablation6/
WORKERS=16 reproducibility/figures/make_figures.sh             # every step -> figures_out/
reproducibility/figures/make_figures.sh fig1 layout tables     # some steps
```

| paper item | script | computed from | retrains models |
|---|---|---|---|
| Fig. 1 | `fig1.py` | fields, radial profiles and simulations of the example systems, from their equations | no |
| Fig. 2 | `fig2.py` | factorial records; panels B and C from the 120 Lorenz models of vanilla and RD data-derived, retrained exactly by `capture_models.py` (then `analyze_models.py`, `field_slices.py`) | yes (120 runs) |
| Fig. 3 | `layout.py` | factorial and ablation records | no |
| Fig. 4 | `layout.py` | factorial records; panel A from four Hopf models retrained exactly by `retrain_capture.py` | yes (4 runs) |
| Figs. S1 to S3 | `layout.py` | factorial, capacity and sweep records | no |
| Tables S1 to S9 | `tables.py` | system definitions, analytic and data-derived constants, and the records | no |
| Table B2 | `table_b2.py` | a numerical computation, no training runs | no |
| Table 1, Table B1, Figs. B1 to B4 | written or drawn by hand, not generated by this code | | |

The records keep each run's metrics and trajectories but not its trained network, so the panels that show learned
fields retrain those runs; each retrained run is compared with its stored record (a `check.json` file next to its
output), and on the same software stack all 124 are identical. Built from the paper's records with the pinned
environment, every figure above is pixel-identical to the manuscript's and every table matches it. On a shared
128-core workstation the 120 Lorenz runs took 25 minutes with 40 workers and their analysis 12 minutes, the four Hopf
runs 11 minutes, and every other step a few minutes.

Outputs in `figures_out/`: `fig1.pdf` to `fig4.pdf` and `figS1.pdf` to `figS3.pdf` (with PNG copies), `tables.md`,
`table_B2.md`, `numbers/` (the values quoted in the captions and the text), and the intermediate data in `cache/` and
`fig2/` (the 120 trained models take 256 MB). The figures use the Liberation Sans font (package `fonts-liberation` on
Debian and Ubuntu); without it matplotlib substitutes another font and the figures change slightly.

## License

MIT (see `LICENSE`).

## Citation

To be added on publication.
