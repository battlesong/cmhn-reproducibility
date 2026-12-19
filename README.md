# CMHN Reproducibility

Code and minimal numerical artifacts for **Constrained Monotone Hazard Networks for First-Passage Laws of Hypoelliptic Ornstein-Uhlenbeck Diffusions** by Shuai Wang and Qian Yang.

## Setup

```bash
python -m pip install -r requirements.txt
```

## Quick Verification

Verify the saved 2D/3D checkpoints and archived curve arrays:

```bash
python smoke_test.py
```

Regenerate all numerical figures from the archived results:

```bash
python reproduce_figures.py
```

## Full Reproduction

To re-run all symbolic checks, PDE/Monte Carlo references, model training, cost benchmarks, and near-wall analyses from scratch:

```bash
python run_all.py
```

Then re-extract curves and regenerate figures:

```bash
mkdir -p regenerated
python src/figures/extract_curves.py regenerated/curves.npz
python src/figures/make_figures.py regenerated
```

## Structure

- `src/cmhn.py`: model architectures, PDE/MC solvers, training, and baseline experiments.
- `src/evaluate.py`: validation, paired statistics, and robustness experiments.
- `src/cost.py`: CPU/GPU accuracy-matched timing and break-even analysis.
- `src/nearwall.py`: near-wall scaling, ablations, quantiles, and Feynman-Kac checks.
- `src/verify.py`, `src/verify_features.py`: symbolic and high-precision analytical checks.
- `src/figures/`: curve extraction and plotting utilities.
- `figure_data/`, `results/`: minimal archived data and seed-0 checkpoints for quick verification and plotting.

Released under the MIT License.
