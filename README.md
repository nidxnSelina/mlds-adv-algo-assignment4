# MLDS Assignment 4: AutoML (Genetic Algorithm and Bayesian Optimization)

Tunes the mini-batch size B ∈ [16, 1024] and the hidden activation ∈ {relu, sigmoid, tanh} of a one-hidden-layer MLP
(784 → 128 → 10, plain mini-batch SGD, lr = 0.1) on the digit subset (labels 0–9) of the Federated EMNIST data.
The objective is the validation macro-F1 at convergence (early stopping, patience 20 epochs, max 1000 epochs).
The report is `report.pdf` (source: `report.docx`).

## Setup
```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```
Put the Canvas data files (`train_data.npy`, `test_data.npy`, same as Assignment 3) in `data/`. They are not in the
repo because they are too large for GitHub. Only labels 0–9 are used. The training file is split 80/20 (stratified,
seed 0) into training and validation; the test file is only used in the `final` step.

## Run
From the repo root, with `PYTHONPATH=src`:

| Step | Command | Output |
|---|---|---|
| All tuning experiments (parallel) | `bash run_all.sh` (uses `PY=python`, `WORKERS=7`) | `results/*.json`, `results/logs/` |
| Ground-truth grid (13 B × 3 activations) | `python src/experiments.py grid` | `results/grid.json` |
| Part 1: Genetic Algorithm | `python src/experiments.py ga --seed 0` (also 1, 2) | `results/ga_s0.json` |
| Part 2: Bayesian Optimization | `python src/experiments.py bo --seed 0` (also 1, 2) | `results/bo_s0.json` (progress table inside) |
| Random-search baseline | `python src/experiments.py random --seed 0` | `results/random_s0.json` |
| Retrain chosen settings, test F1 | `python src/experiments.py final` | `results/final.json` |
| Winner's-curse check | `python src/experiments.py recheck` | `results/recheck.json` |
| Validation tests on the real model | `python src/experiments.py noise` / `shuffle` / `longrun` | `results/noise.json` ... |
| Validation tests on synthetic functions | `python src/tests.py` (all) or `python src/tests.py roulette age` | `results/tests.json` |
| Figures, report | `python src/plots.py`, then `python src/build_report.py` | `figures/`, `report.docx` |

Add `--device cuda` to run on a GPU (the model is small, so CPU is about as fast).

## Tests
| Test | What it checks | Pass criterion |
|---|---|---|
| `tests.py roulette` | Wheel spins match the roulette probabilities; equal / zero fitness | χ² p-values uniform (≈5% below 0.05); uniform probabilities for ties |
| `tests.py encoding` | All 4096 chromosomes decode to a valid (B, act); invalid code 11 repaired; crossover cut | B ∈ [16, 1024], 3 activations equally likely |
| `tests.py age` | Age-based selection for lifetime 1, 3, 6 | Every lifespan = lifetime; N/lifetime replacements per generation |
| `tests.py surrogate` | GA vs. ablations (no selection / mutation / crossover) and random search on a surrogate of the real landscape, 100 seeds | Full GA beats random search and the no-selection ablation |
| `tests.py bo_surr` | BO vs. random search on the surrogate, 30 seeds | BO lower regret |
| `tests.py moved` | Optimum moved to (B = 600, sigmoid) | Both tuners follow it |
| `tests.py flat` | Constant fitness | No crash; GA keeps diversity |
| `tests.py noisy` | Measured seed noise added to the surrogate | Regret and winner's-curse optimism |
| `experiments.py noise` | Same config, 5 training seeds | Seed noise vs. gaps between configs |
| `experiments.py shuffle` | Training labels shuffled | All F1 ≈ chance; GA cannot improve |
| `experiments.py longrun` | 3000-epoch runs for B = 16, 128, 1024 | Ranking of B unchanged |
| `experiments.py recheck` | GA and BO choices re-trained with 5 new seeds | Size of the winner's curse |

## Code
- `src/core.py`: data, MLP, SGD training with early stopping, macro-F1, cached black-box fitness
- `src/ga.py`: Genetic Algorithm (roulette, one-point crossover, mutation, age-based selection), no GA packages
- `src/bo.py`: Bayesian Optimization with `bayesian-optimization`
- `src/experiments.py`, `src/tests.py`: experiments and validation tests
- `src/plots.py`, `src/build_report.py`: figures and report
