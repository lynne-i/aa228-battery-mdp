# Sequential State-of-Charge Management for Battery Frequency Response Under Uncertainty

AA228/CS238 Final Project (Autumn 2026) — Victoria Dinov, Lynne Irvin

Formulate battery SoC management for frequency response as an MDP, solve it with value iteration,
and compare against rule-based baselines on held-out historical frequency traces. See
[`docs/proposal.pdf`](docs/proposal.pdf).

## Layout

```
scripts/           working pipeline: preprocess.py, frequency_mdp.py, make_synthetic_data.py
src/battery_mdp/   package skeleton (stubs only; code currently lives in scripts/frequency_mdp.py)
notebooks/         exploration / data analysis
tests/             unit tests
data/raw/          raw frequency CSVs (git-ignored, do not commit)
data/processed/    1-minute data from preprocess.py (git-ignored)
results/           metrics, transition matrix, run info, figures
report/            status update and final report
docs/              proposal and reference material
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data

NESO (Great Britain) historic system frequency, 1-second resolution, monthly CSVs (columns `dtm`, `f`),
from the NESO Data Portal ("System Frequency" dataset). Supported by National Grid ESO Open Data.

Months used: December 2023 – October 2026, contiguous (35 files, `fnew-2023-12.csv` … `fnew-2026-10.csv`).
Download the monthly CSVs into `data/raw/`. They are too large to commit.

## Run

Run from the repo root (default paths are relative to it):

```bash
python scripts/preprocess.py                              # data/raw -> data/processed (+ summary.csv)
python scripts/frequency_mdp.py --test_start 2026-07-25   # data/processed -> results/
```

Options for `frequency_mdp.py`: `--test_start 2026-07-25` (first held-out date; train on everything
before), `--test_frac 0.25` (last 25% of time held out; used when `--test_start` is not given),
`--nominal 60` for US data, `--gamma 0.9999` (per-minute discount, ~1 week horizon). All model parameters are at the top of
`scripts/frequency_mdp.py`.

Pipeline test without real data (~30 s):

```bash
python scripts/make_synthetic_data.py --days 14 --files 2
python scripts/preprocess.py --raw data/raw_synthetic --out data/processed_synthetic
python scripts/frequency_mdp.py --data data/processed_synthetic --out results_synthetic --test_frac 0.5
```

Outputs in `results/`:
- `results_test.csv`: metrics for each policy on the held-out test trace
- `transition_matrix.csv`: estimated T(f' | f)
- `run_info.json`: data periods, bin counts, all parameters used
- `fig_data.png`, `fig_policy.png`, `fig_soc_test.png`

## Model

- **State:** (SoC on a 51-point grid, bin of last minute's mean frequency deviation; 9 bins).
- **Action:** SoC-management power in {-0.2, ..., 0.2} MW. One step = 1 minute.
- **Dynamics:** droop response (deadband 0.015 Hz, full 1 MW at 0.5 Hz) is served first, management
  power after. T(f' | f) is the Dirichlet posterior mean (alpha = 1) estimated from training data.
- **Reward:** -(100 × shortfall MWh + 1 × throughput MWh + 0.5 × management charging MWh).
- **Solution:** value iteration; evaluated by simulating a continuous-SoC battery on the real held-out trace.
- **Baselines:** no management, proportional controller to 50% SoC, band rule (idle inside 30–70% SoC,
  0.1 MW back toward the band outside it), myopic (gamma = 0).

## Status

The pipeline runs on real NESO data (train 2023-12-01 – 2026-07-24, test 2026-07-25 – 2026-10-31).
Value iteration has the best test reward (-311.3 vs. -410.2 proportional and -2479.0 no management/myopic)
and ends the test at 55% SoC (proportional 49%), so it does not win by draining the battery.

Open items:
- [ ] Myopic baseline is identical to no management (with gamma = 0 recharging never pays off);
      consider a more informative baseline
- [ ] Either refactor `scripts/frequency_mdp.py` into `src/battery_mdp/` or remove the stubs
- [ ] Add unit tests

## Milestones

- [x] Proposal
- [ ] Status update
- [ ] Final report
- [ ] Peer reviews

## Contributions

| Member | Contributions |
| --- | --- |
| Victoria Dinov | |
| Lynne Irvin | |
