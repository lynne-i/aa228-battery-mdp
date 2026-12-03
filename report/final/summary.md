# Summary: methodology and key results

Sequential SoC management for battery frequency response (AA228/CS238 final project).

> **Read this first.** Everything below uses the **original baselines**. The band rule corrects at **0.1 MW**,
> half of value iteration's (VI's) maximum correction power of 0.2 MW. We later found that a band rule at
> **0.2 MW** matches VI to within about 1% (nominal ratio 1.01). VI's learned policy is itself a band rule:
> it idles between about 8% and 96% SoC and corrects at full power outside that range. The 17% advantage below
> is therefore **mostly a weak-baseline effect**. The fair-baseline rerun is in `results/fair_baseline/`
> (see its README). Discuss with Lynne which set the paper reports before drafting the results section.

All figures are in `results/` (PDF and PNG). The detailed write-ups are `report/final/methodology.md` (setup and
sweep tables) and `report/final/robustness.md` (stress tests and walk-forward). `robustness.md` describes an
older 25-month walk-forward; the numbers here are from the current 34-month run.

---

## 1. Problem and data

- **Task.** A 1 MWh battery holds a 1 MW frequency-response commitment. Every minute it must deliver a droop
  response: zero inside ±0.015 Hz, rising linearly to the full 1 MW at ±0.5 Hz. Between events the controller
  chooses a management power that steers SoC so the battery is neither empty nor full when the next event
  arrives. Too little management causes **shortfall** (undelivered response). Too much causes **wear**
  (throughput).
- **Data.** 35 months of 1-minute GB grid frequency from NESO, Dec 2023 to Oct 2026 (1.54 M minutes).
  - **Split by time.** Train on 1 Dec 2023 – 24 Jul 2026 (967 days); test on 25 Jul – 31 Oct 2026 (99 days,
    held out).
  - **Key facts:**
    - Frequency is outside the deadband 91% of the time.
    - There are 898 events below 49.8 Hz, most of them Oct 2024 – Jan 2025 (peak 99 in Jan 2025).
    - The median excursion lasts 5–6 minutes.
    - On a typical day the response alone charges 1.24 MWh and discharges 1.27 MWh, which is more than the
      battery's capacity.
- **Figures:**
  - `fig_schematic` (**Fig 1**): (a) frequency-response concept, (b) control loop, (c) droop curve.
  - `fig_data_deviation_all`: time spent at each frequency deviation, with the 9 MDP bins.
  - `fig_data_deviation_split`: train vs. test distributions.
  - `fig_data_monthly`: time outside the deadband and events per month.
  - `fig_data_excursions`: excursion-length distribution.
  - `fig_data_energy_daily` and `fig_data_energy_one_day`: daily energy the response requires. The worst test
    day, 28 Sep 2026, pushed +1.9 MWh into the 1 MWh battery.
  - `fig_data_time_of_day`: a strong half-hourly settlement-period pattern. It is not in the model (see
    Future work).

## 2. Methodology

### 2.1 MDP and value iteration
- **State:** (SoC on a 51-point grid, the bin of last minute's frequency deviation). There are 9 bins with edges
  at ±0.015, ±0.05, ±0.1 and ±0.2 Hz, giving 459 states.
- **Actions:** management power ∈ {−0.2, −0.1, −0.05, 0, 0.05, 0.1, 0.2} MW.
- **Transitions:**
  - SoC dynamics are deterministic given the frequency, with 95%/95% charge/discharge efficiency (90% round
    trip) and clipping at empty and full.
  - The frequency bin follows a Markov chain T(f′|f), estimated as the Dirichlet posterior mean (α = 1).
- **Reward:** r = −(λ_s·shortfall + λ_d·throughput + λ_e·energy charged), with nominal λ_s = 100, λ_d = 1 and
  λ_e = 0.5 (λ_e = 0.5 ≈ £70/MWh, so 1 unit ≈ £140).
- **Solution:** value iteration with γ = 0.9999 per minute, a horizon of about one week.

### 2.2 Baselines
- **Proportional:** u = k·(0.5 − SoC), k ∈ {0.1, 0.25, 0.5, 1, 2, 5}.
- **Band:** idle inside [b, 1−b] and correct at **±0.1 MW** outside it, for bands 10–90 / 20–80 / 30–70 / 40–60%.
- **No management** (u = 0). **Myopic** (VI with γ = 0) is identical to no management, because recharging never
  pays off within a single minute.

### 2.3 Evaluation
- **Simulation.** Every policy is simulated minute by minute on the **real held-out frequency trace**, not on the
  learned model, so model error shows up in the results.
- **Cost.** Cost = −total reward. Results are reported as VI cost ÷ the cost of the **cheapest rule setting
  chosen with hindsight on the test data**, which favours the rules.

## 3. Key results (original baselines)

### 3.1 Nominal test (`fig_soc_test`, `fig_policy`, `results/results_test.csv`)

| Policy | Full response | Shortfall (MWh) | Throughput (MWh) | Cost |
|---|---|---|---|---|
| Value iteration | 99.97% | 0.11 | 288.9 | **311** |
| Proportional 0.5 (best rule) | 100% | 0 | 376.4 | 377 |
| Band 30–70% | 99.87% | 0.52 | 309.7 | 379 |
| No management | 93.5% | 22.4 | 239.7 | 2,479 |

- **VI is 17% cheaper than the best rule** (ratio 0.83). Almost all of the gain is less wear: 49 MWh of extra
  throughput against 110 MWh for proportional 0.5, for only 0.04% of required energy undelivered.
- **The learned policy (`fig_policy`) is mostly a function of SoC.** It idles across a wide SoC range and
  corrects at ±0.2 MW near the limits. The frequency bin only shifts the thresholds slightly.

### 3.2 Reliability–wear trade-off (`fig_tradeoff`, `fig_tradeoff_by_method`, `fig_tradeoff_capacity`)
- **Sweep.** λ_s = 0.3–1000 for VI, against the gain and band-width sweeps for the rules.
- **VI dominates every rule setting that has nonzero shortfall.** For each such setting, some VI setting has
  less shortfall and less throughput. Example: VI at λ_s = 3 has 0.34 MWh of shortfall and 47.0 MWh of extra
  throughput, against 1.69 MWh / 47.2 MWh for band 10–90%.
- **VI never reaches zero shortfall.** At λ_s = 1000 it still misses 0.07 MWh, while proportional k ≥ 0.5
  reaches zero at 110+ MWh of extra throughput.
- **λ_s ≤ 1 gives no management.** At that weight, shortfall is cheaper than recharging.
- **Capacity sweeps** repeat the trade-off at 0.5, 0.75, 1 and 2 MWh, at fixed and at scaled power.

### 3.3 Sensitivity (`fig_sensitivity_physical`, `fig_sensitivity_modeling`, `fig_sens_<param>`)
These vary one parameter at a time. Each value is VI ÷ the best rule.

| Parameter | Range → ratio |
|---|---|
| Degradation cost λ_d (0.07–10, ≈ £10–1,400/MWh) | 0.79 → 0.95; the advantage shrinks as wear gets expensive |
| Round-trip efficiency (65–96%) | 0.90 → 0.82 |
| Capacity (0.5–4 MWh) | 0.86 at 0.5 MWh, 0.83 at 1, then 0.90–1.00 from 1.25 MWh up (a large battery barely needs management) |
| Frequency bins (1 / 3 / 5 / 9 / 13) | 29 / 0.89 / 0.83 / 0.83 / 0.82; with 1 bin, VI sees no drift and fails |
| Discount γ (0.9 → 0.99999) | 0.87 → 0.83; planning further ahead helps, and the gains level off beyond γ = 0.999 |
| Prior α (0.1–10) | 0.83 at every value; there is enough data that the prior does not matter |

### 3.4 Stress tests (`fig_stress`, `results/stress_summary.csv`)

| Scenario | VI ÷ best rule | VI ÷ proportional 0.5 |
|---|---|---|
| Nominal | 0.83 | 0.83 |
| Jan 2025 (99 events), trained on all other months | 0.99 | 0.82 |
| Nov 2024 (71 events) | 0.99 | 0.83 |
| Oct 2024 (66 events) | 0.90 | 0.81 |
| Train on 2024 only (high-event regime) | 0.83 | 0.83 |
| Train after Feb 2025 only (calm regime) | 0.83 | 0.83 |

- **High-event months:** VI has zero shortfall but nearly ties the hindsight-best band rule. These months have
  many dips but little sustained drift.
- **Regime shift:** the training regime does not change the result.

### 3.5 Walk-forward evaluation (`fig_walk_forward`, `fig_walk_forward_split`, `fig_walk_forward_events`)
- **Setup.** 34 test months, Jan 2024 – Oct 2026. Each month, VI is trained only on the data before it, starting
  from 1 month of training.

| Comparison | Mean ± s.d. | Range | Pooled | Months VI worse |
|---|---|---|---|---|
| vs. best rule for that month (hindsight) | 0.94 ± 0.05 | 0.83–1.00 | 0.94 | 0 of 34 |
| vs. best rule so far (causal; what an operator could pick) | 0.91 ± 0.09 | 0.62–0.99 | 0.89 | 0 of 34 |

- **Shortfall and wear.** VI has shortfall in 6 of 34 months, against 17 for the hindsight-best rule. Its extra
  throughput is 0.42 MWh/day, against 0.54 for that rule.
- **What makes a month hard is sustained drift, not frequency dips.**
  - VI's advantage correlates with the largest one-day net change in stored energy (r = −0.53).
  - It does not correlate with the number of events below 49.8 Hz (r = +0.34, the wrong direction).
- **A correlation that is not causal.** The ratio also correlates with training length (r = −0.54), but that is
  confounded with calendar period. The learning curve below shows that the amount of data does not matter.

### 3.6 Learning curve (`fig_learning_curve`)
- **Setup.** The test window is fixed; VI is trained on the most recent 0, 1, 7, 30, 61, 91, 182, 365 or 730 days,
  or on all of them.
- **The ratio is 0.82–0.83 at every length, including 0 days.** With no data (a uniform prior), VI still learns
  the same policy shape: idle in the middle and correct near the limits. Data only nudges the thresholds.
  - **What VI gets from the MDP:** the SoC dynamics and costs.
  - **What it doesn't get:** any value from the frequency statistics.

## 4. Takeaways (as originally framed)
1. VI is about 17% cheaper than the best simple rule on the nominal test, and 6–11% cheaper walk-forward. It is
   never worse in any month.
2. The gain is reduced wear, at similar reliability.
3. Sustained one-sided drift is the right measure of stress; event counts are not.
4. The result holds across efficiency, capacity, prior, discount (γ ≥ 0.99), bin count (≥ 5) and training regime.
   It shrinks when wear is expensive or the battery is large.

**Caveat (see the top of this document):** with a band rule at 0.2 MW, takeaway 1 becomes "VI matches a tuned
simple rule (within about 1%) without any tuning". VI also loses by 7–19% when wear is cheap (λ_d ≤ 0.2),
because it cannot reach zero shortfall. A likely cause is that a minute-level Markov model underestimates long
excursions.

## 5. Future work
- **Time-of-day state.** Use the minute within the half-hour settlement period, giving 13,770 states. The
  half-hourly pattern in `fig_data_time_of_day` is strong.
- **Better frequency model.** A higher-order or HMM model of the frequency, with QMDP, to capture sustained
  drift.

## 6. Reproduce
Run each script from the repo root:
- `python scripts/frequency_mdp.py`
- `python scripts/sweep.py`
- `python scripts/sensitivity.py`
- `python scripts/stress.py`
- `python scripts/walk_forward.py`
- `python scripts/learning_curve.py`
- `python scripts/fig_schematic.py`
- `python scripts/fig_data_supplement.py`

For the fair-baseline versions, prefix any of these with `FAIR_BASELINE=1` and add `--out results/fair_baseline`.
