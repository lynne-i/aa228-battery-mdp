# Robustness: stress tests and walk-forward evaluation

All runs use the nominal model (1 MWh / 1 MW, 90% round-trip efficiency, 9 bins, γ = 0.9999, α = 1) and weights
(λ_s = 100, λ_d = 1, λ_e = 0.5). In each run, value iteration (VI) is compared with all 10 rule settings: proportional
k ∈ {0.1, 0.25, 0.5, 1, 2, 5} and band 10–90 / 20–80 / 30–70 / 40–60%. Cost = −total reward. A ratio below 1 means
VI is cheaper.

Scripts: `scripts/stress.py`, `scripts/walk_forward.py`. Data: `results/stress*.csv`, `results/walk_forward*.csv`.
Figures: `results/fig_stress.pdf`, `results/fig_walk_forward.pdf`, `results/fig_walk_forward_events.pdf`.

## 1. Walk-forward evaluation (main robustness result)

**Setup.** There are 25 test months, from Oct 2024 to Oct 2026. For each month, the frequency model is estimated
and VI is solved on **all data before that month only**. VI and every rule are then simulated on that month,
starting from 50% SoC. The model never sees the future. Training length grows from 305 days (Oct 2024) to 1,035
days (Oct 2026). The high-event months (Oct 2024 to Jan 2025) are included.

There are two rule comparisons:
- **Best rule for that month (hindsight):** the cheapest of the 10 settings on that month. This is strict and
  favours the rules, since no operator could choose this way.
- **Best rule so far (causal):** the setting with the lowest total cost over the earlier walk-forward months, which
  an operator could actually have chosen. It is band 20–80 in 21 of 25 months. The first month uses proportional 0.5.

**Results.**

| Comparison | Mean VI ÷ rule (± s.d.) | Range | Pooled over all months | Months VI worse |
|---|---|---|---|---|
| vs. best rule (hindsight) | 0.93 ± 0.05 | 0.83–0.99 | 0.925 | **0 of 25** |
| vs. best rule so far (causal) | 0.90 ± 0.09 | 0.62–0.99 | 0.876 | **0 of 25** |

- **Shortfall:** VI misses part of the response in 6 of 25 months, and the hindsight-best rule in 16 of 25. VI's
  worst month is Jun 2026, at 0.19% of required energy. That month the hindsight-best rule (proportional 0.5) has
  no shortfall but almost twice the extra wear (1.42 vs. 0.75 MWh/day).
- **Wear:** VI's extra throughput averages 0.44 MWh/day, against 0.59 MWh/day for the hindsight-best rule.
- **Largest causal gains:** the causal rule is worst in months whose conditions differ from earlier months. In Sep
  2026 VI costs 0.62× the best rule so far, because band 20–80 had 0.83% shortfall that month.

**What makes a month hard: drift, not frequency dips** (`fig_walk_forward_events`).
- The number of low-frequency events (minimum below 49.8 Hz) barely relates to VI's advantage (r = +0.25, and in
  the wrong direction). The four highest-event months (Oct 2024 to Jan 2025) give ratios of 0.90–0.99, and VI
  has zero shortfall in all of them.
- The largest one-day net change in stored energy from the response alone is a much better predictor
  (r = −0.60): the more the frequency pushes the battery one way for a whole day, the more VI gains.
- This makes physical sense. Events below 49.8 Hz are short dips, while SoC limits are reached through hours of
  frequency on one side of 50 Hz. A good example is 28 Sep 2026 (`fig_data_energy_one_day`): +1.9 MWh into a
  1 MWh battery in one day.

**Why monthly ratios (≈ 0.93) are higher than the nominal 99-day ratio (0.83).**
- Choosing the best of 10 rule settings separately for every month is a much stronger baseline than choosing one
  setting for 99 days. The best setting changes from month to month: proportional 0.5 in Sep 2026, band 20–80 in
  Aug 2026, band 30–70 in Oct 2026.
- Each month also restarts at 50% SoC, which likely helps the rules more than VI.
- The causal comparison (0.88 pooled) is the fairer one to quote alongside the nominal result.

## 2. Stress tests (`fig_stress`)

| Scenario | Train | Test | Events in test | VI ÷ best rule (hindsight) | VI ÷ proportional 0.5 |
|---|---|---|---|---|---|
| Nominal | before 25 Jul 2026 (967 days) | 25 Jul–31 Oct 2026 | 49 | 0.83 | 0.83 |
| Jan 2025 | all other months | Jan 2025 | 99 | 0.99 | 0.82 |
| Nov 2024 | all other months | Nov 2024 | 71 | 0.99 | 0.83 |
| Oct 2024 | all other months | Oct 2024 | 66 | 0.90 | 0.81 |
| Train 2024 only (high-event regime) | 2024 (366 days) | nominal window | 49 | 0.83 | 0.83 |
| Train after Feb 2025 (calm regime) | Mar 2025–24 Jul 2026 (511 days) | nominal window | 49 | 0.83 | 0.83 |

- **High-event months:** VI has zero shortfall and stays cheapest. Against the hindsight-best band rule it nearly
  ties (0.99), because these months contain many dips but little sustained drift. Note that these runs train on
  months after the test month, so they are not causal; the walk-forward test covers the same months causally and
  agrees (0.90 / 0.99 / 0.98 / 0.99 for Oct 2024 to Jan 2025).
- **Regime shift:** training only on the high-event regime (2024) or only on the calm regime (after Feb 2025) gives
  the same result as training on everything (0.827 / 0.825 vs. 0.826). The learned policy does not depend on which
  regime it was trained on, so the drop in events after Feb 2025 is not a problem for the model.

## 3. Takeaways for the paper

1. **VI is never worse than the best simple rule in any of 25 months tested walk-forward**, even when the rule is
   chosen with hindsight for each month. It is about 7% cheaper against the hindsight rule and about 12% cheaper
   against a rule an operator could actually have chosen (pooled).
2. **The gain comes mostly from reduced wear**: about 25% less extra throughput, with fewer shortfall months
   (6 vs. 16).
3. **Low-frequency events are the wrong measure of stress for SoC management.** Sustained one-sided drift is what
   matters, and VI's advantage grows with it (r = −0.60).
4. **The policy is robust to the training regime** (2024 only, after Feb 2025 only, or all data give the same
   result).
5. **Report the nominal 17% advantage alongside the walk-forward 7–12%.** The single 99-day window happens to
   contain unusually large drift days, so the walk-forward range is the honest headline.

## 4. Splits not used and why

- **Random minute-level split:** neighbouring minutes are strongly correlated (excursions last minutes to hours),
  so test minutes would leak into training and inflate the results. All splits here are by time.
- **Sliding (fixed-length) training window:** not run. The regime-shift results suggest it would not change the
  conclusions, since training on any single regime gives the same policy.
