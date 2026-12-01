# Methodology

## 1. Approaches

All approaches control the same battery: 1 MWh of usable capacity, 1 MW of committed response, and 95%
charging and discharging efficiency (about 90% round trip). In every one-minute step the battery first
delivers its required droop response: none inside a ±0.015 Hz deadband around 50 Hz, rising linearly to
the full 1 MW at ±0.5 Hz. The controller then chooses a management power u (MW, positive = charging) that
moves the state of charge (SoC) between frequency events. The approaches differ only in how they choose u.

### 1.1 Value iteration (MDP policy)

We model SoC management as a Markov decision process.

- **State** s = (e, f): SoC e on a 51-point grid (0%, 2%, …, 100%), and the bin f of the last minute's mean
  frequency deviation, with 9 bins (edges at ±0.015, ±0.05, ±0.1 and ±0.2 Hz), giving 459 states.
- **Actions:** seven management powers, {−0.2, −0.1, −0.05, 0, 0.05, 0.1, 0.2} MW.
- **Transitions:** SoC follows from the response and management energy, with efficiency losses and clipping
  at empty and full. The frequency bin follows a Markov chain T(f′ | f), estimated from training data as the
  Dirichlet posterior mean (α = 1 pseudo-count per transition).
- **Reward:**

  r = −(λ_s · shortfall + λ_d · throughput + λ_e · charged energy),

  where shortfall is the response energy the battery could not deliver, throughput is the total energy moved
  into and out of the battery (a proxy for degradation), and charged energy is the energy bought for SoC
  management. Nominal weights are λ_s = 100, λ_d = 1 and λ_e = 0.5.
- **Solution:** value iteration with discount γ = 0.9999 per minute, an effective horizon of about one week.

### 1.2 Proportional rule

A fixed rule that steers SoC toward 50% in every minute:

  u = k · (0.5 − SoC),

where SoC is a fraction of capacity, k is the gain, and u is rounded to the nearest allowed action.

### 1.3 Band rule

A fixed rule that does nothing while SoC stays inside a band [b, 1 − b], and otherwise corrects at a fixed
power back toward the band:

  u = +0.1 MW if SoC < b,  −0.1 MW if SoC > 1 − b,  0 otherwise.

### 1.4 Reference policies

- **No management:** u = 0 in every minute, so SoC drifts freely. It shows the size of the problem and is
  not a practical strategy.
- **Myopic:** value iteration with γ = 0, which optimizes only the current minute. It never recharges,
  because recharging only adds cost within a single minute, so it is identical to no management. It isolates
  the value of planning ahead.

### 1.5 Evaluation

The transition model is estimated on December 1, 2023 – July 24, 2026 (967 days). Every policy is then
evaluated by simulating the battery minute by minute on the held-out real frequency trace from July 25 to
October 31, 2026 (99 days), not on the learned model, so errors in the model show up in the results. The
simulated battery tracks SoC continuously, and each policy sees only the previous minute's frequency bin.

## 2. Reliability–wear trade-off (parameter sweep)

Each approach except no management has one parameter that sets how hard it works to stay away from the SoC
limits. Sweeping that parameter traces a curve from "protect the battery" to "protect reliability".

| Approach | Swept parameter | Values | Held fixed |
|---|---|---|---|
| Value iteration | Shortfall weight λ_s | 0.3, 1, 3, 10, 30, 100, 300, 1000 | λ_d = 1, λ_e = 0.5, γ = 0.9999 |
| Proportional rule | Gain k | 0.1, 0.25, 0.5, 1, 2, 5 | Target SoC 50% |
| Band rule | Band [b, 1 − b] | 10–90%, 20–80%, 30–70%, 40–60% | Correction power 0.1 MW |
| No management | — | single point | — |

For value iteration, λ_s is the cost of one MWh of undelivered response relative to one MWh of throughput.
Each λ_s gives a separate MDP, solved separately; the transition model is estimated once and shared.

### The trade-off figure (`results/fig_tradeoff.pdf`)

Every point is one setting of one approach, evaluated on the test trace.

- **x-axis: extra throughput over no management (MWh).** Throughput is the total grid-side energy moved into
  and out of the battery over the test period, from both droop response and management. We subtract the
  throughput of no management (239.7 MWh), so the axis shows the additional energy moved because of the
  policy, our measure of the extra wear it causes. Part of it is response energy that no management failed to
  deliver (about 22 MWh for any policy with near-zero shortfall); the rest is management charging and
  discharging.
- **y-axis: shortfall (MWh, log scale).** The total droop-response energy the grid required but the battery
  could not deliver because it was empty (under-frequency) or full (over-frequency). Policies with zero
  shortfall are drawn on the bottom tick, labelled "0", because zero cannot be shown on a log scale; the gap
  between that tick and 10⁻¹ is not to scale.

A policy is better when it sits lower and further left. One setting **dominates** another if it has no more
shortfall and strictly less throughput.

## 3. Sensitivity analysis (planned)

The trade-off sweep varies a preference: how much reliability is worth relative to wear. The sensitivity
analysis instead varies assumptions we are uncertain about, to test whether the conclusions still hold if
they are wrong. Each parameter is changed one at a time from its nominal value, and value iteration is
compared with the proportional and band rules at each setting.

| Assumption | Nominal | Values tested |
|---|---|---|
| Degradation cost λ_d (from battery cost and cycle life) | 1 (relative) | Low / medium / high scenarios (about £12, £30, £67 per MWh of throughput; values to be sourced) |
| Charging / discharging efficiency η | 0.95 | 0.90, 0.95, 0.98 |
| Battery capacity | 1 MWh | 0.5, 1, 2 MWh |
| Frequency bins | 9 | 5 (coarser), 13 (finer) |
| Discount factor γ | 0.9999 | 0.999, 0.9999, 0.99999 |
| Dirichlet pseudo-count α | 1 | 0.1, 1, 10 |
