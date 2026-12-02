# Final Report Plan — due **Fri Dec 4, 5:00 pm** (Gradescope)

Format: **paper**, 4–6 pages excluding references and appendix, conference template, plus a contributions
section after the conclusions. One member submits and tags the other. We are registered for **4 units**, so
the bar is extra depth: the λ sweep, sensitivity analysis, stress tests and the HMM + QMDP extension.

| Day | Owner | Focus |
|---|---|---|
| Mon Nov 30 | Lynne | Lock the data and code; λ sweep; sensitivity; stress tests; figures |
| Tue Dec 1 | Lynne | HMM + QMDP (time-boxed); finalize results; results outline and handoff |
| Wed Dec 2 | Both → Vicky | **Check-in 1** (handoff walkthrough); Vicky drafts the paper |
| Thu Dec 3 | Vicky → Both | Vicky completes the draft; **Check-in 2** (full review, evening) |
| Fri Dec 4 | Vicky (+ Lynne) | Fix review comments, polish, **submit by noon** (5 pm is the hard stop) |

Rule for the whole week: every number in the paper comes from a file in `results/`. No hand-copied numbers.

---

## Lynne — Mon Nov 30: experiments

### 1. Lock the baseline (≈30 min)
- [x] Commit the current state: 35-month data, `--test_start` option, updated README
- [x] Delete `scripts/README-3.md` (merged into README) and untrack `data/raw/frequency_mdp.zip`
- [x] Commit `results/` from the baseline run:
      `python scripts/frequency_mdp.py --test_start 2026-07-25`
      (VI −311.25, proportional −410.23, none/myopic −2479.01; final SoC 0.554 / 0.490 / 0.453)
- [ ] Record the main settings in one place for the paper's experiment section:
      1 MWh / 1 MW, η = 0.95/0.95, deadband 0.015 Hz, full response at 0.5 Hz, 51 SoC points, 9 bins,
      7 actions, γ = 0.9999, α = 1, train Dec 1 2023 – Jul 24 2026 (967 days),
      test Jul 25 – Oct 31 2026 (99 days)

### 2. λ sweep: the main result (Analysis and Results)
- [x] Add a sweep script (e.g. `scripts/sweep.py`) that reuses the functions in `frequency_mdp.py`
- [x] Sweep λ_s over {0.3, 1, 3, 10, 30, 100, 300, 1000} with λ_d = 1 and λ_e = 0.5 fixed (log-spaced)
- [x] For each λ_s, solve VI and simulate on the test trace. Save the shortfall (MWh and minutes),
      throughput, charging energy, final SoC and total reward to `results/sweep_lambda.csv`
- [x] **Figure: trade-off curve.** x = throughput (wear), y = shortfall (reliability), one point per λ_s
      for VI. Overlay proportional and no management as single reference points.
      Question it answers: "how much extra degradation buys how much reliability?"
- [x] Note where VI **dominates** proportional (equal or lower shortfall with less throughput) and where it doesn't

### 3. Baseline fairness
- [ ] Tune the proportional baseline's gain (and possibly its target) on **training** data, then report the
      tuned version. Otherwise a reviewer can say we beat a weak baseline.
- [ ] Decide how to present myopic: it's identical to no management. Keep it as evidence that planning ahead
      matters, and say so in one sentence.
- [x] Optional: add a deadband rule baseline (recharge only when SoC is outside [0.3, 0.7])

### 4. Sensitivity analysis (Discussion: assumptions and limitations)
One parameter at a time from the nominal settings; VI vs. proportional each time. Save to
`results/sensitivity.csv`.
- [x] Degradation cost λ_d ∈ {0.07, 0.1, 0.2, 0.5, 1, 2, 5, 10} (≈ £10–1,400/MWh; not covered by the λ_s sweep)
- [x] Round-trip efficiency ∈ {65, 75, 85, 90, 96}%
- [x] Capacity E_cap ∈ {0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 3, 4} MWh (with P_commit = 1 MW)
- [x] Bins ∈ {1, 3, 5, 9, 13} (1 bin is degenerate: the model sees no response at all)
- [x] Discount γ ∈ {0.9, 0.99, 0.999, 0.9999, 0.99999} (effective horizon from ~10 min to ~70 days)
- [x] Dirichlet α ∈ {0.1, 1, 10}
- [x] Present it as one compact table, or a small-multiples figure if it reads better
      (`fig_sensitivity_physical` + `fig_sensitivity_modeling` for the main text, `fig_sens_<parameter>` for the appendix)

### 5. Robustness and stress tests (data uncertainty)
- [x] **Rolling evaluation (done as walk-forward, 25 months; `scripts/walk_forward.py`, `report/final/robustness.md`):** leave one month out (or test on each of the last 6 months). Report
      mean ± std of the VI advantage over proportional. That gives error bars instead of one test window.
- [x] **High-event stress months (`scripts/stress.py`):** test on Jan 2025 (99 events < 49.8 Hz), Nov 2024 (71) and Oct 2024 (66),
      training on all other months. These replace December 2023 from the status update, which turned out to be ordinary.
- [x] **Regime shift (`scripts/stress.py`; also train after Feb 2025 only):** events dropped sharply after Feb 2025. Compare training on 2024 only vs. training on all data,
      tested on the same window. That's evidence for the hidden-regime idea.
- [ ] **Markov check:** compare the empirical 2-step transitions with T² (or a lag autocorrelation plot) to see
      how far 1-minute frequency is from Markov. This is a limitation for the paper.

### 6. Figures for the paper (Clarity of visuals). Target: 4–5 figures, all at final size
- [x] Fig 1: problem schematic (`results/fig_schematic.pdf`, from `scripts/fig_schematic.py`)
- [x] Supplemental data figures: `fig_data_*` from `scripts/fig_data_supplement.py`
- [ ] Fig 2: data: deviation histogram and the estimated T(f′|f) heatmap (exists: `results/fig_data.png`)
- [ ] Fig 3: VI policy heatmap over SoC × frequency bin (exists: `results/fig_policy.png`; check labels)
- [ ] Fig 4: **zoomed 2–3 day trace** around a large event. Three stacked panels: deviation, SoC per policy,
      management power. This replaces the unreadable 99-day `fig_soc_test.png`.
- [ ] Fig 5: λ trade-off curve (from step 2)
- [ ] All figures: readable at column width, consistent colors per policy, units on every axis, saved as PDF

---

## Lynne — Tue Dec 1: extension, results, handoff

### 7. HMM + QMDP extension (time-boxed: **stop at 6 pm Tue if it isn't working**)
Motivation: grid behavior shifts between regimes (e.g. normal vs. stressed; see the post-Feb 2025 event drop),
and the regime isn't observed, so the problem is a POMDP.
- [ ] Fit a 2-state HMM to the 1-minute deviation bins (Baum–Welch on training data). Emissions = bin
      distribution for each regime; inspect whether one regime clearly matches high-event periods.
- [ ] Build an MDP over (SoC, bin, regime) with regime-specific T(f′|f). Solve with VI for the Q-values.
- [ ] QMDP policy: keep a forward-filtered belief over the regime online, choose
      argmax_a Σ_z b(z) Q(s, z, a)
- [ ] Evaluate on the same test trace and stress months, and compare with plain VI
- [ ] **If it isn't working by 6 pm:** write up what was tried and move it to Future Work. Don't let it eat the
      results and handoff time.

### 8. Freeze results (by Tue afternoon)
- [ ] Rerun everything from a clean state with one command (or a short list in README) → `results/`
- [ ] Final tables: (a) main comparison, (b) sweep, (c) sensitivity, (d) rolling/stress, (e) QMDP if done
- [ ] Commit and push. **After this, the numbers don't change** unless we find a bug.

### 9. Results outline and handoff (Tue evening) → `report/final/HANDOFF.md`
- [ ] For each figure and table: file path, one-sentence caption, the **one claim** it supports
- [ ] Bullet list of the key findings in order of importance, with numbers
- [ ] Bullet list of limitations we observed (Markov assumption, frequency-only data, flat prices, management discharge earns no energy credit,
      throughput as a wear proxy, discrete actions and grid)
- [ ] Future work: physics-based degradation. The MDP accepts any wear cost that is a function of state and action:
      (1) C-rate-dependent cost per MWh, e.g. λ_d·(1 + β·C²), likely pushing VI from 0.2 MW bang-bang toward gentler,
      earlier recharging; (2) SoC-dependent calendar/cycle stress g(SoC); (3) depth-of-discharge (rainflow) ageing, which
      is not Markov in SoC alone: approximate with an SoC-dependent marginal cycle cost (cite Xu et al. on cycle-ageing
      cost; verify reference), or add last-reversal SoC + direction to the state (~47k states). Temperature/SoH out of scope.
- [ ] **Future work (important): time-of-day state.** The frequency model is time-homogeneous, but the data show a strong
      half-hourly pattern tied to settlement periods (low frequency just after :00/:30, high in the ~8 min before the next
      one; share of time below −0.05 Hz ranges 22–39% by minute) and a weaker daily cycle (more under-frequency at
      06:00 and 14:00–17:00 UTC) (`results/fig_data_time_of_day.pdf`). Average SoC effect is small (≤ ~0.05 MWh over
      several hours vs. daily swings of 1–2 MWh), but it is predictable and the policy could pre-position for it.
      Extension: add the minute within the half-hour (0–29) to the state. It advances deterministically, so the model
      stays exactly Markov: 459 × 30 = 13,770 states, one T(f′|f) per phase (~46k training transitions each), solved
      with the same value iteration (warm-start from the current V). Hour of day alone is not Markov (it would need
      minute of day, ~660k states).
- [ ] Methods notes Vicky needs: exact model definition, parameter table, train/test split, how the
      baselines work, how the metrics are computed (including what "full response %" counts)
- [ ] Rough paragraphs or bullets for the Approach and Experiments sections (Lynne knows these best)
- [ ] Message Vicky with the link once it's pushed

---

## Both — Wed Dec 2: Check-in 1 (≈30–45 min, morning)
- [ ] Lynne walks through HANDOFF.md, figures and results; Vicky asks anything unclear
- [ ] Agree on the paper outline and page budget (below)
- [ ] Agree on any last experiment changes (only small ones; results are frozen)
- [ ] Confirm the LLM usage policy on the course website and agree on the disclosure wording

## Vicky — Wed Dec 2 – Thu Dec 3: write the paper

### 10. Setup (Wed)
- [ ] Choose a template (IEEE conference or NeurIPS; LaTeX on Overleaf) and share it with Lynne
- [ ] Set up biblatex; start the `.bib` with: Kochenderfer et al. 2022 (*Algorithms for Decision Making*),
      Oudalov et al. 2007 (battery frequency regulation), Xu et al. 2018 (battery degradation),
      the NESO data portal (dataset citation and licence), QMDP (Littman, Cassandra & Kaelbling 1995),
      HMM/Baum–Welch (Rabiner 1989)

### 11. Literature review (Wed): Adequacy of references and prior work
- [ ] 6–10 sources across: battery SoC management for frequency response (rule-based and MPC approaches),
      MDP/DP approaches to storage control, degradation models, POMDPs and QMDP
- [ ] For each: one or two sentences on what it does and how ours differs

### 12. Draft (Wed–Thu). Page budget for 6 pages:
| Section | Pages | Rubric item |
|---|---|---|
| Abstract | ~0.2 | Abstract |
| 1 Introduction (problem, why it's a sequential decision, contributions) | 0.6 | Problem clearly stated |
| 2 Related work | 0.5 | References and prior work |
| 3 Problem formulation (MDP: S, A, T, R, γ; droop; dataset) + Fig 1 | 1.0 | Approach clearly stated |
| 4 Approach (VI, Dirichlet transition model, baselines, QMDP extension; **why VI suits this problem**) | 0.8 | Appropriateness of approach |
| 5 Experiments (data, split, parameters, metrics; enough detail to reproduce) | 0.6 | Analysis, reproducibility |
| 6 Results (main table, trade-off curve, trace, sensitivity, stress) | 1.5 | Analysis and results, visuals |
| 7 Discussion and conclusion (limitations, assumptions, future work) | 0.6 | Quality of discussion |
| Contributions (after conclusions, required) | 0.1 | Groups requirement |
| References and appendix | (not counted) | Extra tables go in the appendix |

- [ ] **Appropriateness:** say explicitly why VI. The state space is small (459 states), the model is known after
      estimation, so the exact optimal policy is computable. Compare with RL (needs simulation, no guarantees)
      and MPC (needs forecasts).
- [ ] **Define every term** on first use: SoC, droop, deadband, shortfall, throughput, equivalent full cycles,
      QMDP. Write for classmates, not power engineers.
- [ ] Explain the change of dataset briefly (partner NDA → public NESO data) and what it rules out
      (no event log, so events are detected from frequency)
- [ ] Every figure is referenced in the text and has a caption that states its takeaway
- [ ] Conclusions only claim what the results show (e.g. VI reaches near-perfect reliability with less throughput
      than proportional; it isn't strictly more reliable)

### 13. Thu: complete draft by afternoon, share with Lynne before Check-in 2

## Both — Thu Dec 3: Check-in 2 (evening, ≈1 hr)
- [ ] Read the full draft against the rubric checklist below; each person reads separately first, then compares notes
- [ ] Lynne checks every number against `results/` and every methods detail against the code
- [ ] Agree on cuts if over 6 pages (move to the appendix)
- [ ] Fill in contributions together

## Vicky (+ Lynne) — Fri Dec 4: finish and submit
- [ ] Apply review fixes; final proofread (spelling, figure and table numbering, citations resolve)
- [ ] Check the page count: 4–6 pages excluding references and appendix
- [ ] Export the PDF; open it and check fonts and figures render
- [ ] **Submit on Gradescope by noon**, tag Lynne as a group member; both confirm the submission is visible
- [ ] Tag the repo (`git tag final-report`) so the submitted results are recoverable

---

## Rubric checklist (120 points, scaled to 20)
- [ ] Submitted (20)
- [ ] Problem clearly stated, for classmates (10)
- [ ] Approach clearly stated (10)
- [ ] Appropriateness of approach justified (10)
- [ ] Quantitative analysis with clearly defined metrics, as figures and tables (10)
- [ ] Clear figures, graphs and tables; a diagram for the formulation (10)
- [ ] Discussion: conclusions follow from results; limitations, assumptions, future work (10)
- [ ] References: prior work summarized; algorithms and software cited (NumPy, pandas, matplotlib, NESO data) (10)
- [ ] Structure: sections easy to follow (10)
- [ ] Writing: terms defined, no unnecessary jargon (10)
- [ ] Abstract present (10)
- [ ] Contributions section after the conclusions (required for groups)
- [ ] Reproducible: enough detail to rerun; consider linking the repo
- [ ] 4-unit expectation: the extension, sweep, sensitivity and stress tests show the extra ~30 hours

## Contributions (fill in as we go)
| Member | Contributions |
| --- | --- |
| Lynne Irvin | |
| Victoria Dinov | |
