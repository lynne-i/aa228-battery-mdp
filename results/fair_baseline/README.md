# Fair-baseline results

Same experiments as `results/`, but the rule baselines also include **band rules that correct at 0.2 MW**
(policy name `Band (0.2 MW)`), the same maximum management power value iteration uses. The original rules
(proportional, band at 0.1 MW) are still included, so every comparison here is against the best of all three
rule families.

Why: with no training data VI learns an SoC-only policy (idle 8-96%, full 0.2 MW correction outside), and a
band rule of that shape at 0.2 MW matches VI on the nominal test window. The original band rules were capped at
0.1 MW, which overstated VI's advantage.

Reproduce (from the repo root):

    FAIR_BASELINE=1 python scripts/sweep.py --out results/fair_baseline
    FAIR_BASELINE=1 python scripts/sweep.py --capacities 0.5,0.75,1,2 --out results/fair_baseline
    FAIR_BASELINE=1 python scripts/sweep.py --capacities 0.5,0.75,1,2 --scale_rates --out results/fair_baseline
    FAIR_BASELINE=1 python scripts/sensitivity.py --out results/fair_baseline
    FAIR_BASELINE=1 python scripts/stress.py --out results/fair_baseline
    FAIR_BASELINE=1 python scripts/walk_forward.py --out results/fair_baseline
    FAIR_BASELINE=1 python scripts/learning_curve.py --out results/fair_baseline

Logs from the run are in `logs/`.
