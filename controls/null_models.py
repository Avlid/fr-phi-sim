"""
Controls & Null Models
Note on p-values: Uses conservative (b+1)/(m+1) Monte Carlo correction.
"""
import numpy as np
from typing import List, Dict
from fr_sim.fr_game import FRGame


def sham_run(n_rounds: int = 10000, seed: int = 42) -> Dict:
    game = FRGame(capacity_alice=0.0, capacity_bob=0.0,
                  capacity_ursula=0.0, capacity_wigner=0.0, seed=seed)
    summary = game.run(n_rounds)
    rate = float(summary["contradiction_rate"])
    return {
        "test": "sham_run", "capacity": 0.0, "n_rounds": int(n_rounds),
        "contradiction_rate": rate, "expected": 0.0,
        "pass": rate == 0.0,
        "note": "Pure detectors should produce zero FR contradictions",
    }


def random_baseline(n_rounds: int = 10000, seed: int = 42) -> Dict:
    np.random.seed(seed)
    n_hits = sum(
        1 for _ in range(int(n_rounds))
        if (np.random.randint(0,2), np.random.randint(0,2), np.random.randint(0,2)) == (1,1,1)
    )
    rate = n_hits / int(n_rounds)
    expected = 0.125
    within_2sigma = abs(rate - expected) < 2 * np.sqrt(expected*(1-expected)/int(n_rounds))
    return {
        "test": "random_baseline", "n_rounds": int(n_rounds),
        "contradiction_rate": float(rate), "expected": expected,
        "within_2sigma": bool(within_2sigma),
        "note": "Pure random baseline; forbidden pattern rate should be ~1/8",
    }


def permutation_test(sweep_results: List[Dict], n_permutations: int = 1000, seed: int = 42) -> Dict:
    from scipy import stats
    np.random.seed(seed)
    capacities = np.array([r["capacity"] for r in sweep_results], dtype=float)
    rates      = np.array([r["contradiction_rate"] for r in sweep_results], dtype=float)
    observed_rho, _ = stats.spearmanr(capacities, rates)
    null_rhos = np.array([
        stats.spearmanr(np.random.permutation(capacities), rates)[0]
        for _ in range(int(n_permutations))
    ])
    b = int(np.sum(null_rhos >= observed_rho))
    m = int(n_permutations)
    perm_pval = (b + 1) / (m + 1)  # conservative Monte Carlo correction
    return {
        "test": "permutation_test",
        "observed_rho": float(observed_rho),
        "b_ge_observed": b,
        "n_permutations": m,
        "permutation_p_value": float(perm_pval),
        "null_95th_percentile": float(np.percentile(null_rhos, 95)),
        "significant": bool(perm_pval < 0.05),
        "note": "Conservative Monte Carlo p-value: (b+1)/(m+1)",
    }


def false_positive_audit(n_sham_runs: int = 50, n_rounds_each: int = 1000, seed: int = 42) -> Dict:
    np.random.seed(seed)
    rates = []
    fp = 0
    for i in range(int(n_sham_runs)):
        game = FRGame(capacity_alice=0.0, capacity_bob=0.0,
                      capacity_ursula=0.0, capacity_wigner=0.0, seed=seed+i)
        rate = float(game.run(int(n_rounds_each))["contradiction_rate"])
        rates.append(rate)
        if rate > 0.0:
            fp += 1
    fp_rate = fp / int(n_sham_runs)
    return {
        "test": "false_positive_audit",
        "n_sham_runs": int(n_sham_runs), "n_rounds_each": int(n_rounds_each),
        "false_positive_count": int(fp), "false_positive_rate": float(fp_rate),
        "mean_sham_rate": float(np.mean(rates)), "max_sham_rate": float(np.max(rates)),
        "pass": bool(fp_rate == 0.0),
        "note": "Pipeline sham false-positive audit",
    }
