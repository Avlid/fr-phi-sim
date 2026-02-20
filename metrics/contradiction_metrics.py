"""
Contradiction Strength Metrics
"""
import numpy as np
from typing import List, Dict


def contradiction_rate(round_log: List[Dict]) -> float:
    if not round_log:
        return 0.0
    return sum(1 for r in round_log if r["contradiction"]) / len(round_log)


def mean_inference_depth(round_log: List[Dict]) -> float:
    if not round_log:
        return 0.0
    return float(np.mean([
        int(r.get("ursula_inferred", False)) +
        int(r.get("bob_inferred", False)) +
        int(r.get("wigner_inferred", False))
        for r in round_log
    ]))


def monotonicity_score(sweep_results: List[Dict]) -> Dict:
    from scipy import stats
    capacities = [r["capacity"] for r in sweep_results]
    rates = [r["contradiction_rate"] for r in sweep_results]
    if len(set(rates)) < 2:
        return {"spearman_rho": None, "p_value": None,
                "interpretation": "UNDERDETERMINED", "p6_supported": False}
    rho, pval = stats.spearmanr(capacities, rates)
    if rho > 0.9 and pval < 0.05:
        interp, supported = "STRONG SUPPORT for monotonic scaling (as specified in toy protocol)", True
    elif rho > 0.5 and pval < 0.05:
        interp, supported = "MODERATE SUPPORT: positive trend, not fully monotonic", True
    elif pval >= 0.05:
        interp, supported = "NO SIGNIFICANT TREND under this protocol", False
    else:
        interp, supported = "COUNTER-EVIDENCE: negative or non-monotonic trend", False
    return {"spearman_rho": float(rho), "p_value": float(pval),
            "interpretation": interp, "p6_supported": supported,
            "n_capacity_levels": len(sweep_results)}


def power_law_fit(sweep_results: list) -> dict:
    """Log-log OLS — quick diagnostic; biased when zeros present."""
    from scipy import stats
    data = [(r["capacity"], r["contradiction_rate"])
            for r in sweep_results
            if r["capacity"] > 0 and r["contradiction_rate"] > 0]
    if len(data) < 3:
        return {"alpha_hat": None, "alpha_se": None, "k_hat": None,
                "r_squared": None, "alpha_near_3": None,
                "note": "Insufficient non-zero data for log-log OLS fit"}
    log_cap = np.log([d[0] for d in data])
    log_rate = np.log([d[1] for d in data])
    slope, intercept, r, p, se = stats.linregress(log_cap, log_rate)
    alpha_near_3 = abs(slope - 3.0) < 2 * se
    return {
        "alpha_hat": float(slope), "alpha_se": float(se),
        "k_hat": float(np.exp(intercept)), "r_squared": float(r**2),
        "alpha_near_3": bool(alpha_near_3),
        "note": (f"log-log OLS: α̂={slope:.2f}±{2*se:.2f}; "
                 f"{'consistent with cap³' if alpha_near_3 else 'NOT consistent with cap³'}"),
    }


def _binom_nll_alpha(alpha, caps, ks, ns, base_rate):
    p = base_rate * np.power(caps, alpha)
    p = np.clip(p, 1e-12, 1.0 - 1e-12)
    return -float(np.sum(ks * np.log(p) + (ns - ks) * np.log(1.0 - p)))


def power_law_mle_fixed_k(sweep_results: list, base_rate: float = 1/8,
                           alpha_bounds=(0.0, 8.0)) -> dict:
    """
    Binomial MLE for alpha with k fixed to base_rate.
      k_i ~ Binomial(n_i, p_i),  p_i = base_rate * cap_i^alpha
    Handles zeros correctly. SE via numeric second derivative.
    """
    from scipy.optimize import minimize_scalar

    caps  = np.array([float(r["capacity"]) for r in sweep_results])
    ns    = np.array([int(r.get("n_rounds", 0)) for r in sweep_results])
    rates = np.array([float(r["contradiction_rate"]) for r in sweep_results])
    ks    = np.array([int(round(rates[i] * ns[i])) for i in range(len(ns))])

    if np.any(ns <= 0):
        return {"alpha_hat": None, "alpha_se": None, "alpha_ci95": None,
                "k_hat": float(base_rate), "alpha_near_3": None,
                "note": "Missing/invalid n_rounds"}

    res = minimize_scalar(
        lambda a: _binom_nll_alpha(a, caps, ks, ns, float(base_rate)),
        bounds=(float(alpha_bounds[0]), float(alpha_bounds[1])),
        method="bounded", options={"xatol": 1e-6}
    )
    alpha_hat = float(res.x)

    h = 1e-3
    nll0 = _binom_nll_alpha(alpha_hat, caps, ks, ns, float(base_rate))
    nllp = _binom_nll_alpha(alpha_hat + h, caps, ks, ns, float(base_rate))
    nllm = _binom_nll_alpha(alpha_hat - h, caps, ks, ns, float(base_rate))
    second = (nllp + nllm - 2.0 * nll0) / (h * h)

    if second <= 0 or not np.isfinite(second):
        return {"alpha_hat": alpha_hat, "alpha_se": None, "alpha_ci95": None,
                "k_hat": float(base_rate), "alpha_near_3": None,
                "note": "Binomial MLE: SE unavailable (non-positive curvature)",
                "method": "binomial_mle_fixed_k"}

    alpha_se = float(np.sqrt(1.0 / second))
    ci95 = (float(alpha_hat - 1.96 * alpha_se), float(alpha_hat + 1.96 * alpha_se))
    alpha_near_3 = bool(ci95[0] <= 3.0 <= ci95[1])
    note = (f"Binomial MLE (k fixed to {base_rate:.3f}): "
            f"α̂={alpha_hat:.3f} ± {1.96*alpha_se:.3f} (95% approx); "
            f"{'CI includes 3' if alpha_near_3 else 'CI excludes 3'}")
    return {
        "alpha_hat": alpha_hat, "alpha_se": alpha_se, "alpha_ci95": ci95,
        "k_hat": float(base_rate), "alpha_near_3": alpha_near_3,
        "note": note, "method": "binomial_mle_fixed_k", "n_points": int(len(caps)),
    }
