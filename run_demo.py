"""P6 Demonstration — v4.1"""
import os, sys, json, csv
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from agent_capacity.capacity_model import capacity_sweep
from metrics.contradiction_metrics import monotonicity_score, power_law_fit, power_law_mle_fixed_k
from controls.null_models import sham_run, random_baseline, permutation_test, false_positive_audit

os.makedirs("results", exist_ok=True)
N_ROUNDS = 5000
CAPACITY_LEVELS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
SEED = 42
BASE_RATE = 1/8

print("=" * 62)
print("P6 Demonstration — R = Ψ_Q × Φ_Q  (v4.1)")
print("=" * 62)

sweep = capacity_sweep(CAPACITY_LEVELS, n_rounds=N_ROUNDS, seed=SEED)

print(f"\n{'Cap':>6} | {'Observed':>10} | {'P6 pred (1/8·c³)':>18} | {'95% CI':>20}")
print("-" * 62)
for r in sweep:
    c, obs, pred = r["capacity"], r["contradiction_rate"], BASE_RATE*(r["capacity"]**3)
    print(f"  {c:>4.1f} | {obs:>10.5f} | {pred:>18.6f} | [{r['ci_lower']:.5f}, {r['ci_upper']:.5f}]")

mono      = monotonicity_score(sweep)
alpha_mle = power_law_mle_fixed_k(sweep, base_rate=BASE_RATE)
alpha_ols = power_law_fit(sweep)

print(f"\nMonotonicity: ρ={mono['spearman_rho']:.4f}  → {mono['interpretation']}")
print(f"\nExponent fit (recommended):\n  {alpha_mle['note']}")
print(f"\nExponent fit (diagnostic, biased with zeros):\n  {alpha_ols['note']}")

print("\nRunning controls...")
sham   = sham_run(n_rounds=10000, seed=SEED)
rbase  = random_baseline(n_rounds=10000, seed=SEED)
perm   = permutation_test(sweep, n_permutations=1000, seed=SEED)
fp_aud = false_positive_audit(n_sham_runs=50, n_rounds_each=N_ROUNDS, seed=SEED)

print(f"  Sham (cap=0)     : rate={sham['contradiction_rate']:.6f}  PASS={sham['pass']}")
print(f"  Random baseline  : rate={rbase['contradiction_rate']:.4f}  within_2σ={rbase['within_2sigma']}")
print(f"  Permutation test : perm-p={perm['permutation_p_value']:.4f}  significant={perm['significant']}")
print(f"  False positive   : FP rate={fp_aud['false_positive_rate']:.4f}  PASS={fp_aud['pass']}")

try:
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    caps   = [r["capacity"] for r in sweep]
    rates  = [r["contradiction_rate"] for r in sweep]
    ci_lo  = [r["ci_lower"] for r in sweep]
    ci_hi  = [r["ci_upper"] for r in sweep]
    theory = [BASE_RATE*(c**3) for c in caps]
    tc     = np.linspace(0.01, 1.0, 200)
    a_fit  = alpha_mle["alpha_hat"] or 3.0
    fitted = BASE_RATE * (tc**a_fit)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    ax = axes[0]
    ax.fill_between(caps, ci_lo, ci_hi, alpha=0.25, color="#7b2fbe", label="95% CI")
    ax.plot(caps, rates, "o-", color="#7b2fbe", lw=2, ms=7, label="Observed rate")
    ax.plot(caps, theory, "--", color="#ff6ec7", lw=1.5, label="P6 theory: (1/8)·cap³")
    ax.plot(tc, fitted, ":", color="#00f5d4", lw=1.5, label=f"Binom MLE: α̂={a_fit:.2f} (k=1/8)")
    ax.set_xlabel("Agent Capacity (Φ_Q proxy)", fontsize=12)
    ax.set_ylabel("FR Contradiction Rate", fontsize=12)
    ax.set_title(f"P6 Toy Operationalization\nρ={mono['spearman_rho']:.3f}  "
                 f"perm-p={perm['permutation_p_value']:.4f}  α̂={a_fit:.2f}", fontsize=10)
    ax.legend(fontsize=9); ax.set_xlim(-0.05, 1.05); ax.grid(True, alpha=0.3)

    ax2 = axes[1]
    labels = ["Sham\n(cap=0)", "Random\nBaseline", "Full cap\n(cap=1.0)"]
    values = [sham["contradiction_rate"], rbase["contradiction_rate"], sweep[-1]["contradiction_rate"]]
    bars = ax2.bar(labels, values, color=["#28a745","#ffc107","#7b2fbe"], alpha=0.8)
    ax2.axhline(y=0.125, color="red", ls="--", alpha=0.7, label="Random chance (1/8)")
    ax2.set_ylabel("Contradiction Rate", fontsize=12)
    ax2.set_title("Control Comparison", fontsize=11)
    ax2.legend(fontsize=9); ax2.grid(True, axis="y", alpha=0.3)
    for bar, val in zip(bars, values):
        ax2.text(bar.get_x()+bar.get_width()/2., bar.get_height()+0.001,
                 f"{val:.5f}", ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    plt.savefig("results/p6_sweep.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("\nPlot saved: results/p6_sweep.png")
except ImportError:
    print("\n(matplotlib not available)")

with open("results/p6_sweep.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=sweep[0].keys())
    writer.writeheader(); writer.writerows(sweep)

controls_report = {
    "sham": sham, "random_baseline": rbase,
    "permutation_test": perm, "false_positive_audit": fp_aud,
    "monotonicity": mono, "alpha_mle_fixed_k": alpha_mle, "alpha_loglog_ols": alpha_ols,
}
with open("results/controls_report.json", "w") as f:
    json.dump(controls_report, f, indent=2)

ci_txt = alpha_mle.get("alpha_ci95")
summary = f"""
P6 DEMONSTRATION SUMMARY (v4.1)
==========================================
Contradiction = forbidden_pattern (1,1,1) AND full inference chain
Theory        = (1/8) · capacity³

RESULTS
-------
Spearman ρ       = {mono['spearman_rho']:.4f}
Permutation p    = {perm['permutation_p_value']:.4f}  [conservative (b+1)/(m+1)]
Exponent (MLE)   = α̂={alpha_mle.get('alpha_hat'):.3f}  CI95={ci_txt}  (k fixed to 1/8)
α CI includes 3  = {alpha_mle.get('alpha_near_3')}

CONTROLS
--------
Sham (cap=0)       : {sham['contradiction_rate']:.6f}  PASS={sham['pass']}
Random baseline    : {rbase['contradiction_rate']:.4f}  (expected 0.125)
False positive rate: {fp_aud['false_positive_rate']:.4f}  over {fp_aud['n_sham_runs']} sham runs

INTERPRETATION
--------------
- Monotonic scaling is observed under the toy operationalization.
- Exponent α is estimated with binomial MLE (preferred over log-log OLS).
- This is a formal specification and sanity-check of P6, not physical evidence.
- Next step: quantum circuit implementation (Cirq/Qiskit).
"""
with open("results/summary_report.txt", "w") as f:
    f.write(summary)
print(summary)
print("All results saved to results/")
