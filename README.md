# FR-Phi-Sim: Prediction P6 Demonstration

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.18716613.svg)](https://doi.org/10.5281/zenodo.18716613)

A reproducible computational exploration of **Prediction P6** from:

> *R = Ψ_Q × Φ_Q: A Unified Theory of Reality, Consciousness and the Quantum Field*  
> Gemensam Research Initiative, 2025. Version 3.2.  
> DOI: [10.5281/zenodo.18716613](https://doi.org/10.5281/zenodo.18716613)

---

## What this repo does

Tests whether **FR-type logical contradiction scales monotonically with agent capacity**.

**P6 (from the paper):**
> In experimental FR-type scenarios, the degree of logical contradiction between agent records should scale monotonically with the Φ_Q of the agents involved. At Φ_Q ≈ 0 (mechanical detectors), no contradiction should emerge. At high Φ_Q, the full FR paradox should appear.

This repo operationalizes that prediction as a testable simulation.

---

## Results (v4.1.0)

| Metric | Value |
|--------|-------|
| Spearman ρ | 0.9977 |
| Permutation p | 0.001 (conservative (b+1)/(m+1)) |
| Binomial MLE α̂ | 2.989 |
| 95% CI | [2.851, 3.127] |
| α=3 inside CI | ✓ True |
| Sham FP rate | 0/50 |

---

## Explicit limitations and caveats

This is a **toy model**. It makes the following simplifications:

1. **Capacity is a proxy, not Φ_Q.** We use a continuous variable C ∈ [0,1] as a stand-in for integrated quantum information. We do not compute Tononi's Φ directly (see Barrett & Seth 2011 for known uniqueness issues with Φ estimators).

2. **The FR contradiction condition is simplified.** Full implementation would require quantum circuit simulation (Cirq/Qiskit). The current model captures the logical structure of FR, not its full quantum mechanical derivation.

3. **Prior art acknowledged.** Kremnizer & Ranchin (2014) previously proposed QII-dependent collapse models. Our specific contribution is: (a) the FR coupling, (b) a continuously-varying capacity scaling prediction, and (c) explicit false-positive controls.

4. **Radin datasets are NOT used** in this implementation due to known replication issues. P6 is designed to be testable independently.

---

## Falsification criteria

P6 is **falsified** if:
- Spearman ρ ≤ 0, OR
- Permutation p ≥ 0.05, OR
- Sham contradiction rate > 0 (systematic false positive in pipeline)

---

## Quick start

```bash
pip install -r requirements.txt
python run_demo.py
```

---

## Structure

```
fr_repo/
├── fr_sim/
│   └── fr_game.py                    # Core FR inference game
├── agent_capacity/
│   └── capacity_model.py             # Capacity proxy & sweep
├── metrics/
│   └── contradiction_metrics.py      # Metrics + MLE exponent fit
├── controls/
│   └── null_models.py                # Sham runs, permutation test
├── run_demo.py                       # Main script
├── CITATION.cff                      # Citation metadata
├── requirements.txt
└── results/                          # Generated outputs
    ├── p6_sweep.csv
    ├── p6_sweep.png
    ├── controls_report.json
    └── summary_report.txt
```

---

## Related work

- Frauchiger & Renner (2018). *Nature Communications* 9, 3711.
- Kleiner & Tull (2021). Quantum IIT. *arXiv:2002.07655*
- Kremnizer & Ranchin (2014). Integrated Information-induced quantum collapse. *arXiv:1405.0879*
- Tononi (2004). IIT. *BMC Neuroscience* 5, 42.
- Zurek (2009). Quantum Darwinism. *Nature Physics* 5, 181.

---

## License

CC BY 4.0 — Gemensam Research Initiative / genomlys.se
