"""
Agent Capacity Module
"""
import numpy as np


class AgentCapacityModel:
    def __init__(self, profile: str = "continuous", G_threshold: float = 0.5, noise: float = 0.02):
        assert profile in ("binary", "continuous", "threshold")
        self.profile = profile
        self.G_threshold = float(G_threshold)
        self.noise = float(noise)

    def can_infer(self, capacity: float) -> bool:
        c = float(np.clip(capacity + np.random.normal(0, self.noise), 0, 1))
        if self.profile == "binary":
            return c >= 0.5
        if self.profile == "continuous":
            return np.random.random() < c
        return c > self.G_threshold


def capacity_sweep(capacity_values, n_rounds=5000, profile="continuous",
                   G_threshold=0.5, seed=42):
    from fr_sim.fr_game import FRGame
    np.random.seed(seed)
    model = AgentCapacityModel(profile=profile, G_threshold=G_threshold)
    results = []
    for cap in capacity_values:
        game = FRGame(
            capacity_alice=cap, capacity_bob=cap,
            capacity_ursula=cap, capacity_wigner=cap,
            seed=seed + int(cap * 1000), capacity_model=model,
        )
        summary = game.run(n_rounds)
        cr = summary["contradiction_rate"]
        n = int(n_rounds)
        z = 1.96
        p = float(cr)
        denom  = 1 + z**2 / n
        centre = (p + z**2 / (2*n)) / denom
        half   = (z / denom) * np.sqrt(p*(1-p)/n + z**2/(4*n**2))
        results.append({
            "capacity": float(cap),
            "contradiction_rate": float(cr),
            "ci_lower": float(max(0.0, centre - half)),
            "ci_upper": float(min(1.0, centre + half)),
            "n_rounds": int(n_rounds),
            "profile": profile,
        })
    return results
