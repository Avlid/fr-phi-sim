"""
Frauchiger–Renner (FR) Toy Inference Game — v3

Goal:
- Minimal, reproducible toy model for Prediction P6:
  FR-type logical contradiction scales with agent capacity.

Key toy assumptions:
- Outcomes are 3 independent Bernoulli(0.5) bits (U, B, W).
- "Forbidden pattern" (FR-contradiction event) is (U,B,W)=(1,1,1).
  => Base rate = 1/8 under full capacity.
- Cross-agent inference is capacity-gated; each agent infers
  with probability = capacity.

This is not a physical FR implementation. It is an operational,
falsifiable simulation protocol for the *scaling claim* in P6.
"""

from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from typing import Optional, List, Dict, Any


@dataclass
class InferenceFlags:
    ursula_inferred: bool
    bob_inferred: bool
    wigner_inferred: bool


class FRGame:
    def __init__(
        self,
        capacity_alice: float = 1.0,
        capacity_bob: float = 1.0,
        capacity_ursula: float = 1.0,
        capacity_wigner: float = 1.0,
        assume_Q: bool = True,
        assume_C: bool = True,
        assume_S: bool = True,
        seed: Optional[int] = None,
        capacity_model: Optional[Any] = None,
        forbidden_pattern=(1, 1, 1),
        base_rate: float = 1/8,
    ):
        self.capacities = {
            "alice": float(capacity_alice),
            "bob": float(capacity_bob),
            "ursula": float(capacity_ursula),
            "wigner": float(capacity_wigner),
        }
        self.assume_Q = bool(assume_Q)
        self.assume_C = bool(assume_C)
        self.assume_S = bool(assume_S)
        self.forbidden_pattern = tuple(forbidden_pattern)
        self.base_rate = float(base_rate)
        self.capacity_model = capacity_model
        if seed is not None:
            np.random.seed(seed)
        self.round_log: List[Dict] = []

    def _bit(self, p: float = 0.5) -> int:
        return int(np.random.random() < p)

    def _can_infer(self, agent_id: str) -> bool:
        if not self.assume_C:
            return False
        cap = self.capacities[agent_id]
        if self.capacity_model is None:
            return np.random.random() < cap
        return bool(self.capacity_model.can_infer(cap))

    def run_round(self, round_id: int) -> Dict:
        u = self._bit()
        b = self._bit()
        w = self._bit()

        ursula_inf = self._can_infer("ursula")
        bob_inf    = self._can_infer("bob")
        wigner_inf = self._can_infer("wigner")

        full_chain = ursula_inf and bob_inf and wigner_inf
        forbidden  = (u, b, w) == self.forbidden_pattern

        contradiction = bool(
            self.assume_Q and self.assume_C and self.assume_S
            and full_chain and forbidden
        )

        result = {
            "round": round_id,
            "ursula_outcome": u,
            "bob_outcome": b,
            "wigner_outcome": w,
            "ursula_inferred": ursula_inf,
            "bob_inferred": bob_inf,
            "wigner_inferred": wigner_inf,
            "n_inferences": int(ursula_inf) + int(bob_inf) + int(wigner_inf),
            "n_contradictions": 1 if contradiction else 0,
            "contradiction": contradiction,
            "mean_capacity": float(np.mean(list(self.capacities.values()))),
            "assumptions": {"Q": self.assume_Q, "C": self.assume_C, "S": self.assume_S},
        }
        self.round_log.append(result)
        return result

    def run(self, n_rounds: int = 1000) -> Dict:
        self.round_log = []
        for i in range(int(n_rounds)):
            self.run_round(i)
        n_rc  = sum(1 for r in self.round_log if r["contradiction"])
        n_inf = sum(r["n_inferences"] for r in self.round_log)
        return {
            "n_rounds": int(n_rounds),
            "n_contradictions": int(n_rc),
            "n_rounds_with_contradiction": int(n_rc),
            "contradiction_rate": float(n_rc / n_rounds) if n_rounds else 0.0,
            "inference_rate": float(n_inf / (n_rounds * 3)) if n_rounds else 0.0,
            "mean_capacity": float(np.mean(list(self.capacities.values()))),
            "assumptions": {"Q": self.assume_Q, "C": self.assume_C, "S": self.assume_S},
            "forbidden_pattern": self.forbidden_pattern,
            "base_rate": self.base_rate,
        }
