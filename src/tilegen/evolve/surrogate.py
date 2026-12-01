# src/tilegen/evolve/surrogate.py
#
# Lightweight kernel surrogate over the policy space: predictions come from
# kernel-weighted nearest archived (policy vector -> fitness) pairs, and the
# next probes are chosen by expected improvement — turning the meta loop's
# scored-variant archive into a planner instead of a log.  Standard-library
# only (erf-based normal CDF), no heavy dependencies.

from __future__ import annotations

import math
import random
from typing import Optional, Sequence

SQRT2 = math.sqrt(2.0)


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / SQRT2))


def _norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def kernel_distance(a: tuple, b: tuple, scale: dict[str, float]) -> float:
    """Normalized euclidean distance between two POLICY vectors."""
    total = 0.0
    for (ka, va), (kb, vb) in zip(a, b):
        if ka == kb:
            s = scale.get(ka, 1.0)
            if isinstance(va, bool):
                d = 0.0 if va == vb else 1.0 / s
            else:
                try:
                    d = (float(va) - float(vb)) / s
                except (TypeError, ValueError):
                    d = 0.0 if va == vb else 1.0 / s
            total += d * d
    return math.sqrt(total)


class KernelSurrogate:
    """Kernel regression: mean/sigma estimates from archived pairs."""

    def __init__(self, scale: Optional[dict[str, float]] = None,
                 neighbors: int = 5, bandwidth: float = 0.5):
        self.scale = scale or {}
        self.neighbors = neighbors
        self.bandwidth = bandwidth
        self.pairs: list[tuple[tuple, float]] = []

    def fit(self, pairs: Sequence[tuple[tuple, float]]) -> None:
        self.pairs = list(pairs)

    def predict(self, vector: tuple) -> tuple[float, float]:
        """Return (mean, sigma); sigma grows with distance to the archive."""
        if not self.pairs:
            return 0.0, 1.0
        scored = sorted(
            self.pairs,
            key=lambda p: kernel_distance(vector, p[0], self.scale),
        )[: self.neighbors]
        weights = []
        for other, _ in scored:
            d = kernel_distance(vector, other, self.scale)
            weights.append(math.exp(-(d * d) / (2.0 * self.bandwidth ** 2)))
        total = sum(weights)
        if total <= 0.0:
            return 0.0, 1.0
        mean = sum(w * y for w, (_, y) in zip(weights, scored)) / total
        var = sum(w * (y - mean) ** 2 for w, (_, y) in zip(weights, scored)) / total
        dist = kernel_distance(vector, scored[0][0], self.scale)
        return mean, math.sqrt(var + dist * dist)


def expected_improvement(mean: float, sigma: float, best: float) -> float:
    """EI = (mean - best) * Phi(z) + sigma * phi(z), z = (mean - best)/sigma."""
    if sigma <= 0.0:
        return max(mean - best, 0.0)
    z = (mean - best) / sigma
    return (mean - best) * _norm_cdf(z) + sigma * _norm_pdf(z)


def propose_vectors(
    incumbent: tuple,
    scale: dict[str, float],
    n: int,
    rng: random.Random,
    budget_bounds: Optional[dict[str, tuple]] = None,
) -> list[tuple]:
    """Sample neighbor vectors around the incumbent (one perturbed dim each)."""
    bounds = budget_bounds or {}
    proposals = []
    keys = [k for k, _ in incumbent]
    for _ in range(n * 4):
        key, value = rng.choice(incumbent)
        if key not in scale:
            continue
        if isinstance(value, bool):
            new_value = not value
        elif isinstance(value, int):
            lo, hi = bounds.get(key, (max(1, value - 3), value + 3))
            new_value = max(int(lo), min(int(hi), int(value) + rng.choice([-2, -1, 1, 2])))
        else:
            lo, hi = bounds.get(key, (0.05, 1.0))
            new_value = round(min(hi, max(lo, float(value) * rng.choice([0.5, 0.8, 1.2, 1.5]))), 3)
        vec = tuple(sorted([(k, v if k != key else new_value)
                            for k, v in incumbent]))
        if vec != incumbent and vec not in proposals:
            proposals.append(vec)
        if len(proposals) >= n * 2:
            break
    return proposals[:n]


def value_iteration(
    pairs: Sequence[tuple[tuple, float]],
    gamma: float = 0.9,
    scale: Optional[dict[str, float]] = None,
    neighbors: int = 5,
    iterations: int = 200,
    tol: float = 1e-6,
) -> dict[tuple, float]:
    """Solve V(p) = r(p) + gamma * max V(p') over the archive graph.

    Successors of p are its ``neighbors`` nearest archived vectors; the
    archive is small (hundreds of 6-dim vectors), so plain value iteration
    converges in milliseconds.  Used for horizon-aware probe ranking.
    """
    if not pairs:
        return {}
    scale = scale or {}
    vecs = [p[0] for p in pairs]
    rewards = {p[0]: float(p[1]) for p in pairs}
    succ: dict[tuple, list[tuple]] = {}
    for v in vecs:
        others = [w for w in vecs if w != v]
        succ[v] = sorted(
            others, key=lambda w: kernel_distance(v, w, scale))[:neighbors]
    values = dict(rewards)
    for _ in range(iterations):
        delta = 0.0
        for v in vecs:
            new_value = rewards[v] + gamma * max(
                (values[w] for w in succ[v]), default=0.0)
            delta = max(delta, abs(new_value - values[v]))
            values[v] = new_value
        if delta < tol:
            break
    return values


def propose_by_value(
    incumbent: tuple,
    pairs: Sequence[tuple[tuple, float]],
    scale: dict[str, float],
    n: int,
    rng: random.Random,
    gamma: float = 0.9,
    neighbors: int = 5,
    budget_bounds: Optional[dict[str, tuple]] = None,
) -> list[tuple]:
    """Rank probe candidates by V(candidate) = r_hat + gamma * max V(next).

    Long-term planning: picks candidates whose neighborhood leads to the
    best archived futures, not just the best immediate expected improvement.
    """
    if not pairs:
        return propose_vectors(incumbent, scale, n, rng, budget_bounds)
    sur = KernelSurrogate(scale=scale, neighbors=neighbors)
    sur.fit(pairs)
    values = value_iteration(pairs, gamma=gamma, scale=scale,
                             neighbors=neighbors)
    best_value = max(values.values(), default=0.0)
    candidates = propose_vectors(incumbent, scale, n * 2, rng, budget_bounds)

    def candidate_value(vec: tuple) -> float:
        r_hat, _ = sur.predict(vec)
        nearby = sorted(
            pairs, key=lambda p: kernel_distance(vec, p[0], scale)
        )[:neighbors]
        next_value = max(
            (values.get(p[0], 0.0) for p in nearby), default=best_value)
        return r_hat + gamma * next_value

    return sorted(candidates, key=lambda v: -candidate_value(v))[:n]


__all__ = [
    "KernelSurrogate",
    "expected_improvement",
    "propose_vectors",
    "propose_by_value",
    "value_iteration",
    "kernel_distance",
]
