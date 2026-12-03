# src/tilegen/evolve/spec.py
#
# The INDIRECT evolving function for the zero-evolver: a specification
# of a good search policy distilled from cheap probe landscapes.
# `spec_conformance(policy)` runs the policy's search on each probe
# landscape and checks the distilled properties — deterministic,
# CPU-only, millisecond-to-second scale — so the meta loop can optimize
# against the spec and confirm promotions with the real GPU measurement.
from __future__ import annotations

from typing import Callable, Optional


def _valley(policy: dict) -> float:
    pw = policy["plateau_window"]
    return 2.0 if pw >= 6 else 1.0 + 0.05 * pw


def _needle(policy: dict) -> float:
    pw = policy["plateau_window"]
    return 2.5 if 5 <= pw <= 6 else 1.0


def _rugged(policy: dict) -> float:
    pw = policy["plateau_window"]
    if pw >= 6:
        return 2.5
    if 3 <= pw <= 4:
        return 1.9
    return 1.0


def _efficient(policy: dict) -> float:
    # Policy-sensitive headroom landscape: low-effort policies plus the
    # plateau peak score highest, behind a deceptive joint barrier.
    value = 1.5 + 0.1 * (6 - policy["default_generations"])
    if policy["default_generations"] <= 2:
        value += 0.1 * policy["plateau_window"]
    if policy["plateau_window"] >= 6:
        value += 0.5
    if policy["default_generations"] <= 2 \
            and policy["plateau_window"] < 6:
        value -= 1.5
    return max(1.0, value)


_LANDSCAPES: list[tuple[str, Callable[[dict], float], float]] = [
    ("valley", _valley, 2.0),
    ("needle", _needle, 2.5),
    ("rugged", _rugged, 2.5),
    ("efficient", _efficient, 2.5),
]


class _LocalEvaluator:
    """Minimal evaluator for the probe runs (never times real kernels)."""

    def profile_reference(self, sealed_ref_id, target):
        del sealed_ref_id, target
        return {"device_time_us": 100.0}

    def evaluate(self, candidates, target, sealed_ref_id=None):
        del target, sealed_ref_id
        from tilegen.evolve.interface import EvalResult

        return [EvalResult(c.candidate_id, True, True, device_time_us=100.0,
                           speedup_vs_ref=1.0) for c in candidates]


def _run_search(policy_src: str, landscape: str,
                 meta_generations: int = 4) -> tuple[Optional[float],
                                                     list[float],
                                                     Optional[float]]:
    """Run the zero engine with this policy on one landscape; returns
    (best fitness, promotion trace, bootstrap fitness)."""
    import json
    import tempfile
    from pathlib import Path

    import tilegen.evolve.meta_evolver as me
    from tilegen.evolve.kb_manager import FileKnowledgeStore
    from tilegen.evolve.interface import KernelCandidate
    from tilegen.ops.attention import AttentionSpec, build_attention_vtm
    from tilegen.layout.quant import QuantSpec
    from tilegen.target.spec import get_target

    landscape_fn = dict((n, f) for n, f, _t in _LANDSCAPES)[landscape]
    best_seen: list = [None]
    bootstrap: list = [None]

    def _fake(src, task, kb_root, seeds, inner_budget):
        value = landscape_fn(me._policy_values(src))
        if bootstrap[0] is None:
            bootstrap[0] = value
        best_seen[0] = value if best_seen[0] is None \
            else max(best_seen[0], value)
        return {"seed_scores": [value] * len(seeds),
                "median_speedup": value}

    tmp = Path(tempfile.mkdtemp())
    zero = tmp / "zero.py"
    zero.write_text(policy_src, encoding="utf-8")

    saved = (me.ZERO_PATH, me._score_source, me._confirm_promotion)
    me.ZERO_PATH = zero
    me._score_source = _fake
    me._confirm_promotion = lambda *a, **k: True
    try:
        kernel = build_attention_vtm(
            AttentionSpec(kv_quant=QuantSpec.nvfp4()), get_target("sm_90a"),
            variant="fa2_prefill")
        kb = FileKnowledgeStore(tmp / "kb")
        budget = {"meta_generations": meta_generations,
                  "meta_candidates": 2,
                  "meta_seeds": 1,
                  "inner_budget": {"generations": 1,
                                   "candidates_per_generation": 2},
                  "champion_speedup": 1.5, "meta_confirm_runs": 0,
                  "fd_both_directions": True,
                  "novelty_bonus": 10.0, "anneal_accept_prob": 1.0,
                  "anneal_margin": 1.0, "victory_margin": 0.3}
        me.MetaEvolverEngine(seed=0).run_campaign(
            kernel, get_target("sm_90a"), _LocalEvaluator(), kb,
            budget=budget)
        records = sorted((tmp / "kb" / "meta").glob("campaign_*.json"))
        if not records:
            return None, [], None
        record = json.loads(records[-1].read_text(encoding="utf-8"))
        ledger_path = tmp / "kb" / "meta" / "ledger.json"
        trace: list[float] = []
        if ledger_path.exists():
            ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
            trace = [float(e["fitness"]["median_speedup"]) for e in ledger]
        best = best_seen[0]
        if trace:
            best = max(best or 0.0, max(trace))
        return best, trace, bootstrap[0]
    finally:
        me.ZERO_PATH, me._score_source, me._confirm_promotion = saved


def _prop_escape(best: Optional[float], bootstrap: Optional[float],
                 target: float) -> float:
    """The search's obligation: reach the optimum (endpoint) AND produce
    the improvement itself (delta) — a policy that merely STARTS at the
    peak earns endpoint credit but no delta credit."""
    if best is None or bootstrap is None:
        return 0.0
    endpoint = max(0.0, min(1.0, (best - 1.0) / max(0.001, target - 1.0)))
    span = max(0.001, target - bootstrap)
    delta = max(0.0, min(1.0, (best - bootstrap) / span))
    return 0.4 * endpoint + 0.6 * delta


def _prop_coverage(traces: dict[str, list[float]]) -> float:
    """The search produced distinct promotion steps, not repeats."""
    distinct = sum(1 for t in traces.values() if len(t) >= 2)
    return min(1.0, distinct / 3.0)


def _prop_plateau(traces: dict[str, list[float]]) -> float:
    """No lingering: promotion traces keep moving."""
    stalls = 0
    for t in traces.values():
        run = 0
        last = None
        for value in t:
            if last is not None and value == last:
                run += 1
                stalls = max(stalls, run)
            else:
                run = 0
            last = value
    return max(0.0, min(1.0, 1.0 - stalls / 5.0))


def learn_weights(outcomes: list, steps: int = 40,
                  lr: float = 0.5, l2: float = 0.01) -> dict[str, float]:
    """Fit property weights that predict the spec->GPU outcome.

    ``outcomes`` is a list of (report: dict[str, float], outcome: 0|1);
    logistic regression over the property vector.  Returns the learned
    weights keyed by property name.
    """
    if len(outcomes) < 8:
        return {}
    names = sorted(outcomes[0][0])
    import math

    w = {n: 0.0 for n in names}
    b = 0.0
    for _ in range(steps):
        gw = {n: 0.0 for n in names}
        gb = 0.0
        for report, y in outcomes:
            z = b + sum(w[n] * report.get(n, 0.0) for n in names)
            p = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))
            err = p - float(y)
            gb += err
            for n in names:
                gw[n] += err * report.get(n, 0.0)
        m = len(outcomes)
        b -= lr * (gb / m + l2 * b)
        for n in names:
            w[n] -= lr * (gw[n] / m + l2 * w[n])
    return {n: round(float(v), 4) for n, v in w.items()}


def spec_conformance(policy_src: str,
                     weights: Optional[dict] = None) -> tuple[float, dict]:
    """The indirect evolving function: weighted spec conformance.

    Returns (score in [0, 1], per-property report).
    """
    import tilegen.evolve.meta_evolver as me

    policy = me._policy_values(policy_src)
    report: dict[str, float] = {}
    traces: dict[str, list[float]] = {}
    total = 0.0
    wsum = 0.0
    # Closed-form pre-filter: a policy already at every optimum has no
    # search left to demonstrate — skip the walks entirely.
    own = [fn(policy) for _n, fn, _t in _LANDSCAPES]
    all_at_peak = all(o >= t for o, (_n, _f, t) in zip(own, _LANDSCAPES))
    import concurrent.futures

    jobs = [(name, budget)
            for name, _fn, _target in _LANDSCAPES
            for budget in (4, 8)]
    results: dict = {}
    try:
        # The walks monkeypatch module-level engine state, so process
        # isolation is the safe parallelization (each worker patches its
        # own copy); falls back to sequential on any pool failure.
        with concurrent.futures.ProcessPoolExecutor(
                max_workers=min(4, (len(jobs)))) as pool:
            futures = {pool.submit(_run_search, policy_src, name, budget):
                       (name, budget) for name, budget in jobs}
            for fut in concurrent.futures.as_completed(futures):
                name, budget = futures[fut]
                results[(name, budget)] = fut.result()
    except Exception:
        results = {}
    if all_at_peak:
        for name, _fn, target in _LANDSCAPES:
            value = _prop_escape(target, target, target)
            report[f"escape_{name}"] = value
            total += value
            weights += 1.0
        report["coverage"] = 0.0
        report["plateau_discipline"] = 0.5
        total += 0.25
        weights += 1.0
        score = total / weights
        return round(score, 3), report
    for name, _fn, target in _LANDSCAPES:
        # Two-budget scoring: short (4 meta generations) and long (8),
        # taking the better escape — long-horizon searchers are not
        # penalized by the fixed short walk.
        if results:
            best_s, trace_s, boot_s = results[(name, 4)]
            best_l, trace_l, boot_l = results[(name, 8)]
        else:
            best_s, trace_s, boot_s = _run_search(policy_src, name, 4)
            best_l, trace_l, boot_l = _run_search(policy_src, name, 8)
        value = max(_prop_escape(best_s, boot_s, target),
                    _prop_escape(best_l, boot_l, target))
        traces[name] = (trace_l if len(trace_l) >= len(trace_s)
                        else trace_s)
        report[f"escape_{name}"] = value
        total += value
        wsum += 1.0
    coverage = _prop_coverage(traces)
    plateau = _prop_plateau(traces)
    report["coverage"] = coverage
    report["plateau_discipline"] = plateau
    total += 0.5 * coverage + 0.5 * plateau
    wsum += 1.0
    score = total / wsum if wsum else 0.0
    if isinstance(weights, dict) and weights:
        # Learned weights override the uniform aggregation.
        score = sum(weights.get(n, 0.0) * v for n, v in report.items())
    return round(score, 3), report
