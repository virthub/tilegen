# tests/bench_engine_suite.py
#
# Phase-B kernel-evolver behavioral benchmark: a synthetic knob->fitness
# surface replaces the GPU evaluator, and every built-in strategy engine
# (plus ZeroEngine) must find the optimum on four designed landscapes.
# Metrics differentiate the evolvers: best fitness, anytime AUC, regret,
# exploration breadth, success rate, and robustness across seeds.

from __future__ import annotations

from pathlib import Path

import pytest

from tilegen.evolve.interface import EvalResult, KernelCandidate
from tilegen.evolve.kb_manager import FileKnowledgeStore
from tilegen.layout.quant import QuantSpec
from tilegen.ops.attention import AttentionSpec, build_attention_vtm
from tilegen.target.spec import get_target


def _initial_kernel():
    return build_attention_vtm(
        AttentionSpec(kv_quant=QuantSpec.nvfp4(), seq_len=512),
        get_target("sm_90a"), variant="fa2_prefill")


def _knobs(candidate):
    return candidate.vtm_ir.topology.knobs


# ---- surfaces: speedup(knobs) ----------------------------------------------


def _valley(k):
    # Global optimum at 256x64 / 2 stages; the initial 128x128/2 kernel
    # sits on the slope and the engines must climb.
    d = abs(k.tile_m - 256) + abs(k.tile_n - 64) + 16 * abs(k.pipeline_stages - 2)
    return max(1.0, 2.0 - 0.002 * d)


def _rugged(k):
    near = 1.7 - 0.002 * (abs(k.tile_m - 64) + abs(k.tile_n - 256))
    far = 2.0 - 0.002 * (abs(k.tile_m - 256) + abs(k.tile_n - 64))
    return max(1.0, max(near, far))


def _flat(k):
    del k
    return 1.0


def _swizzle_trap(k):
    base = _valley(k)
    # A cosmetic swizzle bump: looks rewarding, does not move the optimum.
    return base + (0.3 if k.swizzle_mode == "B128" else 0.0)


SURFACES = {
    "valley": (_valley, 2.0),
    "rugged": (_rugged, 2.0),
    "flat": (_flat, 1.0),
    "swizzle_trap": (_swizzle_trap, 2.0),
}


class _SurfaceEvaluator:
    def __init__(self, surface, optimum):
        self.surface = surface
        self.optimum = optimum
        self.calls = {"n": 0}
        self.history: list[float] = []
        self.configs: set = set()

    def profile_reference(self, sealed_ref_id, target):
        del sealed_ref_id, target
        return {"device_time_us": 100.0}

    def evaluate(self, candidates, target, sealed_ref_id=None):
        del target, sealed_ref_id
        self.calls["n"] += 1
        for c in candidates:
            k = _knobs(c)
            speedup = self.surface(k)
            self.configs.add((k.tile_m, k.tile_n, k.pipeline_stages,
                              k.swizzle_mode))
            self.history.append(max(self.history[-1], speedup)
                                if self.history else speedup)
        # Per-call best-so-far for anytime metrics.
        out = []
        for c in candidates:
            speedup = self.surface(_knobs(c))
            out.append(EvalResult(c.candidate_id, True, True,
                                  device_time_us=100.0 / speedup,
                                  speedup_vs_ref=speedup))
        return out


def _metrics(ev, optimum):
    """Anytime metrics from the evaluator's best-so-far history."""
    if not ev.history:
        return {"best": 0.0, "auc": 0.0, "regret": 0.0, "distinct": 0,
                "calls": ev.calls["n"]}
    best = ev.history[-1]
    auc = sum(ev.history) / len(ev.history)
    regret = sum(optimum - v for v in ev.history)
    return {"best": best, "auc": auc, "regret": regret,
            "distinct": len(ev.configs), "calls": ev.calls["n"]}


def _run_engine_seed(engine_cls, seed, surface, optimum, tmp_path, budget):
    ev = _SurfaceEvaluator(surface, optimum)
    kb = FileKnowledgeStore(tmp_path)
    engine = engine_cls() if seed is None else engine_cls(seed=seed)
    kernel = _initial_kernel()
    engine.run_campaign(kernel, get_target("sm_90a"), ev, kb, None,
                        dict(budget))
    return _metrics(ev, optimum)


def _run_engine(engine_cls, seed, surface, optimum, tmp_root, budget,
                seeds=(0, 1, 2, 3)):
    cells = []
    for s in seeds:
        cells.append(_run_engine_seed(
            engine_cls, s if seed is not None else None,
            surface, optimum, tmp_root / f"seed{s}", budget))
    bests = [c["best"] for c in cells]
    return {
        "best": max(bests),
        "mean_best": sum(bests) / len(bests),
        "min_best": min(bests),
        "success": sum(b >= 0.95 * optimum for b in bests) / len(bests),
        "auc": sum(c["auc"] for c in cells) / len(cells),
        "regret": sum(c["regret"] for c in cells) / len(cells),
        "distinct": max(c["distinct"] for c in cells),
        "calls": max(c["calls"] for c in cells),
    }


def _random_floor(surface, optimum, budget_seed=0, samples=16):
    import random

    from tilegen.evolve.mutation import mutate_knobs

    rng = random.Random(budget_seed)
    kernel = _initial_kernel()
    best = 0.0
    for _ in range(samples):
        knobs = mutate_knobs(kernel.topology.knobs, rng)
        from dataclasses import replace

        mutated = replace(
            kernel, topology=replace(kernel.topology, knobs=knobs))
        best = max(best, surface(mutated.topology.knobs))
    return best


_ENGINE_SEEDS = {
    "forgekernel": 0, "rl_rollout": 0, "schedule_codesign": 0,
    "evolutionary": None, "world_model": None, "goal_loop": None,
    "zero": 0,
}

_BUDGET = {"generations": 6, "candidates_per_generation": 8}


@pytest.fixture(scope="module")
def engine_results(tmp_path_factory):
    from tilegen.evolve.strategies import ENGINES
    from tilegen.evolve.zero import ZeroEngine

    registry = dict(ENGINES)
    registry["zero"] = ZeroEngine
    results = {}
    for name, engine_cls in registry.items():
        if name not in _ENGINE_SEEDS:
            continue
        cell = {}
        for surface_name, (surface, optimum) in SURFACES.items():
            base = tmp_path_factory.mktemp(f"{name}_{surface_name}")
            cell[surface_name] = _run_engine(
                engine_cls, _ENGINE_SEEDS[name], surface, optimum, base,
                _BUDGET)
        results[name] = cell
    return results


def _report(engine_results, surface_name, optimum):
    """A per-surface differentiation table (also asserted on)."""
    print(f"== {surface_name} (optimum {optimum}) ==")
    print(f"{'engine':18} {'best':>6} {'mean':>6} {'min':>6} "
          f"{'succ':>5} {'auc':>6} {'regret':>7} {'dist':>4} {'calls':>5}")
    rows = {}
    for name, cell in engine_results.items():
        m = cell[surface_name]
        rows[name] = m
        print(f"{name:18} {m['best']:6.3f} {m['mean_best']:6.3f} "
              f"{m['min_best']:6.3f} {m['success']:5.2f} {m['auc']:6.3f} "
              f"{m['regret']:7.3f} {m['distinct']:4d} {m['calls']:5d}")
    return rows


class TestEngineSuite:
    def test_valley_optimum_reached(self, engine_results):
        floor = _random_floor(_valley, 2.0)
        rows = _report(engine_results, "valley", 2.0)
        winners = sum(1 for m in rows.values() if m["best"] >= 1.9)
        assert winners >= 3, f"only {winners} engines reached the basin"
        for name, m in rows.items():
            assert m["mean_best"] >= 0.95 * floor, f"{name} lost to random"

    def test_metrics_differentiate_the_evolvers(self, engine_results):
        # The whole point of the metrics: they must separate the engines.
        rows = _report(engine_results, "valley", 2.0)
        aucs = {round(m["auc"], 3) for m in rows.values()}
        regr = {round(m["regret"], 3) for m in rows.values()}
        distinct = {m["distinct"] for m in rows.values()}
        assert len(aucs) >= 3, f"AUC does not differentiate ({aucs})"
        assert len(regr) >= 3, f"regret does not differentiate ({regr})"
        assert len(distinct) >= 2, (
            f"exploration breadth does not differentiate ({distinct})")

    def test_rugged_beats_random(self, engine_results):
        floor = _random_floor(_rugged, 2.0)
        rows = _report(engine_results, "rugged", 2.0)
        assert max(m["best"] for m in rows.values()) >= floor
        assert max(m["best"] for m in rows.values()) >= 1.9

    def test_flat_no_crash_no_false_claims(self, engine_results):
        for name, cell in engine_results.items():
            assert cell["flat"]["best"] == 1.0, name
            assert cell["flat"]["calls"] >= 1, name

    def test_swizzle_trap_not_distracted_below_basin(self, engine_results):
        for name, cell in engine_results.items():
            assert cell["swizzle_trap"]["best"] >= 1.8, name
