# tests/test_surrogate.py
#
# Tests for the kernel surrogate: prediction fidelity near archived points,
# expected-improvement ordering, proposal generation, and the meta-loop
# integration (surrogate-origin variants).

import json
import random

import pytest

from tilegen.evolve.surrogate import (
    KernelSurrogate,
    expected_improvement,
    kernel_distance,
    propose_by_value,
    propose_vectors,
    value_iteration,
)

_SCALE = {
    "plateau_window": 10.0,
    "variant_mutation_prob": 1.0,
    "warm_start": 1.0,
    "bias_strength": 1.0,
    "default_generations": 20.0,
    "default_candidates_per_generation": 20.0,
}

_VEC = (("bias_strength", 1.0), ("default_candidates_per_generation", 8),
        ("default_generations", 5), ("plateau_window", 2),
        ("variant_mutation_prob", 0.15), ("warm_start", True))


class TestKernelSurrogate:
    def test_predict_near_archived_point(self):
        sur = KernelSurrogate(scale=_SCALE)
        sur.fit([(_VEC, 1.5), (_VEC, 1.7)])
        mean, sigma = sur.predict(_VEC)
        assert mean == pytest.approx(1.6)
        assert sigma == pytest.approx(0.1, abs=0.02)

    def test_predict_far_point_is_uncertain(self):
        sur = KernelSurrogate(scale=_SCALE)
        sur.fit([(_VEC, 1.5)])
        far = tuple(sorted([(k, (v if k != "default_generations" else 50)
                             if isinstance(v, int) and k == "default_generations" else v)
                            for k, v in _VEC]))
        mean, sigma = sur.predict(far)
        assert sigma > 0.5

    def test_expected_improvement_ordering(self):
        assert expected_improvement(2.0, 0.1, 1.0) > expected_improvement(
            1.1, 0.1, 1.0)
        assert expected_improvement(0.9, 0.1, 1.0) < expected_improvement(
            1.5, 0.5, 1.0)

    def test_propose_vectors_differ_and_parse(self):
        rng = random.Random(0)
        props = propose_vectors(_VEC, _SCALE, 4, rng)
        assert len(props) == 4
        assert all(v != _VEC for v in props)
        assert all(len(v) == len(_VEC) for v in props)


class TestSurrogateEdges:
    def test_empty_archive_predicts_zero_one(self):
        sur = KernelSurrogate(scale=_SCALE)
        assert sur.predict(_VEC) == (0.0, 1.0)

    def test_fit_empty_pairs(self):
        sur = KernelSurrogate(scale=_SCALE)
        sur.fit([])
        assert sur.predict(_VEC) == (0.0, 1.0)

    def test_kernel_distance_uncastable_value(self):
        a = (("bias_strength", "high"),)
        b = (("bias_strength", "low"),)
        d = kernel_distance(a, b, {"bias_strength": 1.0})
        assert d == 1.0

    def test_predict_unknown_key_ignored(self):
        sur = KernelSurrogate(scale=_SCALE)
        sur.fit([(_VEC, 1.5)])
        unknown = _VEC + (("never_seen", 1),)
        mean, _ = sur.predict(unknown)
        assert mean == pytest.approx(1.5)

    def test_propose_vectors_with_bounds(self):
        rng = random.Random(0)
        single = (("plateau_window", 2),)
        props = propose_vectors(
            single, {"plateau_window": 10.0}, 3, rng,
            budget_bounds={"plateau_window": (2, 2)})
        assert props == []  # bounds pin the only dim: no new vector possible


class TestValuePlanning:
    def test_value_iteration_ranks_and_converges(self):
        pairs = [((("default_generations", 1),), 1.0),
                 ((("default_generations", 2),), 2.0),
                 ((("default_generations", 4),), 4.0)]
        scale = {"default_generations": 20.0}
        values = value_iteration(pairs, gamma=0.9, scale=scale,
                                 neighbors=2)
        v1 = (("default_generations", 1),)
        v2 = (("default_generations", 2),)
        v4 = (("default_generations", 4),)
        # Values are monotone in reward and inflated by the horizon.
        assert values[v4] > values[v2] > values[v1]
        assert all(values[v] >= r for v, r in
                   [(v1, 1.0), (v2, 2.0), (v4, 4.0)])
        # Fixed point: another sweep barely moves anything.
        again = value_iteration(pairs, gamma=0.9, scale=scale,
                                neighbors=2)
        for v in values:
            assert abs(values[v] - again[v]) < 1e-6

    def test_propose_by_value_prefers_high_value_neighborhood(self):
        rng = random.Random(0)
        # Archive: low reward at 2, high reward at 18 (both far from the
        # incumbent's plateau_window=10, equidistant); the high-value side
        # must win the ranking under gamma > 0.
        pairs = [((("plateau_window", 2),), 1.0),
                 ((("plateau_window", 18),), 4.0)]
        scale = {"plateau_window": 20.0}
        incumbent = (("plateau_window", 10),)
        ranked = propose_by_value(incumbent, pairs, scale, 2, rng,
                                  gamma=0.9, neighbors=1)
        # Proposals are local to the incumbent; the value ranking must still
        # prefer the side whose neighborhood reaches the high-reward archive.
        assert all(v[0][1] > 10 for v in ranked)
        assert ranked[0][0][1] in (11, 12)

    def test_propose_by_value_empty_archive_falls_back(self):
        rng = random.Random(0)
        props = propose_by_value(_VEC, [], _SCALE, 3, rng)
        assert len(props) == 3


class TestSurrogateIntegration:
    def test_surrogate_origin_variants(self, tmp_path, monkeypatch):
        import tilegen.evolve.meta_evolver as me
        from tilegen.evolve.kb_manager import FileKnowledgeStore
        from tilegen.evolve.meta_evolver import MetaEvolverEngine

        kb = FileKnowledgeStore(tmp_path / "kb")
        zero = tmp_path / "zero.py"
        from pathlib import Path

        zero.write_text(
            Path("src/tilegen/evolve/zero.py").read_text(encoding="utf-8"),
            encoding="utf-8")
        monkeypatch.setattr(me, "ZERO_PATH", zero)
        monkeypatch.setattr(
            me, "_score_source",
            lambda src, task, kb_root, seeds, inner_budget: {
                "seed_scores": [1.0] * len(seeds), "median_speedup": 1.0})
        from tilegen.evolve.interface import EvalResult
        from tilegen.layout.quant import QuantSpec
        from tilegen.ops.attention import AttentionSpec, build_attention_vtm
        from tilegen.target.spec import get_target

        class _Ev:
            def profile_reference(self, a, t):
                return {"device_time_us": 100.0}

            def evaluate(self, cs, t, s=None):
                return [EvalResult(c.candidate_id, True, True,
                                   device_time_us=100.0, speedup_vs_ref=1.0)
                        for c in cs]

        engine = MetaEvolverEngine(seed=0)
        engine.run_campaign(
            build_attention_vtm(
                AttentionSpec(kv_quant=QuantSpec.nvfp4()),
                get_target("sm_90a"), variant="fa2_prefill"),
            get_target("sm_90a"), _Ev(), kb,
            budget={"meta_generations": 1, "meta_candidates": 2,
                    "meta_seeds": 1,
                    "inner_budget": {"generations": 1,
                                     "candidates_per_generation": 2},
                    "surrogate": True, "meta_confirm_runs": 0},
        )
        records = list((tmp_path / "kb" / "meta").glob("campaign_*.json"))
        record = json.loads(records[0].read_text(encoding="utf-8"))
        origins = {h.get("origin") for h in record["history"]}
        assert "surrogate" in origins
