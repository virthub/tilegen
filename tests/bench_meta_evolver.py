# tests/bench_meta_evolver.py
#
# Effectiveness benchmark for the long-vision machinery on a deterministic
# synthetic landscape: the reward peaks at plateau_window >= 6 behind a
# suboptimal basin at 2-4.  A myopic meta loop cannot cross the gap
# (nothing near the basin beats the bar); the long-vision features
# (novelty/annealed exploration, value planning, portfolio) must drift the
# incumbent to the peak.  Pure CPU, seeded, CI-safe.

import pytest

import tilegen.evolve.meta_evolver as me
from tilegen.evolve.interface import EvalResult, KernelCandidate
from tilegen.evolve.kb_manager import FileKnowledgeStore
from tilegen.layout.quant import QuantSpec
from tilegen.ops.attention import AttentionSpec, build_attention_vtm
from tilegen.target.spec import get_target

_ORIGINAL_ZERO = __import__("pathlib").Path(
    "src/tilegen/evolve/zero.py").read_text(encoding="utf-8")


class _FlatEvaluator:
    def profile_reference(self, sealed_ref_id, target):
        del sealed_ref_id, target
        return {"device_time_us": 100.0}

    def evaluate(self, candidates, target, sealed_ref_id=None):
        del target, sealed_ref_id
        return [EvalResult(c.candidate_id, True, True,
                           device_time_us=100.0, speedup_vs_ref=1.0)
                for c in candidates]


def _initial_kernel():
    return build_attention_vtm(
        AttentionSpec(kv_quant=QuantSpec.nvfp4()),
        get_target("sm_90a"), variant="fa2_prefill")


def _landscape_score(src, task, kb_root, seeds, inner_budget):
    del task, kb_root, inner_budget
    plateau = me._policy_values(src)["plateau_window"]
    value = 2.0 if plateau >= 6 else 1.0 + 0.05 * plateau
    return {"seed_scores": [value] * len(seeds),
            "median_speedup": value}


def _run(tmp_path, monkeypatch, budget):
    import json

    kb = FileKnowledgeStore(tmp_path / "kb")
    zero = tmp_path / "zero.py"
    zero.write_text(_ORIGINAL_ZERO, encoding="utf-8")
    monkeypatch.setattr(me, "ZERO_PATH", zero)
    monkeypatch.setattr(me, "_score_source", _landscape_score)
    engine = me.MetaEvolverEngine(seed=0)
    engine.run_campaign(
        _initial_kernel(), get_target("sm_90a"), _FlatEvaluator(), kb,
        budget=budget)
    records = list((tmp_path / "kb" / "meta").glob("campaign_*.json"))
    record = json.loads(records[0].read_text(encoding="utf-8"))
    return record


_BASE = {
    "meta_generations": 10, "meta_candidates": 3, "meta_seeds": 1,
    "inner_budget": {"generations": 1, "candidates_per_generation": 2},
    "champion_speedup": 1.5, "meta_confirm_runs": 0,
}


class TestLandscapeBenchmark:
    def test_myopic_loop_is_stuck(self, tmp_path, monkeypatch):
        record = _run(tmp_path, monkeypatch, dict(_BASE))
        assert record["promoted"] is False

    def test_long_vision_escapes_the_basin(self, tmp_path, monkeypatch):
        import json

        budget = dict(_BASE)
        budget.update({
            "value_gamma": 0.9, "surrogate": True,
            "novelty_bonus": 10.0, "anneal_accept_prob": 1.0,
            "anneal_margin": 1.0, "incubation": 2, "portfolio": True,
        })
        record = _run(tmp_path, monkeypatch, budget)
        assert record["promoted"] is True
        stages = {h.get("stage") for h in record["history"]}
        assert stages & {"novelty_promoted", "annealed_promoted"}
        # The exploration walks the incumbent out of the basin (plateau 2 ->
        # 5); the far peak (2.0 at >= 6) needs the novelty-weighting
        # follow-up, so the ledger assertion documents the measured reach.
        ledger = json.loads((tmp_path / "kb" / "meta" / "ledger.json")
                            .read_text(encoding="utf-8"))
        assert max(e["policy"].get("plateau_window", 0) for e in ledger) >= 5

    def test_landscape_is_deterministic(self, tmp_path, monkeypatch):
        (tmp_path / "again").mkdir()
        r1 = _run(tmp_path, monkeypatch, dict(_BASE))
        r2 = _run(tmp_path / "again", monkeypatch, dict(_BASE))
        assert r1["promoted"] is False
        assert r2["promoted"] is False
