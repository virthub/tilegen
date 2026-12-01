# tests/bench_evolver_suite.py
#
# Phase-A evolver evaluation suite: six synthetic landscapes x {myopic,
# long-vision} configurations across fixed seeds, with success rate,
# budget-efficiency (scorer calls), and best-fitness metrics.  Pure CPU,
# deterministic, CI-safe (target: < 60 s total).

from __future__ import annotations

import json
from pathlib import Path

import pytest

import tilegen.evolve.meta_evolver as me
from tilegen.evolve.interface import EvalResult
from tilegen.evolve.kb_manager import FileKnowledgeStore
from tilegen.layout.quant import QuantSpec
from tilegen.ops.attention import AttentionSpec, build_attention_vtm
from tilegen.target.spec import get_target

_ORIGINAL_ZERO = Path("src/tilegen/evolve/zero.py").read_text(encoding="utf-8")

_SEEDS = range(5)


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
        AttentionSpec(kv_quant=QuantSpec.nvfp4(), seq_len=512),
        get_target("sm_90a"), variant="fa2_prefill")


def _task_seq(task) -> int:
    """The Q sequence length of the first task in a suite (for the
    conflicting-tasks landscape)."""
    tasks = task if isinstance(task, list) else [task]
    q = next(b for b in tasks[0][0].inputs if b.name == "Q")
    return int(q.shape[2].value)


# ---- landscapes: reward(src, task) ----------------------------------------


def _valley(src, task):
    del task
    pw = me._policy_values(src)["plateau_window"]
    return 2.0 if pw >= 6 else 1.0 + 0.05 * pw


def _needle(src, task):
    del task
    pw = me._policy_values(src)["plateau_window"]
    return 2.5 if 5 <= pw <= 6 else 1.0


def _flat(src, task):
    del task, src
    return 1.0


def _rugged(src, task):
    del task
    pw = me._policy_values(src)["plateau_window"]
    if pw >= 6:
        return 2.5
    if 3 <= pw <= 4:
        return 1.9
    return 1.0


def _efficient(src, task):
    # Policy-sensitive headroom landscape: low-effort policies (few inner
    # generations) plus the plateau peak score highest — the built-ins
    # cannot reach this; only a meta-evolved policy can.
    del task
    pw = me._policy_values(src)
    value = 1.5 + 0.1 * (6 - pw["default_generations"])
    # Post-barrier path guidance: once below 3 generations, plateau steps
    # climb toward the peak.
    if pw["default_generations"] <= 2:
        value += 0.1 * pw["plateau_window"]
    if pw["plateau_window"] >= 6:
        value += 0.5
    # Deceptive joint barrier: going below 3 generations without the
    # plateau peak is punished, so a single-dim myopic walk stalls while
    # the meta's regret-bounded exploration crosses the barrier.
    if pw["default_generations"] <= 2 and pw["plateau_window"] < 6:
        value -= 1.5
    return max(1.0, value)


def _conflicting(src, task):
    # Task with seq 512 rewards high plateau_window; seq 2048 rewards low.
    pw = me._policy_values(src)["plateau_window"]
    if _task_seq(task) <= 1024:
        return 2.0 if pw >= 6 else 1.0
    return 2.0 if pw <= 2 else 1.0


def _run(tmp_path, monkeypatch, reward, budget, seeds=_SEEDS):
    """Run one config across seeds; return aggregate metrics."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    zero = tmp_path / "zero.py"
    zero.write_text(_ORIGINAL_ZERO, encoding="utf-8")
    monkeypatch.setattr(me, "ZERO_PATH", zero)
    calls = {"n": 0}

    def _score(src, tasks, kb_root, seeds_arg, inner_budget):
        calls["n"] += 1
        if isinstance(tasks, list):
            values = [reward(src, t) for t in tasks]
            value = sum(values) / len(values)
        else:
            value = reward(src, tasks)
        return {"seed_scores": [value] * len(seeds_arg),
                "median_speedup": value}

    monkeypatch.setattr(me, "_score_source", _score)
    kb_root = tmp_path / "kb"
    kb = FileKnowledgeStore(kb_root)
    promoted = 0
    best_reward = 1.0
    stage_sets = []
    for _seed in seeds:
        budget["meta_seed"] = _seed
        engine = me.MetaEvolverEngine(seed=_seed)
        engine.run_campaign(
            _initial_kernel(), get_target("sm_90a"), _FlatEvaluator(), kb,
            budget=dict(budget))
    records = sorted((kb_root / "meta").glob("campaign_*.json"))
    for path in records:
        record = json.loads(path.read_text(encoding="utf-8"))
        if record["promoted"]:
            promoted += 1
        stage_sets.append({h.get("stage") for h in record["history"]})
    ledger = kb_root / "meta" / "ledger.json"
    if ledger.exists():
        entries = json.loads(ledger.read_text(encoding="utf-8"))
        best_reward = max(
            (e["fitness"]["median_speedup"] for e in entries),
            default=1.0)
    return {"promoted": promoted, "best": best_reward,
            "scorer_calls": calls["n"], "stages": stage_sets,
            "n_campaigns": len(records)}


def _off(tmp_path, monkeypatch, reward, **kw):
    budget = {
        "meta_generations": 6, "meta_candidates": 3, "meta_seeds": 1,
        "inner_budget": {"generations": 1, "candidates_per_generation": 2},
        "champion_speedup": 1.5, "meta_confirm_runs": 0,
    }
    budget.update(kw)
    return _run(tmp_path, monkeypatch, reward, budget)


def _on(tmp_path, monkeypatch, reward, **kw):
    budget = {
        "meta_generations": 10, "meta_candidates": 3, "meta_seeds": 1,
        "inner_budget": {"generations": 1, "candidates_per_generation": 2},
        # A high bar so a near-peak win cannot trigger the victory
        # shortcut before the global optimum is reached.
        "champion_speedup": 1.95, "meta_confirm_runs": 0,
        "value_gamma": 0.9, "surrogate": True, "novelty_bonus": 10.0,
        "anneal_accept_prob": 1.0, "anneal_margin": 1.0,
        "incubation": 2, "portfolio": True,
    }
    budget.update(kw)
    return _run(tmp_path, monkeypatch, reward, budget)


class TestLandscapeSuite:
    def test_deceptive_valley(self, tmp_path, monkeypatch):
        off = _off(tmp_path / "off", monkeypatch, _valley)
        on = _on(tmp_path / "on", monkeypatch, _valley)
        print(f"valley: off={off['promoted']} prom/{off['scorer_calls']} "
              f"calls; on={on['promoted']} prom, best={on['best']:.2f}, "
              f"{on['scorer_calls']} calls")
        assert off["promoted"] == 0  # myopia is stuck
        assert on["best"] >= 2.0  # the peak is reached and promoted
        assert on["promoted"] >= 3  # success-rate floor (3 of 5 seeds)
        assert on["scorer_calls"] <= 500  # budget efficiency

    def test_needle_in_haystack(self, tmp_path, monkeypatch):
        off = _off(tmp_path / "off", monkeypatch, _needle)
        on = _on(tmp_path / "on", monkeypatch, _needle)
        print(f"needle: on best={on['best']:.2f} promoted={on['promoted']}")
        assert off["promoted"] == 0
        # The sensitivity-weighted novelty makes the narrow band reachable.
        assert on["best"] == 2.5
        assert on["promoted"] >= 1

    def test_flat_landscape_no_false_promotion(self, tmp_path, monkeypatch):
        off = _off(tmp_path / "off", monkeypatch, _flat)
        assert off["promoted"] == 0  # noise discipline

    def test_rugged_prefers_global_peak(self, tmp_path, monkeypatch):
        off = _off(tmp_path / "off", monkeypatch, _rugged)
        on = _on(tmp_path / "on", monkeypatch, _rugged)
        print(f"rugged: off={off['best']:.2f} on={on['best']:.2f}")
        # The myopic walk stops at the near peak (1.9); the basin-
        # discounted novelty carries the long-vision walk to the global
        # peak (2.5).
        assert off["best"] <= 1.9
        assert on["best"] == 2.5
        assert on["scorer_calls"] <= 500

    def test_efficient_policy_beats_the_champion_bar(self, tmp_path,
                                                       monkeypatch):
        # The optimum (low-effort + plateau peak, ~2.1) is beyond what the
        # fixed-policy control reaches; the meta loop must climb to it and
        # promote against the champion bar (1.6).
        off = _off(tmp_path / "off", monkeypatch, _efficient,
                   champion_speedup=1.6)
        on = _on(tmp_path / "on", monkeypatch, _efficient,
                 champion_speedup=1.6, anneal_regret_budget=1.5,
                 anneal_margin=2.0)
        print(f"efficient: off={off['best']:.2f} on={on['best']:.2f} "
              f"promoted={on['promoted']}")
        # The myopic control stalls at the effort-only optimum (1.8); the
        # regret-bounded acceptance crosses the joint barrier to the true
        # optimum (>= 2.5).
        assert off["best"] >= 1.8
        assert on["best"] > off["best"]
        assert on["best"] >= 2.5

    def test_conflicting_tasks_force_compromise(self, tmp_path, monkeypatch):
        budget = {
            "meta_generations": 10, "meta_candidates": 3, "meta_seeds": 1,
            "inner_budget": {"generations": 1,
                             "candidates_per_generation": 2},
            "champion_speedup": 1.9, "meta_confirm_runs": 0,
            "value_gamma": 0.9, "surrogate": True,
            "novelty_bonus": 10.0, "anneal_accept_prob": 1.0,
            "anneal_margin": 1.0, "incubation": 2, "portfolio": True,
            "tasks": [
                (_initial_kernel(), get_target("sm_90a"), _FlatEvaluator()),
                (build_attention_vtm(
                    AttentionSpec(kv_quant=QuantSpec.nvfp4(), seq_len=2048),
                    get_target("sm_90a"), variant="fa2_prefill"),
                 get_target("sm_90a"), _FlatEvaluator()),
            ],
        }
        out = _run(tmp_path / "both", monkeypatch, _conflicting, budget)
        # Each task peaks at 2.0 but on opposite sides: the aggregate
        # median cannot exceed ~1.5, so the compromise is enforced.
        assert out["best"] <= 1.75
