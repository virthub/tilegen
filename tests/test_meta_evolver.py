# tests/test_meta_evolver.py
#
# Tests for the Meta-Evolver (the evolver of the evolver) and the Zero
# evolver artifact it develops.

import json
import random
from pathlib import Path

from tilegen.evolve.interface import EvalResult
from tilegen.evolve.kb_manager import FileKnowledgeStore
from tilegen.evolve.meta_evolver import (
    MetaEvolverEngine,
    ZERO_PATH,
    _confirm_promotion,
    _fd_variants,
    _policy_values,
    _promote,
    _set_policy,
    champion_baseline,
    llm_propose_policy,
    load_best_policy,
    mutate_source,
    policy_bias,
    smoke_gate,
    static_gate,
)
from tilegen.evolve.strategies import get_engine
from tilegen.evolve.zero import POLICY, ZeroEngine, ZeroEvolveEngine
from tilegen.layout.quant import QuantSpec
from tilegen.ops.attention import AttentionSpec, build_attention_vtm
from tilegen.target.spec import get_target

_ORIGINAL_ZERO = Path(__file__).resolve().parent.parent / "src" / "tilegen" / "evolve" / "zero.py"


def _initial_kernel():
    spec = AttentionSpec(kv_quant=QuantSpec.nvfp4())
    return build_attention_vtm(spec, get_target("sm_90a"), variant="fa2_prefill")


class _FlatEvaluator:
    """Every correct candidate times identically (slightly better than ref)."""

    def __init__(self, time_us=90.0, ref_time=100.0):
        self.time_us = time_us
        self.ref_time = ref_time

    def profile_reference(self, sealed_ref_id, target):
        del sealed_ref_id, target
        return {"device_time_us": self.ref_time}

    def evaluate(self, candidates, target, sealed_ref_id=None):
        del target, sealed_ref_id
        return [
            EvalResult(
                c.candidate_id, True, True, device_time_us=self.time_us,
                speedup_vs_ref=self.ref_time / self.time_us,
            )
            for c in candidates
        ]


class TestZeroEvolver:
    def test_campaign_runs_and_promotes(self, tmp_path):
        kb = FileKnowledgeStore(tmp_path)
        cand = ZeroEngine(seed=0).run_campaign(
            _initial_kernel(), get_target("sm_90a"), _FlatEvaluator(), kb,
            budget={"generations": 1, "candidates_per_generation": 2},
        )
        assert cand.candidate_id.startswith("gen0_c")
        assert any(p.name.startswith("reference_") for p in tmp_path.glob("*.json"))

    def test_policy_kwargs_override(self):
        engine = ZeroEngine(policy={**POLICY, "plateau_window": 99})
        assert engine.policy["plateau_window"] == 99
        assert engine.policy["variant_mutation_prob"] == POLICY["variant_mutation_prob"]


class TestChampionAndVictory:
    def test_champion_baseline_and_cache(self, tmp_path):
        kb_root = tmp_path / "kb"
        task = (_initial_kernel(), get_target("sm_90a"), _FlatEvaluator())
        best = champion_baseline(task, kb_root, {"generations": 1, "candidates_per_generation": 2}, [0])
        assert best["engine"] in ("forgekernel", "evolutionary", "world_model",
                                  "goal_loop", "rl_rollout", "schedule_codesign")
        assert best["speedup"] > 1.0
        cached = champion_baseline(task, kb_root, {"generations": 1, "candidates_per_generation": 2}, [0])
        assert cached["engine"] == best["engine"]
        assert (kb_root / "meta" / "champion.json").exists()

    def test_zero_evolve_engine_records_champion(self, tmp_path, monkeypatch):
        kb = FileKnowledgeStore(tmp_path / "kb")
        zero = tmp_path / "zero.py"
        zero.write_text(_ORIGINAL_ZERO.read_text(encoding="utf-8"), encoding="utf-8")
        monkeypatch.setattr("tilegen.evolve.meta_evolver.ZERO_PATH", zero)

        engine = ZeroEvolveEngine(seed=0)
        cand = engine.run_campaign(
            _initial_kernel(), get_target("sm_90a"), _FlatEvaluator(), kb,
            budget={
                "meta_generations": 1,
                "meta_candidates": 1,
                "meta_seeds": 1,
                "champion_speedup": 1.5, # explicit bar above all variant scores
                "inner_budget": {"generations": 1, "candidates_per_generation": 2},
            },
        )
        records = list((tmp_path / "kb" / "meta").glob("campaign_*.json"))
        assert records
        record = json.loads(records[0].read_text(encoding="utf-8"))
        assert record["champion_speedup"] == 1.5
        assert record["victory"] is False
        assert cand is not None


class TestSmartMetaLoop:
    def test_policy_bias_mapping(self):
        bias = policy_bias({"tensorcore_idle": 1.0, "sfu_stall": 0.0})
        assert bias == {"default_candidates_per_generation": 1,
                        "bias_strength": 1}
        assert policy_bias({}) == {}

    def test_mutate_source_bias_restricts_dims(self):
        src = ZERO_PATH.read_text(encoding="utf-8")
        rng = random.Random(0)
        for _ in range(10):
            new, notes = mutate_source(
                src, rng, bias={"default_generations": +1})
            assert notes
            for n in notes:
                assert n.startswith("default_generations:")

    def test_policy_values_roundtrip(self):
        src = ZERO_PATH.read_text(encoding="utf-8")
        values = _policy_values(src)
        assert values["plateau_window"] == 2
        new = _set_policy(src, {"plateau_window": 9, "unknown_key": 3})
        assert _policy_values(new)["plateau_window"] == 9
        assert "unknown_key" not in _policy_values(new)
        assert "# src/tilegen/evolve/zero.py" in new
        assert static_gate(new) == []

    def test_policy_memory_store_and_load(self, tmp_path, monkeypatch):
        monkeypatch.setattr("tilegen.evolve.meta_evolver.ZERO_PATH",
                            tmp_path / "zero.py")
        src = _ORIGINAL_ZERO.read_text(encoding="utf-8")
        _promote(src, {"median_speedup": 1.1}, tmp_path / "kb", ["t"],
                 task_key="tk42")
        stored = load_best_policy(tmp_path / "kb", "tk42")
        assert stored is not None and stored["plateau_window"] == 2
        assert load_best_policy(tmp_path / "kb", "missing") is None

    def test_warm_start_policy_applied(self, tmp_path, monkeypatch):
        from tilegen.evolve.meta_evolver import _task_key

        kb = FileKnowledgeStore(tmp_path / "kb")
        zero = tmp_path / "zero.py"
        zero.write_text(_ORIGINAL_ZERO.read_text(encoding="utf-8"),
                        encoding="utf-8")
        monkeypatch.setattr("tilegen.evolve.meta_evolver.ZERO_PATH", zero)
        kernel = _initial_kernel()
        target = get_target("sm_90a")
        tk = _task_key(kernel, target)
        (tmp_path / "kb" / "meta").mkdir(parents=True, exist_ok=True)
        import json as _json

        (tmp_path / "kb" / "meta" / f"policy_{tk}.json").write_text(
            _json.dumps({"task_key": tk,
                         "policy": {"plateau_window": 7}, "fitness": {}}))
        engine = MetaEvolverEngine(seed=0)
        engine.run_campaign(
            kernel, target, _FlatEvaluator(), kb,
            budget={"meta_generations": 1, "meta_candidates": 1,
                    "meta_seeds": 1,
                    "inner_budget": {"generations": 1, "candidates_per_generation": 2}},
        )
        # The campaign record names the warm-start task key.
        records = list((tmp_path / "kb" / "meta").glob("campaign_*.json"))
        record = _json.loads(records[0].read_text(encoding="utf-8"))
        assert record.get("task_key") == tk

    def test_fd_variants_probe_each_dim(self):
        from tilegen.evolve.meta_evolver import _POLICY_KINDS

        src = ZERO_PATH.read_text(encoding="utf-8")
        variants = _fd_variants(src, random.Random(0))
        dims = []
        for new, notes in variants:
            assert notes and len(notes) == 1
            dims.append(notes[0].split(":")[0])
            assert new != src
            assert static_gate(new) == []
        assert sorted(dims) == sorted(_POLICY_KINDS)

    def test_fd_first_generation_screens_all_dims(self, tmp_path, monkeypatch):
        import json as _json

        kb = FileKnowledgeStore(tmp_path / "kb")
        zero = tmp_path / "zero.py"
        zero.write_text(_ORIGINAL_ZERO.read_text(encoding="utf-8"),
                        encoding="utf-8")
        monkeypatch.setattr("tilegen.evolve.meta_evolver.ZERO_PATH", zero)
        engine = MetaEvolverEngine(seed=0)
        engine.run_campaign(
            _initial_kernel(), get_target("sm_90a"), _FlatEvaluator(), kb,
            budget={"meta_generations": 1, "meta_candidates": 1,
                    "meta_seeds": 1,
                    "inner_budget": {"generations": 1, "candidates_per_generation": 2}},
        )
        records = list((tmp_path / "kb" / "meta").glob("campaign_*.json"))
        record = _json.loads(records[0].read_text(encoding="utf-8"))
        screened = [h for h in record["history"]
                    if h.get("stage") == "screen" and h.get("ok")]
        dims = {h["notes"][0].split(":")[0] for h in screened}
        assert len(dims) == 6 # one finite-difference probe per POLICY dim


class TestMetaConfirmation:
    def test_accepts_clear_winner(self, monkeypatch):
        import tilegen.evolve.meta_evolver as me

        # Variant scores 1.2x, incumbent 1.0x -> latency LCB 1.2 >= 1.015.
        monkeypatch.setattr(
            me, "_score_source",
            lambda src, task, kb_root, seeds, inner_budget: {
                "seed_scores": [1.2] * len(seeds),
                "median_speedup": 1.2,
            },
        )
        assert me._confirm_promotion(
            "src", (_initial_kernel(), get_target("sm_90a"), _FlatEvaluator()),
            __import__("pathlib").Path("/tmp"), {"generations": 1},
            [1.0, 1.0, 1.0], [0], {"meta_confirm_runs": 5},
        ) is True

    def test_rejects_below_floor(self, monkeypatch):
        import tilegen.evolve.meta_evolver as me

        monkeypatch.setattr(
            me, "_score_source",
            lambda src, task, kb_root, seeds, inner_budget: {
                "seed_scores": [1.0] * len(seeds),
                "median_speedup": 1.0,
            },
        )
        assert me._confirm_promotion(
            "src", (_initial_kernel(), get_target("sm_90a"), _FlatEvaluator()),
            __import__("pathlib").Path("/tmp"), {"generations": 1},
            [1.2, 1.2, 1.2], [0], {"meta_confirm_runs": 5},
        ) is False

    def test_disabled_by_budget(self, monkeypatch):
        import tilegen.evolve.meta_evolver as me

        assert me._confirm_promotion(
            "src", (_initial_kernel(), get_target("sm_90a"), _FlatEvaluator()),
            __import__("pathlib").Path("/tmp"), {"generations": 1},
            [1.0], [0], {"meta_confirm_runs": 0},
        ) is True


class _FakeLLM:
    def __init__(self, reply):
        self.reply = reply
        self.prompt = None

    def complete(self, prompt, timeout=None):
        self.prompt = prompt
        return self.reply


class TestLLMProposals:
    def test_parses_code_fenced_dict(self):
        src = ZERO_PATH.read_text(encoding="utf-8")
        fake = _FakeLLM("```python\nPOLICY = {\"plateau_window\": 7, "
                        "\"bias_strength\": 0.6}\n```")
        new, notes = llm_propose_policy(src, {"x": 1}, fake)
        assert new is not None and notes
        from tilegen.evolve.meta_evolver import _policy_values

        values = _policy_values(new)
        assert values["plateau_window"] == 7
        assert values["bias_strength"] == 0.6
        assert "# src/tilegen/evolve/zero.py" in new
        assert static_gate(new) == []

    def test_rejects_garbage_and_unknown_keys(self):
        src = ZERO_PATH.read_text(encoding="utf-8")
        assert llm_propose_policy(src, {}, _FakeLLM("no dict here")) is None
        assert llm_propose_policy(src, {}, _FakeLLM('{"nope": 1}')) is None

    def test_client_failure_returns_none(self):
        class _Boom:
            def complete(self, prompt, timeout=None):
                raise RuntimeError("no network")

        assert llm_propose_policy(
            ZERO_PATH.read_text(encoding="utf-8"), {}, _Boom()) is None

    def test_review_flag_parks_llm_variant(self, tmp_path, monkeypatch):
        import json as _json

        import tilegen.evolve.meta_evolver as me

        kb = FileKnowledgeStore(tmp_path / "kb")
        zero = tmp_path / "zero.py"
        original = _ORIGINAL_ZERO.read_text(encoding="utf-8")
        zero.write_text(original, encoding="utf-8")
        monkeypatch.setattr(me, "ZERO_PATH", zero)
# Make every scored source a clear winner so the LLM variant reaches
        # the promotion stage.
        monkeypatch.setattr(
            me, "_score_source",
            lambda src, task, kb_root, seeds, inner_budget: {
                "seed_scores": [2.0] * len(seeds),
                "median_speedup": 2.0,
            })
        fake = _FakeLLM('{"plateau_window": 9}')
        engine = MetaEvolverEngine(seed=0)
        engine.run_campaign(
            _initial_kernel(), get_target("sm_90a"), _FlatEvaluator(), kb,
            budget={"meta_generations": 1, "meta_candidates": 1,
                    "meta_seeds": 1,
                    "inner_budget": {"generations": 1, "candidates_per_generation": 2},
                    "llm_mutations": True, "require_review": True,
                    "llm_client": fake,
                    "meta_confirm_runs": 0},
        )
        # The parked proposal exists; zero.py was NOT overwritten.
        parked = list((tmp_path / "kb" / "meta").glob("review_pending_*.py"))
        assert len(parked) == 1
        assert zero.read_text(encoding="utf-8") == original
        records = list((tmp_path / "kb" / "meta").glob("campaign_*.json"))
        record = _json.loads(records[0].read_text(encoding="utf-8"))
        assert any(h.get("stage") == "review_required"
                   for h in record["history"])

    def test_llm_variant_promotes_without_review(self, tmp_path, monkeypatch):
        import tilegen.evolve.meta_evolver as me

        kb = FileKnowledgeStore(tmp_path / "kb")
        zero = tmp_path / "zero.py"
        original = _ORIGINAL_ZERO.read_text(encoding="utf-8")
        zero.write_text(original, encoding="utf-8")
        monkeypatch.setattr(me, "ZERO_PATH", zero)
# The incumbent scores 1.0; the LLM variant (plateau_window 9) scores
        # 9.0, so it strictly beats the promotion bar.
        def _fake_score(src, task, kb_root, seeds, inner_budget):
            # _render_policy uses repr(), so the literal is single-quoted.
            value = 9.0 if "'plateau_window': 9" in src else 1.0
            return {"seed_scores": [value] * len(seeds),
                    "median_speedup": value}

        monkeypatch.setattr(me, "_score_source", _fake_score)
        fake = _FakeLLM('{"plateau_window": 9}')
        engine = MetaEvolverEngine(seed=0)
        engine.run_campaign(
            _initial_kernel(), get_target("sm_90a"), _FlatEvaluator(), kb,
            budget={"meta_generations": 1, "meta_candidates": 1,
                    "meta_seeds": 1,
                    "inner_budget": {"generations": 1, "candidates_per_generation": 2},
                    "llm_mutations": True, "require_review": False,
                    "llm_client": fake,
                    "meta_confirm_runs": 0},
        )
        from tilegen.evolve.meta_evolver import _policy_values

        assert _policy_values(zero.read_text(encoding="utf-8"))[
            "plateau_window"] == 9


class TestChampionCacheRoundtrip:
    def test_candidate_roundtrips_through_cache(self, tmp_path):
        import json as _json

        from tilegen.evolve.adapter import candidate_to_dict
        from tilegen.evolve.interface import KernelCandidate
        from tilegen.evolve.meta_evolver import _task_key

        kernel = _initial_kernel()
        target = get_target("sm_90a")
        task = (kernel, target, _FlatEvaluator())
        tk = _task_key(kernel, target)
        cand = KernelCandidate("champ_c", [], kernel, rationale="champion")
        # Write a cache entry carrying a candidate, then read it back.
        meta_dir = tmp_path / "kb" / "meta"
        meta_dir.mkdir(parents=True)
        (meta_dir / "champion.json").write_text(
            _json.dumps({"task_key": tk,
                         "result": {"speedup": 1.2, "engine": "rl_rollout",
                                    "candidate": candidate_to_dict(cand)}}))
        best = champion_baseline(task, tmp_path / "kb",
                                 {"generations": 1}, [0])
        assert best["candidate"] is not None
        assert best["candidate"].candidate_id == "champ_c"
        assert best["candidate"].rationale == "champion"
        assert best["speedup"] == 1.2


class TestLongVision:
    def test_incubation_promotes_on_longer_horizon(self, tmp_path, monkeypatch):
        import json as _json

        import tilegen.evolve.meta_evolver as me

        kb = FileKnowledgeStore(tmp_path / "kb")
        zero = tmp_path / "zero.py"
        original = _ORIGINAL_ZERO.read_text(encoding="utf-8")
        zero.write_text(original, encoding="utf-8")
        monkeypatch.setattr(me, "ZERO_PATH", zero)
        # Short-horizon scoring gives 1.0 (below the bar); the doubled
        # incubation horizon (policy 5 x 2 = 10 generations) scores 2.0.
        def _fake_score(src, task, kb_root, seeds, inner_budget):
            value = (2.0 if int(inner_budget.get("generations", 2)) >= 10
                     else 1.0)
            return {"seed_scores": [value] * len(seeds),
                    "median_speedup": value}

        monkeypatch.setattr(me, "_score_source", _fake_score)
        engine = MetaEvolverEngine(seed=0)
        engine.run_campaign(
            _initial_kernel(), get_target("sm_90a"), _FlatEvaluator(), kb,
            budget={"meta_generations": 1, "meta_candidates": 1,
                    "meta_seeds": 1,
                    "inner_budget": {"generations": 2, "candidates_per_generation": 2},
                    "incubation": 2, "incubation_margin": 0.5,
                    "meta_confirm_runs": 0},
        )
        records = list((tmp_path / "kb" / "meta").glob("campaign_*.json"))
        record = _json.loads(records[0].read_text(encoding="utf-8"))
        stages = [h.get("stage") for h in record["history"]]
        assert "incubating" in stages
        assert "incubation_promoted" in stages
        assert record["promoted"] is True

    def test_lineage_credit_for_big_jump(self, tmp_path, monkeypatch):
        import json as _json

        import tilegen.evolve.meta_evolver as me

        kb = FileKnowledgeStore(tmp_path / "kb")
        zero = tmp_path / "zero.py"
        zero.write_text(_ORIGINAL_ZERO.read_text(encoding="utf-8"),
                        encoding="utf-8")
        monkeypatch.setattr(me, "ZERO_PATH", zero)
        calls = {"n": 0}

        def _fake_score(src, task, kb_root, seeds, inner_budget):
            calls["n"] += 1
            if calls["n"] == 1:          # bootstrap incumbent
                value = 1.0
            elif calls["n"] <= 10:       # gen-0 screens + fulls: modest win
                value = 1.5
            else:                        # gen-1 variant: big win
                value = 2.0
            return {"seed_scores": [value] * len(seeds),
                    "median_speedup": value}

        monkeypatch.setattr(me, "_score_source", _fake_score)
        engine = MetaEvolverEngine(seed=0)
        engine.run_campaign(
            _initial_kernel(), get_target("sm_90a"), _FlatEvaluator(), kb,
            budget={"meta_generations": 2, "meta_candidates": 1,
                    "meta_seeds": 1,
                    "inner_budget": {"generations": 1, "candidates_per_generation": 2},
                    "incubation": 1, "meta_confirm_runs": 0},
        )
        credits_path = tmp_path / "kb" / "meta" / "credits.json"
        assert credits_path.exists()
        credits = _json.loads(credits_path.read_text(encoding="utf-8"))
        assert len(credits) >= 1
        assert credits[0]["ancestor_sha"] != credits[0]["descendant_sha"]
        assert credits[0]["credit"] > 0


class TestMultiTaskSuite:
    def test_aggregate_across_tasks(self):
        import tilegen.evolve.meta_evolver as me

        class _TaskEvaluator:
            def __init__(self, speedup):
                self.speedup = speedup

            def profile_reference(self, sealed_ref_id, target):
                del sealed_ref_id, target
                return {"device_time_us": 100.0}

            def evaluate(self, candidates, target, sealed_ref_id=None):
                del target, sealed_ref_id
                return [EvalResult(c.candidate_id, True, True,
                                   device_time_us=100.0 / self.speedup,
                                   speedup_vs_ref=self.speedup)
                        for c in candidates]

        from tilegen.evolve.kb_manager import FileKnowledgeStore
        from tilegen.target.spec import get_target

        kernel = _initial_kernel()
        target = get_target("sm_90a")
        tasks = [(kernel, target, _TaskEvaluator(2.0)),
                 (kernel, target, _TaskEvaluator(1.0))]
        import tempfile
        from pathlib import Path

        tmp = Path(tempfile.mkdtemp())
        fit = me._score_source(
            _ORIGINAL_ZERO.read_text(encoding="utf-8"), tasks,
            tmp / "work", [0], {"generations": 1,
                                "candidates_per_generation": 2})
        assert fit is not None
        # Median-of-task-medians: the upper middle of [1.0, 2.0].
        assert fit["median_speedup"] == 2.0
        assert fit["seed_scores"] == [2.0, 1.0]

    def test_engine_accepts_tasks_budget(self, tmp_path, monkeypatch):
        import json as _json

        import tilegen.evolve.meta_evolver as me

        kb = FileKnowledgeStore(tmp_path / "kb")
        zero = tmp_path / "zero.py"
        zero.write_text(_ORIGINAL_ZERO.read_text(encoding="utf-8"),
                        encoding="utf-8")
        monkeypatch.setattr(me, "ZERO_PATH", zero)
        kernel = _initial_kernel()
        target = get_target("sm_90a")
        engine = MetaEvolverEngine(seed=0)
        engine.run_campaign(
            kernel, target, _FlatEvaluator(), kb,
            budget={"meta_generations": 1, "meta_candidates": 1,
                    "meta_seeds": 1,
                    "inner_budget": {"generations": 1,
                                     "candidates_per_generation": 2},
                    "meta_confirm_runs": 0,
                    "tasks": [(kernel, target, _FlatEvaluator()),
                              (kernel, target, _FlatEvaluator())]},
        )
        records = list((tmp_path / "kb" / "meta").glob("campaign_*.json"))
        assert records
        record = _json.loads(records[0].read_text(encoding="utf-8"))
        assert record["best_sha"]


class TestExploration:
    def _run(self, tmp_path, monkeypatch, budget):
        import tilegen.evolve.meta_evolver as me

        kb = FileKnowledgeStore(tmp_path / "kb")
        zero = tmp_path / "zero.py"
        zero.write_text(_ORIGINAL_ZERO.read_text(encoding="utf-8"),
                        encoding="utf-8")
        monkeypatch.setattr(me, "ZERO_PATH", zero)

        def _sloped(src, task, kb_root, seeds, inner_budget):
            # A steep plateau slope so the FD probes measure a real
            # sensitivity AND the step escapes the incumbent's fitness
            # basin (the basin-discounted novelty must still act).
            pw = me._policy_values(src)["plateau_window"]
            value = 1.0 + 0.2 * pw
            return {"seed_scores": [value] * len(seeds),
                    "median_speedup": value}

        monkeypatch.setattr(me, "_score_source", _sloped)
        engine = MetaEvolverEngine(seed=0)
        engine.run_campaign(
            _initial_kernel(), get_target("sm_90a"), _FlatEvaluator(), kb,
            budget=budget)
        import json as _json

        records = list((tmp_path / "kb" / "meta").glob("campaign_*.json"))
        record = _json.loads(records[0].read_text(encoding="utf-8"))
        return {h.get("stage") for h in record["history"]}, tmp_path

    def test_novelty_promotion(self, tmp_path, monkeypatch):
        stages, root = self._run(
            tmp_path, monkeypatch,
            {"meta_generations": 1, "meta_candidates": 1, "meta_seeds": 1,
             "inner_budget": {"generations": 1, "candidates_per_generation": 2},
             "champion_speedup": 1.2, "novelty_bonus": 10.0,
             "meta_confirm_runs": 0})
        assert "novelty_promoted" in stages
        archive = (root / "kb" / "meta" / "novelty_archive.json")
        assert archive.exists()

    def test_annealed_promotion_and_control(self, tmp_path, monkeypatch):
        stages, _ = self._run(
            tmp_path, monkeypatch,
            {"meta_generations": 1, "meta_candidates": 1, "meta_seeds": 1,
             "inner_budget": {"generations": 1, "candidates_per_generation": 2},
             "champion_speedup": 1.2, "anneal_accept_prob": 1.0,
             "anneal_margin": 0.5, "meta_confirm_runs": 0})
        assert "annealed_promoted" in stages

    def test_no_exploration_when_disabled(self, tmp_path, monkeypatch):
        stages, _ = self._run(
            tmp_path, monkeypatch,
            {"meta_generations": 1, "meta_candidates": 1, "meta_seeds": 1,
             "inner_budget": {"generations": 1, "candidates_per_generation": 2},
             "champion_speedup": 1.2, "meta_confirm_runs": 0})
        assert "novelty_promoted" not in stages
        assert "annealed_promoted" not in stages


class TestLongVisionEdges:
    def _run(self, tmp_path, monkeypatch, budget, scores):
        import tilegen.evolve.meta_evolver as me

        kb = FileKnowledgeStore(tmp_path / "kb")
        zero = tmp_path / "zero.py"
        zero.write_text(_ORIGINAL_ZERO.read_text(encoding="utf-8"),
                        encoding="utf-8")
        monkeypatch.setattr(me, "ZERO_PATH", zero)
        calls = {"n": 0}

        def _fake(src, task, kb_root, seeds, inner_budget):
            value = scores[calls["n"]] if calls["n"] < len(scores) else scores[-1]
            calls["n"] += 1
            return {"seed_scores": [value] * len(seeds),
                    "median_speedup": value}

        monkeypatch.setattr(me, "_score_source", _fake)
        engine = MetaEvolverEngine(seed=0)
        engine.run_campaign(
            _initial_kernel(), get_target("sm_90a"), _FlatEvaluator(), kb,
            budget=budget)
        import json as _json

        records = list((tmp_path / "kb" / "meta").glob("campaign_*.json"))
        record = _json.loads(records[0].read_text(encoding="utf-8"))
        return {h.get("stage") for h in record["history"]}

    def test_incubation_expiry(self, tmp_path, monkeypatch):
        # All scores tie at the bar: nothing promotes, incubated variants
        # eventually expire.
        stages = self._run(
            tmp_path, monkeypatch,
            {"meta_generations": 1, "meta_candidates": 1, "meta_seeds": 1,
             "inner_budget": {"generations": 1, "candidates_per_generation": 2},
             "champion_speedup": 1.2, "incubation": 1,
             "incubation_margin": 0.5, "meta_confirm_runs": 0},
            scores=[1.0])
        assert "incubating" in stages
        assert "incubation_expired" in stages

    def test_novelty_empty_archive_is_zero(self):
        # The novelty distance to an empty archive is defined as 0.0.
        import tilegen.evolve.meta_evolver as me

        assert me._novelty((("plateau_window", 2),), set()) == 0.0

    def test_anneal_fails_lcb_confirmation(self, tmp_path, monkeypatch):
        # Annealed acceptance proposes, but the LCB confirmation rejects it.
        import tilegen.evolve.meta_evolver as me

        kb = FileKnowledgeStore(tmp_path / "kb")
        zero = tmp_path / "zero.py"
        zero.write_text(_ORIGINAL_ZERO.read_text(encoding="utf-8"),
                        encoding="utf-8")
        monkeypatch.setattr(me, "ZERO_PATH", zero)
        monkeypatch.setattr(
            me, "_score_source",
            lambda src, task, kb_root, seeds, inner_budget: {
                "seed_scores": [1.0] * len(seeds), "median_speedup": 1.0})
        monkeypatch.setattr(me, "_confirm_promotion",
                            lambda *a, **k: False)
        engine = MetaEvolverEngine(seed=0)
        engine.run_campaign(
            _initial_kernel(), get_target("sm_90a"), _FlatEvaluator(), kb,
            budget={"meta_generations": 1, "meta_candidates": 1,
                    "meta_seeds": 1,
                    "inner_budget": {"generations": 1,
                                     "candidates_per_generation": 2},
                    "champion_speedup": 1.2, "anneal_accept_prob": 1.0,
                    "anneal_margin": 0.5, "meta_confirm_runs": 0})
        import json as _json

        records = list((tmp_path / "kb" / "meta").glob("campaign_*.json"))
        record = _json.loads(records[0].read_text(encoding="utf-8"))
        stages = {h.get("stage") for h in record["history"]}
        assert "annealed_promoted" not in stages
        assert record["promoted"] is False

    def test_surrogate_every_generation(self, tmp_path, monkeypatch):
        import tilegen.evolve.meta_evolver as me

        kb = FileKnowledgeStore(tmp_path / "kb")
        zero = tmp_path / "zero.py"
        zero.write_text(_ORIGINAL_ZERO.read_text(encoding="utf-8"),
                        encoding="utf-8")
        monkeypatch.setattr(me, "ZERO_PATH", zero)
        monkeypatch.setattr(
            me, "_score_source",
            lambda src, task, kb_root, seeds, inner_budget: {
                "seed_scores": [1.0] * len(seeds), "median_speedup": 1.0})
        engine = MetaEvolverEngine(seed=0)
        engine.run_campaign(
            _initial_kernel(), get_target("sm_90a"), _FlatEvaluator(), kb,
            budget={"meta_generations": 2, "meta_candidates": 1,
                    "meta_seeds": 1,
                    "inner_budget": {"generations": 1,
                                     "candidates_per_generation": 2},
                    "surrogate": True, "surrogate_every_generation": True,
                    "meta_confirm_runs": 0})
        import json as _json

        records = list((tmp_path / "kb" / "meta").glob("campaign_*.json"))
        record = _json.loads(records[0].read_text(encoding="utf-8"))
        origins = {h.get("origin") for h in record["history"]}
        assert "surrogate" in origins


class TestLedgerSerialization:
    def test_promote_with_candidate_object(self, tmp_path):
        # A real fitness dict carries a KernelCandidate; the ledger write
        # must serialize it (regression: eco2 campaign crashed here).
        import json

        import tilegen.evolve.meta_evolver as me
        from tilegen.evolve.interface import KernelCandidate

        cand = KernelCandidate("c", [], _initial_kernel())
        fitness = {"median_speedup": 1.2, "seed_scores": [1.2],
                   "best_candidate": cand, "telemetry_agg": {}}
        sha = me._promote(_ORIGINAL_ZERO.read_text(encoding="utf-8"),
                          fitness, tmp_path, ["note"])
        ledger = json.loads((tmp_path / "meta" / "ledger.json").read_text(
            encoding="utf-8"))
        assert ledger[0]["sha"] == sha
        assert ledger[0]["fitness"]["best_candidate"]["candidate_id"] == "c"
        # The cross-task policy memory must serialize too.
        sha2 = me._promote(_ORIGINAL_ZERO.read_text(encoding="utf-8"),
                           fitness, tmp_path, ["note"], "task_sig")
        policy_mem = json.loads(
            (tmp_path / "meta" / "policy_task_sig.json")
            .read_text(encoding="utf-8"))
        assert policy_mem["fitness"]["best_candidate"]["candidate_id"] == "c"
        assert sha2 == sha


class TestPortfolio:
    def test_portfolio_niches_persisted(self, tmp_path, monkeypatch):
        import json as _json

        import tilegen.evolve.meta_evolver as me

        kb = FileKnowledgeStore(tmp_path / "kb")
        zero = tmp_path / "zero.py"
        zero.write_text(_ORIGINAL_ZERO.read_text(encoding="utf-8"),
                        encoding="utf-8")
        monkeypatch.setattr(me, "ZERO_PATH", zero)
        calls = {"n": 0}

        def _fake(src, task, kb_root, seeds, inner_budget):
            calls["n"] += 1
            value = 1.0 if calls["n"] == 1 else (1.5 if calls["n"] <= 9 else 2.0)
            return {"seed_scores": [value] * len(seeds),
                    "median_speedup": value}

        monkeypatch.setattr(me, "_score_source", _fake)
        engine = MetaEvolverEngine(seed=0)
        engine.run_campaign(
            _initial_kernel(), get_target("sm_90a"), _FlatEvaluator(), kb,
            budget={"meta_generations": 2, "meta_candidates": 1,
                    "meta_seeds": 1,
                    "inner_budget": {"generations": 1,
                                     "candidates_per_generation": 2},
                    "portfolio": True, "meta_confirm_runs": 0},
        )
        path = tmp_path / "kb" / "meta" / "portfolio.json"
        assert path.exists()
        data = _json.loads(path.read_text(encoding="utf-8"))
        assert set(data) == {"exploit", "explore", "robust"}
        for niche in data.values():
            assert niche["sha"] and niche["median_speedup"] >= 1.0

    def test_portfolio_parent_variants(self, tmp_path, monkeypatch):
        import json as _json

        import tilegen.evolve.meta_evolver as me

        kb = FileKnowledgeStore(tmp_path / "kb")
        zero = tmp_path / "zero.py"
        zero.write_text(_ORIGINAL_ZERO.read_text(encoding="utf-8"),
                        encoding="utf-8")
        monkeypatch.setattr(me, "ZERO_PATH", zero)
        calls = {"n": 0}

        def _fake(src, task, kb_root, seeds, inner_budget):
            calls["n"] += 1
            value = 1.0 if calls["n"] == 1 else (1.5 if calls["n"] <= 9 else 2.0)
            return {"seed_scores": [value] * len(seeds),
                    "median_speedup": value}

        monkeypatch.setattr(me, "_score_source", _fake)
        engine = MetaEvolverEngine(seed=0)
        engine.run_campaign(
            _initial_kernel(), get_target("sm_90a"), _FlatEvaluator(), kb,
            budget={"meta_generations": 2, "meta_candidates": 1,
                    "meta_seeds": 1,
                    "inner_budget": {"generations": 1,
                                     "candidates_per_generation": 2},
                    "portfolio": True, "meta_confirm_runs": 0},
        )
        records = list((tmp_path / "kb" / "meta").glob("campaign_*.json"))
        record = _json.loads(records[0].read_text(encoding="utf-8"))
        origins = {h.get("origin") for h in record["history"]}
        assert "portfolio" in origins


class TestStrategyMemory:
    def _run(self, tmp_path, monkeypatch, budget):
        import tilegen.evolve.meta_evolver as me

        kb = FileKnowledgeStore(tmp_path / "kb")
        zero = tmp_path / "zero.py"
        zero.write_text(_ORIGINAL_ZERO.read_text(encoding="utf-8"),
                        encoding="utf-8")
        monkeypatch.setattr(me, "ZERO_PATH", zero)
        monkeypatch.setattr(
            me, "_score_source",
            lambda src, task, kb_root, seeds, inner_budget: {
                "seed_scores": [1.0] * len(seeds), "median_speedup": 1.0})
        engine = MetaEvolverEngine(seed=0)
        engine.run_campaign(
            _initial_kernel(), get_target("sm_90a"), _FlatEvaluator(), kb,
            budget=budget)
        return tmp_path

    def test_notebook_appends_across_campaigns(self, tmp_path, monkeypatch):
        budget = {"meta_generations": 1, "meta_candidates": 1,
                  "meta_seeds": 1,
                  "inner_budget": {"generations": 1,
                                   "candidates_per_generation": 2},
                  "meta_confirm_runs": 0}
        self._run(tmp_path, monkeypatch, budget)
        self._run(tmp_path, monkeypatch, budget)
        import json as _json

        entries = _json.loads(
            (tmp_path / "kb" / "meta" / "strategy_notebook.json")
            .read_text(encoding="utf-8"))
        assert len(entries) == 2
        assert entries[0]["champion_engine"] is None
        assert "promoted" in entries[0]

    def test_ledger_vectors_replay(self, tmp_path, monkeypatch):
        import json as _json

        import tilegen.evolve.meta_evolver as me

        # A prior campaign left a ledger with a policy vector.
        (tmp_path / "kb" / "meta").mkdir(parents=True)
        (tmp_path / "kb" / "meta" / "ledger.json").write_text(
            _json.dumps([{
                "sha": "abc",
                "policy": {"plateau_window": 4,
                           "variant_mutation_prob": 0.3},
                "fitness": {"median_speedup": 1.7},
                "notes": ["x"], "promoted_at": 0.0,
            }]), encoding="utf-8")
        kb = FileKnowledgeStore(tmp_path / "kb")
        zero = tmp_path / "zero.py"
        zero.write_text(_ORIGINAL_ZERO.read_text(encoding="utf-8"),
                        encoding="utf-8")
        monkeypatch.setattr(me, "ZERO_PATH", zero)
        monkeypatch.setattr(
            me, "_score_source",
            lambda src, task, kb_root, seeds, inner_budget: {
                "seed_scores": [1.0] * len(seeds), "median_speedup": 1.0})
        engine = MetaEvolverEngine(seed=0)
        engine.run_campaign(
            _initial_kernel(), get_target("sm_90a"), _FlatEvaluator(), kb,
            budget={"meta_generations": 1, "meta_candidates": 1,
                    "meta_seeds": 1,
                    "inner_budget": {"generations": 1,
                                     "candidates_per_generation": 2},
                    "replay_ledger": True, "surrogate": True,
                    "meta_confirm_runs": 0})
        # The replayed pair seeded the surrogate planner; the run completes
        # and the ledger remains readable.
        entries = _json.loads(
            (tmp_path / "kb" / "meta" / "ledger.json")
            .read_text(encoding="utf-8"))
        assert any(e.get("policy") for e in entries)

    def test_llm_context_includes_notebook(self, tmp_path, monkeypatch):
        import json as _json

        import tilegen.evolve.meta_evolver as me

        # Seed a notebook from a previous campaign.
        (tmp_path / "kb" / "meta").mkdir(parents=True)
        (tmp_path / "kb" / "meta" / "strategy_notebook.json").write_text(
            _json.dumps([{"lesson": "previous campaign lesson"}]))
        kb = FileKnowledgeStore(tmp_path / "kb")
        zero = tmp_path / "zero.py"
        zero.write_text(_ORIGINAL_ZERO.read_text(encoding="utf-8"),
                        encoding="utf-8")
        monkeypatch.setattr(me, "ZERO_PATH", zero)
        monkeypatch.setattr(
            me, "_score_source",
            lambda src, task, kb_root, seeds, inner_budget: {
                "seed_scores": [1.0] * len(seeds), "median_speedup": 1.0})
        captured = {}

        def _fake_llm(incumbent_source, context, client):
            captured.update(context)
            return None

        monkeypatch.setattr(me, "llm_propose_policy", _fake_llm)
        monkeypatch.setattr(me, "_llm_client", lambda budget: object())
        engine = MetaEvolverEngine(seed=0)
        engine.run_campaign(
            _initial_kernel(), get_target("sm_90a"), _FlatEvaluator(), kb,
            budget={"meta_generations": 1, "meta_candidates": 1,
                    "meta_seeds": 1,
                    "inner_budget": {"generations": 1,
                                     "candidates_per_generation": 2},
                    "llm_mutations": True, "meta_confirm_runs": 0})
        assert captured.get("strategy_notebook") == [
            {"lesson": "previous campaign lesson"}]


class TestEnvironmentShift:
    def _seed_snapshot(self, tmp_path, engine, speedup, median):
        import json as _json

        (tmp_path / "kb" / "meta").mkdir(parents=True, exist_ok=True)
        (tmp_path / "kb" / "meta" / "environment_snapshot.json").write_text(
            _json.dumps({"task_key": "t", "champion_engine": engine,
                         "champion_speedup": speedup,
                         "best_median_speedup": median, "saved_at": 0.0}))

    def _run(self, tmp_path, monkeypatch, champion):
        import json as _json

        import tilegen.evolve.meta_evolver as me

        kb = FileKnowledgeStore(tmp_path / "kb")
        zero = tmp_path / "zero.py"
        zero.write_text(_ORIGINAL_ZERO.read_text(encoding="utf-8"),
                        encoding="utf-8")
        monkeypatch.setattr(me, "ZERO_PATH", zero)
        monkeypatch.setattr(me, "champion_baseline",
                            lambda *a, **k: champion)
        monkeypatch.setattr(
            me, "_score_source",
            lambda src, task, kb_root, seeds, inner_budget: {
                "seed_scores": [1.0] * len(seeds), "median_speedup": 1.0})
        engine = MetaEvolverEngine(seed=0)
        engine.run_campaign(
            _initial_kernel(), get_target("sm_90a"), _FlatEvaluator(), kb,
            budget={"meta_generations": 1, "meta_candidates": 1,
                    "meta_seeds": 1,
                    "inner_budget": {"generations": 1,
                                     "candidates_per_generation": 2},
                    "beat_builtin_engines": True, "meta_confirm_runs": 0})
        records = list((tmp_path / "kb" / "meta").glob("campaign_*.json"))
        record = _json.loads(records[0].read_text(encoding="utf-8"))
        return {h.get("stage") for h in record["history"]}

    def test_engine_change_triggers_shift(self, tmp_path, monkeypatch):
        self._seed_snapshot(tmp_path, "rl_rollout", 1.2, 1.0)
        stages = self._run(
            tmp_path, monkeypatch,
            {"speedup": 1.2, "engine": "evolutionary", "candidate": None})
        assert "env_shift" in stages

    def test_speedup_jump_triggers_shift(self, tmp_path, monkeypatch):
        self._seed_snapshot(tmp_path, "rl_rollout", 1.2, 1.0)
        stages = self._run(
            tmp_path, monkeypatch,
            {"speedup": 1.4, "engine": "rl_rollout", "candidate": None})
        assert "env_shift" in stages

    def test_within_threshold_no_shift(self, tmp_path, monkeypatch):
        self._seed_snapshot(tmp_path, "rl_rollout", 1.2, 1.0)
        stages = self._run(
            tmp_path, monkeypatch,
            {"speedup": 1.25, "engine": "rl_rollout", "candidate": None})
        assert "env_shift" not in stages

    def test_snapshot_written(self, tmp_path, monkeypatch):
        import json as _json

        import tilegen.evolve.meta_evolver as me

        kb = FileKnowledgeStore(tmp_path / "kb")
        zero = tmp_path / "zero.py"
        zero.write_text(_ORIGINAL_ZERO.read_text(encoding="utf-8"),
                        encoding="utf-8")
        monkeypatch.setattr(me, "ZERO_PATH", zero)
        monkeypatch.setattr(
            me, "_score_source",
            lambda src, task, kb_root, seeds, inner_budget: {
                "seed_scores": [1.0] * len(seeds), "median_speedup": 1.0})
        engine = MetaEvolverEngine(seed=0)
        engine.run_campaign(
            _initial_kernel(), get_target("sm_90a"), _FlatEvaluator(), kb,
            budget={"meta_generations": 1, "meta_candidates": 1,
                    "meta_seeds": 1,
                    "inner_budget": {"generations": 1,
                                     "candidates_per_generation": 2},
                    "meta_confirm_runs": 0})
        snap = _json.loads(
            (tmp_path / "kb" / "meta" / "environment_snapshot.json")
            .read_text(encoding="utf-8"))
        assert "champion_speedup" in snap
        assert snap["best_median_speedup"] == 1.0


class TestAfterActionReflection:
    class _FakeClient:
        def __init__(self, reply):
            self.reply = reply

        def complete(self, user, timeout=None):
            del user, timeout
            return self.reply

    def _run(self, tmp_path, monkeypatch, reply, budget_extra=None):
        import json as _json

        import tilegen.evolve.meta_evolver as me

        kb = FileKnowledgeStore(tmp_path / "kb")
        zero = tmp_path / "zero.py"
        zero.write_text(_ORIGINAL_ZERO.read_text(encoding="utf-8"),
                        encoding="utf-8")
        monkeypatch.setattr(me, "ZERO_PATH", zero)
        monkeypatch.setattr(
            me, "_score_source",
            lambda src, task, kb_root, seeds, inner_budget: {
                "seed_scores": [1.0] * len(seeds), "median_speedup": 1.0})
        monkeypatch.setattr(me, "_llm_client",
                            lambda budget: self._FakeClient(reply))
        engine = MetaEvolverEngine(seed=0)
        budget = {"meta_generations": 1, "meta_candidates": 1,
                  "meta_seeds": 1,
                  "inner_budget": {"generations": 1,
                                   "candidates_per_generation": 2},
                  "llm_reflect": True, "meta_confirm_runs": 0}
        budget.update(budget_extra or {})
        engine.run_campaign(
            _initial_kernel(), get_target("sm_90a"), _FlatEvaluator(), kb,
            budget=budget)
        return _json

    def test_lesson_recorded_and_refinement_parked(self, tmp_path, monkeypatch):
        _json = self._run(
            tmp_path, monkeypatch,
            '{"lesson": "prefer larger plateau windows", '
            '"policy": {"plateau_window": 4}}')
        entries = _json.loads(
            (tmp_path / "kb" / "meta" / "strategy_notebook.json")
            .read_text(encoding="utf-8"))
        assert entries[0]["lesson"] == "prefer larger plateau windows"
        assert entries[0]["source"] == "llm"
        assert entries[0]["reflection_parked_sha"]
        parked = list((tmp_path / "kb" / "meta").glob(
            "review_pending_*.py"))
        assert parked
        assert "plateau_window" in parked[0].read_text(encoding="utf-8")

    def test_garbage_reply_degrades(self, tmp_path, monkeypatch):
        _json = self._run(tmp_path, monkeypatch, "not a json dict at all")
        entries = _json.loads(
            (tmp_path / "kb" / "meta" / "strategy_notebook.json")
            .read_text(encoding="utf-8"))
        assert entries[0].get("lesson") is None
        assert not list((tmp_path / "kb" / "meta").glob("review_pending_*.py"))

    def test_unknown_policy_keys_filtered(self, tmp_path, monkeypatch):
        _json = self._run(
            tmp_path, monkeypatch,
            '{"lesson": "ok", "policy": {"plateau_window": 3, "evil": 1}}')
        entries = _json.loads(
            (tmp_path / "kb" / "meta" / "strategy_notebook.json")
            .read_text(encoding="utf-8"))
        parked = list((tmp_path / "kb" / "meta").glob(
            "review_pending_*.py"))
        assert parked
        text = parked[0].read_text(encoding="utf-8")
        assert "evil" not in text
        assert entries[0]["source"] == "llm"


class TestMetaKnobProposals:
    def _run(self, tmp_path, monkeypatch, reply):
        import json as _json

        import tilegen.evolve.meta_evolver as me

        kb = FileKnowledgeStore(tmp_path / "kb")
        zero = tmp_path / "zero.py"
        zero.write_text(_ORIGINAL_ZERO.read_text(encoding="utf-8"),
                        encoding="utf-8")
        monkeypatch.setattr(me, "ZERO_PATH", zero)
        monkeypatch.setattr(
            me, "_score_source",
            lambda src, task, kb_root, seeds, inner_budget: {
                "seed_scores": [1.0] * len(seeds), "median_speedup": 1.0})

        class _Client:
            def complete(self, user, timeout=None):
                del user, timeout
                return reply

        monkeypatch.setattr(me, "_llm_client", lambda budget: _Client())
        engine = MetaEvolverEngine(seed=0)
        engine.run_campaign(
            _initial_kernel(), get_target("sm_90a"), _FlatEvaluator(), kb,
            budget={"meta_generations": 1, "meta_candidates": 1,
                    "meta_seeds": 1,
                    "inner_budget": {"generations": 1,
                                     "candidates_per_generation": 2},
                    "llm_reflect": True, "meta_confirm_runs": 0})
        return _json

    def test_proposals_parked_and_clamped(self, tmp_path, monkeypatch):
        _json = self._run(
            tmp_path, monkeypatch,
            '{"lesson": "tune", "meta_knobs": {'
            '"value_gamma": "0.8", "novelty_bonus": 99, "evil_knob": 1, '
            '"incubation": "4"}}')
        proposals = _json.loads(
            (tmp_path / "kb" / "meta" / "knob_proposals.json")
            .read_text(encoding="utf-8"))[-1]["proposals"]
        assert proposals["value_gamma"] == 0.8
        assert proposals["novelty_bonus"] == 10.0  # clamped to the schema max
        assert proposals["incubation"] == 4
        assert "evil_knob" not in proposals

    def test_no_knobs_no_file(self, tmp_path, monkeypatch):
        self._run(tmp_path, monkeypatch,
                  '{"lesson": "just a lesson"}')
        assert not (tmp_path / "kb" / "meta" / "knob_proposals.json").exists()

    def test_reader_returns_pending(self, tmp_path, monkeypatch):
        import tilegen.evolve.meta_evolver as me

        self._run(tmp_path, monkeypatch,
                  '{"lesson": "tune", "meta_knobs": {"value_gamma": 0.5}}')
        pending = me._pending_knob_proposals(tmp_path / "kb")
        assert len(pending) == 1
        assert pending[0]["proposals"]["value_gamma"] == 0.5


class TestPortfolioCuration:
    def _run(self, tmp_path, monkeypatch, reply):
        import json as _json

        import tilegen.evolve.meta_evolver as me

        kb = FileKnowledgeStore(tmp_path / "kb")
        zero = tmp_path / "zero.py"
        zero.write_text(_ORIGINAL_ZERO.read_text(encoding="utf-8"),
                        encoding="utf-8")
        monkeypatch.setattr(me, "ZERO_PATH", zero)
        monkeypatch.setattr(
            me, "_score_source",
            lambda src, task, kb_root, seeds, inner_budget: {
                "seed_scores": [1.0] * len(seeds), "median_speedup": 1.0})

        class _Client:
            def complete(self, user, timeout=None):
                del user, timeout
                return reply

        monkeypatch.setattr(me, "_llm_client", lambda budget: _Client())
        engine = MetaEvolverEngine(seed=0)
        engine.run_campaign(
            _initial_kernel(), get_target("sm_90a"), _FlatEvaluator(), kb,
            budget={"meta_generations": 1, "meta_candidates": 1,
                    "meta_seeds": 1,
                    "inner_budget": {"generations": 1,
                                     "candidates_per_generation": 2},
                    "llm_reflect": True, "meta_confirm_runs": 0})
        return _json

    def test_curation_parked_and_filtered(self, tmp_path, monkeypatch):
        _json = self._run(
            tmp_path, monkeypatch,
            '{"lesson": "curate", "portfolio": {'
            '"prune": ["explore", "bogus"], '
            '"reparent": {"robust": "exploit", "exploit": "exploit", '
            '"x": "y"}}}')
        entries = _json.loads(
            (tmp_path / "kb" / "meta" / "portfolio_curation.json")
            .read_text(encoding="utf-8"))
        curation = entries[0]["curation"]
        assert curation["prune"] == ["explore"]
        assert curation["reparent"] == {"robust": "exploit"}

    def test_no_curation_no_file(self, tmp_path, monkeypatch):
        self._run(tmp_path, monkeypatch,
                  '{"lesson": "nothing to curate"}')
        assert not (tmp_path / "kb" / "meta" /
                    "portfolio_curation.json").exists()


class TestPersistenceRobustness:
    def test_corrupt_notebook_and_snapshot_fall_back(self, tmp_path):
        import json

        import tilegen.evolve.meta_evolver as me

        meta = tmp_path / "meta"
        meta.mkdir()
        (meta / "strategy_notebook.json").write_text("{corrupt", encoding="utf-8")
        (meta / "environment_snapshot.json").write_text("[]", encoding="utf-8")
        (meta / "ledger.json").write_text("not json", encoding="utf-8")
        assert me._load_notebook(tmp_path) == []
        assert me._load_snapshot(tmp_path) == {}
        assert me._ledger_vectors(tmp_path) == []

    def test_corrupt_parking_files_append_cleanly(self, tmp_path):
        import json

        import tilegen.evolve.meta_evolver as me

        meta = tmp_path / "meta"
        meta.mkdir()
        (meta / "knob_proposals.json").write_text("{bad", encoding="utf-8")
        (meta / "portfolio_curation.json").write_text("42", encoding="utf-8")
        me._park_knob_proposals(tmp_path, {"value_gamma": 0.5},
                                {"campaign_ts": 1.0, "task_key": "t"})
        me._park_curation(tmp_path, {"prune": ["explore"]},
                          {"campaign_ts": 1.0, "task_key": "t"})
        knobs = json.loads((meta / "knob_proposals.json").read_text(
            encoding="utf-8"))
        curation = json.loads((meta / "portfolio_curation.json").read_text(
            encoding="utf-8"))
        assert knobs == [{"proposals": {"value_gamma": 0.5},
                          "campaign_ts": 1.0, "task_key": "t",
                          "parked_at": knobs[0]["parked_at"]}]
        assert curation[0]["curation"] == {"prune": ["explore"]}

    def test_reflection_client_exception_degrades(self, tmp_path, monkeypatch):
        import json

        import tilegen.evolve.meta_evolver as me

        kb = FileKnowledgeStore(tmp_path / "kb")
        zero = tmp_path / "zero.py"
        zero.write_text(_ORIGINAL_ZERO.read_text(encoding="utf-8"),
                        encoding="utf-8")
        monkeypatch.setattr(me, "ZERO_PATH", zero)
        monkeypatch.setattr(
            me, "_score_source",
            lambda src, task, kb_root, seeds, inner_budget: {
                "seed_scores": [1.0] * len(seeds), "median_speedup": 1.0})

        class _BoomClient:
            def complete(self, user, timeout=None):
                del user, timeout
                raise RuntimeError("provider down")

        monkeypatch.setattr(me, "_llm_client", lambda budget: _BoomClient())
        engine = MetaEvolverEngine(seed=0)
        engine.run_campaign(
            _initial_kernel(), get_target("sm_90a"), _FlatEvaluator(), kb,
            budget={"meta_generations": 1, "meta_candidates": 1,
                    "meta_seeds": 1,
                    "inner_budget": {"generations": 1,
                                     "candidates_per_generation": 2},
                    "llm_reflect": True, "meta_confirm_runs": 0})
        entries = json.loads(
            (tmp_path / "kb" / "meta" / "strategy_notebook.json")
            .read_text(encoding="utf-8"))
        assert entries[0].get("lesson") is None
        assert entries[0].get("source") is None


class TestChampionBaselineCache:
    def test_cache_hit_skips_engines(self, tmp_path, monkeypatch):
        import tilegen.evolve.meta_evolver as me
        from tilegen.evolve.interface import EvalResult, KernelCandidate

        kb = FileKnowledgeStore(tmp_path / "kb")
        kernel = _initial_kernel()
        target = get_target("sm_90a")
        calls = {"n": 0}

        class _FakeEngine:
            def __init__(self, seed=None):
                self.seed = seed

            def run_campaign(self, kernel, target, evaluator, kb,
                             sealed_ref_id=None, inner_budget=None):
                calls["n"] += 1
                return KernelCandidate("champ", [], kernel)

        class _Ev:
            def evaluate(self, candidates, target, sealed_ref_id=None):
                return [EvalResult(c.candidate_id, True, True,
                                   device_time_us=100.0,
                                   speedup_vs_ref=1.5)
                        for c in candidates]

            def profile_reference(self, sealed_ref_id, target):
                return {"device_time_us": 100.0}

        import tilegen.evolve.strategies as strategies_mod

        monkeypatch.setattr(strategies_mod, "ENGINES",
                            {"evolutionary": _FakeEngine})
        monkeypatch.setattr(me, "BUILTIN_ENGINES", ["evolutionary"])
        first = me.champion_baseline((kernel, target, _Ev()), tmp_path / "kb",
                                     {}, [0])
        second = me.champion_baseline((kernel, target, _Ev()), tmp_path / "kb",
                                      {}, [0])
        assert first["speedup"] == 1.5
        assert first["engine"] == "evolutionary"
        assert second["speedup"] == 1.5
        assert calls["n"] == 1  # the cached champion skipped the engines
        # recompute bypasses the cache
        third = me.champion_baseline((kernel, target, _Ev()), tmp_path / "kb",
                                     {}, [0], recompute=True)
        assert calls["n"] == 2


class TestJsonishParsing:
    def test_parse_tolerates_json_booleans(self):
        import tilegen.evolve.meta_evolver as me

        out = me._parse_jsonish(
            '{"lesson": "ok", "policy": {"warm_start": false}, '
            '"meta_knobs": {"portfolio": true}}')
        assert out["policy"] == {"warm_start": False}
        assert out["meta_knobs"] == {"portfolio": True}

    def test_reflection_accepts_boolean_reply(self, tmp_path, monkeypatch):
        import json as _json

        import tilegen.evolve.meta_evolver as me

        kb = FileKnowledgeStore(tmp_path / "kb")
        zero = tmp_path / "zero.py"
        zero.write_text(_ORIGINAL_ZERO.read_text(encoding="utf-8"),
                        encoding="utf-8")
        monkeypatch.setattr(me, "ZERO_PATH", zero)
        monkeypatch.setattr(
            me, "_score_source",
            lambda src, task, kb_root, seeds, inner_budget: {
                "seed_scores": [1.0] * len(seeds), "median_speedup": 1.0})

        class _Client:
            def complete(self, user, timeout=None):
                del user, timeout
                return ('{"lesson": "tune", "meta_knobs": '
                        '{"portfolio": true}}')

        monkeypatch.setattr(me, "_llm_client", lambda budget: _Client())
        engine = MetaEvolverEngine(seed=0)
        engine.run_campaign(
            _initial_kernel(), get_target("sm_90a"), _FlatEvaluator(), kb,
            budget={"meta_generations": 1, "meta_candidates": 1,
                    "meta_seeds": 1,
                    "inner_budget": {"generations": 1,
                                     "candidates_per_generation": 2},
                    "llm_reflect": True, "meta_confirm_runs": 0})
        entries = _json.loads(
            (tmp_path / "kb" / "meta" / "strategy_notebook.json")
            .read_text(encoding="utf-8"))
        assert entries[0]["lesson"] == "tune"
        assert entries[0]["knob_proposals"] == ["portfolio"]


class TestMemoryReloadAndTabu:
    def _run(self, tmp_path, monkeypatch, budget):
        import tilegen.evolve.meta_evolver as me

        kb = FileKnowledgeStore(tmp_path / "kb")
        zero = tmp_path / "zero.py"
        zero.write_text(_ORIGINAL_ZERO.read_text(encoding="utf-8"),
                        encoding="utf-8")
        monkeypatch.setattr(me, "ZERO_PATH", zero)
        calls = {"n": 0}

        def _fake(src, task, kb_root, seeds, inner_budget):
            calls["n"] += 1
            value = 1.0 if calls["n"] == 1 else (1.5 if calls["n"] <= 10 else 2.0)
            return {"seed_scores": [value] * len(seeds),
                    "median_speedup": value}

        monkeypatch.setattr(me, "_score_source", _fake)
        engine = MetaEvolverEngine(seed=0)
        engine.run_campaign(
            _initial_kernel(), get_target("sm_90a"), _FlatEvaluator(), kb,
            budget=budget)
        return tmp_path

    def test_portfolio_reload_seeds_next_campaign(self, tmp_path, monkeypatch):
        import json as _json

        budget = {"meta_generations": 2, "meta_candidates": 1,
                  "meta_seeds": 1,
                  "inner_budget": {"generations": 1,
                                   "candidates_per_generation": 2},
                  "portfolio": True, "meta_confirm_runs": 0}
        self._run(tmp_path, monkeypatch, budget)
        self._run(tmp_path, monkeypatch, budget)
        records = sorted((tmp_path / "kb" / "meta").glob("campaign_*.json"))
        second = _json.loads(records[1].read_text(encoding="utf-8"))
        origins = {h.get("origin") for h in second["history"]}
        # The second campaign's gen-1 parents must come from the reloaded
        # portfolio niches.
        assert "portfolio" in origins

    def test_tabu_skips_exhausted_variants(self, tmp_path, monkeypatch):
        import tilegen.evolve.meta_evolver as me

        # Flat landscape with a champion bar: every variant loses and is
        # tabu'd; the next campaign must screen fewer variants.
        calls = {"n": 0}

        def _fake(src, task, kb_root, seeds, inner_budget):
            calls["n"] += 1
            return {"seed_scores": [1.0] * len(seeds),
                    "median_speedup": 1.0}

        kb = FileKnowledgeStore(tmp_path / "kb")
        zero = tmp_path / "zero.py"
        zero.write_text(_ORIGINAL_ZERO.read_text(encoding="utf-8"),
                        encoding="utf-8")
        monkeypatch.setattr(me, "ZERO_PATH", zero)
        monkeypatch.setattr(me, "_score_source", _fake)
        engine = MetaEvolverEngine(seed=0)
        budget = {"meta_generations": 2, "meta_candidates": 2,
                  "meta_seeds": 1,
                  "inner_budget": {"generations": 1,
                                   "candidates_per_generation": 2},
                  "champion_speedup": 1.5, "tabu_campaigns": 2,
                  "meta_confirm_runs": 0}
        engine.run_campaign(
            _initial_kernel(), get_target("sm_90a"), _FlatEvaluator(), kb,
            budget=dict(budget))
        first_calls = calls["n"]
        calls["n"] = 0
        engine.run_campaign(
            _initial_kernel(), get_target("sm_90a"), _FlatEvaluator(), kb,
            budget=dict(budget))
        assert calls["n"] < first_calls  # tabu'd variants were skipped

    def test_tabu_entries_expire(self, tmp_path, monkeypatch):
        import json as _json

        import tilegen.evolve.meta_evolver as me

        # Flat landscape: every variant loses, so the tabu list fills.
        kb = FileKnowledgeStore(tmp_path / "kb")
        zero = tmp_path / "zero.py"
        zero.write_text(_ORIGINAL_ZERO.read_text(encoding="utf-8"),
                        encoding="utf-8")
        monkeypatch.setattr(me, "ZERO_PATH", zero)
        monkeypatch.setattr(
            me, "_score_source",
            lambda src, task, kb_root, seeds, inner_budget: {
                "seed_scores": [1.0] * len(seeds), "median_speedup": 1.0})
        engine = MetaEvolverEngine(seed=0)
        budget = {"meta_generations": 2, "meta_candidates": 1,
                  "meta_seeds": 1,
                  "inner_budget": {"generations": 1,
                                   "candidates_per_generation": 2},
                  "champion_speedup": 1.5,
                  "tabu_campaigns": 2, "meta_confirm_runs": 0}

        def _run():
            engine.run_campaign(
                _initial_kernel(), get_target("sm_90a"), _FlatEvaluator(),
                kb, budget=dict(budget))

        _run()
        tabu = (tmp_path / "kb" / "meta" / "tabu.json")
        assert tabu.exists()
        first = len(_json.loads(tabu.read_text(encoding="utf-8")))
        assert first >= 1
        _run()
        _run()
        final = _json.loads(tabu.read_text(encoding="utf-8"))
        # Old entries expired after two campaigns; only recent ones remain.
        assert len(final) < first or all(
            e["remaining"] <= 2 for e in final)
        self._run(tmp_path, monkeypatch, budget)
        tabu = (tmp_path / "kb" / "meta" / "tabu.json")
        assert tabu.exists()
        first = len(_json.loads(tabu.read_text(encoding="utf-8")))
        assert first >= 1
        self._run(tmp_path, monkeypatch, budget)
        self._run(tmp_path, monkeypatch, budget)
        final = _json.loads(tabu.read_text(encoding="utf-8"))
        # Old entries expired after two campaigns; only recent ones remain.
        assert len(final) < first or all(
            e["remaining"] <= 2 for e in final)


class TestCreditsRevival:
    def test_stagnation_revives_credited_ancestor(self, tmp_path, monkeypatch):
        import json as _json

        import tilegen.evolve.meta_evolver as me

        kb = FileKnowledgeStore(tmp_path / "kb")
        meta = tmp_path / "kb" / "meta"
        meta.mkdir(parents=True)
        # A credited ancestor whose archived policy has plateau_window 9.
        import hashlib

        revived_src = me._set_policy(
            _ORIGINAL_ZERO.read_text(encoding="utf-8"),
            {"plateau_window": 9})
        sha = hashlib.sha256(revived_src.encode("utf-8")).hexdigest()[:12]
        (meta / f"zero_{sha}.py").write_text(revived_src, encoding="utf-8")
        (meta / "credits.json").write_text(_json.dumps([
            {"ancestor_sha": sha, "descendant_sha": "x", "credit": 1.0}]))
        zero = tmp_path / "zero.py"
        zero.write_text(_ORIGINAL_ZERO.read_text(encoding="utf-8"),
                        encoding="utf-8")
        monkeypatch.setattr(me, "ZERO_PATH", zero)
        # Flat landscape except the revived policy (plateau 9) scores 2.0.
        monkeypatch.setattr(
            me, "_score_source",
            lambda src, task, kb_root, seeds, inner_budget: {
                "seed_scores": [1.0] * len(seeds),
                "median_speedup": (
                    2.0 if me._policy_values(src)["plateau_window"] >= 9
                    else 1.0)})
        engine = MetaEvolverEngine(seed=0)
        engine.run_campaign(
            _initial_kernel(), get_target("sm_90a"), _FlatEvaluator(), kb,
            budget={"meta_generations": 1, "meta_candidates": 1,
                    "meta_seeds": 1,
                    "inner_budget": {"generations": 1,
                                     "candidates_per_generation": 2},
                    "champion_speedup": 1.5, "incubation": 1,
                    "incubation_margin": 0.05,
                    "credits_revive": True, "meta_confirm_runs": 0})
        records = list((tmp_path / "kb" / "meta").glob("campaign_*.json"))
        record = _json.loads(records[0].read_text(encoding="utf-8"))
        stages = {h.get("stage") for h in record["history"]}
        assert "credits_revived" in stages
        assert "incubation_promoted" in stages
        ledger = _json.loads((meta / "ledger.json").read_text(
            encoding="utf-8"))
        assert any(e["policy"]["plateau_window"] >= 9 for e in ledger)


class TestKnobApplication:
    def test_applies_newest_unapplied_proposal(self, tmp_path, monkeypatch):
        import json as _json

        import tilegen.evolve.meta_evolver as me

        kb = FileKnowledgeStore(tmp_path / "kb")
        meta = tmp_path / "kb" / "meta"
        meta.mkdir(parents=True)
        (meta / "knob_proposals.json").write_text(_json.dumps([
            {"proposals": {"value_gamma": 0.4}, "parked_at": 1.0},
            {"proposals": {"value_gamma": 0.6, "evil": 1}, "parked_at": 2.0},
        ]))
        zero = tmp_path / "zero.py"
        zero.write_text(_ORIGINAL_ZERO.read_text(encoding="utf-8"),
                        encoding="utf-8")
        monkeypatch.setattr(me, "ZERO_PATH", zero)
        monkeypatch.setattr(
            me, "_score_source",
            lambda src, task, kb_root, seeds, inner_budget: {
                "seed_scores": [1.0] * len(seeds), "median_speedup": 1.0})
        engine = MetaEvolverEngine(seed=0)
        engine.run_campaign(
            _initial_kernel(), get_target("sm_90a"), _FlatEvaluator(), kb,
            budget={"meta_generations": 1, "meta_candidates": 1,
                    "meta_seeds": 1,
                    "inner_budget": {"generations": 1,
                                     "candidates_per_generation": 2},
                    "value_gamma": 0.7,  # campaign wins over the parked 0.6
                    "apply_knob_proposals": True, "meta_confirm_runs": 0})
        records = list((tmp_path / "kb" / "meta").glob("campaign_*.json"))
        record = _json.loads(records[0].read_text(encoding="utf-8"))
        stages = {h.get("stage") for h in record["history"]}
        assert "knobs_applied" in stages
        pending = _json.loads((meta / "knob_proposals.json").read_text(
            encoding="utf-8"))
        assert pending[1].get("applied_at")
        assert not pending[0].get("applied_at")  # only the newest consumed

    def test_no_application_without_flag(self, tmp_path, monkeypatch):
        import json as _json

        import tilegen.evolve.meta_evolver as me

        kb = FileKnowledgeStore(tmp_path / "kb")
        meta = tmp_path / "kb" / "meta"
        meta.mkdir(parents=True)
        (meta / "knob_proposals.json").write_text(_json.dumps([
            {"proposals": {"value_gamma": 0.6}, "parked_at": 2.0}]))
        zero = tmp_path / "zero.py"
        zero.write_text(_ORIGINAL_ZERO.read_text(encoding="utf-8"),
                        encoding="utf-8")
        monkeypatch.setattr(me, "ZERO_PATH", zero)
        monkeypatch.setattr(
            me, "_score_source",
            lambda src, task, kb_root, seeds, inner_budget: {
                "seed_scores": [1.0] * len(seeds), "median_speedup": 1.0})
        engine = MetaEvolverEngine(seed=0)
        engine.run_campaign(
            _initial_kernel(), get_target("sm_90a"), _FlatEvaluator(), kb,
            budget={"meta_generations": 1, "meta_candidates": 1,
                    "meta_seeds": 1,
                    "inner_budget": {"generations": 1,
                                     "candidates_per_generation": 2},
                    "meta_confirm_runs": 0})
        records = list((tmp_path / "kb" / "meta").glob("campaign_*.json"))
        record = _json.loads(records[0].read_text(encoding="utf-8"))
        stages = {h.get("stage") for h in record["history"]}
        assert "knobs_applied" not in stages
        pending = _json.loads((meta / "knob_proposals.json").read_text(
            encoding="utf-8"))
        assert not pending[0].get("applied_at")


class TestScoringBudget:
    def test_honor_policy_scales_effort(self):
        import tilegen.evolve.meta_evolver as me

        src = _ORIGINAL_ZERO.read_text(encoding="utf-8")
        cheap = me._scoring_budget(src, {"generations": 1,
                                         "candidates_per_generation": 2},
                                   False)
        assert cheap == {"generations": 1, "candidates_per_generation": 2}
        honored = me._scoring_budget(src, {"generations": 1,
                                           "candidates_per_generation": 2,
                                           "other": 3}, True)
        assert honored["generations"] == 5  # the policy default
        assert honored["candidates_per_generation"] == 8
        assert honored["other"] == 3
        scaled = me._scoring_budget(src, {"generations": 1}, True, 2.0)
        assert scaled["generations"] == 10


class TestConfirmationThrottling:
    def _run(self, tmp_path, monkeypatch, budget, score):
        import json as _json

        import tilegen.evolve.meta_evolver as me

        kb = FileKnowledgeStore(tmp_path / "kb")
        zero = tmp_path / "zero.py"
        zero.write_text(_ORIGINAL_ZERO.read_text(encoding="utf-8"),
                        encoding="utf-8")
        monkeypatch.setattr(me, "ZERO_PATH", zero)
        calls = {"n": 0}

        def _fake(src, task, kb_root, seeds, inner_budget):
            calls["n"] += 1
            value = 1.0 if calls["n"] == 1 else score  # cheap bootstrap
            return {"seed_scores": [value] * len(seeds),
                    "median_speedup": value}

        monkeypatch.setattr(me, "_score_source", _fake)
        confirm_calls = {"n": 0}

        def _confirm(*a, **k):
            confirm_calls["n"] += 1
            return True

        monkeypatch.setattr(me, "_confirm_promotion", _confirm)
        engine = MetaEvolverEngine(seed=0)
        engine.run_campaign(
            _initial_kernel(), get_target("sm_90a"), _FlatEvaluator(), kb,
            budget=budget)
        records = list((tmp_path / "kb" / "meta").glob("campaign_*.json"))
        record = _json.loads(records[0].read_text(encoding="utf-8"))
        return ({h.get("stage") for h in record["history"]},
                confirm_calls["n"])

    def test_clear_win_skips_confirmation(self, tmp_path, monkeypatch):
        stages, n = self._run(
            tmp_path, monkeypatch,
            {"meta_generations": 1, "meta_candidates": 1, "meta_seeds": 1,
             "inner_budget": {"generations": 1,
                              "candidates_per_generation": 2},
             "champion_speedup": 1.0, "confirm_margin": 0.2,
             "meta_confirm_runs": 0},
            score=2.0)
        assert "confirm_skipped" in stages
        assert n == 0  # no confirmation was paid

    def test_borderline_win_confirms(self, tmp_path, monkeypatch):
        stages, n = self._run(
            tmp_path, monkeypatch,
            {"meta_generations": 1, "meta_candidates": 1, "meta_seeds": 1,
             "inner_budget": {"generations": 1,
                              "candidates_per_generation": 2},
             "champion_speedup": 1.0, "confirm_margin": 0.5,
             "meta_confirm_runs": 0},
            score=1.05)
        assert "confirm_skipped" not in stages
        assert n >= 1

    def test_default_margin_always_confirms(self, tmp_path, monkeypatch):
        stages, n = self._run(
            tmp_path, monkeypatch,
            {"meta_generations": 1, "meta_candidates": 1, "meta_seeds": 1,
             "inner_budget": {"generations": 1,
                              "candidates_per_generation": 2},
             "champion_speedup": 1.0, "meta_confirm_runs": 0},
            score=2.0)
        assert "confirm_skipped" not in stages
        assert n >= 1


class TestVictoryControls:
    def _run(self, tmp_path, monkeypatch, budget, scores):
        import json as _json

        import tilegen.evolve.meta_evolver as me

        kb = FileKnowledgeStore(tmp_path / "kb")
        zero = tmp_path / "zero.py"
        zero.write_text(_ORIGINAL_ZERO.read_text(encoding="utf-8"),
                        encoding="utf-8")
        monkeypatch.setattr(me, "ZERO_PATH", zero)
        calls = {"n": 0}

        def _fake(src, task, kb_root, seeds, inner_budget):
            calls["n"] += 1
            value = scores[calls["n"] - 1] if calls["n"] <= len(scores) \
                else scores[-1]
            return {"seed_scores": [value] * len(seeds),
                    "median_speedup": value}

        monkeypatch.setattr(me, "_score_source", _fake)
        engine = MetaEvolverEngine(seed=0)
        engine.run_campaign(
            _initial_kernel(), get_target("sm_90a"), _FlatEvaluator(), kb,
            budget=budget)
        records = list((tmp_path / "kb" / "meta").glob("campaign_*.json"))
        record = _json.loads(records[0].read_text(encoding="utf-8"))
        ledger = _json.loads(
            (tmp_path / "kb" / "meta" / "ledger.json").read_text(
                encoding="utf-8"))
        return record, ledger

    def test_margin_defers_victory(self, tmp_path, monkeypatch):
        record, _ = self._run(
            tmp_path, monkeypatch,
            {"meta_generations": 2, "meta_candidates": 1, "meta_seeds": 1,
             "inner_budget": {"generations": 1,
                              "candidates_per_generation": 2},
             "champion_speedup": 1.5, "victory_margin": 0.1,
             "meta_confirm_runs": 0},
            scores=[1.0, 1.6])
        assert record["victory"] is False  # 1.6 < 1.5 * 1.1

    def test_continue_past_victory_keeps_better_later_policy(
            self, tmp_path, monkeypatch):
        scores = [1.0] + [2.0] * 9 + [2.5] * 10
        record, ledger = self._run(
            tmp_path, monkeypatch,
            {"meta_generations": 2, "meta_candidates": 1, "meta_seeds": 1,
             "inner_budget": {"generations": 1,
                              "candidates_per_generation": 2},
             "champion_speedup": 1.5, "continue_past_victory": True,
             "meta_confirm_runs": 0},
            scores=scores)
        assert record["victory"] is True
        assert max(e["fitness"]["median_speedup"] for e in ledger) >= 2.5

    def test_default_stops_at_first_victory(self, tmp_path, monkeypatch):
        scores = [1.0] + [2.0] * 9 + [2.5] * 10
        record, ledger = self._run(
            tmp_path, monkeypatch,
            {"meta_generations": 2, "meta_candidates": 1, "meta_seeds": 1,
             "inner_budget": {"generations": 1,
                              "candidates_per_generation": 2},
             "champion_speedup": 1.5, "meta_confirm_runs": 0},
            scores=scores)
        assert record["victory"] is True
        assert max(e["fitness"]["median_speedup"] for e in ledger) < 2.5


class TestQualifierRanking:
    def test_score_beats_bigger_novelty_bonus(self):
        import tilegen.evolve.meta_evolver as me

        qualifiers = [
            {"kind": "novelty", "effective": 9.0, "src": "n"},
            {"kind": "score", "effective": 1.8, "src": "s"},
            {"kind": "anneal", "effective": 9.0, "src": "a"},
        ]
        ranked = me._rank_qualifiers(qualifiers)
        assert ranked[0]["src"] == "s"
        assert ranked[1]["kind"] == "novelty"
        assert ranked[2]["kind"] == "anneal"

    def test_within_kind_sorts_by_effective(self):
        import tilegen.evolve.meta_evolver as me

        qualifiers = [
            {"kind": "novelty", "effective": 2.0, "src": "low"},
            {"kind": "novelty", "effective": 4.0, "src": "high"},
        ]
        ranked = me._rank_qualifiers(qualifiers)
        assert ranked[0]["src"] == "high"


class TestTaskAggregation:
    def test_median_of_task_medians_resists_outliers(self, tmp_path):
        import tempfile
        from pathlib import Path

        import tilegen.evolve.meta_evolver as me

        class _TaskEvaluator:
            def __init__(self, speedup):
                self.speedup = speedup

            def profile_reference(self, sealed_ref_id, target):
                del sealed_ref_id, target
                return {"device_time_us": 100.0}

            def evaluate(self, candidates, target, sealed_ref_id=None):
                del target, sealed_ref_id
                return [EvalResult(c.candidate_id, True, True,
                                   device_time_us=100.0 / self.speedup,
                                   speedup_vs_ref=self.speedup)
                        for c in candidates]

        kernel = _initial_kernel()
        target = get_target("sm_90a")
        # Two good tasks and one outlier: the aggregate must be the
        # median (2.0), not the mean (1.33).
        tasks = [(kernel, target, _TaskEvaluator(2.0)),
                 (kernel, target, _TaskEvaluator(2.0)),
                 (kernel, target, _TaskEvaluator(0.0))]
        tmp = Path(tempfile.mkdtemp())
        fit = me._score_source(
            _ORIGINAL_ZERO.read_text(encoding="utf-8"), tasks,
            tmp / "work", [0], {"generations": 1,
                                "candidates_per_generation": 2})
        assert fit["median_speedup"] == 2.0
        assert fit["seed_scores"] == [2.0, 2.0, 0.0]


class TestSelfBaselineGate:
    def test_failed_bootstrap_persists_any_working_promotion(
            self, tmp_path, monkeypatch):
        import json as _json

        import tilegen.evolve.meta_evolver as me

        kb = FileKnowledgeStore(tmp_path / "kb")
        zero = tmp_path / "zero.py"
        original = _ORIGINAL_ZERO.read_text(encoding="utf-8")
        zero.write_text(original, encoding="utf-8")
        monkeypatch.setattr(me, "ZERO_PATH", zero)
        calls = {"n": 0}

        def _fake(src, task, kb_root, seeds, inner_budget):
            calls["n"] += 1
            # The bootstrap (call 1) fails: the original policy is
            # non-functional; later variants work at 1.5.
            if calls["n"] == 1:
                return None
            return {"seed_scores": [1.5] * len(seeds),
                    "median_speedup": 1.5}

        monkeypatch.setattr(me, "_score_source", _fake)
        monkeypatch.setattr(me, "_confirm_promotion",
                            lambda *a, **k: True)
        engine = MetaEvolverEngine(seed=0)
        engine.run_campaign(
            _initial_kernel(), get_target("sm_90a"), _FlatEvaluator(), kb,
            budget={"meta_generations": 2, "meta_candidates": 2,
                    "meta_seeds": 1,
                    "inner_budget": {"generations": 1,
                                     "candidates_per_generation": 2},
                    "champion_speedup": 1.0, "novelty_bonus": 10.0,
                    "meta_confirm_runs": 0})
        # A working promotion persists (the 0.0 baseline is by design).
        assert zero.read_text(encoding="utf-8") != original
        records = list((tmp_path / "kb" / "meta").glob("campaign_*.json"))
        record = _json.loads(records[0].read_text(encoding="utf-8"))
        stages = {h.get("stage") for h in record["history"]}
        assert "self_baseline_revert" not in stages

    def test_revert_restores_the_knowledge_store(self, tmp_path,
                                                   monkeypatch):
        import json as _json

        import tilegen.evolve.meta_evolver as me

        kb = FileKnowledgeStore(tmp_path / "kb")
        meta = tmp_path / "kb" / "meta"
        meta.mkdir(parents=True)
        # A pre-existing ledger entry that must survive the revert.
        pre = [{"sha": "pre", "policy": {"plateau_window": 1},
                "fitness": {"median_speedup": 0.5}, "notes": ["pre"],
                "promoted_at": 0.0}]
        (meta / "ledger.json").write_text(_json.dumps(pre),
                                          encoding="utf-8")
        zero = tmp_path / "zero.py"
        original = _ORIGINAL_ZERO.read_text(encoding="utf-8")
        zero.write_text(original, encoding="utf-8")
        monkeypatch.setattr(me, "ZERO_PATH", zero)
        calls = {"n": 0}

        def _fake(src, task, kb_root, seeds, inner_budget):
            calls["n"] += 1
            value = 2.0 if calls["n"] <= 8 else 1.5
            return {"seed_scores": [value] * len(seeds),
                    "median_speedup": value}

        monkeypatch.setattr(me, "_score_source", _fake)
        monkeypatch.setattr(me, "_confirm_promotion",
                            lambda *a, **k: True)
        engine = MetaEvolverEngine(seed=0)
        engine.run_campaign(
            _initial_kernel(), get_target("sm_90a"), _FlatEvaluator(), kb,
            budget={"meta_generations": 2, "meta_candidates": 2,
                    "meta_seeds": 1,
                    "inner_budget": {"generations": 1,
                                     "candidates_per_generation": 2},
                    "champion_speedup": 1.0, "novelty_bonus": 10.0,
                    "meta_confirm_runs": 0})
        assert zero.read_text(encoding="utf-8") == original
        ledger = _json.loads((meta / "ledger.json").read_text(
            encoding="utf-8"))
        assert ledger == pre  # the promoted entries were rolled back

    def test_regressing_policy_reverts(self, tmp_path, monkeypatch):
        import json as _json

        import tilegen.evolve.meta_evolver as me

        kb = FileKnowledgeStore(tmp_path / "kb")
        zero = tmp_path / "zero.py"
        original = _ORIGINAL_ZERO.read_text(encoding="utf-8")
        zero.write_text(original, encoding="utf-8")
        monkeypatch.setattr(me, "ZERO_PATH", zero)
        calls = {"n": 0}

        def _fake(src, task, kb_root, seeds, inner_budget):
            calls["n"] += 1
            # The original's own search result is 2.0; the walk's
            # novelty promotion lands at 1.5 — a regression.
            value = 2.0 if calls["n"] <= 8 else 1.5
            return {"seed_scores": [value] * len(seeds),
                    "median_speedup": value}

        monkeypatch.setattr(me, "_score_source", _fake)
        monkeypatch.setattr(me, "_confirm_promotion",
                            lambda *a, **k: True)
        engine = MetaEvolverEngine(seed=0)
        engine.run_campaign(
            _initial_kernel(), get_target("sm_90a"), _FlatEvaluator(), kb,
            budget={"meta_generations": 2, "meta_candidates": 2,
                    "meta_seeds": 1,
                    "inner_budget": {"generations": 1,
                                     "candidates_per_generation": 2},
                    "champion_speedup": 1.0, "novelty_bonus": 10.0,
                    "meta_confirm_runs": 0})
        assert zero.read_text(encoding="utf-8") == original
        records = list((tmp_path / "kb" / "meta").glob("campaign_*.json"))
        record = _json.loads(records[0].read_text(encoding="utf-8"))
        stages = {h.get("stage") for h in record["history"]}
        assert "self_baseline_revert" in stages


class TestSelfOnlyMode:
    def test_self_only_record_has_no_champion(self, tmp_path, monkeypatch):
        import json as _json

        import tilegen.evolve.meta_evolver as me

        kb = FileKnowledgeStore(tmp_path / "kb")
        zero = tmp_path / "zero.py"
        zero.write_text(_ORIGINAL_ZERO.read_text(encoding="utf-8"),
                        encoding="utf-8")
        monkeypatch.setattr(me, "ZERO_PATH", zero)
        monkeypatch.setattr(
            me, "_score_source",
            lambda src, task, kb_root, seeds, inner_budget: {
                "seed_scores": [1.0] * len(seeds), "median_speedup": 1.0})
        engine = MetaEvolverEngine(seed=0)
        engine.run_campaign(
            _initial_kernel(), get_target("sm_90a"), _FlatEvaluator(), kb,
            budget={"meta_generations": 1, "meta_candidates": 1,
                    "meta_seeds": 1,
                    "inner_budget": {"generations": 1,
                                     "candidates_per_generation": 2},
                    "beat_builtin_engines": False,
                    "meta_confirm_runs": 0})
        records = list((tmp_path / "kb" / "meta").glob("campaign_*.json"))
        record = _json.loads(records[0].read_text(encoding="utf-8"))
        assert record["champion_engine"] is None
        assert record["champion_speedup"] is None


class TestGradientAscent:
    def test_step_direction_and_clamps(self):
        import tilegen.evolve.meta_evolver as me

        src = _ORIGINAL_ZERO.read_text(encoding="utf-8")
        up, notes = me._gradient_step_policy(
            src, {"default_generations": 0.3,
                  "variant_mutation_prob": -0.2})
        vals = me._policy_values(up)
        assert vals["default_generations"] == 6  # 5 + 1
        assert "gradient_step" in notes[0]
        down, notes = me._gradient_step_policy(
            src, {"variant_mutation_prob": -0.2})
        vals = me._policy_values(down)
        assert vals["variant_mutation_prob"] == round(0.15 * 0.8, 3)

    def test_scale_and_min_slope_knobs(self):
        import tilegen.evolve.meta_evolver as me

        src = _ORIGINAL_ZERO.read_text(encoding="utf-8")
        up, _ = me._gradient_step_policy(
            src, {"default_generations": 0.3,
                  "default_candidates_per_generation": -0.1},
            scale=2.0)
        vals = me._policy_values(up)
        assert vals["default_generations"] == 7  # 5 + round(2)
        weak, _ = me._gradient_step_policy(
            src, {"default_generations": 0.3,
                  "default_candidates_per_generation": -0.1},
            min_slope=0.2)
        vals = me._policy_values(weak)
        # Only the 0.3-slope dim passes the 0.2 threshold.
        assert vals["default_generations"] == 6
        assert vals["default_candidates_per_generation"] == 8

    def test_bool_dims_skipped(self):
        import tilegen.evolve.meta_evolver as me

        src = _ORIGINAL_ZERO.read_text(encoding="utf-8")
        out, notes = me._gradient_step_policy(src, {"warm_start": 0.5})
        assert out == src and not notes

    def test_gradient_candidate_appears_in_campaign(self, tmp_path,
                                                    monkeypatch):
        import json as _json

        import tilegen.evolve.meta_evolver as me

        kb = FileKnowledgeStore(tmp_path / "kb")
        zero = tmp_path / "zero.py"
        zero.write_text(_ORIGINAL_ZERO.read_text(encoding="utf-8"),
                        encoding="utf-8")
        monkeypatch.setattr(me, "ZERO_PATH", zero)
        monkeypatch.setattr(
            me, "_score_source",
            lambda src, task, kb_root, seeds, inner_budget: {
                "seed_scores": [1.0] * len(seeds),
                "median_speedup": 1.0 + 0.05
                * me._policy_values(src)["plateau_window"]})
        engine = MetaEvolverEngine(seed=0)
        engine.run_campaign(
            _initial_kernel(), get_target("sm_90a"), _FlatEvaluator(), kb,
            budget={"meta_generations": 2, "meta_candidates": 2,
                    "meta_seeds": 1,
                    "inner_budget": {"generations": 1,
                                     "candidates_per_generation": 2},
                    "champion_speedup": 1.5, "meta_confirm_runs": 0,
                    "fd_both_directions": True})
        records = list((tmp_path / "kb" / "meta").glob("campaign_*.json"))
        record = _json.loads(records[0].read_text(encoding="utf-8"))
        origins = {h.get("origin") for h in record["history"]}
        assert "gradient" in origins


class TestSpecConformance:
    def test_spec_discriminates_policy_quality(self):
        import tilegen.evolve.meta_evolver as me
        from tilegen.evolve.spec import spec_conformance

        base = _ORIGINAL_ZERO.read_text(encoding="utf-8")
        good = spec_conformance(
            me._set_policy(base, {"plateau_window": 6}))[0]
        bad = spec_conformance(
            me._set_policy(base, {"plateau_window": 1,
                                  "default_generations": 1}))[0]
        assert good > bad
        assert good >= 0.4

    def test_spec_ranks_between_score_and_novelty(self):
        import tilegen.evolve.meta_evolver as me

        qualifiers = [
            {"kind": "novelty", "effective": 9.0, "src": "n"},
            {"kind": "spec", "effective": 1.6, "src": "sp"},
            {"kind": "score", "effective": 1.8, "src": "s"},
        ]
        ranked = me._rank_qualifiers(qualifiers)
        assert [q["src"] for q in ranked] == ["s", "sp", "n"]


class TestSpecSelfTuning:
    def test_weight_learner_prefers_predictive_properties(self):
        from tilegen.evolve.spec import learn_weights

        outcomes = [({"escape_valley": 0.9, "escape_needle": 0.1,
                      "coverage": 0.5}, 1.0)] * 6
        outcomes += [({"escape_valley": 0.1, "escape_needle": 0.9,
                       "coverage": 0.5}, 0.0)] * 6
        w = learn_weights(outcomes)
        assert w["escape_valley"] > w["escape_needle"]

    def test_acceptance_adjusts_the_threshold(self):
        import tilegen.evolve.meta_evolver as me

        assert me._spec_threshold(0.6, None) == 0.6
        # Spec candidates always fail confirmation: raise the bar.
        assert me._spec_threshold(0.6, 0.0) == 0.7
        # They always pass: lower it.
        assert me._spec_threshold(0.6, 1.0) == 0.5
        # Clamped.
        assert me._spec_threshold(0.9, 0.0, gain=0.5) == 0.9
        assert me._spec_threshold(0.3, 1.0, gain=0.5) == 0.3


class TestSpecSelfBaseline:
    def test_spec_baseline_blocks_spec_regressions(self, tmp_path,
                                                  monkeypatch):
        import json as _json

        import tilegen.evolve.meta_evolver as me
        import tilegen.evolve.spec as spec_mod

        kb = FileKnowledgeStore(tmp_path / "kb")
        zero = tmp_path / "zero.py"
        original = _ORIGINAL_ZERO.read_text(encoding="utf-8")
        zero.write_text(original, encoding="utf-8")
        monkeypatch.setattr(me, "ZERO_PATH", zero)
        monkeypatch.setattr(
            me, "_score_source",
            lambda src, task, kb_root, seeds, inner_budget: {
                "seed_scores": [1.5] * len(seeds), "median_speedup": 1.5})
        monkeypatch.setattr(me, "_confirm_promotion",
                            lambda *a, **k: True)
        scores = {}

        def _fake_spec(src, weights=None):
            sha = src[:200]
            return scores.get(sha, 0.9), {}

        monkeypatch.setattr(spec_mod, "spec_conformance", _fake_spec)
        # The original policy's own spec score is 0.7 (the baseline);
        # every candidate scores 0.65 — below the baseline.
        scores[original[:200]] = 0.7
        import hashlib

        orig_sha = hashlib.sha256(
            original.encode("utf-8")).hexdigest()[:12]
        scores = {"__orig__": 0.7}

        def _fake_spec2(src, weights=None):
            del weights
            # the candidate srcs differ from the original
            return (0.7 if src == original else 0.65), {}

        monkeypatch.setattr(spec_mod, "spec_conformance", _fake_spec2)
        engine = MetaEvolverEngine(seed=0)
        engine.run_campaign(
            _initial_kernel(), get_target("sm_90a"), _FlatEvaluator(), kb,
            budget={"meta_generations": 1, "meta_candidates": 1,
                    "meta_seeds": 1,
                    "inner_budget": {"generations": 1,
                                     "candidates_per_generation": 2},
                    "champion_speedup": 1.0, "novelty_bonus": 10.0,
                    "meta_confirm_runs": 0,
                    "spec_fitness": True, "spec_threshold": 0.6})
        records = list((tmp_path / "kb" / "meta").glob("campaign_*.json"))
        record = _json.loads(records[0].read_text(encoding="utf-8"))
        stages = {h.get("stage") for h in record["history"]}
        # The candidates never exceed the 0.7 baseline: no spec qualifier.
        assert "spec_qualified" not in stages

    def test_revert_restores_spec_artifacts(self, tmp_path, monkeypatch):
        import json as _json

        import tilegen.evolve.meta_evolver as me

        kb = FileKnowledgeStore(tmp_path / "kb")
        meta = tmp_path / "kb" / "meta"
        meta.mkdir(parents=True)
        pre = {"abc123": 0.9}
        (meta / "spec_scores.json").write_text(_json.dumps(pre))
        zero = tmp_path / "zero.py"
        original = _ORIGINAL_ZERO.read_text(encoding="utf-8")
        zero.write_text(original, encoding="utf-8")
        monkeypatch.setattr(me, "ZERO_PATH", zero)
        calls = {"n": 0}

        def _fake(src, task, kb_root, seeds, inner_budget):
            calls["n"] += 1
            value = 2.0 if calls["n"] <= 8 else 1.5
            return {"seed_scores": [value] * len(seeds),
                    "median_speedup": value}

        monkeypatch.setattr(me, "_score_source", _fake)
        monkeypatch.setattr(me, "_confirm_promotion",
                            lambda *a, **k: True)
        engine = MetaEvolverEngine(seed=0)
        engine.run_campaign(
            _initial_kernel(), get_target("sm_90a"), _FlatEvaluator(), kb,
            budget={"meta_generations": 2, "meta_candidates": 2,
                    "meta_seeds": 1,
                    "inner_budget": {"generations": 1,
                                     "candidates_per_generation": 2},
                    "champion_speedup": 1.0, "novelty_bonus": 10.0,
                    "meta_confirm_runs": 0})
        restored = _json.loads((meta / "spec_scores.json").read_text(
            encoding="utf-8"))
        assert restored == pre


class TestSpecClearWin:
    def test_clear_spec_win_skips_confirmation(self):
        import tilegen.evolve.meta_evolver as me

        q = {"kind": "spec", "spec_score": 0.85}
        assert me._spec_clear_win(q, 0.6, 0.15, 1.6, 1.5) is True
        # GPU fit below the bar: no skip.
        assert me._spec_clear_win(q, 0.6, 0.15, 1.4, 1.5) is False
        # Spec score below baseline + margin: no skip.
        assert me._spec_clear_win(q, 0.6, 0.15, 1.6, 1.5) is True
        q2 = {"kind": "spec", "spec_score": 0.7}
        assert me._spec_clear_win(q2, 0.6, 0.15, 1.6, 1.5) is False
        # Non-spec candidates never skip via this path.
        q3 = {"kind": "score"}
        assert me._spec_clear_win(q3, 0.0, 0.15, 9.9, 0.0) is False


class TestSpecGain:
    def test_rejected_big_margins_raise_the_gain(self):
        import tilegen.evolve.meta_evolver as me

        assert me._spec_gain({}, 0.2) == 0.2
        # Rejected candidates had large margins: adapt faster.
        g = me._spec_gain({"rejected_margin_mean": 0.3,
                           "confirmed_margin_mean": 0.1}, 0.2)
        assert g > 0.2
        # Balanced margins: near the base gain.
        g2 = me._spec_gain({"rejected_margin_mean": 0.1,
                            "confirmed_margin_mean": 0.1}, 0.2)
        assert abs(g2 - 0.4) < 1e-9
        # Clamped.
        assert me._spec_gain({"rejected_margin_mean": 1.0,
                              "confirmed_margin_mean": 0.01}, 0.2) == 0.6


class TestMetaEvolver:
    def test_get_engine_registration(self):
        assert isinstance(get_engine("zero"), ZeroEvolveEngine)
        assert isinstance(get_engine("meta_evolver"), MetaEvolverEngine)

    def test_static_gate(self):
        assert static_gate(ZERO_PATH.read_text(encoding="utf-8")) == []
        assert static_gate("import os\n") == ["import os"]
        assert static_gate("x = eval('1')\n") == ["call eval"]
        assert static_gate("from subprocess import run\n") == ["from subprocess import ..."]

    def test_smoke_gate(self):
        assert smoke_gate(ZERO_PATH.read_text(encoding="utf-8")) is None
        assert smoke_gate("import os\n") is not None
        assert smoke_gate("def broken(:\n") is not None

    def test_mutate_source_preserves_header(self):
        src = ZERO_PATH.read_text(encoding="utf-8")
        new, notes = mutate_source(src, random.Random(0))
        assert notes
        assert "# src/tilegen/evolve/zero.py" in new # header preserved verbatim
        assert "class ZeroEngine" in new
        assert static_gate(new) == []

    def test_promote_writes_archive_ledger_and_file(self, tmp_path, monkeypatch):
        monkeypatch.setattr("tilegen.evolve.meta_evolver.ZERO_PATH", tmp_path / "zero.py")
        src = _ORIGINAL_ZERO.read_text(encoding="utf-8")
        sha = _promote(src, {"median_speedup": 1.1, "seed_scores": [1.1]},
                       tmp_path / "kb", ["t: a -> b"])
        assert (tmp_path / "zero.py").read_text(encoding="utf-8") == src
        assert (tmp_path / "kb" / "meta" / f"zero_{sha}.py").exists()
        ledger = json.loads((tmp_path / "kb" / "meta" / "ledger.json").read_text(encoding="utf-8"))
        assert ledger[-1]["sha"] == sha
        assert ledger[-1]["notes"] == ["t: a -> b"]

    def test_campaign_completes_with_artifact(self, tmp_path, monkeypatch):
        kb = FileKnowledgeStore(tmp_path / "kb")
        zero = tmp_path / "zero.py"
        zero.write_text(_ORIGINAL_ZERO.read_text(encoding="utf-8"), encoding="utf-8")
        monkeypatch.setattr("tilegen.evolve.meta_evolver.ZERO_PATH", zero)

        engine = MetaEvolverEngine(seed=0)
        cand = engine.run_campaign(
            _initial_kernel(), get_target("sm_90a"), _FlatEvaluator(), kb,
            budget={
                "meta_generations": 1,
                "meta_candidates": 2,
                "meta_seeds": 1,
                "inner_budget": {"generations": 1, "candidates_per_generation": 2},
            },
        )
        assert cand is not None and cand.vtm_ir is not None
        # Whatever was promoted (or the bootstrap copy) must still parse.
        assert static_gate(zero.read_text(encoding="utf-8")) == []
        # The campaign record is always written, even without a promotion.
        records = list((tmp_path / "kb" / "meta").glob("campaign_*.json"))
        assert records
        record = json.loads(records[0].read_text(encoding="utf-8"))
        assert record["best_sha"]
        assert isinstance(record["history"], list)
