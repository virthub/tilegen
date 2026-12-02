# instruments/eval_bottleneck.py
#
# Bottleneck instrumentation for the meta-evolver: wraps _score_source and
# TritonAttentionEvaluator.evaluate to attribute wall time across the meta
# phases (bootstrap / screen / full / confirmation / incubation) and across
# the kernel variants (SDPA, FA1, FA2, FA3, FA4) the ZeroEngine evaluates.
# Run on a GPU node:
#   python -m instruments.eval_bottleneck --conf conf/evolve/zero_meta.yaml \
#       --kb /tmp/kb_bott
import argparse
import json
import time
from pathlib import Path

import tilegen.evolve.meta_evolver as me
from tilegen.evolve.kb_manager import FileKnowledgeStore
from tilegen.target.spec import get_target
from tilegen.layout.quant import QuantSpec
from tilegen.ops.attention import AttentionSpec, build_attention_vtm

PHASES = {"bootstrap": [], "screen": [], "full": [], "confirm": [],
          "incubation": []}
VARIANTS = {}

_orig_score = me._score_source
_orig_confirm = me._confirm_promotion


def _phase_of(inner_budget):
    gens = inner_budget.get("generations", -1)
    if gens == 1 and inner_budget.get("candidates_per_generation") == 2 \
            and len(inner_budget) <= 3:
        return "screen"
    return "full"


def _scoring(src, task, kb_root, seeds, inner_budget):
    t0 = time.perf_counter()
    out = _orig_score(src, task, kb_root, seeds, inner_budget)
    PHASES[_phase_of(inner_budget)].append(time.perf_counter() - t0)
    return out


def _confirming(src, task, kb_root, inner_budget, incumbent_seed_scores,
                seeds, budget):
    t0 = time.perf_counter()
    out = _orig_confirm(src, task, kb_root, inner_budget,
                        incumbent_seed_scores, seeds, budget)
    PHASES["confirm"].append(time.perf_counter() - t0)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--conf", required=True)
    parser.add_argument("--kb", required=True)
    args = parser.parse_args()

    import yaml

    import tilegen.cli as cli
    import tilegen.evolve.evaluator as ev_mod

    cfg = yaml.safe_load(Path(args.conf).read_text())
    target = get_target(cfg.get("target", "sm_90a"))
    spec = cli._build_attention_config(cfg)
    kernel = build_attention_vtm(spec, target,
                                 variant=cfg.get("variant", "fa2_prefill"))
    import torch

    torch.manual_seed(0)
    q = torch.randn(spec.batch, spec.num_heads, spec.seq_len, spec.head_dim,
                    device="cuda", dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    evaluator = ev_mod.TritonAttentionEvaluator(
        q, k, v, is_causal=True, sm_scale=spec.scale,
        reference_params=ev_mod.knobs_to_params(kernel.topology.knobs))

    orig_eval = ev_mod.TritonAttentionEvaluator.evaluate

    def timed_eval(self, candidates, target, sealed_ref_id=None):
        t0 = time.perf_counter()
        out = orig_eval(self, candidates, target, sealed_ref_id)
        for c, r in zip(candidates, out):
            VARIANTS.setdefault(c.variant, []).append(
                r.device_time_us or 0.0)
        return out

    ev_mod.TritonAttentionEvaluator.evaluate = timed_eval

    t0 = time.perf_counter()
    me._score_source = _scoring
    me._confirm_promotion = _confirming
    budget = dict(cfg.get("budget") or {})
    kb = FileKnowledgeStore(args.kb)
    from tilegen.evolve.zero import ZeroEvolveEngine

    engine = ZeroEvolveEngine(seed=0)
    best = engine.run_campaign(kernel, target, evaluator, kb, budget=budget)
    total = time.perf_counter() - t0

    # Native SDPA reference timing (the evaluator's baseline).
    import torch.nn.functional as F

    torch.cuda.synchronize()
    r0 = time.perf_counter()
    for _ in range(50):
        F.scaled_dot_product_attention(q, k, v, is_causal=True)
    torch.cuda.synchronize()
    sdpa_us = (time.perf_counter() - r0) / 50 * 1e6

    report = {
        "total_s": round(total, 2),
        "phases_s": {p: round(sum(v), 2) for p, v in PHASES.items()},
        "phase_counts": {p: len(v) for p, v in PHASES.items()},
        "variant_times_us": {v: round(sum(t) / max(1, len(t)), 2)
                             for v, t in sorted(VARIANTS.items())},
        "variant_counts": {v: len(t) for v, t in sorted(VARIANTS.items())},
        "sdpa_us": round(sdpa_us, 2),
        "best": getattr(best, "candidate_id", None),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
