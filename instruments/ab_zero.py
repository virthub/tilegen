# instruments/ab_zero.py
#
# Head-to-head A/B: the evolved ZeroEngine policy vs its un-evolved
# baseline, each running the same task with the same budget.  Times each
# engine's winning kernel directly against native SDPA.
#   python -m instruments.ab_zero --conf conf/evolve/task_4096_causal.yaml \
#       --baseline /tmp/zero_baseline.py --kb-a /tmp/kb_a --kb-b /tmp/kb_b
import argparse
import time
from pathlib import Path

import tilegen.evolve.meta_evolver as me
from tilegen.evolve.kb_manager import FileKnowledgeStore
from tilegen.evolve.strategies import get_engine
from tilegen.evolve.evaluator import TritonAttentionEvaluator, knobs_to_params
from tilegen.target.spec import get_target


def _bench(fn, iters=50, warmup=5):
    import torch

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6


def _run_policy(args, policy_path, kb_path, n_seeds=3):
    import torch
    import yaml

    import tilegen.cli as cli
    from tilegen.ops.attention import build_attention_vtm
    from tilegen.ops.flash import flash_attention_forward

    cfg = yaml.safe_load(Path(args.conf).read_text())
    target = get_target(cfg.get("target", "sm_90a"))
    spec = cli._build_attention_config(cfg)
    kernel = build_attention_vtm(spec, target,
                                 variant=cfg.get("variant", "fa2_prefill"))
    knobs_seed = dict(cfg.get("knobs") or {})
    if knobs_seed:
        import dataclasses

        from tilegen.ir.topology import TacticalKnobs

        kernel = dataclasses.replace(
            kernel,
            topology=dataclasses.replace(
                kernel.topology,
                knobs=TacticalKnobs(**knobs_seed)))
    torch.manual_seed(0)
    B, H, N, D = spec.batch, spec.num_heads, spec.seq_len, spec.head_dim
    q = torch.randn(B, H, N, D, device="cuda", dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    evaluator = TritonAttentionEvaluator(
        q, k, v, is_causal=True, sm_scale=spec.scale,
        reference_params=knobs_to_params(kernel.topology.knobs),
        iters=int(cfg.get("iters", 50)))
    budget = dict(cfg.get("budget") or {})
    budget.setdefault("inner_budget",
                      {"generations": 4, "candidates_per_generation": 8})
    budget["beat_builtin_engines"] = False
    me.ZERO_PATH = Path(policy_path)
    ratios = []
    best = None
    t0 = time.perf_counter()
    for i in range(n_seeds):
        kb = FileKnowledgeStore(str(Path(kb_path) / f"seed{i}"))
        from tilegen.evolve.zero import ZeroEvolveEngine

        best = ZeroEvolveEngine(seed=i).run_campaign(
            kernel, target, evaluator, kb, budget=budget)
        if best is None:
            continue
        params = knobs_to_params(best.vtm_ir.topology.knobs)
        winner_us = _bench(lambda: flash_attention_forward(
            q, k, v, is_causal=True, **params)[0])
        sdpa_us = _bench(
            lambda: torch.nn.functional.scaled_dot_product_attention(
                q, k, v, is_causal=True))
        ratios.append(sdpa_us / winner_us)
    wall = time.perf_counter() - t0
    # The honest number: 3-seed median of the winning kernel's direct
    # ratio against SDPA.
    params = (knobs_to_params(best.vtm_ir.topology.knobs)
              if best is not None else None)
    ratio = sorted(ratios)[len(ratios) // 2] if ratios else None
    return (getattr(best, "candidate_id", None), params, None, None,
            ratio, wall)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conf", required=True)
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--kb-a", required=True)
    ap.add_argument("--kb-b", required=True)
    args = ap.parse_args()

    evolved = Path("src/tilegen/evolve/zero.py")
    out_a = _run_policy(args, args.baseline, args.kb_a)
    out_b = _run_policy(args, evolved, args.kb_b)
    print(f"baseline: best={out_a[0]} params={out_a[1]} "
          f"ratio={out_a[4]:.3f}x wall={out_a[5]:.1f}s")
    print(f"evolved : best={out_b[0]} params={out_b[1]} "
          f"ratio={out_b[4]:.3f}x wall={out_b[5]:.1f}s")
    if out_a[4] and out_b[4]:
        verdict = "WIN" if out_b[4] > out_a[4] else "LOSS"
        print(f"delta   : evolved/baseline = {out_b[4] / out_a[4]:.3f}x "
              f"({verdict})")


if __name__ == "__main__":
    main()
