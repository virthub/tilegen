# instruments/seed_spread.py
#
# Run one policy across many seeds and report the spread of the winning
# kernel's direct SDPA ratio (median / MAD).
#   python -m instruments.seed_spread --conf /tmp/task_4096_unseeded.yaml \
#       --policy /tmp/zero_evolved4.py --n 10
import argparse
import statistics
import time
from pathlib import Path

import tilegen.evolve.meta_evolver as me
from tilegen.evolve.kb_manager import FileKnowledgeStore
from tilegen.evolve.evaluator import TritonAttentionEvaluator, knobs_to_params
from tilegen.target.spec import get_target


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conf", required=True)
    ap.add_argument("--policy", required=True)
    ap.add_argument("--n", type=int, default=10)
    args = ap.parse_args()

    import torch
    import yaml

    import tilegen.cli as cli
    from tilegen.evolve.zero import ZeroEvolveEngine
    from tilegen.ops.attention import build_attention_vtm
    from tilegen.ops.flash import flash_attention_forward

    cfg = yaml.safe_load(Path(args.conf).read_text())
    target = get_target(cfg.get("target", "sm_90a"))
    spec = cli._build_attention_config(cfg)
    kernel = build_attention_vtm(spec, target,
                                 variant=cfg.get("variant", "fa2_prefill"))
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
    me.ZERO_PATH = Path(args.policy)
    ratios = []
    for i in range(args.n):
        kb = FileKnowledgeStore(f"/tmp/kb_spread_{i}")
        t0 = time.perf_counter()
        best = ZeroEvolveEngine(seed=i).run_campaign(
            kernel, target, evaluator, kb, budget=budget)
        wall = time.perf_counter() - t0
        if best is None:
            ratios.append(None)
            print(f"seed {i}: FAIL ({wall:.1f}s)")
            continue
        params = knobs_to_params(best.vtm_ir.topology.knobs)

        def bench(fn, iters=50, warmup=5):
            for _ in range(warmup):
                fn()
            torch.cuda.synchronize()
            t0b = time.perf_counter()
            for _ in range(iters):
                fn()
            torch.cuda.synchronize()
            return (time.perf_counter() - t0b) / iters * 1e6

        winner = bench(lambda: flash_attention_forward(
            q, k, v, is_causal=True, **params)[0])
        sdpa = bench(lambda: torch.nn.functional.scaled_dot_product_attention(
            q, k, v, is_causal=True))
        ratio = sdpa / winner
        ratios.append(ratio)
        print(f"seed {i}: {best.candidate_id} {params} ratio={ratio:.3f} "
              f"({wall:.1f}s)")
    ok = [r for r in ratios if r is not None]
    if ok:
        med = statistics.median(ok)
        mad = statistics.median([abs(r - med) for r in ok])
        print(f"median={med:.3f} MAD={mad:.4f} min={min(ok):.3f} "
              f"max={max(ok):.3f} n={len(ok)}")


if __name__ == "__main__":
    main()
