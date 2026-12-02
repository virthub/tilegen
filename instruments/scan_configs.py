# instruments/scan_configs.py
#
# Scan FA2/FA4 launcher configs at one shape to find the best SDPA ratio
# the kernel search space can reach.
#   python -m instruments.scan_configs [--seq 4096] [--causal]
import argparse
import time

import torch
import torch.nn.functional as F

from tilegen.ops.flash import flash_attention_forward
from tilegen.ops.flash_tilelang import flash_attention_tilelang_forward


def bench(fn, iters=30, warmup=5):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", type=int, default=4096)
    ap.add_argument("--causal", type=int, default=1)
    ap.add_argument("--b", type=int, default=1)
    ap.add_argument("--h", type=int, default=8)
    args = ap.parse_args()
    causal = bool(args.causal)
    torch.manual_seed(0)
    q = torch.randn(args.b, args.h, args.seq, 64, device="cuda",
                    dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    sdpa = bench(lambda: F.scaled_dot_product_attention(
        q, k, v, is_causal=causal))
    print(f"sdpa {sdpa:.2f}us")
    rows = []
    for bm in (32, 64, 128):
        for bn in (32, 64, 128, 256):
            for stages in (1, 2, 3, 4):
                try:
                    us = bench(lambda: flash_attention_forward(
                        q, k, v, is_causal=causal, block_m=bm, block_n=bn,
                        num_warps=4, num_stages=stages)[0])
                except Exception:
                    continue
                rows.append((sdpa / us, "fa2", bm, bn, stages, us))
                print(f"fa2 {bm}x{bn} s{stages}: {us:.2f}us "
                      f"({sdpa/us:.3f}x)")
    for bm in (64, 128):
        for bn in (64, 128, 256):
            for stages in (1, 2, 3):
                try:
                    us = bench(lambda: flash_attention_tilelang_forward(
                        q, k, v, is_causal=causal, block_m=bm, block_n=bn,
                        num_stages=stages)[0])
                except Exception:
                    continue
                rows.append((sdpa / us, "fa4", bm, bn, stages, us))
                print(f"fa4 {bm}x{bn} s{stages}: {us:.2f}us "
                      f"({sdpa/us:.3f}x)")
    rows.sort(reverse=True)
    print("TOP5:", [(r[1], r[2], r[3], r[4], round(r[0], 3)) for r in rows[:5]])


if __name__ == "__main__":
    main()
