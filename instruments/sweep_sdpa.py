# instruments/sweep_sdpa.py
#
# Measure the generated FA2/FA4 kernels against native SDPA across shapes
# to find where the ZeroEngine's search can realistically win.
#   python -m instruments.sweep_sdpa
import time

import torch
import torch.nn.functional as F

from tilegen.ops.flash import flash_attention_forward
from tilegen.ops.flash_tilelang import flash_attention_tilelang_forward


def bench(fn, q, k, v, causal, iters=50, warmup=5):
    for _ in range(warmup):
        fn(q, k, v, is_causal=causal)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn(q, k, v, is_causal=causal)
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6


def main():
    results = []
    for seq in (512, 1024, 2048, 4096):
        for causal in (True, False):
            for b, h in ((1, 8), (4, 32)):
                d = 64
                q = torch.randn(b, h, seq, d, device="cuda",
                                dtype=torch.bfloat16)
                k = torch.randn_like(q)
                v = torch.randn_like(q)
                sdpa = bench(lambda q_, k_, v_, **kw: F.scaled_dot_product_attention(
                    q_, k_, v_, is_causal=kw["is_causal"]), q, k, v, causal)
                fa2 = None
                fa4 = None
                try:
                    fa2 = bench(lambda q_, k_, v_, **kw: flash_attention_forward(
                        q_, k_, v_, is_causal=kw["is_causal"])[0],
                        q, k, v, causal)
                except Exception:
                    pass
                try:
                    fa4 = bench(lambda q_, k_, v_, **kw: flash_attention_tilelang_forward(
                        q_, k_, v_, is_causal=kw["is_causal"])[0],
                        q, k, v, causal)
                except Exception:
                    pass
                results.append((seq, causal, b, h, sdpa, fa2, fa4))
                print(f"seq={seq:5d} causal={int(causal)} b={b} h={h:2d} | "
                      f"sdpa={sdpa:7.2f}us fa2={fa2 if fa2 is None else round(fa2,2)} "
                      f"fa4={fa4 if fa4 is None else round(fa4,2)}")
    best = [r for r in results if r[5] is not None and r[5] > 0]
    if best:
        win = max(best, key=lambda r: r[4] / r[5])
        print("BEST FA2 ratio: seq=%d causal=%d b=%d h=%d %.2fx"
              % (win[0], win[1], win[2], win[3], win[4] / win[5]))
    best4 = [r for r in results if r[6] is not None and r[6] > 0]
    if best4:
        win4 = max(best4, key=lambda r: r[4] / r[6])
        print("BEST FA4 ratio: seq=%d causal=%d b=%d h=%d %.2fx"
              % (win4[0], win4[1], win4[2], win4[3], win4[4] / win4[6]))


if __name__ == "__main__":
    main()
