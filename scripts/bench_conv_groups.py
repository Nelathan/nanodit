"""Times the conv mixer's F.conv2d (forward + backward, bf16, CUDA) for each (CONV_GROUP, value groups) pair.

usage: bench_conv_groups.py [BATCH GRID]   (defaults: micro-batch 64, 8x8 token grid at 128 px)
Run only while no training job holds the GPU. The weight is [width, G, 3, 3] with groups = value groups, as in
Block.forward; the plain conv is value groups = width / G."""

import sys

import torch
import torch.nn.functional as F

WIDTH, DEPTH_CONV = 768, 18


def bench(G: int, kv_groups: int, batch: int, grid: int, iters: int = 200) -> float:
    x = torch.randn(batch, kv_groups * G, grid, grid, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(WIDTH, G, 3, 3, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    for i in range(iters + 20):
        if i == 20:
            torch.cuda.synchronize()
            start = torch.cuda.Event(enable_timing=True); stop = torch.cuda.Event(enable_timing=True)
            start.record()
        F.conv2d(x, w, padding=1, groups=kv_groups).sum().backward()
    stop.record()
    torch.cuda.synchronize()
    return start.elapsed_time(stop) / iters


if __name__ == "__main__":
    batch, grid = (int(a) for a in sys.argv[1:3]) if len(sys.argv) > 2 else (64, 8)
    torch.backends.cudnn.benchmark = True
    print(f"conv2d fwd+bwd, B={batch}, grid {grid}x{grid}, x{DEPTH_CONV} conv blocks per step")
    for G in (64, 32):
        for kv in (WIDTH // G, WIDTH // G // 2, WIDTH // G // 3, WIDTH // G // 4, WIDTH // G // 6):
            ms = bench(G, kv, batch, grid)
            print(f"G={G:2d} kv_groups={kv:2d} (ratio {WIDTH // G // kv}:1)  {ms:6.3f} ms/call  {ms * DEPTH_CONV:6.2f} ms/step")
