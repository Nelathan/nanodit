"""What each block reads on the slice: the slice entering each block split into its start (the slice entering block 0)
and the rest, the writes so far (the blocks' and the long skips'), at the score's 10 t on the first rows of the held-out
set with the score's noise. Per block and t: the RMS of the start and of the writes, the writes' slope on the start (how much
of the start the skips and blocks have added back), and the cosine of the writes with the part of the target the trunk
is left, T − c(t)·x_t, the error of the best linear prediction. Whatever scale the
slice starts at, F's linear part is c(t)·x_t, so the writes are the trunk's running estimate of that part. CPU, fp32:
it runs beside a training run.

usage: probe_slice_read.py RUN_DIR STEP ROWS
"""
import sys
import tomllib
from pathlib import Path

import torch
from safetensors.torch import load_file

from nanodit.data import read_rows
from nanodit.model import TOKEN_DIM, linear_skip, patchify
from nanodit.objective import noisy, t_uniform, target
from train import Config, build_model

PROBE_TS = 10  # the probe's t: the midpoints of equal bins of t


def rms(x: torch.Tensor) -> float:
    return x.square().mean().sqrt().item()


@torch.no_grad()
def main(run_dir: str, step: int, rows: int) -> None:
    run = Path(run_dir)
    with open(run / "config.toml", "rb") as f:
        cfg = Config(**tomllib.load(f))
    model = build_model(cfg, torch.device("cpu"), torch.float32).requires_grad_(False)
    model.load_state_dict(load_file(run / "checkpoints" / f"step_{step:07d}" / "model.safetensors"))
    x, prompt = read_rows(cfg.eval_set, cfg.resolution)
    noise = torch.randn(x.shape, generator=torch.Generator().manual_seed(cfg.eval_seed))[:rows]  # the score's draw over the whole set
    x, prompt = x[:rows].float(), prompt.rows(0, rows).to(torch.device("cpu"), torch.float32)
    slices = []  # the slice entering each block, then the slice after the last
    hooks = [block.register_forward_pre_hook(lambda m, args: slices.append(args[0][..., :TOKEN_DIM])) for block in model.blocks]
    hooks.append(model.blocks[-1].register_forward_hook(lambda m, args, out: slices.append(out[..., :TOKEN_DIM])))
    print(f"{run.name} step {step}, {rows} held-out rows; per t: start RMS / writes RMS / writes' slope on the start / cosine of the writes with T − c(t)·x_t")
    ts = t_uniform(PROBE_TS)
    columns = []
    for t in ts:
        slices.clear()
        x_t = noisy(x, noise, t.expand(rows))
        model(x_t, t.expand(rows), prompt)
        left = patchify(target(x, noise, x_t) - linear_skip(t) * x_t)[0].flatten()
        start = slices[0].flatten()
        cells = []
        for s in slices:
            writes = s.flatten() - start
            slope = (writes @ start / (start @ start)).item()
            cos = (writes @ left / (writes.norm() * left.norm()).clamp_min(1e-12)).item()
            cells.append(f"{rms(start):.2f}/{rms(writes):.3f}/{slope:+.2f}/{cos:+.2f}")
        columns.append(cells)
    for h in hooks:
        h.remove()
    print("into   " + "  ".join(f"{t:>23.2f}" for t in ts))
    for b in range(len(columns[0])):
        label = f"{b:2d}" if b < len(model.blocks) else "out"
        print(f"{label:7s}" + "  ".join(f"{c[b]:>23s}" for c in columns), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
