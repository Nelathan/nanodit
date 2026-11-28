"""The size of the per-block bounded adaLN gates and read gains of a checkpoint at the score's 10 t: per block,
post-tanh write gates `tanh(mod_g)` and bounded read gains `(1 + tanh(0.5 * mod_s))^2`. CPU, fp32: it runs beside a
training run.

usage: probe_gates.py RUN_DIR STEP
"""
import sys
from pathlib import Path

import torch

from nanodit.model import GATE_ROWS, TOKEN_DIM
from nanodit.objective import t_uniform
from train import load_run

PROBE_TS = 10  # the probe's t: the midpoints of equal bins of t


@torch.no_grad()
def main(run_dir: str, step: int) -> None:
    run = Path(run_dir)
    cfg, model = load_run(run, step, torch.device("cpu"), torch.float32)
    t = t_uniform(PROBE_TS)
    mod = model.modulation(t)  # [t, depth, 4, width]
    print(f"{run.name} step {step}: per block, mixer then MLP gate (post-tanh RMS / max |g|); mean gain [ms mm ps pm]; pre-tanh gate RMS; slice/meta gate RMS")
    for i, block in enumerate(model.blocks):
        bm = mod[:, i]  # [t, 4, width]
        gains = (1 + torch.tanh(0.5 * bm[:, [0, 2]])).square()
        gates = torch.tanh(bm[:, list(GATE_ROWS)])
        reads = [f"{g.square().mean().sqrt():.3f} / {g.abs().max():.2f}" for g in gates.unbind(1)]
        raw_rms = " / ".join(f"{g.square().mean().sqrt():.3f}" for g in bm[:, list(GATE_ROWS)].unbind(1))
        gm = " ".join(f"{v:.2f}" for g in gains.unbind(1) for v in (g[..., :TOKEN_DIM].mean(), g[..., TOKEN_DIM:].mean()))
        lanes = "   ".join(f"{g[..., :TOKEN_DIM].square().mean().sqrt():.3f} / {g[..., TOKEN_DIM:].square().mean().sqrt():.3f}" for g in gates.unbind(1))
        print(f"{i:2d} {'conv' if block.is_conv else 'attn'} " + "   ".join(reads) + f"   g [{gm}]   raw {raw_rms}   slice/meta {lanes}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
