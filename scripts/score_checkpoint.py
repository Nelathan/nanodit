"""Score a finished run's checkpoint on a joined eval set at another resolution: how a position code, trained at 128 px,
carries to a bigger token grid. Same loss, noise and t rule as the training score; appends to RUN_DIR/score_<res>.jsonl.
The eval set is the fused shard of `precompute_lunara.py`, which holds both resolutions.

usage: score_checkpoint.py RUN_DIR STEP EVAL_SET RESOLUTION
"""
import sys
import tomllib
from pathlib import Path

import torch
from safetensors.torch import load_file

from train import Config, append_jsonl, build_model, score, score_rows

BATCH = 16


def main(run_dir: str, step: int, eval_set: str, resolution: int) -> None:
    run = Path(run_dir)
    with open(run / "config.toml", "rb") as f:
        cfg = Config(**tomllib.load(f))
    device = torch.device("cuda")
    model = build_model(cfg, device, torch.bfloat16)
    model.load_state_dict(load_file(run / "checkpoints" / f"step_{step:07d}" / "model.safetensors"))
    scores = score(model, *score_rows(eval_set, resolution, cfg.eval_seed), BATCH, device)
    append_jsonl(run / f"score_{resolution}.jsonl", dict(step=step) | scores)
    print(f"{run.name} step {step} at {resolution}: loss {scores['loss']:.4f}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4]))
