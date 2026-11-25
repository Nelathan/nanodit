"""Score a run's checkpoint as training scores it (same loss, noise and t rule, the config's eval seed and micro-batch)
on one eval set at one resolution, under the code it runs from: the held-out or Lunara set again after the score
changed, or a set at another resolution, such as Lunara's fused shard (`precompute_lunara.py`) at 128 or 256 px.
Appends to RUN_DIR/score_NAME_RESOLUTION.jsonl, apart from the scores training writes.

usage: score_checkpoint.py RUN_DIR STEP EVAL_SET RESOLUTION NAME
"""
import sys
from pathlib import Path

import torch

from train import append_jsonl, score, score_rows, load_run


def main(run_dir: str, step: int, eval_set: str, resolution: int, name: str) -> None:
    run = Path(run_dir)
    device = torch.device("cuda")
    cfg, model = load_run(run, step, device, torch.bfloat16)
    scores = score(model, *score_rows(eval_set, resolution, cfg.eval_seed), cfg.micro_batch, device)
    append_jsonl(run / f"score_{name}_{resolution}.jsonl", dict(step=step) | scores)
    print(f"{run.name} step {step}, {name} at {resolution}: loss {scores['loss']:.4f}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4]), sys.argv[5])
