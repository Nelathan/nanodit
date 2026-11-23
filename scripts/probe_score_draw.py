"""How evenly the score's seeded t draw covers (0, 1): per score set of a config, its Kolmogorov-Smirnov distance from
uniform against the 5 % critical value, its mean, and the draws in each tenth of t. CPU.

usage: probe_score_draw.py CONFIG.toml
"""
import sys
import tomllib

import torch

from train import Config, score_rows


def main(config: str) -> None:
    with open(config, "rb") as f:
        cfg = Config(**tomllib.load(f))
    for path, resolution in ((cfg.eval_set, cfg.resolution), (cfg.lunara_set, cfg.lunara_resolution)):
        t = score_rows(path, resolution, cfg.eval_seed)[3].flatten().double().sort().values
        n = len(t)
        ks = max((torch.arange(1, n + 1) / n - t).max().item(), (t - torch.arange(n) / n).max().item())
        print(f"{path}: {n} t, KS {ks:.4f} (5 % critical {1.36 / n**0.5:.4f}), mean {t.mean():.4f}, "
              f"per tenth {torch.histc(t, 10, 0, 1).int().tolist()}")


if __name__ == "__main__":
    main(sys.argv[1])
