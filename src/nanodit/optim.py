"""Optimizers: UsuiTrack for 2-D Linear weights and stacked 3-D grouped conv weights, StochasticAdamW for the rest."""

import math

from torch import nn
from usuitrack import Molegrad, StochasticAdamW, UsuiTrack

# Tables, the null prompt's tokens and the attention sink's null keys are not shared linear maps.
USUI_EXCLUDED = ("table", "null")


def build_optimizers(model: nn.Module, usui_lr: float, beta: float, rank_fraction: float, fallback_lr: float) -> tuple[UsuiTrack, StochasticAdamW]:
    """UsuiTrack for 2-D Linear weights and 3-D stacked grouped-conv weights `[groups, c_out, c_in*9]`,
    StochasticAdamW (AdamW whose bf16 updates round stochastically) for everything else (1-D, biases, tables, null
    tokens), at its defaults without weight decay.
    Molegrad is attached to the model (which must already be on its device), wrapping tracked Linears so they never
    form a full `.grad`; full-space non-Linear stacks (the grouped conv) remain on autograd and step in UsuiTrack's
    full space.
    Every Usui group takes `step_rule="fixed"` (shape-scaled spectral step, so zero-initialized matrices like
    `ada.1` move from step 1) with random frames and absolute Frobenius ceiling `sqrt(fan_out)` per 2-D matrix slice."""
    by_ceiling: dict[int, list[nn.Parameter]] = {}
    fallback = []
    for name, param in model.named_parameters():
        if param.ndim in (2, 3) and not any(key in name for key in USUI_EXCLUDED):
            by_ceiling.setdefault(param.shape[-2], []).append(param)
        else:
            fallback.append(param)
    groups = [
        {"params": params, "step_rule": "fixed", "frame_init": "random", "norm_bounds": (None, math.sqrt(fan_out))}
        for fan_out, params in by_ceiling.items()
    ]
    matrix = UsuiTrack(groups, lr=usui_lr, beta=beta, rank_fraction=rank_fraction, diagnostics=True)
    Molegrad(model, matrix)
    return matrix, StochasticAdamW(fallback, lr=fallback_lr, weight_decay=0.0)
