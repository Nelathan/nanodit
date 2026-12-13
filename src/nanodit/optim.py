"""Optimizers: UsuiTrack for 2-D Linear weights and stacked 3-D linear/conv stacks, StochasticAdamW for the rest."""

import math

from torch import nn
from usuitrack import Molegrad, StochasticAdamW, UsuiTrack

# The null prompt's tokens and the attention sink's null keys are not shared linear maps.
USUI_EXCLUDED = ("null",)


def build_optimizers(model: nn.Module, usui_lr: float, beta: float, rank_fraction: float, fallback_lr: float) -> tuple[UsuiTrack, StochasticAdamW]:
    """UsuiTrack for 2-D Linear weights and 3-D stacked linear/conv maps (`conv_weight` `[groups, c_out, c_in*9]`,
    `ada_blocks` `[depth, N_MOD * width, ADA_DIM]`), StochasticAdamW (AdamW whose bf16 updates round stochastically)
    for everything else (1-D, biases, null tokens, null keys), at its defaults without weight decay.
    Molegrad is attached to the model (which must already be on its device), wrapping tracked Linears so they never
    form a full `.grad`; 3-D non-Linear stacks (`conv_weight`, `ada_blocks`) step in UsuiTrack's full space
    (`rank_fraction=1.0`) on standard autograd.
    Every Usui group sets `max_norm = sqrt(fan_out)` per 2-D matrix slice, giving angular step `lr * max_norm` (moving
    zero-initialized matrices like `ada_blocks` from step 1) and radial Frobenius cap `<= max_norm`."""
    by_group: dict[tuple[int, bool], list[nn.Parameter]] = {}
    fallback = []
    for name, param in model.named_parameters():
        if param.ndim in (2, 3) and not any(key in name for key in USUI_EXCLUDED):
            by_group.setdefault((param.shape[-2], param.ndim == 3), []).append(param)
        else:
            fallback.append(param)
    groups = [
        {"params": params, "max_norm": math.sqrt(fan_out), **({"rank_fraction": 1.0} if is_stack else {})}
        for (fan_out, is_stack), params in by_group.items()
    ]
    matrix = UsuiTrack(groups, lr=usui_lr, beta=beta, rank_fraction=rank_fraction, diagnostics=True)
    Molegrad(model, matrix)
    return matrix, StochasticAdamW(fallback, lr=fallback_lr, weight_decay=0.0)
