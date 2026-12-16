import copy
import math

import torch
from conftest import PAIR, needs_cuda, open_gates
from usuitrack.frame import is_full, rank

from nanodit.data import pad_sequences
from nanodit.model import NULL_TOKENS, SEQ_DIM, DiT, Prompt
from nanodit.objective import flow_loss, noisy, target
from nanodit.optim import build_optimizers


def test_split_covers_every_parameter_once_and_routes_by_role():
    model = DiT(torch.randn(NULL_TOKENS, SEQ_DIM), depth=2, width=512, layout=PAIR)
    matrix, fallback = build_optimizers(model, 1e-3, 0.95, 0.1, 1e-3)
    names = {id(p): n for n, p in model.named_parameters()}
    usui = {names[id(p)] for g in matrix.param_groups for p in g["params"]}
    adam = {names[id(p)] for g in fallback.param_groups for p in g["params"]}
    assert usui | adam == set(names.values()) and not usui & adam
    assert all(model.get_parameter(n).ndim in (2, 3) for n in usui)
    assert {"null_tokens", "ada_proj.1.bias", "patch_embed.bias", "blocks.1.q_norm.weight", "blocks.1.null_key", "blocks.1.mlp_norm.weight", "blocks.0.conv_sink"} <= adam
    assert {"ada_proj.1.weight", "ada_blocks", "blocks.1.qkv.weight", "blocks.1.gate.weight", "blocks.0.out.weight", "blocks.0.conv_in.weight", "blocks.0.conv_weight", "patch_embed.weight"} <= usui
    assert all(g["side"] == "right" for g in matrix.param_groups)
    for g in matrix.param_groups:
        for p in g["params"]:
            assert g["max_norm"] == math.sqrt(p.shape[-2])
            if p.ndim == 3:
                assert is_full(p.shape[-2:], rank(p.shape[-2:], g["rank_fraction"]))
            else:
                assert g["rank_fraction"] == 0.1
    # Neutral identity init: per-block ada_blocks starts at exact zero (moved from zero under max_norm),
    # while every non-zero Usui matrix starts at ~0.5 * max_norm (INIT_SCALE = 0.5).
    assert model.ada_blocks.abs().max().item() == 0.0
    for g in matrix.param_groups:
        ceiling = g["max_norm"]
        for p in g["params"]:
            if p is model.ada_blocks:
                continue
            ratios = torch.linalg.vector_norm(p.detach().float(), dim=(-2, -1)) / ceiling
            assert (ratios > 0.45).all() and (ratios < 0.55).all(), (names[id(p)], ratios)


@needs_cuda
def test_the_first_step_moves_only_what_the_zero_gates_leave_a_gradient():
    torch.manual_seed(0)
    model = DiT(torch.randn(NULL_TOKENS, SEQ_DIM), depth=2, width=512, layout=PAIR).cuda().bfloat16()
    fallback_lr = 1e-3
    optimizers = build_optimizers(model, 3e-3, 0.95, 0.1, fallback_lr)
    tracked = {id(p) for g in optimizers[0].param_groups for p in g["params"]}
    matrices = {n: p.detach().clone() for n, p in model.named_parameters() if id(p) in tracked}
    train_step(model, optimizers, *batch(0))
    # F = c(t)·x_t at init: the loss reaches ada_blocks through the gate rows, and nothing else, since every other
    # tracked matrix sits behind a zero gate: its gradient is exactly zero, so it does not move
    stepped = {n for n, p in model.named_parameters() if "moment" in optimizers[0].state.get(p, {})}
    assert len(matrices) > 10 and stepped == set(matrices)
    assert model.ada_blocks.float().norm().item() > 1e-2  # moved from exact zero under max_norm
    assert optimizers[0].state[model.ada_blocks]["moment"].float().norm().item() > 0
    # Every other tracked matrix had zero gradient: its moment stays zero, and its direction does not move
    # (any ~0.1-0.6% norm shift is strictly the absolute ceiling clamping a Gaussian draw slightly above sqrt(fan_out))
    for n, before in matrices.items():
        if n == "ada_blocks":
            continue
        p = model.get_parameter(n)
        assert optimizers[0].state[p]["moment"].abs().max().item() == 0.0, n
        p_flat, b_flat = p.float().flatten(-2), before.float().flatten(-2)
        cos = ((p_flat * b_flat).sum(-1) / (p_flat.norm(dim=-1) * b_flat.norm(dim=-1))).min().item()
        assert cos > 1 - 1e-4, (n, cos)
    # On step 2 (step 1 had zero gradient, so AdamW's step-2 bias correction scales sign(g) by ~0.744 * fallback_lr)
    train_step(model, optimizers, *batch(1))
    expected = fallback_lr * ((1 - 0.9) / (1 - 0.9**2)) / math.sqrt((1 - 0.999) / (1 - 0.999**2))
    assert abs(model.ada_proj[1].bias.float().abs().mean().item() / expected - 1) < 0.05


def trained_model(steps=2):
    """A depth-2 bf16 model with open gates (so every matrix gets a gradient), stepped `steps` times."""
    torch.manual_seed(0)
    model = DiT(torch.randn(NULL_TOKENS, SEQ_DIM), depth=2, width=512, layout=PAIR).cuda()
    open_gates(model)
    model.bfloat16()
    optimizers = build_optimizers(model, 3e-3, 0.95, 0.1, 1e-3)
    for _ in range(steps):
        train_step(model, optimizers, *batch(0))
    return model, optimizers


def batch(seed):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(8, 2, 32, 32, generator=g)
    tokens, mask = pad_sequences([torch.randn(2 + i % 4, SEQ_DIM, generator=g) for i in range(8)], torch.float32)
    return x.cuda(), Prompt(tokens, mask).to("cuda", torch.float32)


def train_step(model, optimizers, x, prompt, micro_batch=8):
    for i in range(0, len(x), micro_batch):
        loss, *_ = flow_loss(model, x[i : i + micro_batch], prompt.rows(i, i + micro_batch), shift=1.0)
        (loss * micro_batch / len(x)).backward()
    for optimizer in optimizers:
        optimizer.step()
        optimizer.zero_grad()


@needs_cuda
def test_tracked_matrices_have_no_gradient_and_still_move():
    model, optimizers = trained_model(steps=0)
    qkv = model.blocks[1].qkv.weight
    before = qkv.detach().clone()
    train_step(model, optimizers, *batch(0))
    train_step(model, optimizers, *batch(1))
    assert qkv.grad is None and not qkv.requires_grad
    assert not torch.equal(qkv, before)
    assert optimizers[0].state[qkv]["frame"].shape[-1] == rank(qkv.shape, 0.1)
    assert model.ada_proj[1].bias.requires_grad  # fallback parameters keep their gradients


@needs_cuda
def test_the_production_layout_trains_a_step():
    torch.manual_seed(0)
    model = DiT(torch.randn(NULL_TOKENS, SEQ_DIM), depth=4, width=512).cuda().bfloat16()
    open_gates(model)
    optimizers = build_optimizers(model, 3e-3, 0.95, 0.1, 1e-3)
    conv, caption = model.blocks[0].conv_weight.detach().clone(), model.blocks[2].cross_kv.weight.detach().clone()
    train_step(model, optimizers, *batch(0))
    assert not torch.equal(model.blocks[0].conv_weight, conv) and not torch.equal(model.blocks[2].cross_kv.weight, caption)


@needs_cuda
def test_accumulated_micro_batches_give_the_full_batch_fallback_gradient():
    x, prompt = batch(0)
    grads = []
    for micro_batch in (8, 2):
        torch.manual_seed(1)
        model = DiT(torch.randn(NULL_TOKENS, SEQ_DIM), depth=2, width=512, layout=PAIR).cuda()
        open_gates(model)
        build_optimizers(model.bfloat16(), 3e-3, 0.95, 0.1, 1e-3)
        torch.manual_seed(2)  # t, ε and dropout draws differ with the split, so fix the inputs instead
        t, eps = torch.rand(8, device="cuda"), torch.randn_like(x)
        for i in range(0, 8, micro_batch):
            sl = slice(i, i + micro_batch)
            x_t = noisy(x[sl], eps[sl], t[sl])
            loss = (model(x_t, t[sl], prompt.rows(i, i + micro_batch)) - target(x[sl], eps[sl], x_t)).square().mean()
            (loss * micro_batch / 8).backward()
        grads.append(model.blocks[0].mlp_norm.weight.grad.clone())
    # bf16 sums the split batch in a different order, so equal only up to rounding; a lost or doubled
    # micro-batch would be off by tens of percent
    assert grads[0].abs().max() > 0 and (grads[0].float() - grads[1].float()).norm() < 0.03 * grads[0].float().norm()  # measured 0.003


@needs_cuda
def test_checkpoint_round_trip_continues_exactly_where_training_left_off():
    model, optimizers = trained_model()
    state = copy.deepcopy((model.state_dict(), [o.state_dict() for o in optimizers]))  # state_dict() aliases live tensors
    torch.manual_seed(5)
    train_step(model, optimizers, *batch(1))  # the uninterrupted run

    restored = DiT(torch.zeros(NULL_TOKENS, SEQ_DIM), depth=2, width=512, layout=PAIR).cuda().bfloat16()
    restored.load_state_dict(state[0])
    resumed = build_optimizers(restored, 3e-3, 0.95, 0.1, 1e-3)
    for optimizer, saved in zip(resumed, state[1]):
        optimizer.load_state_dict(saved)
    qkv = restored.blocks[1].qkv
    assert not qkv.basis.requires_grad  # reads the loaded frame, no refit pending
    assert torch.equal(qkv.basis, resumed[0].state[qkv.weight]["frame"])
    torch.manual_seed(5)
    train_step(restored, resumed, *batch(1))
    for (name, a), (_, b) in zip(model.named_parameters(), restored.named_parameters()):
        assert torch.equal(a, b), name  # the stochastic rounding draws repeat under the same seed


@needs_cuda
def test_no_tracked_norm_grows_past_its_ceiling():
    torch.manual_seed(0)
    model = DiT(torch.randn(NULL_TOKENS, SEQ_DIM), depth=2, width=512, layout=PAIR).cuda()
    open_gates(model)
    model.bfloat16()
    optimizers = build_optimizers(model, 0.1, 0.95, 0.1, 1e-3)
    for seed in range(20):
        train_step(model, optimizers, *batch(seed))
    # unbounded, these 20 steps grow tracked norms well past sqrt(fan_out); bf16 rounds the clipped norm by up to 2e-3
    for group in optimizers[0].param_groups:
        ceiling = group["max_norm"]
        for p in group["params"]:
            norms = torch.linalg.vector_norm(p.detach().float(), dim=(-2, -1))
            assert (norms / ceiling < 1 + 2e-3).all()
