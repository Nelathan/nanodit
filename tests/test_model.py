import copy

import pytest
import torch
import torch.nn.functional as F

from conftest import PAIR, needs_cuda, open_gates
from nanodit.data import pad_sequences
from nanodit.model import ADA_DIM, Block, CONV_GROUP, DiT, GATE_ROWS, HEAD_DIM, N_MOD, NULL_TOKENS, Prompt, SEQ_DIM, TOKEN_DIM, apply_rope, c_in, clean_skip, hold, linear_skip, patchify, rope_angles, unpatchify


@pytest.mark.parametrize("size, tokens", [(128, 64), (256, 256)])
def test_output_shape_and_token_count(model, prompt, size, tokens):
    x = torch.randn(3, 2, size // 2, size // 2)
    assert patchify(x)[0].shape == (3, tokens, 128)
    assert model(x, torch.rand(3), prompt).shape == x.shape


def test_patchify_roundtrip():
    x = torch.randn(2, 2, 64, 64)
    tokens, h, w = patchify(x)
    assert torch.equal(unpatchify(tokens, h, w), x)


def test_patchify_places_each_latent_pixel_in_its_token_and_channel():
    # Non-square: 4 x 6 tokens. Pixel (channel 1, row 19, col 42) is in patch (2, 5), at offset (3, 2) inside it.
    x = torch.zeros(1, 2, 32, 48)
    x[0, 1, 19, 42] = 1
    tokens, h, w = patchify(x)
    assert (h, w) == (4, 6)
    expected = torch.zeros(1, 24, 128)
    expected[0, 2 * 6 + 5, 1 * 64 + 3 * 8 + 2] = 1
    assert torch.equal(tokens, expected)
    assert torch.equal(unpatchify(tokens, h, w), x)


def test_output_is_the_linear_prediction_at_init(model, prompt):
    """The stream's first 128 channels start as k(t)·x_t and the zero gates add nothing, so writes = 0 and F = c(t)·x_t."""
    x, t = torch.randn(3, 2, 64, 64), torch.rand(3)
    expected = linear_skip(t)[:, None, None, None] * x
    assert torch.allclose(model(x, t, prompt), expected, rtol=1e-6)
    # s0 is subtracted in model dtype before .float(), so bf16 init cancels bitwise to fp32 c(t)·x_t
    assert torch.equal(copy.deepcopy(model).bfloat16()(x, t, prompt), expected)


def test_the_linear_skip_is_the_regression_of_the_target_on_the_input():
    """For unit-variance latents, c(t) is the slope of T = x_t - v on x_t: the trunk is left only the part of the
    target that is not a multiple of its input."""
    gen = torch.Generator().manual_seed(0)
    x, eps = torch.randn(2, 1_000_000, generator=gen)
    for t in (0.1, 0.5, 0.84):
        x_t = (1 - t) * x + t * eps
        T = x_t - (eps - x)
        assert abs((T * x_t).sum() / x_t.square().sum() - linear_skip(torch.tensor(t))) < 0.01


def test_patch_embed_fills_the_meta_channels_only(model):
    assert model.patch_embed.weight.shape == (512 - TOKEN_DIM, TOKEN_DIM) and (model.patch_embed.bias == 0).all()


def test_output_reads_c_in_scaled_writes_over_linear_skip(model, prompt):
    open_gates(model)
    seen = {}
    model.blocks[0].register_forward_pre_hook(lambda module, args: seen.update(s0=args[0][..., :TOKEN_DIM]))
    model.blocks[-1].register_forward_hook(lambda module, args, out: seen.update(stream=out))
    x, t = torch.randn(3, 2, 64, 64), torch.rand(3)
    out = model(x, t, prompt)
    expected_s0 = clean_skip(t)[:, None, None] * patchify(x)[0]
    torch.testing.assert_close(seen["s0"], expected_s0)
    writes = unpatchify((seen["stream"][..., :TOKEN_DIM] - seen["s0"]).float(), 8, 8)
    assert writes.abs().max() > 0
    expected = linear_skip(t)[:, None, None, None] * x.float() + c_in(t)[:, None, None, None] * writes
    assert torch.equal(out, expected)
    torch.testing.assert_close(clean_skip(torch.tensor([0.0, 0.5, 1.0])), torch.tensor([1.0, 1.0, 0.0]))
    torch.testing.assert_close(c_in(torch.tensor([0.0, 0.5, 1.0])), torch.tensor([1.0, 2.0**0.5, 1.0]))


def test_modulation_starts_at_zero(model):
    assert N_MOD == 4  # scale and gate per branch, no shift
    assert model.ada_blocks.shape == (len(model.blocks), N_MOD * model.width, ADA_DIM)
    assert (model.ada_blocks == 0).all()


def test_perblock_bounded_read_gains_and_additive_meta_write(model, prompt):
    model.ada_proj[1].weight.data.zero_()
    model.ada_proj[1].bias.data.fill_(1.0)  # z = ones(B, ADA_DIM), unit RMS
    w = model.ada_blocks.data.view(len(model.blocks), N_MOD, model.width, ADA_DIM)
    # block 0: mixer slice scale -> -inf (gain 0), meta -> 0 (gain 1); MLP slice -> +inf (gain 4), meta -> 0 (gain 1)
    w[0, 0, :TOKEN_DIM] = -5.0
    w[0, 2, :TOKEN_DIM] = 5.0
    seen = {}
    block = model.blocks[0]
    block.register_forward_pre_hook(lambda m, args: seen.__setitem__("x_in", args[0].clone()))
    block.conv_in.register_forward_pre_hook(lambda m, args: seen.__setitem__("mixer_y", args[0].clone()))
    block.w_gate.register_forward_pre_hook(lambda m, args: seen.__setitem__("mlp_y", args[0].clone()))
    model(torch.randn(2, 2, 64, 64), torch.rand(2), prompt.rows(0, 2))
    x_in = seen["x_in"]
    torch.testing.assert_close(seen["mixer_y"][..., :TOKEN_DIM], torch.zeros_like(x_in[..., :TOKEN_DIM]))
    torch.testing.assert_close(seen["mixer_y"][..., TOKEN_DIM:], x_in[..., TOKEN_DIM:])
    torch.testing.assert_close(seen["mlp_y"][..., :TOKEN_DIM], 4.0 * x_in[..., :TOKEN_DIM])
    torch.testing.assert_close(seen["mlp_y"][..., TOKEN_DIM:], x_in[..., TOKEN_DIM:])

    torch.manual_seed(0)
    x = torch.cat([torch.randn(2, 4, TOKEN_DIM), hold(torch.randn(2, 4, 512 - TOKEN_DIM))], dim=-1)
    delta = torch.randn_like(x)
    torch.testing.assert_close(Block.write(x, torch.zeros_like(x)), x)
    mid = Block.write(x, 0.5 * delta)
    torch.testing.assert_close(mid[..., :TOKEN_DIM], x[..., :TOKEN_DIM] + 0.5 * delta[..., :TOKEN_DIM])
    torch.testing.assert_close(mid[..., TOKEN_DIM:], hold(x[..., TOKEN_DIM:] + 0.5 * delta[..., TOKEN_DIM:]))


def test_the_text_enters_at_unit_rms_whatever_its_scale(model, prompt):
    open_gates(model)
    x, t = torch.randn(3, 2, 64, 64), torch.rand(3)
    base = model(x, t, prompt)
    assert (model(x, t, Prompt(3 * prompt.tokens, prompt.mask)) - base).norm() < 1e-4 * base.norm()  # equal up to fp32 rounding in the norm


def test_text_and_timestep_condition_the_network_once_trained(model, prompt):
    # Open the gates so the blocks reach F, then check every input does.
    open_gates(model)
    x, t = torch.randn(3, 2, 64, 64), torch.rand(3)
    base = model(x, t, prompt)
    assert not torch.equal(base, x)
    assert not torch.allclose(base, model(x, t, Prompt(*(a.flip(0) for a in prompt))))
    assert not torch.allclose(base, model(x, 1 - t, prompt))
    assert not torch.allclose(base, model(x.flip(-1), t, prompt))


def test_bf16_network_takes_fp32_inputs_and_returns_fp32_close_to_the_fp32_network(model, prompt):
    open_gates(model)
    x, t = torch.randn(3, 2, 64, 64), torch.rand(3)
    reference = model(x, t, prompt)
    out = copy.deepcopy(model).bfloat16()(x, t, prompt)
    assert out.dtype == torch.float32 and out.shape == x.shape
    assert (out - reference).norm() < 0.02 * reference.norm()  # measured 0.007


@needs_cuda
def test_gradient_reaches_every_zero_init_role(model, prompt):
    model, prompt = model.cuda(), prompt.to("cuda", torch.float32)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    x, t = torch.randn(3, 2, 64, 64, device="cuda"), torch.rand(3, device="cuda")
    for _ in range(4):
        loss = (model(x, t, prompt) - 1).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    conv_block, block = model.blocks
    ada_w = model.ada_blocks.view(len(model.blocks), N_MOD, 512, ADA_DIM)
    assert ada_w[:, list(GATE_ROWS)].abs().max() > 0
    assert model.ada_proj[1].weight.grad.abs().max() > 0
    assert block.qkv.weight.grad.abs().max() > 0 and conv_block.conv_weight.grad.abs().max() > 0  # behind the gates, reached once they opened
    assert conv_block.conv_sink.grad.abs().max() > 0
    assert block.cross_kv.weight.grad.abs().max() > 0


def test_the_token_states_condition_the_network_and_padding_does_not(model, prompt):
    open_gates(model)
    x, t = torch.randn(3, 2, 64, 64), torch.rand(3)
    base = model(x, t, prompt)
    assert not torch.allclose(base, model(x, t, prompt._replace(tokens=prompt.tokens.flip(0))))
    noise = torch.randn_like(prompt.tokens) * ~prompt.mask[..., None]  # garbage where the mask is false
    assert torch.equal(base, model(x, t, prompt._replace(tokens=prompt.tokens + noise)))


def test_a_caption_is_the_same_alone_and_padded_in_a_batch(model, prompt):
    open_gates(model)
    x, t = torch.randn(3, 2, 64, 64), torch.rand(3)
    batched = model(x, t, prompt)
    n = int(prompt.mask[2].sum())
    alone = Prompt(prompt.tokens[2:, :n], prompt.mask[2:, :n])
    assert torch.allclose(model(x[2:], t[2:], alone), batched[2:], atol=1e-5)


def test_a_caption_with_no_tokens_is_the_null_prompt(model, prompt):
    open_gates(model)
    x, t = torch.randn(3, 2, 64, 64), torch.rand(3)
    empty = prompt._replace(mask=prompt.mask & torch.tensor([True, False, True])[:, None])
    out = model(x, t, empty)
    assert out.isfinite().all()
    assert torch.allclose(out[1], model(x[1:2], t[1:2], model.null_prompt(1, prompt.tokens.shape[1]))[0], atol=1e-5)
    assert torch.allclose(out[[0, 2]], model(x, t, prompt)[[0, 2]], atol=1e-5)


class TestRope:
    """With the same q and k vector at every token, logits depend on position only through RoPE."""

    def logits(self, q_vec, k_vec, h=6, w=6):
        cos, sin = rope_angles(h, w)
        q = apply_rope(q_vec.expand(1, 1, h * w, HEAD_DIM), cos, sin)
        k = apply_rope(k_vec.expand(1, 1, h * w, HEAD_DIM), cos, sin)
        return (q[..., :, None, :] * k[..., None, :, :])

    def test_logits_depend_on_relative_position_only(self):
        q, k = torch.randn(HEAD_DIM), torch.randn(HEAD_DIM)
        logit = self.logits(q, k).sum(-1)[0, 0].view(6, 6, 6, 6)  # [r_q, c_q, r_k, c_k]
        assert torch.allclose(logit[0, 0, 1, 2], logit[3, 2, 4, 4], atol=1e-5)
        assert not torch.allclose(logit[0, 0, 1, 2], logit[0, 0, 2, 2], atol=1e-3)
        assert not torch.allclose(logit[0, 0, 1, 2], logit[0, 0, 1, 3], atol=1e-3)

    def test_rows_and_columns_use_separate_dims(self):
        # Row-only displacement leaves the column dims' contribution unchanged, and vice versa.
        q, k = torch.randn(HEAD_DIM), torch.randn(HEAD_DIM)
        pairwise = self.logits(q, k)[0, 0].view(6, 6, 6, 6, HEAD_DIM)
        quarter = HEAD_DIM // 4  # row angle dims are [0:q] and [2q:3q], column [q:2q] and [3q:4q]
        col_dims = list(range(quarter, 2 * quarter)) + list(range(3 * quarter, 4 * quarter))
        col_logit = pairwise[..., col_dims].sum(-1)
        assert torch.allclose(col_logit[0, 0, 0, 0], col_logit[0, 0, 3, 0], atol=1e-5)
        assert not torch.allclose(col_logit[0, 0, 0, 0], col_logit[0, 0, 0, 3], atol=1e-3)


def test_a_branch_adds_at_most_its_gate_however_large_its_weights(model, prompt):
    open_gates(model)
    x, t = torch.randn(3, 2, 64, 64), torch.rand(3)
    base = model(x, t, prompt)
    for block in model.blocks:
        block.w_down.weight.data *= 1e3  # the mixers have no branch norm: the conv's sits on its read, attention's per head
    assert torch.allclose(model(x, t, prompt), base, atol=1e-3)  # the post-norm removes the weights' scale


def test_mlp_norm_scales_slice_and_meta_separately_over_shared_rms(model):
    norm = model.blocks[0].mlp_norm
    assert norm.weight.shape == (2,) and torch.equal(norm.weight, torch.ones(2))
    torch.manual_seed(0)
    h = torch.randn(2, 4, model.width)
    norm.weight.data.copy_(torch.tensor([0.25, 2.5]))
    out = norm(h)
    rms = h.square().mean(-1, keepdim=True).sqrt()
    torch.testing.assert_close(out[..., :TOKEN_DIM], 0.25 * h[..., :TOKEN_DIM] / rms)
    torch.testing.assert_close(out[..., TOKEN_DIM:], 2.5 * h[..., TOKEN_DIM:] / rms)
    # shared RMS denominator: scaling meta up shrinks the slice output (token-level slice abstention preserved)
    h_big_meta = torch.cat([h[..., :TOKEN_DIM], 10.0 * h[..., TOKEN_DIM:]], dim=-1)
    assert norm(h_big_meta)[..., :TOKEN_DIM].abs().max() < 0.2 * out[..., :TOKEN_DIM].abs().max()


def build(**kw):
    torch.manual_seed(0)
    return DiT(torch.randn(NULL_TOKENS, SEQ_DIM), depth=4, width=512, **kw)


CONV, ATTN = "conv", "attn"


@pytest.mark.parametrize("layout, convs", [((ATTN,), [0] * 4), ((CONV, ATTN), [1, 0, 1, 0]), ((CONV, CONV, ATTN), [1, 1, 0, 1]), ((CONV, ATTN, CONV), [1, 0, 1, 1])])
def test_the_layout_repeats_to_the_depth_and_the_last_repeat_is_cut_short(layout, convs):
    assert [int(b.is_conv) for b in build(layout=layout).blocks] == convs


def test_the_default_layout_puts_attention_third_of_every_four_blocks():
    assert [int(b.is_conv) for b in build().blocks] == [1, 1, 0, 1]


def test_a_caption_reaches_the_network_only_through_attention():
    with pytest.raises(AssertionError):
        build(layout=(CONV,))
    model = build(layout=PAIR)
    open_gates(model)
    x, t = torch.randn(3, 2, 64, 64), torch.rand(3)
    tokens, mask = pad_sequences([torch.randn(n, SEQ_DIM) for n in (5, 3, 2)], torch.float32)
    prompt = Prompt(tokens, mask)
    assert not torch.allclose(model(x, t, prompt), model(x, t, prompt._replace(tokens=prompt.tokens.flip(0))))


def test_attention_uses_grouped_key_value_heads_and_a_quarter_of_the_rotary_frequencies():
    block = build(layout=(CONV, ATTN)).blocks[1]
    assert (block.heads, block.kv_heads) == (8, 2) and block.qkv.weight.shape == (512 + 2 * 2 * HEAD_DIM, 512)
    assert block.cross_kv.weight.shape == (2 * 2 * HEAD_DIM, SEQ_DIM)  # the caption's keys share the grouping
    cos, sin = rope_angles(4, 4)
    assert sin[:, :4].abs().max() > 0 and sin[:, 4:16].eq(0).all() and sin[:, 16:20].abs().max() > 0 and sin[:, 20:].eq(0).all()  # 4 of 16 per axis


def conv_block_change(prompt, poke=None):
    """The first conv block's change to the stream, with the MLP gate closed so it is the mixer's alone; after `poke`
    edits the input, the change again."""
    model = build(layout=PAIR)
    open_gates(model)
    model.ada_blocks.data.view(len(model.blocks), N_MOD, model.width, ADA_DIM)[0, GATE_ROWS[1]] = 0
    seen = {}
    model.blocks[0].register_forward_hook(lambda module, args, out: seen.update(stream_in=args[0], stream_out=out))
    x, t = torch.randn(1, 2, 64, 64), torch.rand(1)
    model(x, t, prompt.rows(0, 1))
    first = seen["stream_out"] - seen["stream_in"]
    if poke is None:
        return first, None
    poke(x)
    model(x, t, prompt.rows(0, 1))
    return first, seen["stream_out"] - seen["stream_in"]


def test_every_block_reads_the_meta_channels_at_unit_rms_after_writes(prompt):
    """The read takes the stream as it is, so the meta channels must enter every block held."""
    torch.manual_seed(0)
    model = DiT(torch.randn(NULL_TOKENS, SEQ_DIM), depth=6, width=512)
    open_gates(model)
    seen = []
    for block in model.blocks:
        block.register_forward_pre_hook(lambda m, args: seen.append(args[0][..., TOKEN_DIM:]))
    model(torch.randn(3, 2, 64, 64), torch.rand(3), prompt)
    assert len(seen) == 6
    for meta in seen:
        torch.testing.assert_close(meta.square().mean(-1).sqrt(), torch.ones(meta.shape[:-1]), rtol=1e-3, atol=0)


def test_a_conv_block_writes_all_channels(prompt):
    change, _ = conv_block_change(prompt)
    assert change[..., :TOKEN_DIM].abs().amax((0, 1)).gt(0).all() and change[..., TOKEN_DIM:].abs().amax((0, 1)).gt(0).all()


def test_a_small_c_makes_a_small_conv_write(prompt):
    """C scaled by 1e-3 scales the write with it; a branch norm after `out` would scale it back to unit RMS."""
    model = build(layout=PAIR)
    open_gates(model)
    block = model.blocks[0]
    model.ada_blocks.data.view(len(model.blocks), N_MOD, model.width, ADA_DIM)[0, GATE_ROWS[1]] = 0  # the MLP's gate: the change is the conv's alone
    block.conv_in.weight.data[:block.width] *= 1e-3  # C's rows
    seen = {}
    block.register_forward_hook(lambda module, args, out: seen.update(stream_in=args[0], stream_out=out))
    model(torch.randn(1, 2, 64, 64), torch.rand(1), prompt.rows(0, 1))
    assert 0 < (seen["stream_out"] - seen["stream_in"]).abs().max() < 0.02


def test_a_conv_block_mixes_only_neighbouring_tokens(prompt):
    def poke(x):
        x[0, :, 0:8, 0:8] += 1  # token (0, 0)
    first, second = conv_block_change(prompt, poke)
    moved = (second - first).abs().amax(-1).view(8, 8) > 0
    expected = torch.zeros(8, 8, dtype=torch.bool)
    expected[:2, :2] = True
    assert torch.equal(moved, expected)


def test_a_conv_channel_reads_the_channels_of_its_group_and_no_others():
    blk = build(layout=PAIR).blocks[0]
    ratio = blk.conv_groups // blk.conv_kv_groups
    x = torch.zeros(1, blk.conv_kv_groups * CONV_GROUP, 8, 8)
    x[0, CONV_GROUP + 5, 4, 4] = 1  # one channel of the second shared v group
    out = torch.nn.functional.conv2d(x, blk.conv_weight.view(512, CONV_GROUP, 3, 3), padding=1, groups=blk.conv_kv_groups)
    moved = out.abs().amax((0, 2, 3)) > 0
    expected = torch.zeros(512, dtype=torch.bool)
    expected[ratio * CONV_GROUP : 2 * ratio * CONV_GROUP] = True
    assert torch.equal(moved, expected)


@torch.no_grad()
def test_conv_soft_floor_isolates_groups_and_preserves_quiet_reads(prompt):
    """Per-group soft-floor RMSNorm bounds loud groups independently without crushing sibling groups, and keeps quiet
    neighborhoods small instead of re-inflating them to unit RMS."""
    model = build(layout=PAIR)
    open_gates(model)
    block = model.blocks[0]
    torch.testing.assert_close(F.softplus(block.conv_sink), torch.full((block.width // CONV_GROUP,), 0.5))

    def capture_out_input(m):
        seen = {}
        h = m.blocks[0].out.register_forward_pre_hook(lambda mod, args: seen.__setitem__("cr", args[0].clone()))
        m(x, t, prompt.rows(0, 1))
        h.remove()
        return seen["cr"]

    torch.manual_seed(0)
    x, t = torch.randn(1, 2, 64, 64), torch.rand(1)
    base_cr = capture_out_input(model)

    # Loud group 0 must not crush groups 1..G-1, and group 0 stays strictly bounded by the norm.
    loud = copy.deepcopy(model)
    loud.blocks[0].conv_weight.data[0] *= 1e3
    loud_cr = capture_out_input(loud)
    torch.testing.assert_close(loud_cr[..., CONV_GROUP:], base_cr[..., CONV_GROUP:])
    assert loud_cr[..., :CONV_GROUP].abs().max() < 20 * base_cr[..., :CONV_GROUP].abs().max()

    # Quiet neighborhoods stay small under the soft floor (unlike bare RMSNorm, which re-inflates to ~1).
    quiet = copy.deepcopy(model)
    quiet.blocks[0].conv_weight.data *= 1e-3
    quiet_cr = capture_out_input(quiet)
    assert quiet_cr.norm() < 5e-3 * base_cr.norm()

    # Driving the floor toward 0 recovers bare per-group RMSNorm on the same quiet read.
    quiet.blocks[0].conv_sink.data.fill_(-20.0)
    unfloored_cr = capture_out_input(quiet)
    assert unfloored_cr.norm() > 50 * quiet_cr.norm()


@torch.no_grad()
def test_joint_attention_reads_the_caption_and_ignores_its_padding(prompt):
    model = build(layout=PAIR)
    open_gates(model)
    x, t = torch.randn(3, 2, 64, 64), torch.rand(3)
    base = model(x, t, prompt)
    assert not torch.allclose(base, model(x, t, prompt._replace(tokens=prompt.tokens.flip(0))))
    noise = torch.randn_like(prompt.tokens) * ~prompt.mask[..., None]
    assert torch.allclose(base, model(x, t, prompt._replace(tokens=prompt.tokens + noise)), atol=1e-6)
    alone = model(x[2:], t[2:], prompt.rows(2, 3)._replace(tokens=prompt.tokens[2:, :2], mask=prompt.mask[2:, :2]))
    assert torch.allclose(base[2:], alone, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="flex_attention compiles on CUDA")
@torch.no_grad()  # the eval sampler and the score run the compiled blocks without gradients
def test_a_compiled_joint_block_gives_the_eager_output_without_gradients(prompt):
    eager = build(layout=PAIR).cuda().bfloat16()
    open_gates(eager)
    compiled = copy.deepcopy(eager)
    for block in compiled.blocks:
        block.compile()
    x, t, rows = torch.randn(3, 2, 64, 64).cuda(), torch.rand(3).cuda(), Prompt(*(a.cuda() for a in prompt))
    reference, eager32 = eager(x, t, rows), copy.deepcopy(eager).float()(x, t, rows)
    assert (compiled(x, t, rows) - reference).abs().max() <= 2 * (reference - eager32).abs().max()  # bf16's own error


@torch.no_grad()
def test_a_head_whose_null_key_outweighs_every_key_writes_next_to_nothing(prompt):
    """The stream a constant 50 on the meta channels, every query the same vector u, positive there and zero on the
    patch channels, and a null key along it: its logit outweighs the real keys' lse, so σ(lse − b) nearly closes each
    head, where the null key at zero leaves it open. A branch norm after `out` would scale a small write back to unit
    RMS; an exact zero would survive the norm, so the head is nearly closed, not shut."""
    changes = {}
    for along in (False, True):
        model = build(layout=PAIR)
        open_gates(model)
        block = model.blocks[1]
        ada_w = model.ada_blocks.data.view(len(model.blocks), N_MOD, model.width, ADA_DIM)
        ada_w[1, GATE_ROWS[1]] = 0  # the MLP's gate: the change is the attention's alone
        ada_w[0, list(GATE_ROWS)] = 0  # the conv block passes the stream through
        model.patch_embed.weight.data.zero_()
        model.patch_embed.bias.data.fill_(50.0)  # the meta channels 50 at every token, so y is positive there
        u = torch.rand(1, block.width)
        u[:, :TOKEN_DIM] = 0  # off the patch channels, so u · y > 0
        block.qkv.weight.data[:block.width] = u  # every query row the same u
        if along:
            block.null_key.data.fill_(1.5)
        seen = {}
        block.register_forward_hook(lambda module, args, out: seen.update(stream_in=args[0], stream_out=out))
        model(torch.randn(1, 2, 64, 64), torch.rand(1), prompt.rows(0, 1))
        changes[along] = (seen["stream_out"] - seen["stream_in"]).abs().max()
    assert changes[True] < 0.02 and changes[False] > 0.2  # INIT_SCALE=0.5 scales un-normed out(v) by 0.25x at init


def open_refiner(model):
    for block in model.refiner:
        block.attn_gate.data.fill_(0.5)
        block.mlp_gate.data.fill_(0.5)


@torch.no_grad()
def test_the_caption_refiner_starts_as_the_identity(prompt):
    text = F.rms_norm(prompt.tokens, (SEQ_DIM,))
    assert all(torch.equal(block(text, prompt.mask), text) for block in build().refiner)


@torch.no_grad()
def test_the_caption_refiner_mixes_a_captions_tokens_and_ignores_its_padding(prompt):
    model = build(layout=PAIR)
    open_gates(model), open_refiner(model)
    x, t = torch.randn(3, 2, 64, 64), torch.rand(3)
    base = model(x, t, prompt)
    noise = torch.randn_like(prompt.tokens) * ~prompt.mask[..., None]
    assert torch.allclose(base, model(x, t, prompt._replace(tokens=prompt.tokens + noise)), atol=1e-6)
    alone = model(x[2:], t[2:], Prompt(prompt.tokens[2:, :2], prompt.mask[2:, :2]))
    assert torch.allclose(base[2:], alone, atol=1e-5)
    text = F.rms_norm(prompt.tokens, (SEQ_DIM,))
    refined = model.refiner[0](text, prompt.mask)
    other = text.clone()
    other[0, 1] = torch.randn(SEQ_DIM)  # another second token changes the first token's refined state
    assert not torch.allclose(refined[0, 0], model.refiner[0](other, prompt.mask)[0, 0])
