"""The DiT of SPEC §2, §3 and §5."""

import math
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn.attention.flex_attention import AuxRequest, flex_attention

PATCH = 8
LATENT_CHANNELS = 2
TOKEN_DIM = LATENT_CHANNELS * PATCH * PATCH  # 128
HEAD_DIM = 64
SEQ_DIM = 512  # the encoder's token states, before its projection to 768
NULL_TOKENS = 2  # the empty caption's <bos> and <eos> states, the null prompt's tokens at init
TIME_DIM = 256
ROPE_BASE = 10000.0
N_MOD = 4  # scale and gate for the token mixer (attention or conv), then for the MLP
GATE_ROWS = (1, 3)
ADA_DIM = 32  # bottleneck width feeding every block's per-channel modulation from time_mlp(t)
MLP_RATIO = 4  # SwiGLU hidden over the stream width
CONV_GROUP = 64  # channels per conv group: each output channel reads its group's channels at each tap
CONV_KV_RATIO = 4  # output conv groups per shared input value group (3 KV groups at d768)
CONV_SINK_INIT = 0.5  # initial per-group soft-floor RMSNorm sink ε_g = softplus(conv_sink)
KV_RATIO = 4  # query heads per key/value head
REFINER_DEPTH = 2  # caption refiner blocks over the token states
ROPE_FRACTION = 0.25  # of each axis' frequencies rotate: the fast ones; the slow ones barely turn on the grid and carry no position


MIXERS = ("conv", "attn")
LAYOUT = ("conv", "conv", "attn", "conv")  # each block's mixer, repeated to the depth (SPEC §3)
# flex_attention's default 128-row tiles are about 6x slower than SDPA at 64 + L keys (one 128 px image and its
# caption); 64 x 32 tiles bring it level with SDPA's self then cross attention there. CUDA only.
FLEX_TILES = dict(BLOCK_M=64, BLOCK_N=32)


def joint_attention(q: Tensor, k: Tensor, v: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
    """Softmax attention of q [B, H, N, D] over k, v [B, KV, N + L, D], the N image keys then the L caption keys, with
    the caption keys where mask [B, L] is false masked out; returns the output and the natural log of each query's
    softmax sum, [B, H, N]."""
    N = q.shape[2]

    # reads the caller's mask as is: a mask built in the compiled graph (a cat) is inlined into the score_mod, which
    # inductor fails to lower under no_grad (torch 2.15)
    def mask_padding(score, b, h, q_index, k_index):
        return torch.where((k_index < N) | mask[b, (k_index - N).clamp(0, mask.shape[1] - 1)], score, -float("inf"))
    out, aux = flex_attention(q, k, v, score_mod=mask_padding, enable_gqa=True, return_aux=AuxRequest(lse=True),
                              kernel_options=FLEX_TILES if q.is_cuda else None)
    return out, aux.lse


class Prompt(NamedTuple):
    """The text side of a batch: the caption's token states, which the attention blocks read as keys."""

    tokens: Tensor  # [B, L, 512], zero past a caption's end, L >= NULL_TOKENS
    mask: Tensor  # [B, L] bool, true on a caption's tokens

    def to(self, device: torch.device, dtype: torch.dtype) -> Prompt:
        return Prompt(self.tokens.to(device, dtype), self.mask.to(device))

    def rows(self, start: int, stop: int) -> Prompt:
        return Prompt(self.tokens[start:stop], self.mask[start:stop])


def patchify(x: Tensor) -> tuple[Tensor, int, int]:
    """[B, 2, H, W] latent -> [B, h*w, 128] row-major tokens and the grid (h, w)."""
    tokens = F.pixel_unshuffle(x, PATCH)
    return tokens.flatten(2).transpose(1, 2), tokens.shape[2], tokens.shape[3]


def unpatchify(tokens: Tensor, h: int, w: int) -> Tensor:
    return F.pixel_shuffle(tokens.transpose(1, 2).reshape(-1, TOKEN_DIM, h, w), PATCH)


def linear_skip(t: Tensor) -> Tensor:
    """c(t) = 2(1 - t)² / ((1 - t)² + t²): the slope of the target x_t - v regressed on x_t for unit-variance latents,
    2 at t = 0, 1 at t = 0.5, 0 at t = 1 (topics/prediction-target.md)."""
    return 2 * (1 - t) ** 2 / ((1 - t) ** 2 + t**2)


def clean_skip(t: Tensor) -> Tensor:
    """k(t) = (1 - t) / ((1 - t)² + t²): the best linear estimate of clean x from x_t for unit-variance latents,
    1 at t = 0 and 0.5, 0 at t = 1; k(t)·x_t has RMS α(t) = (1 - t) / √((1 - t)² + t²) ∈ [0, 1]."""
    return (1 - t) / ((1 - t) ** 2 + t**2)


def c_in(t: Tensor) -> Tensor:
    """1 / √((1 - t)² + t²): scales unit-RMS orthogonal writes onto the residual target T - c(t)·x_t = c_in(t)·w."""
    return ((1 - t) ** 2 + t**2).rsqrt()


def timestep_sinusoid(t: Tensor) -> Tensor:
    freqs = torch.exp(-math.log(10000.0) * torch.arange(TIME_DIM // 2, device=t.device) / (TIME_DIM // 2))
    args = 1000.0 * t[:, None] * freqs  # t in [0, 1]
    return torch.cat([args.cos(), args.sin()], dim=-1)


def rope_angles(h: int, w: int, device: torch.device | None = None) -> tuple[Tensor, Tensor]:
    """cos, sin of shape [h*w, HEAD_DIM/2]: the first half of the angles encodes the row, the second the column.
    Only the first ROPE_FRACTION of each axis' frequencies rotate; the rest get angle 0, so those dims carry no position."""
    pairs = HEAD_DIM // 4
    freqs = ROPE_BASE ** (-torch.arange(pairs, device=device) / pairs)
    freqs = freqs * (torch.arange(pairs, device=device) < ROPE_FRACTION * pairs)
    rows = torch.arange(h, device=device)[:, None].expand(h, w).reshape(-1, 1)
    cols = torch.arange(w, device=device)[None, :].expand(h, w).reshape(-1, 1)
    angles = torch.cat([rows * freqs, cols * freqs], dim=-1)
    return angles.cos(), angles.sin()


def apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Rotate every dim of each head (split-half pairs)."""
    x1, x2 = x.chunk(2, dim=-1)
    cos, sin = cos.to(x.dtype), sin.to(x.dtype)
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


def hold(meta: Tensor) -> Tensor:
    """The meta channels held at unit RMS per token."""
    return F.rms_norm(meta, (meta.shape[-1],))


class SplitRMSNorm(nn.Module):
    """RMSNorm over the full stream width with two learned scales: one for the slice, one for the meta channels."""

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(2))

    def forward(self, x: Tensor) -> Tensor:
        scale = torch.cat([self.weight[0].expand(TOKEN_DIM), self.weight[1].expand(x.shape[-1] - TOKEN_DIM)])
        return F.rms_norm(x, (x.shape[-1],), scale)


class Block(nn.Module):
    """A conv block mixes tokens by LFM2's gated short conv, a 3x3 conv over groups of CONV_GROUP channels on the
    token grid between two per-channel gates, and writes all channels. An attention block mixes with gated
    grouped-query joint attention: the image tokens' queries read the image keys (RoPE) and the caption's keys (no RoPE) in one softmax, beside a
    learned null key per KV head through which a head can write nothing."""

    def __init__(self, width: int, mixer: str):
        super().__init__()
        assert mixer in MIXERS, mixer
        self.width, self.heads, hidden = width, width // HEAD_DIM, MLP_RATIO * width
        self.kv_heads = max(1, self.heads // KV_RATIO)
        assert self.heads % self.kv_heads == 0
        self.is_conv = mixer == "conv"
        if self.is_conv:
            assert width % CONV_GROUP == 0
            self.conv_groups = width // CONV_GROUP
            self.conv_kv_groups = max(1, self.conv_groups // CONV_KV_RATIO)
            assert self.conv_groups % self.conv_kv_groups == 0
            # [groups, CONV_GROUP, CONV_GROUP * 9]: each group is a 2D [64, 576] map for full-rank UsuiTrack,
            # zero-copy reshaped to [width, CONV_GROUP, 3, 3] for F.conv2d(..., groups=conv_kv_groups).
            self.conv_weight = nn.Parameter(torch.empty(self.conv_groups, CONV_GROUP, CONV_GROUP * 9))
            self.conv_sink = nn.Parameter(torch.full((self.conv_groups,), math.log(math.expm1(CONV_SINK_INIT))))
            self.out = nn.Linear(width, width, bias=False)
            self.conv_in = nn.Linear(width, width + self.conv_kv_groups * CONV_GROUP, bias=False)  # C and shared v
        else:
            self.qkv = nn.Linear(width, width + 2 * self.kv_heads * HEAD_DIM, bias=False)
            self.gate = nn.Linear(width, width, bias=False)
            self.q_norm = nn.RMSNorm(HEAD_DIM)
            self.k_norm = nn.RMSNorm(HEAD_DIM)
            self.out = nn.Linear(width, width, bias=False)
            self.cross_kv = nn.Linear(SEQ_DIM, 2 * self.kv_heads * HEAD_DIM, bias=False)  # the caption's keys and values
            self.cross_k_norm = nn.RMSNorm(HEAD_DIM)  # its gain is the only place the caption keys' temperature against the image keys' lives
            self.null_key = nn.Parameter(torch.zeros(self.kv_heads, HEAD_DIM))  # b = 0 at init: a head's openness starts as σ(lse)
        self.mlp_norm = SplitRMSNorm()
        self.w_gate = nn.Linear(width, hidden, bias=False)
        self.w_up = nn.Linear(width, hidden, bias=False)
        self.w_down = nn.Linear(hidden, width, bias=False)

    def forward(self, x: Tensor, mod: Tensor, rope: tuple[Tensor, Tensor], text: Tensor, mask: Tensor, h: int, w: int) -> Tensor:
        B, N, _ = x.shape
        scale_a, gate_a, scale_m, gate_m = mod.unbind(1)
        # bounded positive read gains in (0, 4) with f(0) = 1, f'(0) = 1; bounded write gates in (-1, 1)
        gain_a = (1 + torch.tanh(0.5 * scale_a)).square()
        gain_m = (1 + torch.tanh(0.5 * scale_m)).square()
        alpha_a = torch.tanh(gate_a)
        alpha_m = torch.tanh(gate_m)

        # the branch reads the stream as it is: the slice raw (k(t)·x_t + writes), the meta channels held at
        # unit RMS, so the slice's share of the read is set by the slice alone
        y = x * gain_a[:, None]
        if self.is_conv:
            kv_dim = self.conv_kv_groups * CONV_GROUP
            c, v = self.conv_in(y).split([self.width, kv_dim], dim=-1)
            w_conv = self.conv_weight.view(self.width, CONV_GROUP, 3, 3)
            read = F.conv2d(v.transpose(1, 2).reshape(B, kv_dim, h, w), w_conv, padding=1, groups=self.conv_kv_groups).flatten(2).transpose(1, 2)
            # Per-group soft-floor RMSNorm: read_g / sqrt(mean(read_g²) + ε_g²). Bounded (< 1) per group while
            # preserving quiet 3x3 neighborhoods without hacking a DC sink channel; the norm sits on the read, not after
            # `out`, so a small C or quiet neighborhood makes a small write.
            read_g = read.unflatten(-1, (self.conv_groups, CONV_GROUP))
            floor_sq = F.softplus(self.conv_sink.float()).square()  # [groups] in fp32
            inv_rms = (read_g.float().square().mean(dim=-1, keepdim=True) + floor_sq[:, None] + 1e-6).rsqrt().to(read.dtype)
            x = self.write(x, alpha_a[:, None] * self.out(c * (read_g * inv_rms).flatten(-2)))
        else:
            kv = self.kv_heads * HEAD_DIM
            q, k, v = self.qkv(y).split([self.width, kv, kv], dim=-1)
            q = q.view(B, N, self.heads, HEAD_DIM).transpose(1, 2)
            k, v = (a.view(B, N, self.kv_heads, HEAD_DIM).transpose(1, 2) for a in (k, v))
            q_normed = self.q_norm(q)
            q, k = apply_rope(q_normed, *rope), apply_rope(self.k_norm(k), *rope)
            x = self.write(x, alpha_a[:, None] * self.out(self.joint_read(q, q_normed, k, v, text, mask) * torch.sigmoid(self.gate(y))))

        y = x * gain_m[:, None]
        return self.write(x, alpha_m[:, None] * self.mlp_norm(self.w_down(F.silu(self.w_gate(y)) * self.w_up(y))))

    @staticmethod
    def write(x: Tensor, delta: Tensor) -> Tensor:
        """A branch's write: added to the slice; added to the meta channels, which are then normed back to unit RMS,
        so the meta part cannot grow and a write's weight against it is its bounded gate."""
        return torch.cat([x[..., :TOKEN_DIM] + delta[..., :TOKEN_DIM], hold(x[..., TOKEN_DIM:] + delta[..., TOKEN_DIM:])], dim=-1)

    def joint_read(self, q: Tensor, q_normed: Tensor, k: Tensor, v: Tensor, text: Tensor, mask: Tensor) -> Tensor:
        """Each head's read over [image keys, caption keys], RMS-normed per head with no gain and scaled by the share of its mass the null key leaves: softmax with a null key of logit b and value 0 is
        σ(lse − b) · softmax(s)V, lse over the real keys. With no branch norm after `out`, a closed head writes nothing.
        The null key meets the query before RoPE (`q_normed`), so b does not depend on the position; it is not normed,
        so its length sets how readily a head abstains."""
        B, N = q.shape[0], q.shape[2]
        text_k, text_v = self.cross_kv(text).view(B, -1, 2, self.kv_heads, HEAD_DIM).permute(2, 0, 3, 1, 4)
        read, lse = joint_attention(q, torch.cat([k, self.cross_k_norm(text_k)], dim=2), torch.cat([v, text_v], dim=2), mask)
        read = F.rms_norm(read, (HEAD_DIM,))
        # query head h reads KV head h // (heads / kv_heads), as enable_gqa groups them
        null_logit = (q_normed.float().unflatten(1, (self.kv_heads, -1)) @ self.null_key[:, None, :, None].float()).flatten(1, 2).squeeze(-1)
        read = read * torch.sigmoid(lse - HEAD_DIM**-0.5 * null_logit)[..., None].to(read.dtype)  # in fp32, as lse
        return read.transpose(1, 2).reshape(B, N, self.width)


INIT_SCALE = 0.5  # start non-zero Usui weights at 0.5 * sqrt(fan_out) (75% clean squared-norm budget)


@torch.no_grad()
def fan_in_normal(m: nn.Module) -> None:
    if isinstance(m, nn.Linear):
        m.weight.normal_(0, INIT_SCALE * m.in_features**-0.5)
        if m.bias is not None:
            m.bias.zero_()
    elif isinstance(m, Block) and m.is_conv:
        m.conv_weight.normal_(0, INIT_SCALE * (CONV_GROUP * 9) ** -0.5)


class CaptionRefinerBlock(nn.Module):
    """Self-attention then SwiGLU over the caption's token states alone, at their native SEQ_DIM. No t and no
    image tokens reach it, so it runs once per sample; no RoPE, as the encoder's states carry their positions. Each branch ends in a norm and a
    static per-channel gate initialised to zero, so the block starts as the identity."""

    def __init__(self):
        super().__init__()
        self.heads = SEQ_DIM // HEAD_DIM
        self.qkv = nn.Linear(SEQ_DIM, 3 * SEQ_DIM, bias=False)
        self.q_norm = nn.RMSNorm(HEAD_DIM)
        self.k_norm = nn.RMSNorm(HEAD_DIM)
        self.out = nn.Linear(SEQ_DIM, SEQ_DIM, bias=False)
        self.attn_norm = nn.RMSNorm(SEQ_DIM)
        self.attn_gate = nn.Parameter(torch.zeros(SEQ_DIM))
        self.w_gate = nn.Linear(SEQ_DIM, MLP_RATIO * SEQ_DIM, bias=False)
        self.w_up = nn.Linear(SEQ_DIM, MLP_RATIO * SEQ_DIM, bias=False)
        self.w_down = nn.Linear(MLP_RATIO * SEQ_DIM, SEQ_DIM, bias=False)
        self.mlp_norm = nn.RMSNorm(SEQ_DIM)
        self.mlp_gate = nn.Parameter(torch.zeros(SEQ_DIM))

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        """x [B, L, SEQ_DIM], mask [B, L]: padded positions are never keys, so a real token's state does not see them."""
        B, L, _ = x.shape
        q, k, v = self.qkv(F.rms_norm(x, (SEQ_DIM,))).view(B, L, 3, self.heads, HEAD_DIM).permute(2, 0, 3, 1, 4)
        attn = F.scaled_dot_product_attention(self.q_norm(q), self.k_norm(k), v, attn_mask=mask[:, None, None])
        x = x + self.attn_gate * self.attn_norm(self.out(attn.transpose(1, 2).reshape(B, L, SEQ_DIM)))
        y = F.rms_norm(x, (SEQ_DIM,))
        return x + self.mlp_gate * self.mlp_norm(self.w_down(F.silu(self.w_gate(y)) * self.w_up(y)))


class DiT(nn.Module):
    def __init__(self, null_tokens: Tensor, depth: int, width: int, layout: tuple[str, ...] = LAYOUT):
        """`layout` repeats to `depth` blocks, the last repeat cut short when it does not divide the depth. The caption
        refiner runs over the token states before any block reads them."""
        super().__init__()
        assert null_tokens.shape == (NULL_TOKENS, SEQ_DIM), null_tokens.shape
        assert layout, "a layout needs at least one block"
        mixers = [layout[i % len(layout)] for i in range(depth)]
        assert "attn" in mixers, "the caption reaches the network only through attention"
        self.width = width
        self.null_tokens = nn.Parameter(null_tokens.detach().clone().float())  # [NULL_TOKENS, 512]
        self.patch_embed = nn.Linear(TOKEN_DIM, width - TOKEN_DIM)  # fills the meta channels; the first TOKEN_DIM carry k(t) times the patch
        self.time_mlp = nn.Sequential(nn.Linear(TIME_DIM, width), nn.SiLU(), nn.Linear(width, width))
        # Per-block bottleneck adaLN: c [B, width] -> unit-RMS z [B, ADA_DIM] -> [B, depth, N_MOD, width].
        # Stacked as a 3-D [depth, N_MOD * width, ADA_DIM] full-rank Usui parameter (zero unbounded per-block tables).
        self.ada_proj = nn.Sequential(nn.SiLU(), nn.Linear(width, ADA_DIM))
        self.ada_blocks = nn.Parameter(torch.zeros(depth, N_MOD * width, ADA_DIM))
        self.blocks = nn.ModuleList(Block(width, mixer) for mixer in mixers)
        self.refiner = nn.ModuleList(CaptionRefinerBlock() for _ in range(REFINER_DEPTH))
        self.init_weights()

    @torch.no_grad()
    def init_weights(self) -> None:
        for m in self.modules():
            fan_in_normal(m)
        # Neutral identity init: per-block modulation projections start at exact zero (gain = 1, alpha = 0).
        # Under max_norm = sqrt(fan_out), ada_blocks steps at lr * max_norm from zero on its first nonzero gradient.
        self.ada_blocks.zero_()

    def null_prompt(self, batch: int, length: int) -> Prompt:
        """The empty caption for `batch` rows, its tokens padded to `length`."""
        tokens = F.pad(self.null_tokens, (0, 0, 0, length - NULL_TOKENS)).expand(batch, -1, -1)
        mask = (torch.arange(length, device=tokens.device) < NULL_TOKENS).expand(batch, -1)
        return Prompt(tokens, mask)

    def modulation(self, t: Tensor) -> Tensor:
        """Each block's own t-conditioned adaLN rows, [B, depth, N_MOD, width]."""
        c = self.time_mlp(timestep_sinusoid(t).to(self.patch_embed.weight.dtype))
        z = F.rms_norm(self.ada_proj(c), (ADA_DIM,))
        return torch.einsum("bd,lmd->blm", z, self.ada_blocks).view(-1, len(self.blocks), N_MOD, self.width)

    def forward(self, x: Tensor, t: Tensor, prompt: Prompt) -> Tensor:
        """x [B, 2, H, W] latent at noise level t [B] -> F [B, 2, H, W].
        The network runs in the parameters' dtype (bf16 in training); x and the prompt are cast on the way in
        and F comes back fp32, so the objective and the sampler never see the network's dtype. t stays
        fp32 up to the sinusoid, whose phases need the precision. A caption with no tokens is the null prompt, so the
        refiner never attends over a fully masked row."""
        empty = (~prompt.mask.any(1)).view(-1, 1)
        null = self.null_prompt(*prompt.tokens.shape[:2])
        prompt = Prompt(torch.where(empty[..., None], null.tokens, prompt.tokens), torch.where(empty, null.mask, prompt.mask))
        dtype = self.patch_embed.weight.dtype
        tokens, h, w = patchify(x.to(dtype))
        text_tokens = F.rms_norm(prompt.tokens, (SEQ_DIM,)).to(dtype)
        for block in self.refiner:
            text_tokens = block(text_tokens, prompt.mask)
        mod = self.modulation(t)
        rope = rope_angles(h, w, x.device)

        # the slice starts at the best linear clean estimate k(t)·x_t (RMS α(t) ∈ [0, 1]); meta embeds x_t itself
        s0 = clean_skip(t).to(dtype)[:, None, None] * tokens
        tokens = torch.cat([s0, hold(self.patch_embed(tokens))], dim=-1)
        for i, block in enumerate(self.blocks):
            tokens = block(tokens, mod[:, i], rope, text_tokens, prompt.mask, h, w)
        # subtract s0 in model dtype before .float() so step-0 forward and backward cancel identically in bf16
        writes = unpatchify((tokens[..., :TOKEN_DIM] - s0).float(), h, w)
        return linear_skip(t)[:, None, None, None] * x.float() + c_in(t)[:, None, None, None] * writes
