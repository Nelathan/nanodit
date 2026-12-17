# nanodit — Design Spec

Notation: rectified flow, `x_t = (1 - t)·x + t·ε`, `t = 1` is pure noise, velocity `v = ε - x`.

---

## 1. Data

| Item | Decision |
|---|---|
| Dataset | `jackyhate/text-to-image-2M`, the `data_512_2M` WebDataset shards (512×512 crops, ~2M pairs), and `ma-xu/fine-t2i`, all five subsets (each image scaled to cover the nearest of seven aspect buckets and centre-cropped, each row captioned by its `prompt`) |
| Subset | all 47 shards and all of Fine-T2I; trials train on the same set as long runs |
| Resolutions | 128 px and 256 px, each a Lanczos resize of the 512 crop |
| Captions | full caption as encoded; in training and at sampling the token states are cut at 512, with a warning |
| Excluded rows | a set's `excluded_keys.txt` lists the keys of rows that are never streamed: captions that match a defect pattern (escaped bytes, a short unit repeated 12 times or more, a leaked chat template, any CJK character, empty). The shuffle writes it empty and `scripts/exclude_captions.py` fills it |
| Held-out rows | a set's `heldout_keys.txt` lists the keys of its held-out eval set, never streamed: 1,000 rows of Fine-T2I's square subset with enhanced prompts, generator FLUX.2-dev, the 1,000 with the smallest SHA-256 of their key, not among the excluded. The shuffle writes it empty and `scripts/holdout.py` fills it and writes their rows |
| Text encoder | `google/embeddinggemma-2`, text path only (`vision_config=None`, `audio_config=None`), loaded through `sentence-transformers`, bf16 or fp32 (never fp16) |
| Text prefix | none: the caption is encoded as it is, for training and inference |
| Embedding | mean-pooled, projected 768-d, L2-normalized as the model returns it; stored, not read by the model |
| Token states | the encoder's 512-d states of the caption's tokens after its final norm, before the projection to 768; `<bos>` and `<eos>` dropped, unpadded |
| VAE | `ostris/primal_vae`, variant `2x2`: 2 channels at 2× downsample, deterministic, unit-normal per image and channel, no scale/shift factors. Image sides must be multiples of 16 |
| Precompute | latents encoded separately per resolution and embeddings computed once, stored bf16. Streamed per source shard or tar: download, encode, write one Parquet file per shard (key, source, caption, embedding, token states, both latents; a Fine-T2I file also its bucket), delete the download and any intermediate copy |
| Training data | both datasets merged into one set per resolution: one Parquet per aspect bucket, its rows in uniformly random order, each image once across both datasets (a repeated latent keeps its first row, text-to-image-2M first); new data means shuffling again. Each micro-batch is one bucket, drawn with probability proportional to its rows; a batch's micro-batches weigh by their tokens. A bucket streams in blocks of row groups, dealt anew at random every pass, the blocks visited in random order and rows shuffled within a block. The order follows the run's seed |
| Augmentation | none |
| Shapes | seven aspect buckets per stage, one preallocated input buffer per bucket. At 128 px: 128×128, 112×144, 144×112, 112×160, 160×112, 96×176, 176×96 |

## 2. Tokens

Primal 2x2 latent `[B, 2, H/2, W/2]` → patch 8 on the latent (`pixel_unshuffle(8)`) → 128-d tokens at a 16-px image stride.

| Resolution | Latent | Token grid | Tokens |
|---|---|---|---|
| 128 px | 2×64×64 | 8×8 | 64 |
| 256 px | 2×128×128 | 16×16 | 256 |

Patch size is fixed across stages, so the patch embedding carries over unchanged.

## 3. Model

Architecture **a6**: §2, this section and §5 as they stand. A change to any of them is a new version, and run names carry it (`a6-1ep`).

DiT over image tokens; the caption's tokens are keys, never queries or stream positions. Three of every four blocks mix over the 3×3 neighbourhood on the token grid by LFM2's gated short conv, writing all channels (conv-first), the third by joint attention. The adaLN conditioning takes the timestep alone. The caption enters only through the attention blocks, which read its 512-d token states after a caption refiner.

| Component | Decision |
|---|---|
| Width | 768 |
| Depth | 24 layers |
| Layout | A sequence of mixers, repeated to the depth: conv, conv, attention, conv, so the 3rd, 7th, … block is attention and the last a conv |
| Mixer | LFM2's gated short conv: one Linear width → width + width / 4 from the modulated input gives C (width) and v (width / 4: `CONV_KV_RATIO = 4`, so 3 shared value groups of 64 channels at d768); a 3×3 conv over groups of 64 channels on the token grid (stored as a contiguous 3D stacked parameter `[width // 64, 64, 64 × 9]`, zero-copy reshaped in `F.conv2d` with `groups` = the value groups) reads v, each group of 4 consecutive output groups reading the same 64 value channels at each tap; its read is normalized per group by a soft-floor RMSNorm `read_g / √(mean(read_g²) + ε_g² + 10⁻⁶)` with one learned positive floor `ε_g = softplus(conv_sink_g)` per group (fp32 reduction), times C, then an output Linear width → width and the gate into all channels. No branch norm, so a small C or quiet neighborhood makes a small write |
| Attention | Joint: the image tokens' queries read, in one softmax, the image keys and the caption's keys and values (a Linear 512 → key/value heads, its own k norm, no RoPE; padding masked). GQA: query heads of dim 64 (12 at width 768), a quarter as many key/value heads. Each head's read is RMS-normed without a gain |
| Sink | A learned null key per key/value head with value 0, met by the query before RoPE: a head with logit b on it writes σ(lse − b) times its normed read, so it can write nothing |
| Caption refiner | Two blocks over the caption's token states alone, at their native 512, before any attention block reads them. The states enter RMS-normed to unit RMS, and each branch reads the state RMS-normed without a gain: self-attention (8 heads of 64, QK RMSNorm, no RoPE, padding masked) then SwiGLU (hidden 4 × 512), each branch with a branch norm and a zero-initialised per-channel gate; no t and no image tokens, so they run once per sample |
| QK norm | RMSNorm on Q and K |
| Branch norm | Sandwich norm (LFM3) on the MLP branch: `SplitRMSNorm`, one shared full-width RMS denominator with two learned scalars `[s_slice, s_meta]` (initialized to `ones(2)`, 48 fallback parameters at depth 24) before its gate and the residual add, decoupling slice and meta write scales while preserving token-level slice abstention. The mixers have their norm before the output Linear instead, so a small read makes a small write: the conv's on its read (Mixer), attention's per head (Attention) |
| Output gate | Krea-style sigmoid gate on the attention output: `o = attn(·) ⊙ σ(W_g h)` |
| Position | 2D axial RoPE on the first quarter of the frequencies per axis, the rest position-free; the convs carry local position |
| MLP | SwiGLU, hidden 4 × width |
| Modulation | Blockwise bottleneck adaLN: a shared bottleneck (`SiLU`, `Linear width → 32`, RMS-normed without a gain) maps the conditioning vector to a unit-RMS `z` `[B, 32]`; a 3-D stacked parameter `ada_blocks` `[depth, 4 × width, 32]` projects `z` to each block's own four per-channel rows (mixer scale, mixer gate, MLP scale, MLP gate), per image and not per token, with no shift. Read gains are bounded in `(0, 4)` as `(1 + tanh(0.5 · scale))²` (`1` at `0`, unit slope at `0`); write gates are bounded in `(−1, 1)` as `tanh(gate)` |
| Stream | Two parts: the slice, the first 128 channels, which the output reads, and the meta channels, the rest. A branch reads the slice raw and the meta channels as held, at unit RMS; a write adds to both, and the meta channels are normed back to unit RMS after it, so the meta part cannot grow and a write's weight against it is its gate |
| Conditioning vector | `c = MLP_t(sinusoid(t))` |
| Output | `F = c(t)·x_t + c_in(t)·unpatchify((slice − s_0).float())`, where `c(t) = 2(1 − t)² / ((1 − t)² + t²)` is the best linear prediction of `T` from `x_t` and `c_in(t) = 1 / √((1 − t)² + t²)` scales unit-RMS orthogonal writes; `s_0` is subtracted in model dtype before `.float()` so step-0 forward and backward cancel identically in bf16. No final norm, modulation, or linear. The patch embed concatenates: the slice starts at the unit-variance linear clean estimate `s_0 = k(t)·x_t`, `k(t) = (1 − t) / ((1 − t)² + t²)` (RMS `α(t) ∈ [0, 1]`, `0` at `t = 1`); a Linear 128 → width − 128 of the raw patch, held at unit RMS, fills the meta channels. |
| Size | Parameter counts by width and depth: `scripts/count_params.py` |

## 4. Objective: x0 velocity

- Network output `F`. Target `T = x_t - v = x + (1 - t)(x - ε)`.
- Loss: `‖F - T‖²`, unweighted. This is identically `‖v̂ - v‖²` with `v̂ = x_t - F`.
- The sampler receives `v̂ = x_t - F`; any flow-matching sampler runs unchanged.
- Timestep sampling: logit-normal with logit std 1 and shift 1 at 128 px. Shift grows with resolution, scaled by √(token ratio) per stage.
- Prompt dropout: 10%, replaced by the learned null tokens → classifier-free guidance at sampling. A caption with no tokens is the null prompt, in training and at sampling; the encoder warns of it and stores no token states.

## 5. Initialization

Default: half-norm fan-in normal, `std = 0.5 / √fan_in` (`INIT_SCALE = 0.5`), starting every non-zero Usui matrix at `0.5 · max_norm` (`75%` clean squared-norm budget).

| Role | Init | Optimizer (§6) |
|---|---|---|
| Patch embed 128→(width − 128) | half-norm fan-in normal, zero bias; the first 128 channels start at `k(t)·x_t`, no parameters | Usui |
| Timestep MLP | half-norm fan-in normal | Usui |
| Null tokens | EmbeddingGemma 2's `<bos>` and `<eos>` states of the empty caption, learned from there | fallback |
| Q, K, V (fused, GQA), the caption's k, v, the refiner's Linears | half-norm fan-in normal | Usui |
| Null keys | zero | fallback |
| Conv block input Linear (C, v), grouped 3×3 and output Linear | half-norm fan-in normal (`std = 0.5 / √(64 × 9)` on the grouped 3×3) | Usui (Linears tracked; grouped 3×3 full space) |
| Conv soft-floor sinks (`conv_sink`) | `softplus(conv_sink) = 0.5` (`width // 64` scalars per conv block) | fallback |
| Sigmoid gate projection | half-norm fan-in normal (σ ≈ 0.5 at start) | Usui |
| Attention out-proj | half-norm fan-in normal | Usui |
| SwiGLU up / gate / down | half-norm fan-in normal | Usui |
| Blockwise adaLN bottleneck (`ada_proj`: `width → 32`) | half-norm fan-in normal weight, zero bias | Usui (weight, full space); fallback (bias) |
| Blockwise adaLN per-block projections (`ada_blocks` `[depth, 4 × width, 32]`) | zero | Usui (full space, per-block ceiling `√(4 × width)`) |
| Refiner gates | zero | fallback |
| MLP `SplitRMSNorm` 2-scalar gains, refiner branch-norm gains, QK-RMSNorm gains, biases | ones / zero | fallback |

At step 0 the zero `ada_blocks` and zero refiner gates make every block and every refiner block the exact identity (read gain `(1 + tanh(0))² = 1`, write gate `tanh(0) = 0`), so `slice − s_0 = 0` and `F = c(t)·x_t`.

## 6. Optimizer: UsuiTrack

- Every 2-D `Linear` weight and every 3-D stacked linear/conv map (each grouped conv kernel `[width // 64, 64, 64 × 9]` and `ada_blocks` `[depth, 4 × width, 32]`) trains on `UsuiTrack` (`usuitrack >= 0.3.1`, smooth `eigh`-free post-polar alignment gate) with `max_norm = √fan_out` per matrix slice and no weight decay. Every matrix steps by `lr · max_norm` (moving zero-initialized matrices like `ada_blocks` from step 1, with every shape and rank scaling uniformly in radians) and is radially capped at `‖W‖_F ≤ max_norm` (`√64` per conv group slice, `√(4 × width)` per block slice of `ada_blocks`).
- Frame size: one rank fraction for 2-D `Linear` weights (`rank_fraction = 0.1` on the trunk); matrices whose rank reaches half their shorter side (such as `ada_proj` `[32, width]` at `r = 32`) step in their full space with no frame. 3-D non-`Linear` stacks (`conv_weight`, `ada_blocks`) set `rank_fraction = 1.0` so they always step in their full space (`r = 64` and `r = 32`) on standard autograd. Every tracked matrix is framed on its input side (`side = "right"`).
- Frames are drawn at random on the parameter's device when the optimizer is built (private generator seeded at `0`, leaving training RNG untouched).
- Linear LR warmup on both optimizers, then a constant lr (`usui_lr = 0.0025`, `beta = 0.98`, `fallback_lr = 0.0025` on the trunk). An anneal decays Usui's lr by a cosine to `1e-5` (and the fallback's by the same factor), either over trailing `anneal_steps` of a single run or as a separate continuation run from a checkpoint. Short-run comparisons take 5000 constant-lr steps plus a 1000-step trailing cooldown (`6000` steps total) and are judged on the annealed score. No EMA of the weights, no merging of checkpoints.
- Everything else (norms, biases, refiner gates, null tokens/keys, conv soft-floor sinks) trains on Usui's fallback, `StochasticAdamW`, at its default betas and without weight decay.
- Weight gradients for subspace-tracked `Linear`s flow through Usui's `Molegrad` (no `G` formed); full-space matrices stay on standard PyTorch autograd; batches are built by gradient accumulation over micro-batches.
- Precision: the model's parameters and activations are bf16; both optimizers write with stochastic rounding.

## 7. Training schedule

About 50 image tokens per image parameter in all:

1. 128 px — eleven epochs at batch 256.
2. 256 px — three epochs, continued from the 128 px checkpoint, timestep shift raised.

## 8. Sampling and eval

- Sampler for eval: Euler, 30 steps, guidance 1: the conditional prediction alone, the null branch not run.
- Eval grid: 16 fixed prompts, each with its own fixed noise, one 4×4 grid every N steps.
- Loss logged bucketed by t, with R² = 1 − loss·t²/E, E the mean square of the clean latents. The F loss is the clean-latent error over t, so R² is the share of the latents' energy the prediction recovers from the noisy input: 0 is no better than predicting zero, 1 is exact. Ten equal-width buckets in the records; wandb shows the loss in five (each the pooled pair).
- Score at every eval, on two sets never trained on, each into its own record: the set's held-out rows (§1, in the training distribution), the eval, at the training resolution; and Lunara (out of it) at 256 px, whatever the training resolution. The score is the loss with each row's caption at 10 t per row drawn uniformly on (0, 1), whatever t the run trains on, with the row's own noise; noise and t are fixed by the eval seed, the same at every eval. Each set gives one loss and one R², and each in ten equal bins of t; and R² per band of spatial frequency on the latent, by the period in tokens: over three tokens (beyond a 3×3 conv's reach), one to three, inside one token, each its error's share over its share of the latents' energy, per bin and over all.
- At every eval, of the Usui-trained matrices: the global Frobenius norm and its ratio to the configured `max_norm` ceilings; per role (the parameter name without the block index, prefixed by the block's mixer) the normalized stable rank `‖W‖²_F / (s · σ²_max)` and exact Gram participation ratio `(Σ σ_i²)² / (s · Σ σ_i⁴)` over the shorter side `s`, averaged over the role's blocks/slices via `UsuiTrack.weight_reads`; and per role the norm of each matrix's (or group slice's) step before the lift, `‖unit_polar(moment)‖`.
- Logs: plain JSONL files, the record: one line per `log_every` steps, the reads averaged over them on the GPU. wandb mirrors a part for live curves: the training reads, the loss and R² of both score sets, the held-out score's loss by t in fifths, the weight reads and the eval grid.
