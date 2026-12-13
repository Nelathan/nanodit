# Handover

For the next agent session, starting cold. Read this, `FACTS.md` and `AGENTS.md` first; `SPEC.md` is the design,
`PLAN.md` the open questions.

## How to work with the maintainer

One topic at a time: the most valuable one, worked through with the maintainer. Everything else goes into PLAN or
here, not into the conversation. The score is the uniform loss on held-out and on Lunara at 256 px; short-run arms
compare on the **annealed** score of a single-run `6k` cooldown (`steps = 6000`, `warmup = 300`, constant lr through
step 5000, then trailing `anneal_steps = 1000` cosine cooldown to `1e-5`, `configs/trunk-6k.toml`).

## Where it stands (2026-12-13)

The trunk on `main` (`0d72ccc` + closure docs, WIP ahead of finalized a6 — no 1-pass run yet) has PyPI
**`usuitrack >= 0.3.0`** (`627d0c2`), **blockwise bottleneck adaLN** (archive `2026-11-28-blockwise-adaln`), **zero
long skips** (archive `2026-11-28-remove-mirrored-skips`), **`SplitRMSNorm`** 2-scalar MLP norm (`f4bb562`, archive
`2026-12-13-mlp-norm-2scalar`), and **analytical Wiener `k(t)·x_t` slice start + `c_in(t)` readout** (`0d72ccc`,
archive `2026-12-13-k3-wiener-notaps`):
- d768 × 24 at 128 px, `(conv, conv, attention, conv) × 6`, grouped 3×3 conv (`CONV_GROUP = 128`) stored as contiguous
  3-D `[6, 128, 1152]` zero-copy reshaped in `F.conv2d`, joint attention (GQA 12/3 + sink), held meta stream with split
  read, no layer-to-layer long skips, logit-normal `t` (`σ = 1, shift = 1`).
- **Slice start & readout:** slice enters at `s_0 = k(t)·x_t` (RMS `α(t) ∈ [0, 1]`, `0` at `t = 1`); readout is
  `F = c(t)·x_t + c_in(t)·unpatchify((slice − s_0).float())` with `s_0` subtracted in model dtype before `.float()`.
- **MLP branch norm:** `SplitRMSNorm` (shared full-width RMS denominator + 2 fallback scalars `[s_slice, s_meta]` per
  block, `48` fallback params across 24 blocks).
- **Blockwise bottleneck adaLN:** `ada_proj` (`SiLU → Linear(768, 32) → rms_norm`) feeding one 3-D stacked full-rank
  Usui parameter `ada_blocks` (`[24, 3072, 32]`, zero-init, `max_norm = √3072`), with bounded read gains
  `(1 + tanh(0.5 · scale))² ∈ (0, 4)` and bounded write gates `tanh(gate) ∈ (−1, 1)` on additive `Block.write(x, delta)`.
- **Optimizer (`usuitrack >= 0.3.0` from PyPI):** `max_norm = √fan_out` per matrix slice (uniform `lr` rad across every
  shape and rank, radially capped), `rank_fraction = 0.1` on 2-D Linears, `rank_fraction = 1.0` (full space) on 3-D
  non-Linear stacks (`conv_weight`, `ada_blocks`), random frames by default, `weight_reads` reporting `stable_rank` and
  `participation`, and tracker health (`moment_participation`, `aim_orthogonal_share`, `transport_speed`).
- **Pre-v0.3.0 reference (`trunk-6k`, `main` `496ed60`, old `step_rule="fixed"` at `usui_lr = 0.01`, fleet `relative_step ≈ 0.0064`):**
  - 5k: HO `1.24216`, LU `1.28268`.
  - 6k annealed: **HO `1.21812`, LU `1.26321`** (R² `0.63539 / 0.61689`, idle throughput `~473 img/s` at 198 W).
- **Next:** upgrade stack to Python 3.15 + PyTorch 2.15/cu134, then re-baseline `trunk-6k` on `usuitrack` 0.3.0 (PLAN C2
  `usui_lr` re-centering: under `max_norm`, every matrix steps at `usui_lr` rad uniformly instead of `0.0029–0.010`), then
  start **PLAN G10** (conv block redesign).

## Parked topics (in priority order, one at a time)

1. **Trunk re-baseline & `usui_lr` check on `usuitrack` 0.3.0 (PLAN C2).**
2. **Conv block redesign (PLAN G10, `topics/block-design.md`):** revisit `out(c * rms_norm(read))` gain & linear budget,
   sweep `CONV_GROUP` (`32, 64, 128`) under full-rank Usui, and test multi-head topic-matched sender × receiver local
   conv (`64`-d or `128`-d heads, GQA-style shared sender/value `4` or `6` of `12` with unshared receiver/query).
3. **SwiGLU vs ReLU² (PLAN F6, `topics/speedrun-ports.md`):** grounded in CP-MLPs (`arXiv:2611.13647`), `6×`
   param-matched and `4×` width-matched ReLU².
4. **Pooled refined prompt into conv (PLAN J8) & latent feedback / multi-pass recurrence (PLAN M6).**
5. **Harness & speed:** pinned non-blocking H2D copies in `data.py` (PLAN H1), prompt binding metric (PLAN D7), hero run
   (SPEC §7).

## Runs and checkpoints

Under `/mnt/mars/ai/tiny-dit/runs/`; each run keeps its logs, `config.toml`, `eval/*.png`, and probes.
- Note: pre-v0.3.0 / pre-`SplitRMSNorm` checkpoints no longer load into the current model or `load_checkpoint`.
- Pruned on 2026-12-13 (K3 closure + superseded pre-v0.3.0 arm checkpoints): `a6-base-6k`, `a6-c-in-input-gains-6k`,
  `a6-c-in-readout-6k`, `a6-c-in-wiener-6k`, `raw-input-curves-6k`, `raw-no-skips-6k`, `arm-mlp-norm-2scalar`,
  `arm-mlp-norm-bare-5k`, `arm-k3-wiener-notaps`, `arm-no-skips-anneal1k`, `arm-perblock-ada-tanh-anneal1k`,
  `trunk-base-5k`, `trunk-base-anneal1k`.
- Held pre-v0.3.0 reference checkpoint until new v0.3.0 `trunk-6k` re-baseline completes: `trunk-6k` (`step_0006000`).
- Older pre-a6 references: `a5-1ep` (all), `a5-1ep-anneal6k` (36000, 38173), `a4-ref-1ep` (32173) + anneal (38173),
  and 8-block `a5-d8-base-6k`, `a5-d8-group128-6k`, `a5-d8-a7a5-3333-6k` (step 6000).
- Power limit: 200 W (resets on reboot, `pkexec nvidia-smi -pl 200`).
- Training: idle (GPU free).

## Branches

- `main`: upgraded WIP trunk with PyPI `usuitrack >= 0.3.0`, blockwise adaLN, zero long skips, `SplitRMSNorm`, and
  analytical Wiener `k(t)·x_t` start + `c_in(t)` readout (`0d72ccc` + docs; unpushed).
- Arm records: `arm/mlp-norm-2scalar` (`45959aa`, merged), `arm/mlp-pre-wdown-norm` (`4f210f4`), `arm/k3-wiener-notaps`
  (`8208a68`, merged), `arm/k3-unit-w-loss` (`265234b`), `arm/k3-bounded-inout` (`31df060`), `arm/mlp-norm-bare`
  (`63b1735`), `arm/mlp-norm-none` (`88e4496`), `arm/no-skips` (`f6efbec`, merged), `arm/sparse-meta-taps` (`d91c79a`),
  `arm/k3-wiener-taps` (`62edca9`), tables-replacement (`arm/simple-tables-v2`, `arm/tables-tread-ema`,
  `arm/perblock-ada-ema`, `arm/perblock-ada-raw`, `arm/perblock-ada-tanh`), optimizer upgrade (`arm/usui-fixed-bounds`,
  `arm/usui-fixed-conv`), K3 (`arm/c-in-readout`, `arm/c-in-input-gains`, `arm/c-in-wiener`, `arm/raw-no-skips`,
  `arm/raw-input-curves`).
