# Handover

For the next agent session, starting cold. Read this, `FACTS.md` and `AGENTS.md` first; `SPEC.md` is the design,
`PLAN.md` the open questions.

## How to work with the maintainer

One topic at a time: the most valuable one, worked through with the maintainer. Everything else goes into PLAN or
here, not into the conversation. The score is the uniform loss on held-out and on Lunara at 256 px; short-run arms
compare on the **annealed** score of a `5k + 1k` cooldown run (`5000` constant-lr steps at `usui_lr = 0.01`, then a
`1000`-step cosine cooldown to `1e-5`, SPEC §6).

## Where it stands (2026-11-28)

The trunk on `main` (`2cd33bc` + docs, WIP ahead of finalized a6 — no 1-pass run yet) has the merged optimizer upgrade
(archives `2026-11-27-*`), **blockwise bottleneck adaLN** (archive `2026-11-28-blockwise-adaln`), AND **zero long skips**
(archive `2026-11-28-remove-mirrored-skips`):
- d768 × 24 at 128 px, `(conv, conv, attention, conv) × 6`, grouped 3×3 conv (`CONV_GROUP = 128`) stored as contiguous
  3-D `[6, 128, 1152]` zero-copy reshaped in `F.conv2d`, joint attention (GQA 12/3 + sink), held meta stream with split
  read, no layer-to-layer long skips, linear skip `c(t)·x_t`, logit-normal `t` (`σ = 1, shift = 1`).
- **Blockwise bottleneck adaLN:** `ada_proj` (`SiLU → Linear(768, 32) → rms_norm`) feeding one 3-D stacked full-rank
  Usui parameter `ada_blocks` (`[24, 3072, 32]`, zero-init, ceiling `√3072`, zero `block.table`), with bounded read
  gains `(1 + tanh(0.5 · scale))² ∈ (0, 4)` and bounded write gates `tanh(gate) ∈ (−1, 1)` on 2-arg additive
  `Block.write(x, delta)`.
- `UsuiTrack` (`step_rule = "fixed"`, `frame_init = "random"`, `rank_fraction = 0.1`, `usui_lr = 0.01`) grouped by
  `fan_out` with absolute Frobenius ceilings `(None, √fan_out)`. `usuitrack` is temporarily pinned locally in
  `pyproject.toml` to `{ path = "../usuitrack", editable = true }` on `usuitrack`'s local `lab` branch (`04bc6b5`,
  unpushed).
- **Current trunk `5k + 1k` baseline (`arm-no-skips`, math-identical to `main` `2cd33bc`):**
  - 5k: HO `1.24281`, LU `1.28293`, median `470.9 img/s`.
  - 6k annealed: **HO `1.21820`, LU `1.26306`** (R² `0.63547 / 0.61700`, LU low/mid/high R² `0.7406 / 0.6521 / 0.6110`),
    median `463.8 img/s`.

## Active queue (approved 2026-11-28)

0. **Harness cleanup (`scripts/train.py`):** add single-run cooldown schedule (`anneal_steps: int | None = None`, so a
   6000-step config with `warmup = 376, anneal_to = 1e-5, anneal_steps = 1000` runs constant lr through step 5000 then
   cosine-decays 5001→6000 in **one wandb run** without reload/recompile overhead; keep `anneal_steps = None` backward
   compatible for standalone anneal runs).
1. **G12 — Block MLP normalization as two parallel streams (2 arms on `main` `2cd33bc`):**
   - Arm 1 (`arm/mlp-norm-2scalar`): bare `F.rms_norm(h, (width,))` + 2 fallback scalars `[s_slice, s_meta]` per block
     (`48` params vs `18,432`), keeping the meta-anchored shared denominator (token-level slice abstention) while
     decoupling slice vs meta scales.
   - Arm 2 (`arm/mlp-pre-wdown-norm`): remove `Block.mlp_norm` after `w_down` and put bare `F.rms_norm` on the SwiGLU
     hidden vector *before* `w_down` (`w_down(F.rms_norm(silu(w_gate y) * w_up y))`) — zero affine params, unifies MLP
     with conv and attention (zero post-projection norms anywhere in `Block`), and lets `w_down`'s slice/meta rows
     decouple natively inside Usui's ceiling.
2. **K3 — Analytical / bounded slice gain & target geometry (on top of the G12 winner, or `main` `2cd33bc`):**
   - Re-test pure analytical `k(t)·x_t` start + `c_in(t)` readout (zero epilogue slice taps — removes the `4.09×` low-`t`
     pileup while keeping `k(t)`'s `≤ 1.2` unit-scale slice and `k(1) = 0` noise drop) vs bounded `in_gain(t)` +
     `out_gain(t)` from `z` (zero taps), plus evaluate whether a unit-RMS geometric target (`w = βx − αε` / re-derived
     target or end-of-`t` support at `t = 0.05` and `t = 0.95`) improves learning at the hard `t` ends.

## Parked topics (in priority order, one at a time)

3. **Conv block redesign (PLAN G10, `topics/block-design.md`):** revisit `out(c * rms_norm(read))` gain & linear budget,
   sweep `CONV_GROUP` (`32, 64, 128`) under full-rank Usui, and test multi-head topic-matched sender × receiver local
   conv (`64`-d or `128`-d heads, GQA-style shared sender/value `4` or `6` of `12` with unshared receiver/query).
4. **SwiGLU vs ReLU² (PLAN F6, `topics/speedrun-ports.md`):** grounded in CP-MLPs (`arXiv:2611.13647`), `6×`
   param-matched and `4×` width-matched ReLU².
5. **Pooled refined prompt into conv (PLAN J8) & latent feedback / multi-pass recurrence (PLAN M6).**
6. **Harness & `usuitrack` speed:** pinned non-blocking H2D copies in `data.py` (PLAN H1), `usuitrack` PLAN V2
   (`RANK_CAP`, `FULL_SHARE`, `KERNEL_RANK` 96 vs 128), `Molegrad` for tracked 3-D MoE stacks (`usuitrack` PLAN S2),
   prompt binding metric (PLAN D7), hero run (SPEC §7).

## Runs and checkpoints

Under `/mnt/mars/ai/tiny-dit/runs/`; each run keeps its logs, `config.toml`, `eval/*.png`, and probes.
- Kept checkpoints:
  - **Current trunk reference (`main` `2cd33bc` equivalent):** `arm-no-skips-anneal1k` (`step_0006000`).
  - Prior blockwise-adaLN (12-skip) reference: `arm-perblock-ada-tanh-anneal1k` (`step_0006000`).
  - Pre-blockwise-adaLN reference: `trunk-base-5k` (`step_0005000`), `trunk-base-anneal1k` (`step_0006000`).
  - K3 checkpoints (until K3 closes): `a6-base-6k`, `a6-c-in-readout-6k`, `a6-c-in-input-gains-6k`, `a6-c-in-wiener-6k`,
    `raw-no-skips-6k`, `raw-input-curves-6k` (step 6000).
  - Older pre-a6 references: `a5-1ep` (all), `a5-1ep-anneal6k` (36000, 38173), `a4-ref-1ep` (32173) + anneal (38173),
    and 8-block `a5-d8-base-6k`, `a5-d8-group128-6k`, `a5-d8-a7a5-3333-6k` (step 6000).
- Power limit: 198 W (resets on reboot, `pkexec nvidia-smi -pl 198`).
- Training: idle (GPU free).

## Branches

- `main`: upgraded WIP trunk with blockwise adaLN + zero long skips (`2cd33bc` + docs; unpushed).
- Arm records: `arm/mlp-norm-bare` (`63b1735`), `arm/mlp-norm-none` (`88e4496`), `arm/no-skips` (`f6efbec`, merged),
  `arm/sparse-meta-taps` (`d91c79a`), `arm/k3-wiener-taps` (`62edca9`), tables-replacement (`arm/simple-tables-v2`,
  `arm/tables-tread-ema`, `arm/perblock-ada-ema`, `arm/perblock-ada-raw`, `arm/perblock-ada-tanh`), optimizer upgrade
  (`arm/usui-fixed-bounds`, `arm/usui-fixed-conv`), K3 (`arm/c-in-readout`, `arm/c-in-input-gains`, `arm/c-in-wiener`,
  `arm/raw-no-skips`, `arm/raw-input-curves`).
