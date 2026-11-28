# Handover

For the next agent session, starting cold. Read this, `FACTS.md` and `AGENTS.md` first; `SPEC.md` is the design,
`PLAN.md` the open questions.

## How to work with the maintainer

One topic at a time: the most valuable one, worked through with the maintainer. Everything else goes into PLAN or
here, not into the conversation. The score is the uniform loss on held-out and on Lunara at 256 px; short-run arms
compare on the **annealed** score of a `5k + 1k` cooldown run (`5000` constant-lr steps at `usui_lr = 0.01`, then a
`1000`-step cosine cooldown to `1e-5`, SPEC §6).

## Where it stands (2026-11-28)

The trunk on `main` (`e29f7d8`, WIP ahead of finalized a6 — no 1-pass run yet) has the merged optimizer upgrade
(archives `2026-11-27-*`) AND **blockwise bottleneck adaLN** (archive `2026-11-28-blockwise-adaln`, closing G11 tables
and J7):
- d768 × 24 at 128 px, `(conv, conv, attention, conv) × 6`, grouped 3×3 conv (`CONV_GROUP = 128`) stored as contiguous
  3-D `[6, 128, 1152]` zero-copy reshaped in `F.conv2d`, joint attention (GQA 12/3 + sink), held meta stream with split
  read, 12 mirrored scalar skips, linear skip `c(t)·x_t`, logit-normal `t` (`σ = 1, shift = 1`).
- **Blockwise bottleneck adaLN:** `ada_proj` (`SiLU → Linear(768, 32) → rms_norm`) feeding one 3-D stacked full-rank
  Usui parameter `ada_blocks` (`[24, 3072, 32]`, zero-init, ceiling `√3072`, zero `block.table`), with bounded read
  gains `(1 + tanh(0.5 · scale))² ∈ (0, 4)` and bounded write gates `tanh(gate) ∈ (−1, 1)` on 2-arg additive
  `Block.write(x, delta)`.
- `UsuiTrack` (`step_rule = "fixed"`, `frame_init = "random"`, `rank_fraction = 0.1`, `usui_lr = 0.01`) grouped by
  `fan_out` with absolute Frobenius ceilings `(None, √fan_out)` on all 2-D `Linear` weights and 3-D stacked linear/conv
  maps (`conv_weight` `[6, 128, 1152]`, `ada_blocks` `[24, 3072, 32]`). `Molegrad` wraps subspace-tracked `Linear`s;
  full-space matrices stay on PyTorch autograd. `StochasticAdamW` (`fallback_lr = 0.0025`) trains norms, biases,
  refiner gates, long-skip weights, and null tokens/keys.
- **`usuitrack` local pin:** `pyproject.toml` points to `{ path = "../usuitrack", editable = true }` on `usuitrack`'s
  local `lab` branch (`04bc6b5`, unpushed — maintainer will push `lab` and repin before finalizing a6).
- **Current trunk `5k + 1k` baseline (`arm-perblock-ada-tanh`, math-identical to `main` `e29f7d8`):**
  - 5k constant: HO `1.24385`, LU `1.28388`, median `459.0 img/s`.
  - 6k annealed: **HO `1.21911`, LU `1.26328`** (R² `0.63533` / `0.61724`, low/mid/high LU R² `0.7413 / 0.6524 / 0.6112`),
    median `458.8 img/s`.

## Active topic (queued now, maintainer approved)

1. **`mlp_norm` check (2 quick arms on `main` `e29f7d8`):**
   - Arm 1 (`arm/mlp-norm-bare`): bare `F.rms_norm(..., (width,))` (drops 18,432 unbounded AdamW affine weights, keeps
     the sandwich norm).
   - Arm 2 (`arm/mlp-norm-none`): remove `mlp_norm` completely (tests if Usui `√fan_out` bounds + bounded blockwise
     adaLN replace the MLP sandwich norm without spikes).
2. **Rip off mirrored skips + K3 input taps + speedrun sparse taps (PLAN G12 + K3):**
   - Arm 3 (`arm/no-skips`): remove all 12 mirrored U-Net skips on the blockwise-adaLN trunk, then probe slice RMS and
     linear-skip curves across depth × `t` to see what changed under blockwise adaLN.
   - Arm 4 (`arm/sparse-taps-k3`): sparse modded-nanogpt speedrun layer taps (`2–3` taps, max `6`, prologue → work →
     epilogue) + sparse bounded/convex `t`-dependent input taps (`x_t` / `z`, protecting `t = 0.95` and keeping slice
     bounded since it cannot be normed). Never grow a per-layer tap garden.

## Parked topics (in priority order, one at a time)

3. **Conv block redesign (PLAN G10, `topics/block-design.md`):** revisit `out(c * rms_norm(read))` gain & linear
   budget, sweep `CONV_GROUP` (`32, 64, 128`) under full-rank Usui, and test multi-head topic-matched sender × receiver
   local conv (`64`-d or `128`-d heads, GQA-style shared sender/value `4` or `6` of `12` with unshared receiver/query).
4. **SwiGLU vs ReLU² (PLAN F6, `topics/speedrun-ports.md`):** grounded in CP-MLPs (`arXiv:2611.13647`), `6×`
   param-matched and `4×` width-matched ReLU².
5. **Pooled refined prompt into conv (PLAN J8) & latent feedback / multi-pass recurrence (PLAN M6).**
6. **Harness & `usuitrack` speed:** pinned non-blocking H2D copies in `data.py` (PLAN H1), `usuitrack` PLAN V2
   (`RANK_CAP`, `FULL_SHARE`, `KERNEL_RANK` 96 vs 128), `Molegrad` for tracked 3-D MoE stacks (`usuitrack` PLAN S2),
   prompt binding metric (PLAN D7), hero run (SPEC §7).

## Runs and checkpoints

Under `/mnt/mars/ai/tiny-dit/runs/`; each run keeps its logs, `config.toml`, `eval/*.png`, and probes.
- Kept checkpoints:
  - Current trunk reference (`main` `e29f7d8` equivalent): `arm-perblock-ada-tanh-anneal1k` (`step_0006000`).
  - Pre-blockwise-adaLN reference: `trunk-base-5k` (`step_0005000`), `trunk-base-anneal1k` (`step_0006000`).
  - K3 checkpoints (until K3 closes): `a6-base-6k`, `a6-c-in-readout-6k`, `a6-c-in-input-gains-6k`, `a6-c-in-wiener-6k`,
    `raw-no-skips-6k`, `raw-input-curves-6k` (step 6000).
  - Older pre-a6 references: `a5-1ep` (all), `a5-1ep-anneal6k` (36000, 38173), `a4-ref-1ep` (32173) + anneal (38173),
    and 8-block `a5-d8-base-6k`, `a5-d8-group128-6k`, `a5-d8-a7a5-3333-6k` (step 6000).
- Power limit: 198 W (resets on reboot, `pkexec nvidia-smi -pl 198`).
- Training: idle (GPU free), ready for `mlp_norm` + mirrored-skip removal + K3/sparse-taps arms.

## Branches

- `main`: upgraded WIP trunk with blockwise adaLN (`e29f7d8` + closure/topic docs).
- Tables-replacement arms (kept as records): `arm/simple-tables-v2` (`3def793`), `arm/tables-tread-ema` (`3f1d525`),
  `arm/perblock-ada-ema` (`319d642`), `arm/perblock-ada-raw` (`cf1cf46`), `arm/perblock-ada-tanh` (`b4843f8`, merged).
- Optimizer upgrade arm records: `arm/usui-fixed-bounds` (`cc0de12`), `arm/usui-fixed-conv` (`ca9ee95`).
- K3 arms (kept as records): `arm/c-in-readout`, `arm/c-in-input-gains`, `arm/c-in-wiener`, `arm/raw-no-skips`,
  `arm/raw-input-curves`. Older arms: `git branch --list 'arm/*'`.
- `stash@{0}` dropped (rebuilt and recorded as `arm/simple-tables-v2`).
