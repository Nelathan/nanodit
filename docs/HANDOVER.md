# Handover

For the next agent session, starting cold. Read this, `FACTS.md` and `AGENTS.md` first; `SPEC.md` is the design,
`PLAN.md` the open questions.

## How to work with the maintainer

One topic at a time: the most valuable one, worked through with the maintainer. Everything else goes into PLAN or
here, not into the conversation. The score is the uniform loss on held-out and on Lunara at 256 px; short-run arms
compare on the **annealed** score of a `5k + 1k` cooldown run (`5000` constant-lr steps at `usui_lr = 0.01`, then a
`1000`-step cosine cooldown to `1e-5`, SPEC §6).

## Where it stands (2026-11-28)

The trunk on `main` (`e29f7d8` + docs, WIP ahead of finalized a6 — no 1-pass run yet) has the merged optimizer upgrade
(archives `2026-11-27-*`) AND **blockwise bottleneck adaLN** (archive `2026-11-28-blockwise-adaln`):
- d768 × 24 at 128 px, `(conv, conv, attention, conv) × 6`, grouped 3×3 conv (`CONV_GROUP = 128`) stored as contiguous
  3-D `[6, 128, 1152]` zero-copy reshaped in `F.conv2d`, joint attention (GQA 12/3 + sink), held meta stream with split
  read, 12 mirrored scalar skips, linear skip `c(t)·x_t`, logit-normal `t` (`σ = 1, shift = 1`).
- **Blockwise bottleneck adaLN:** `ada_proj` (`SiLU → Linear(768, 32) → rms_norm`) feeding one 3-D stacked full-rank
  Usui parameter `ada_blocks` (`[24, 3072, 32]`, zero-init, ceiling `√3072`, zero `block.table`), with bounded read
  gains `(1 + tanh(0.5 · scale))² ∈ (0, 4)` and bounded write gates `tanh(gate) ∈ (−1, 1)` on 2-arg additive
  `Block.write(x, delta)`.
- `UsuiTrack` (`step_rule = "fixed"`, `frame_init = "random"`, `rank_fraction = 0.1`, `usui_lr = 0.01`) grouped by
  `fan_out` with absolute Frobenius ceilings `(None, √fan_out)`. `usuitrack` is temporarily pinned locally in
  `pyproject.toml` to `{ path = "../usuitrack", editable = true }` on `usuitrack`'s local `lab` branch (`04bc6b5`,
  unpushed).
- **Current trunk `5k + 1k` baseline (`arm-perblock-ada-tanh`, math-identical to `main` `e29f7d8`):**
  - 5k: HO `1.24385`, LU `1.28388`, median `459.1 img/s`.
  - 6k annealed: **HO `1.21911`, LU `1.26328`** (R² `0.63533 / 0.61724`, LU low-band R² `0.7413`), median `459.3 img/s`.

## Completed today (waiting for maintainer decisions before merging)

1. **`mlp_norm` study (`log/2026-11-28-mlp-norm.md`, PLAN G12):**
   - `arm/mlp-norm-bare` (`63b1735`, `elementwise_affine=False`): 6k HO `1.21944` (`+0.00033`), LU `1.26443` (`+0.00116`),
     `465.4 img/s`; collapses `w_down` stable rank (`0.035 → 0.021`).
   - `arm/mlp-norm-none` (`88e4496`, no `mlp_norm`): 6k HO `1.22024` (`+0.00113`), LU `1.26493` (`+0.00166`),
     `471.0 img/s`, zero non-finite grads; loses LU low-band R² (`0.7360` vs `0.7413`).
   - **Recommendation:** keep `main`'s affine `Block.mlp_norm` and close this check.
2. **Mirrored-skip removal, sparse meta taps, and K3 Wiener input taps (`log/2026-11-28-skips-and-k3-taps.md`, PLAN G12 + K3):**
   - **`arm/no-skips` (`f6efbec`, winner):** removes all 12 mirrored skips; beats `main` at every step `1k..6k` on both
     sets — 6k annealed **HO `1.21820` (`−0.00091`), LU `1.26306` (`−0.00022`)**, `470.9 / 463.8 img/s` (`+1.0–2.6%`).
   - `arm/sparse-meta-taps` (`d91c79a`, 3 bounded `t`-conditioned meta taps `embed→22, 2→18, 6→14`): 6k HO `1.21841`
     (`−0.00069`), LU `1.26359` (`+0.00031`), `463.9 img/s` — behind `arm/no-skips` on both sets.
   - `arm/k3-wiener-taps` (`62edca9`, `k(t)·x_t` start + 3 bounded epilogue slice taps `14, 18, 22` + `c_in` readout):
     5k HO `1.24244` (`−0.00141`), 6k HO `1.21886` (`−0.00025`, highest HO R² `0.63558`, best `t = 0.75–0.95` HO and
     `t = 0.95` protected on both sets), LU `1.26431` (`+0.00103`), `471.5 img/s` — behind `arm/no-skips` because the 3
     epilogue taps piled `G(t)·k(t)` up to `4.09×` at `t = 0.15`.
   - **Recommendation:** merge `arm/no-skips` (`f6efbec`) into `main`, close G12 (delete mirrored skips, keep affine
     `mlp_norm`), and either close K3 (keep `c(t)·x_t` with zero skips) or run one optional ablation (`k(t)·x_t` +
     `c_in(t)` with zero epilogue slice taps) before moving on.

## Parked topics (in priority order, one at a time)

1. **Conv block redesign (PLAN G10, `topics/block-design.md`):** revisit `out(c * rms_norm(read))` gain & linear budget,
   sweep `CONV_GROUP` (`32, 64, 128`) under full-rank Usui, and test multi-head topic-matched sender × receiver local
   conv (`64`-d or `128`-d heads, GQA-style shared sender/value `4` or `6` of `12` with unshared receiver/query).
2. **SwiGLU vs ReLU² (PLAN F6, `topics/speedrun-ports.md`):** grounded in CP-MLPs (`arXiv:2611.13647`), `6×`
   param-matched and `4×` width-matched ReLU².
3. **Pooled refined prompt into conv (PLAN J8) & latent feedback / multi-pass recurrence (PLAN M6).**
4. **Harness & `usuitrack` speed:** pinned non-blocking H2D copies in `data.py` (PLAN H1), `usuitrack` PLAN V2
   (`RANK_CAP`, `FULL_SHARE`, `KERNEL_RANK` 96 vs 128), `Molegrad` for tracked 3-D MoE stacks (`usuitrack` PLAN S2),
   prompt binding metric (PLAN D7), hero run (SPEC §7).

## Runs and checkpoints

Under `/mnt/mars/ai/tiny-dit/runs/`; each run keeps its logs, `config.toml`, `eval/*.png`, and probes.
- Kept checkpoints:
  - Winning skip-removal candidate (held for maintainer review / potential next baseline):
    `arm-no-skips-anneal1k` (`step_0006000`).
  - Current trunk reference (`main` `e29f7d8` equivalent): `arm-perblock-ada-tanh-anneal1k` (`step_0006000`).
  - Pre-blockwise-adaLN reference: `trunk-base-5k` (`step_0005000`), `trunk-base-anneal1k` (`step_0006000`).
  - K3 checkpoints (until K3 closes): `a6-base-6k`, `a6-c-in-readout-6k`, `a6-c-in-input-gains-6k`, `a6-c-in-wiener-6k`,
    `raw-no-skips-6k`, `raw-input-curves-6k` (step 6000).
  - Older pre-a6 references: `a5-1ep` (all), `a5-1ep-anneal6k` (36000, 38173), `a4-ref-1ep` (32173) + anneal (38173),
    and 8-block `a5-d8-base-6k`, `a5-d8-group128-6k`, `a5-d8-a7a5-3333-6k` (step 6000).
- Pruned today: checkpoints of `arm-mlp-norm-bare`, `arm-mlp-norm-none`, `arm-sparse-meta-taps`, `arm-k3-wiener-taps`,
  and `arm-no-skips-5k`.
- Power limit: 198 W (resets on reboot, `pkexec nvidia-smi -pl 198`).
- Training: idle (GPU free).

## Branches

- `main`: upgraded WIP trunk with blockwise adaLN (`e29f7d8` + docs; unpushed).
- Today's arm records: `arm/mlp-norm-bare` (`63b1735`), `arm/mlp-norm-none` (`88e4496`), `arm/no-skips` (`f6efbec`,
  winning candidate), `arm/sparse-meta-taps` (`d91c79a`), `arm/k3-wiener-taps` (`62edca9`).
- Prior records: tables-replacement (`arm/simple-tables-v2`, `arm/tables-tread-ema`, `arm/perblock-ada-ema`,
  `arm/perblock-ada-raw`, `arm/perblock-ada-tanh`), optimizer upgrade (`arm/usui-fixed-bounds`, `arm/usui-fixed-conv`),
  K3 (`arm/c-in-readout`, `arm/c-in-input-gains`, `arm/c-in-wiener`, `arm/raw-no-skips`, `arm/raw-input-curves`).
