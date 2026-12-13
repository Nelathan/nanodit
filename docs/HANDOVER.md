# Handover

For the next agent session, starting cold. Read this, `FACTS.md` and `AGENTS.md` first; `SPEC.md` is the design,
`PLAN.md` the open questions.

## How to work with the maintainer

One topic at a time: the most valuable one, worked through with the maintainer. Everything else goes into PLAN or
here, not into the conversation. The score is the uniform loss on held-out and on Lunara at 256 px; short-run arms
compare on the **annealed** score of a single-run `6k` cooldown (`steps = 6000`, `warmup = 300`, constant `usui_lr = 0.01`
through step 5000, then trailing `anneal_steps = 1000` cosine cooldown to `1e-5`, `configs/trunk-6k.toml`).

## Where it stands (2026-11-29)

The trunk on `main` (`496ed60` + docs, WIP ahead of finalized a6 — no 1-pass run yet) has the merged optimizer upgrade
(archives `2026-11-27-*`), **blockwise bottleneck adaLN** (archive `2026-11-28-blockwise-adaln`), **zero long skips**
(archive `2026-11-28-remove-mirrored-skips`), and single-run trailing `anneal_steps` cooldown in `scripts/train.py`:
- d768 × 24 at 128 px, `(conv, conv, attention, conv) × 6`, grouped 3×3 conv (`CONV_GROUP = 128`) stored as contiguous
  3-D `[6, 128, 1152]` zero-copy reshaped in `F.conv2d`, joint attention (GQA 12/3 + sink), held meta stream with split
  read, no layer-to-layer long skips, linear skip `c(t)·x_t`, logit-normal `t` (`σ = 1, shift = 1`).
- **Blockwise bottleneck adaLN:** `ada_proj` (`SiLU → Linear(768, 32) → rms_norm`) feeding one 3-D stacked full-rank
  Usui parameter `ada_blocks` (`[24, 3072, 32]`, zero-init, ceiling `√3072`, zero `block.table`), with bounded read
  gains `(1 + tanh(0.5 · scale))² ∈ (0, 4)` and bounded write gates `tanh(gate) ∈ (−1, 1)` on 2-arg additive
  `Block.write(x, delta)`.
- `UsuiTrack` (`usuitrack>=0.3.0` from PyPI, `max_norm = √fan_out` per matrix slice, `rank_fraction = 0.1` on 2-D Linears,
  `rank_fraction = 1.0` full space on 3-D stacks `conv_weight`/`ada_blocks`, random frames by default). Note: pre-v0.3.0
  `optimizer.pt` files no longer load into `load_checkpoint` (`model.safetensors` still loads via `load_run`).
- **Current trunk 6k single-run reference (`trunk-6k`, `main` `496ed60`):**
  - 5k: HO `1.24216`, LU `1.28268`.
  - 6k annealed: **HO `1.21812`, LU `1.26321`** (R² `0.63539 / 0.61689`, LU low/mid/high R² `0.7421 / 0.6520 / 0.6108`).
  - Idle throughput for this `Block` layout is `~473 img/s` (`trunk-6k` saw host activity in q4: median `461.3 img/s`).

## Waiting for maintainer decision (completed overnight 2026-11-28/29)

1. **G12 — Block MLP normalization as two parallel streams (`log/2026-11-29-mlp-2stream-norm.md`):**
   - **`arm/mlp-norm-2scalar` (`45959aa`):** `SplitRMSNorm` (shared 768-ch RMS + 2 fallback scalars `[s_slice, s_meta]`
     per block, `48` params vs `18,432`) lands level/slightly ahead on LU (**HO `1.21826` `+0.00014`, LU `1.26297`
     `−0.00024`**, `w_down` SR `0.0382/0.0423` vs `0.0346/0.0360`, idle parity `472.6 img/s`), with `s_slice ≈ 0` across
     pure-meta blocks `3–8`. **Recommendation:** merge `arm/mlp-norm-2scalar` and close G12.
   - **`arm/mlp-pre-wdown-norm` (`4f210f4`):** bare `F.rms_norm` on the SwiGLU hidden vector before `w_down` loses
     `+0.00423` HO / `+0.00419` LU (`478.9 img/s`, `+1.2%`) because normalizing after `silu * up` destroys per-token
     MLP abstention. Reject.
2. **K3 — Slice start, unit-RMS `w`-loss, and bounded in/out gains (`log/2026-11-29-k3-geometry-and-loss.md`):**
   - **`arm/k3-wiener-notaps` (`8208a68`):** analytical `k(t)·x_t` start (slice RMS `α(t) ∈ [0, 1]`) + `c_in(t)` readout,
     zero taps, zero new params — edges `trunk-6k` on both sets (**HO `1.21794` `−0.00018`, LU `1.26311` `−0.00011`**,
     highest R² `0.63562 / 0.61708`, wins `t = 0.65–0.95` on both sets). **Candidate to merge or close K3.**
   - **`arm/k3-unit-w-loss` (`265234b`):** unweighted `‖ŵ − w‖²` (`2×` end-to-midpoint weight) gives the best `t = 0.05–0.15`
     scores of any run (and improves `t = 0.85–0.95` over `trunk-6k` and `k3-wiener-notaps`) while trading `+0.002` in mid-`t`
     (`+0.00047 / +0.00012` overall). Reject on uniform velocity loss; keeps unweighted `‖F − T‖²` justified.
   - **`arm/k3-bounded-inout` (`31df060`):** bounded learned `in_gain ∈ (0, 2k(t))` and `out_gain ∈ (0, 4c_in(t))` wins
     `t = 0.75–0.95` (`−0.0023` HO at `0.95`, `−0.0032` LU at `0.75`) by pushing `in_gain` to `1.3–1.84× k(t)` and
     shrinking `out_gain` to `0.34–0.86× c_in(t)`, but early moving-scale drag (`+0.008` at 1k) leaves it `+0.00084 / +0.00045`
     behind at 6k. Reject online learning; optionally test a fixed analytical curve (`1.5·k(t)` / `0.5–1.0·c_in(t)`) or
     close K3 on `arm/k3-wiener-notaps` (or `c(t)·x_t`) and move directly to G10.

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
  - **Current trunk 6k single-run reference (`main` `496ed60`):** `trunk-6k` (`step_0006000`).
  - **Pending review candidates:** `arm-mlp-norm-2scalar` (`step_0006000`), `arm-k3-wiener-notaps` (`step_0006000`).
  - Prior 2-run trunk reference (`main` `2cd33bc` equivalent): `arm-no-skips-anneal1k` (`step_0006000`).
  - Prior blockwise-adaLN (12-skip) reference: `arm-perblock-ada-tanh-anneal1k` (`step_0006000`).
  - Pre-blockwise-adaLN reference: `trunk-base-5k` (`step_0005000`), `trunk-base-anneal1k` (`step_0006000`).
  - K3 checkpoints (until K3 closes): `a6-base-6k`, `a6-c-in-readout-6k`, `a6-c-in-input-gains-6k`, `a6-c-in-wiener-6k`,
    `raw-no-skips-6k`, `raw-input-curves-6k` (step 6000).
  - Older pre-a6 references: `a5-1ep` (all), `a5-1ep-anneal6k` (36000, 38173), `a4-ref-1ep` (32173) + anneal (38173),
    and 8-block `a5-d8-base-6k`, `a5-d8-group128-6k`, `a5-d8-a7a5-3333-6k` (step 6000).
- Pruned overnight: temporary checkpoints of `arm-mlp-pre-wdown-norm`, `arm-k3-unit-w-loss`, `arm-k3-bounded-inout`.
- Power limit: 198 W (resets on reboot, `pkexec nvidia-smi -pl 198`).
- Training: idle (GPU free).

## Branches

- `main`: upgraded WIP trunk with blockwise adaLN + zero long skips + single-run `anneal_steps` (`496ed60` + docs; unpushed).
- Arm records: `arm/mlp-norm-2scalar` (`45959aa`), `arm/mlp-pre-wdown-norm` (`4f210f4`), `arm/k3-wiener-notaps` (`8208a68`),
  `arm/k3-unit-w-loss` (`265234b`), `arm/k3-bounded-inout` (`31df060`), `arm/mlp-norm-bare` (`63b1735`),
  `arm/mlp-norm-none` (`88e4496`), `arm/no-skips` (`f6efbec`, merged), `arm/sparse-meta-taps` (`d91c79a`),
  `arm/k3-wiener-taps` (`62edca9`), tables-replacement (`arm/simple-tables-v2`, `arm/tables-tread-ema`,
  `arm/perblock-ada-ema`, `arm/perblock-ada-raw`, `arm/perblock-ada-tanh`), optimizer upgrade (`arm/usui-fixed-bounds`,
  `arm/usui-fixed-conv`), K3 (`arm/c-in-readout`, `arm/c-in-input-gains`, `arm/c-in-wiener`, `arm/raw-no-skips`,
  `arm/raw-input-curves`).
