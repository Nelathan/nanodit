# Handover

For the next agent session, starting cold. Read this, `FACTS.md` and `AGENTS.md` first; `SPEC.md` is the design,
`PLAN.md` the open questions.

## How to work with the maintainer

One topic at a time: the most valuable one, worked through with the maintainer. Everything else goes into PLAN or
here, not into the conversation. The score is the uniform loss on held-out and on Lunara at 256 px; short-run arms
compare on the **annealed** score of a `5k + 1k` cooldown run (`5000` constant-lr steps at `usui_lr = 0.01`, then a
`1000`-step cosine cooldown to `1e-5`, SPEC §6).

## Where it stands (2026-11-28)

The trunk on `main` (`96329c4`, WIP ahead of finalized a6 — no 1-pass run yet) has the merged optimizer upgrade
(archives `2026-11-27-usui-eigh-removed`, `2026-11-27-adaln-zero-init`, `2026-11-27-usui-fixed-bounds-and-conv`):
- d768 × 24 at 128 px, `(conv, conv, attention, conv) × 6`, grouped 3×3 conv (`CONV_GROUP = 128`) stored as contiguous
  3D `[6, 128, 1152]` zero-copy reshaped in `F.conv2d`, joint attention (GQA 12/3 + sink), held meta stream with split
  read, shared zero-init `ada.1` + per-block zero-init `table`, 12 mirrored scalar skips, linear skip `c(t)·x_t`,
  logit-normal `t` (`σ = 1, shift = 1`).
- `UsuiTrack` (`step_rule = "fixed"`, `frame_init = "random"`, `rank_fraction = 0.1`, `usui_lr = 0.01`) grouped by
  `fan_out` with absolute Frobenius ceilings `(None, √fan_out)` on all 2D `Linear` weights and all 108 full-rank
  `[128, 1152]` conv group slices (`r = 128`, ceiling `√128 = 11.31`). `Molegrad` wraps subspace-tracked `Linear`s;
  full-space matrices stay on PyTorch autograd. `StochasticAdamW` (`fallback_lr = 0.0025`) trains norms, biases,
  refiner gates, long-skip weights, null tokens/keys, and adaLN tables.
- **`usuitrack` local pin:** `pyproject.toml` points to `{ path = "../usuitrack", editable = true }` on `usuitrack`'s
  local `lab` branch (`04bc6b5`, unpushed — maintainer will push `lab` and repin before finalizing a6).
- **Trunk short-run reference completed (`configs/trunk-base-5k.toml` + `configs/trunk-base-anneal1k.toml`):**
  - 5k constant: HO `1.24807`, LU `1.28934`, median `453.0 img/s`.
  - 6k annealed: HO `1.22680`, LU `1.27206` (R² `0.63407` / `0.61535`), median `456.8 img/s`.

## Active topic — waiting on maintainer decision

1. **Tables replacement (PLAN G11 + J7, `log/2026-11-28-tables-replacement.md`):**
   - Complete 5-arm `5k + 1k` study done against `trunk-base` (`1.22680` / `1.27206`):
     - `arm/simple-tables-v2` (`3def793`, faithful `stash@{0}`): `+0.01305` / `+0.01182` (mid-`t` crater).
     - `arm/tables-tread-ema` (`3f1d525`, `N_MOD = 4` + 8 scalars/block + bounded reads + EMA meta): `+0.00908` / `+0.00738`.
     - `arm/perblock-ada-raw` (`cf1cf46`, per-block Usui bottleneck `[24, 3072, 32]`, zero `table`, raw `1+s`, additive): `−0.00462` / `−0.00499` (but `|gate|` grows to `5–7`).
     - `arm/perblock-ada-ema` (`319d642`, same + bounded reads `(1+tanh(0.5·s))²` + EMA `hold((1−α²)·meta + α·δ)`): `−0.00760` / `−0.00725`.
     - **`arm/perblock-ada-tanh` (`b4843f8`, same + bounded reads `(1+tanh(0.5·s))²` + `tanh` gates + additive `hold(meta + α·δ)`): `−0.00769` HO (`1.21911`) / `−0.00878` LU (`1.26328`), best across all 10 `t` bins and all 3 frequency bands, `−49k` net params, zero `block.table`, `+0.4–1.3 %` throughput.**
   - Waiting on maintainer sign-off to merge `arm/perblock-ada-tanh` into `main` (simplifying `Block.write(x, delta)` back to 2 args and removing temporary arm configs), close G11 (tables) and J7, update `SPEC.md`, drop obsolete `stash@{0}`, and move to K3.

## Parked topics (in priority order, one at a time)

2. **Slice start / input curves (PLAN K3, next after tables merges):** all 6 K3 checkpoints still kept (`a6-base-6k`,
   `a6-c-in-readout-6k`, `a6-c-in-input-gains-6k`, `a6-c-in-wiener-6k`, `raw-no-skips-6k`, `raw-input-curves-6k`).
3. **Skips replacement (PLAN G12):** replace mirrored skips (including degenerate `11→12`) with speedrun-style taps
   after K3 settles.
4. **Conv formula & group size recheck at 24 blocks (PLAN G10):** revisit `out(c * rms_norm(read))` and sweep
   `CONV_GROUP` (`32, 64, 128`) under full-rank Usui (`rel_step / lr = 1.000` at every `G`).
5. **Harness & `usuitrack` speed:** pinned non-blocking H2D copies in `data.py` (PLAN H1), `usuitrack` PLAN V2
   (end-to-end re-verify `RANK_CAP`, `FULL_SHARE`, `KERNEL_RANK` 96 vs 128), `Molegrad` for tracked 3D MoE stacks
   (`usuitrack` PLAN S2), prompt into conv (PLAN J8), prompt binding metric (PLAN D7), hero run (SPEC §7).

## Runs and checkpoints

Under `/mnt/mars/ai/tiny-dit/runs/`; each run keeps its logs, `config.toml`, `eval/*.png`, and probes.
- Kept checkpoints:
  - Active trunk reference: `trunk-base-5k` (`step_0005000`), `trunk-base-anneal1k` (`step_0006000`).
  - Winning tables-replacement candidate (held until maintainer decides): `arm-perblock-ada-tanh-anneal1k` (`step_0006000`).
  - K3 checkpoints (until K3 closes): `a6-base-6k`, `a6-c-in-readout-6k`, `a6-c-in-input-gains-6k`, `a6-c-in-wiener-6k`,
    `raw-no-skips-6k`, `raw-input-curves-6k` (step 6000).
  - Older pre-a6 references: `a5-1ep` (all), `a5-1ep-anneal6k` (36000, 38173), `a4-ref-1ep` (32173) + anneal (38173),
    and 8-block `a5-d8-base-6k`, `a5-d8-group128-6k`, `a5-d8-a7a5-3333-6k` (step 6000).
- Power limit: 198 W (resets on reboot, `pkexec nvidia-smi -pl 198`).
- Training: idle (GPU free).

## Branches

- `main`: upgraded WIP trunk (`96329c4` + tables-replacement log and doc updates).
- Tables-replacement arms (kept as records): `arm/simple-tables-v2` (`3def793`), `arm/tables-tread-ema` (`3f1d525`),
  `arm/perblock-ada-ema` (`319d642`), `arm/perblock-ada-raw` (`cf1cf46`), `arm/perblock-ada-tanh` (`b4843f8`, winner).
- Optimizer upgrade arm records: `arm/usui-fixed-bounds` (`cc0de12`), `arm/usui-fixed-conv` (`ca9ee95`).
- K3 arms (kept as records): `arm/c-in-readout`, `arm/c-in-input-gains`, `arm/c-in-wiener`, `arm/raw-no-skips`,
  `arm/raw-input-curves`. Older arms: `git branch --list 'arm/*'`.
- `stash@{0}`: pre-a6 `arm/simple-tables` (now rebuilt and measured as `arm/simple-tables-v2`; ready to drop once
  maintainer confirms).
