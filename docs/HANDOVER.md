# Handover

For the next agent session, starting cold. Read this, `FACTS.md` and `AGENTS.md` first; `SPEC.md` is the design,
`PLAN.md` the open questions.

## How to work with the maintainer

One topic at a time: the most valuable one, worked through with the maintainer. Everything else goes into PLAN or
here, not into the conversation. The score is the uniform loss on held-out and on Lunara at 256 px; short-run arms
compare on the **annealed** score of a `5k + 1k` cooldown run (`5000` constant-lr steps at `usui_lr = 0.01`, then a
`1000`-step cosine cooldown to `1e-5`, SPEC §6).

## Where it stands (2026-11-27)

The trunk on `main` (`1b10837`, WIP ahead of finalized a6 — no 1-pass run yet) has the merged optimizer upgrade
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
- **Step profile (`log/2026-11-27-step-profile-d24-usui-lab.md`):** warm step `556.7 ms` (`460 img/s`): `data 9.2 ms`,
  `forward_backward 474.8 ms` (85.3 %), `usui_step 72.0 ms` wall / `38.4 ms` GPU (12.9 %), `fallback_step 0.7 ms`.
- **New trunk short-run reference:** `configs/trunk-base-5k.toml` + `configs/trunk-base-anneal1k.toml` (`usui_lr = 0.01`,
  `5000` + `1000` cooldown to `1e-5`), launching next.

## Next topic (after `trunk-base-5k` + `trunk-base-anneal1k` reference finishes)

1. **Tables replacement (`arm/simple-tables`, pre-a6 work in `stash@{0}`, PLAN G11):** rebuild cleanly on the upgraded
   trunk against the new `5k + 1k` annealed reference.

## Parked topics (in priority order, one at a time)

2. **Slice start / input curves (PLAN K3, paused until after tables):** all 6 K3 checkpoints still kept (`a6-base-6k`,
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
- Kept checkpoints: `a6-base-6k`, `a6-c-in-readout-6k`, `a6-c-in-input-gains-6k`, `a6-c-in-wiener-6k`,
  `raw-no-skips-6k`, `raw-input-curves-6k` (step 6000, until K3 closes); older pre-a6 references `a5-1ep` (all),
  `a5-1ep-anneal6k` (36000, 38173), `a4-ref-1ep` (32173) + anneal (38173), and 8-block `a5-d8-base-6k`,
  `a5-d8-group128-6k`, `a5-d8-a7a5-3333-6k` (step 6000).
- Power limit: 198 W (resets on reboot, `pkexec nvidia-smi -pl 198`).
- Training: launching `trunk-base-5k` + `trunk-base-anneal1k`.

## Branches

- `main`: upgraded WIP trunk (`1b10837` + closure docs/profile).
- Optimizer upgrade arm records: `arm/usui-fixed-bounds` (`cc0de12`), `arm/usui-fixed-conv` (`ca9ee95`).
- K3 arms (kept as records): `arm/c-in-readout`, `arm/c-in-input-gains`, `arm/c-in-wiener`, `arm/raw-no-skips`,
  `arm/raw-input-curves`. Older arms: `git branch --list 'arm/*'`.
- `stash@{0}`: pre-a6 `arm/simple-tables` (do not drop until rebuilt on the new trunk).
