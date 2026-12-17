# Handover

For the next agent session, starting cold. Read this, `FACTS.md` and `AGENTS.md` first; `SPEC.md` is the design,
`PLAN.md` the open questions.

## How to work with the maintainer

One topic at a time: the most valuable one, worked through with the maintainer. Everything else goes into PLAN or
here, not into the conversation. The score is the uniform loss on held-out and on Lunara at 256 px; short-run arms
compare on the **annealed** score of a single-run `6k` cooldown (`steps = 6000`, `warmup = 300`, constant lr through
step 5000, then trailing `anneal_steps = 1000` cosine cooldown to `1e-5`, `configs/trunk-6k.toml`).

## Where it stands (2026-12-16)

The trunk on `main` (unpushed, WIP ahead of finalized a6 — no 1-pass run yet) runs Python 3.15.2 /
`torch 2.15.0+cu134` / PyPI **`usuitrack >= 0.3.1`**, **blockwise bottleneck adaLN** (archive `2026-11-28-blockwise-adaln`), **zero long
skips** (archive `2026-11-28-remove-mirrored-skips`), **`SplitRMSNorm`** 2-scalar MLP norm (archive
`2026-12-13-mlp-norm-2scalar`), **analytical Wiener `k(t)·x_t` slice start + `c_in(t)` readout** (archive
`2026-12-13-k3-wiener-notaps`), **half-norm weight init `INIT_SCALE = 0.5` + `usuitrack 0.3.1` at `usui_lr = 0.0025`,
`beta = 0.98`, `rank_fraction = 0.1`, `fallback_lr = 0.0025`** (archive `2026-12-16-usuitrack-v31-and-half-norm-init`),
**per-group soft-floor RMSNorm on the conv read** (archive `2026-12-16-conv-group-softfloor`, merged `8c8f28d`), and
**`CONV_GROUP = 64`** (`12` groups/block, archive `2026-12-16-conv-group-64`), and **conv `conv_in` = C and shared `v` only, `CONV_KV_RATIO = 4`** (`226.94M` params, archive `2026-12-17-conv-drop-b-and-gqa-4to1`).

- **`tiny-dit → nanodit` migration complete (`7738653`):** `/mnt/mars/ai/nanodit`, `/run/media/djg/vel-ssd/nanodit`,
  `/mnt/luna/nanodit`, `wandb_project = "nanodit"` in `configs/trunk-6k.toml` and `configs/a6-1ep.toml`.
- **Current 6k trunk reference (`arm-v31-conv-g64`, wandb `48wdhv4r`, `log/2026-12-16-conv-group-sweep.md`):**
  - **HO 6k:** `1.22419` (`R² = 0.63460`, `low/mid/high = 0.8138 / 0.6879 / 0.6249`), HO 5k `1.24169`.
  - **LU 6k:** `1.26779` (`R² = 0.61652`, `low/mid/high = 0.7405 / 0.6523 / 0.6104`), LU 5k `1.28223`.
  - **Throughput:** `499.3 img/s` at 220 W (`8796 MiB` VRAM, `nonfinite_grads = 0`, `norm_ratio = 0.99949`; prior `G = 128`
    reference `arm-v31-conv-group-softfloor` was `1.22371 / 1.26730` at `485.5 img/s`, `9777 MiB`).
- **Closed on 2026-12-16 (PLAN C2):**
  - `beta = 0.95 / usui_lr = 0.0040` (`lr_eff`-matched) lost by `+0.00258` HO / `+0.00342` LU (`1.22722 / 1.27150`).
  - `rank_fraction = 0.05` gained `+8.8%` speed (`526.5` vs `483.9 img/s`) but regressed `+0.01482` HO / `+0.01289` LU.
  - `INIT_SCALE = 0.5` beat full-norm init (`-0.00096` HO / `-0.00047` LU) and was merged into `main` (`f6e13f8`).
- **Probed on 2026-12-16 (PLAN C5, parked for 1-epoch):** `arm-v31-inspan-tan-sq` (`vj4gvghb`, branch
  `arm/inspan-tan-sq` `2bae397`, `log/2026-12-16-inspan-tan-sq.md`) — soft-gated one-sided in-span tangential projection
  (`⊥ W Q`) broke the `~1.5× r` rank ceiling (`erank` `1.61–3.03× r`, capture `0.4666 → 0.5181`), but lost `+0.00258`
  HO / `+0.00202` LU at 6k by preserving `W_0` noise in `W_out`. Parked for 1-epoch candidates (offset gate,
  ceiling-only, tiny init).

### Active topic: Conv block redesign (PLAN G10, `topics/block-design.md`)

1. **Per-group soft-floor conv RMSNorm merged (`8c8f28d`, archive `2026-12-16-conv-group-softfloor`, `log/2026-12-16-conv-group-softfloor.md`).**
2. **`CONV_GROUP = 64` merged (archive `2026-12-16-conv-group-64`, `log/2026-12-16-conv-group-sweep.md`):** equal-wall-clock
   tie with `G = 128` (`499.3` vs `485.5 img/s`, `−7.96M` params, `−1 GB` VRAM, preferred 6k samples).
3. **Measured (2026-12-17, `log/2026-12-17-conv-drop-b-and-gqa.md`, all at `180 W`):**
   - `arm-v31-conv-drop-b` (`ca005m8w`, `arm/conv-drop-b` `0e27646`, `234.90M`, `−10.62M`): `1.22492 / 1.26882`
     (`+0.00073 / +0.00103` vs `g64`), `500.8 img/s`, eliminates `t = 0.85` read spiking (`4.08–19.02× → 1.25–1.98×`).
   - GQA-conv (`CONV_KV_RATIO = 2, 3, 4` on `drop-b`): `gqa6` (`229.59M`, `488.8 img/s`, `1.22649 / 1.26960`), `gqa4`
     (`227.82M`, `504.4 img/s`, `1.22667 / 1.26951`), `gqa3` (`226.94M`, `503.1 img/s`, `1.22585 / 1.26897`).
   - `arm-v31-conv-g32-gqa4to1` (`ugdfghum`, `222.96M`, `log/2026-12-17-conv-g32-gqa4to1.md`): loss level with `gqa3`, `475.5 img/s`
     (`groups = 6` conv at `G = 32` is slow). *Decided* (2026-12-17): `drop-b` + 4:1 at `G = 64` (`arm/conv-gqa3`) merged. Next topic:
     topic-matched sender × receiver local conv (PLAN G10 item 2). Checkpoints pruned.

## Parked topics (in priority order, one at a time)

1. **Conv block redesign (PLAN G10, `topics/block-design.md`).**
2. **SwiGLU vs ReLU² (PLAN F6, `topics/speedrun-ports.md`):** grounded in CP-MLPs (`arXiv:2611.13647`), `6×`
   param-matched and `4×` width-matched ReLU².
3. **Pooled refined prompt into conv (PLAN J8) & latent feedback / multi-pass recurrence (PLAN M6).**
4. **Harness & speed:** pinned non-blocking H2D copies in `data.py` (PLAN H1), prompt binding metric (PLAN D7), hero run
   (SPEC §7).

## Runs and checkpoints

Under `/mnt/mars/ai/nanodit/runs/`; each run keeps its logs, `config.toml`, `eval/*.png`, and probes.
- Pruned on 2026-12-16: closed C2 checkpoints, `arm-v31-inspan-tan-sq`, `arm-v31-conv-group-softfloor`,
  `arm-v31-conv-g32`, `arm-v31-conv-g64`, `arm-v31-conv-g256`, and incompatible pre-softfloor `arm-v31-init-half-norm`.
- Older pre-a6 references: `a5-1ep` (all), `a5-1ep-anneal6k` (36000, 38173), `a4-ref-1ep` (32173) + anneal (38173),
  and 8-block `a5-d8-base-6k`, `a5-d8-group128-6k`, `a5-d8-a7a5-3333-6k` (step 6000).
- Power limit: set to **`180 W`** (`pkexec` / maintainer terminal) for quiet operation.
- Training: launching `arm-v31-conv-drop-b` at `180 W`.

## Branches

- `main`: upgraded WIP trunk with PyPI `usuitrack >= 0.3.1`, Python 3.15 / `torch 2.15+cu134`,
  blockwise adaLN, zero long skips, `SplitRMSNorm`, analytical Wiener `k(t)·x_t` start + `c_in(t)` readout,
  `INIT_SCALE = 0.5`, `usui_lr = 0.0025 / beta = 0.98 / rf = 0.10`, per-group soft-floor conv RMSNorm (`8c8f28d`),
  `CONV_GROUP = 64`, and `nanodit` paths/wandb (unpushed).
- G10 / C2 / C5 / `usuitrack 0.3.x` arm records: `arm/conv-drop-b`, `arm/conv-group-256` (`44ee513`),
  `arm/conv-group-32` (`0e8b79e`), `arm/conv-group-64` (`4bd7f10`, merged), `arm/conv-group-softfloor` (`40be7b9`, merged),
  `arm/inspan-tan-sq` (`2bae397`), `arm/v31-init-half-norm` (`f6e13f8`, merged), `arm/v3-soft-raw` (`b0225f3`),
  `arm/v3-hold-prepolar` (`12d06a9`), `arm/v3-hold-gate` (`7b7a826`), `arm/init-half-norm` (`5664388`),
  `arm/v3-maxnorm-polar-mtz` (`4695f4e`), `arm/v3-aim-polar-mtz` (`458ebcd`), `arm/v3-old-steplaw` (`8728e78`).
- Prior arm records: `arm/mlp-norm-2scalar` (`45959aa`, merged), `arm/mlp-pre-wdown-norm` (`4f210f4`),
  `arm/k3-wiener-notaps` (`8208a68`, merged), `arm/k3-unit-w-loss` (`265234b`), `arm/k3-bounded-inout` (`31df060`),
  `arm/mlp-norm-bare` (`63b1735`), `arm/mlp-norm-none` (`88e4496`), `arm/no-skips` (`f6efbec`, merged),
  `arm/sparse-meta-taps` (`d91c79a`), `arm/k3-wiener-taps` (`62edca9`), tables-replacement, optimizer upgrade, K3.
