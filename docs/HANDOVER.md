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
`2026-12-13-k3-wiener-notaps`), and **half-norm weight init `INIT_SCALE = 0.5` + `usuitrack 0.3.1` at `usui_lr = 0.0025`,
`beta = 0.98`, `rank_fraction = 0.1`, `fallback_lr = 0.0025`** (archive `2026-12-16-usuitrack-v31-and-half-norm-init`).

- **`tiny-dit → nanodit` migration complete (`7738653`):** `/mnt/mars/ai/nanodit`, `/run/media/djg/vel-ssd/nanodit`,
  `/mnt/luna/nanodit`, `wandb_project = "nanodit"` in `configs/trunk-6k.toml` and `configs/a6-1ep.toml`.
- **Current 6k trunk reference (`arm-v31-init-half-norm`, wandb `mf9rpoq6`, `log/2026-12-16-usuitrack-v31-c2-sweep.md`):**
  - **HO 6k:** `1.22368` (`R² = 0.63475`, `low/mid/high = 0.8134 / 0.6881 / 0.6250`), HO 5k `1.24170`.
  - **LU 6k:** `1.26760` (`R² = 0.61631`, `low/mid/high = 0.7396 / 0.6520 / 0.6102`), LU 5k `1.28115`.
  - **Throughput:** `484.0 img/s` at 220 W (`nonfinite_grads = 0`, `norm_ratio = 0.9995`, `sr = 0.2078`, `part = 0.4920`,
    step-6k norm capture `0.6690`, energy capture `0.4666`, `ada_proj.1` SV1 `2.789` / `51.1%` at `norm_ratio = 0.690`).
- **Closed on 2026-12-16 (PLAN C2):**
  - `beta = 0.95 / usui_lr = 0.0040` (`lr_eff`-matched) lost by `+0.00258` HO / `+0.00342` LU (`1.22722 / 1.27150`) —
    deeper negative plateau `cos` (`-0.106` vs `-0.070`) clamped `soft_gate` harder and stalled `3k → 5k`.
  - `rank_fraction = 0.05` gained `+8.8%` speed (`526.5` vs `483.9 img/s` at 220 W) but regressed `+0.01482` HO /
    `+0.01289` LU (`1.23946 / 1.28096`) by rank-starving wide SwiGLU layers (`w_down` `r = 64` vs `160`).
  - `INIT_SCALE = 0.5` beat full-norm init at 6/6 HO and 5/6 LU checkpoints (`-0.00096` HO / `-0.00047` LU) and was
    merged into `main` (`f6e13f8`) and `SPEC.md`.
- **Probed on 2026-12-16 (PLAN C5, parked for 1-epoch):** `arm-v31-inspan-tan-sq` (`vj4gvghb`, branch
  `arm/inspan-tan-sq` `2bae397`, `log/2026-12-16-inspan-tan-sq.md`) — soft-gated (`‖W‖² / max_norm²`) one-sided
  in-span tangential projection (`⊥ W Q`) broke the `~1.5× r` rank ceiling (`erank` climbed `2k → 6k` to
  `1.61–3.03× r`, `+54–78%`, and exact step-6k energy capture rose `0.4666 → 0.5181`), but lost `+0.00258` HO /
  `+0.00202` LU (`1.22626 / 1.26962`) at 6k by preserving random init noise `W_0` in `W_out` and capping dominant
  singular values `30–35%` lower. Parked for 1-epoch / delayed or partial-strength testing.

### Active topic: Conv block redesign (PLAN G10, `topics/block-design.md`)

1. **Arm 1 read (2026-12-16, `log/2026-12-16-conv-group-softfloor.md`, branch `arm/conv-group-softfloor` `40be7b9`):**
   - CPU probes on `arm-v31-init-half-norm` showed late conv blocks (`11–23`) hack a 1–4 channel DC sink inside bare
     global `F.rms_norm(read, (768,))` (`52–98×` max/med, `74–91%` energy in top-8 channels, silenced by `c` to
     `0.03–0.12×`) to preserve quiet-neighborhood amplitude, crushing the other 5 groups and inflating zero-padded
     border writes by `1.15–1.68×` at `t = 0.85`.
   - Replacing bare global RMSNorm with **per-group soft-floor RMSNorm** (`read_g / √(mean(read_g²) + ε_g²)`, 6 learned
     `softplus` scalars/block initialized at `0.5`, `+108` fallback params) eliminated the hacked sink (`max/med`
     `2.6–4.7×`, top-8 `4–9%`), cross-group crushing, and border inflation at identical throughput (`485.5` vs
     `483.9 img/s` at 220 W, `nonfinite_grads = 0`).
   - Scores at 6k: HO `1.22371` (`+0.00003`, `R² 0.63485` `+0.00010`), LU `1.26730` (`−0.00030`, `R² 0.61669`
     `+0.00038`, `−0.00320` at `t = 0.9–1.0`); ahead at 5/5 constant-LR HO checkpoints (`−0.00073` at 5k) and all 3
     spatial-frequency bands on both sets. All 108 `ε_g` grew to `0.60–0.82` (`r / ε_g = 0.08–0.43`, near-linear
     soft-capped regime). Waiting on maintainer decision to merge into `main`.
2. **Next G10 arms:**
   - Unconfounded **`CONV_GROUP` diminishing-returns sweep (`64` and `256` vs `128`, plus `32` if `64` stays close)**
     under full-rank Usui (`max_norm = √G`).
   - **Linear budget & GQA-grouped conv:** drop `b` (`3W → 2W`, `-10.6M` params) and GQA-style shared sender/value
     groups with unshared receiver heads.

## Parked topics (in priority order, one at a time)

1. **Conv block redesign (PLAN G10, `topics/block-design.md`).**
2. **SwiGLU vs ReLU² (PLAN F6, `topics/speedrun-ports.md`):** grounded in CP-MLPs (`arXiv:2611.13647`), `6×`
   param-matched and `4×` width-matched ReLU².
3. **Pooled refined prompt into conv (PLAN J8) & latent feedback / multi-pass recurrence (PLAN M6).**
4. **Harness & speed:** pinned non-blocking H2D copies in `data.py` (PLAN H1), prompt binding metric (PLAN D7), hero run
   (SPEC §7).

## Runs and checkpoints

Under `/mnt/mars/ai/nanodit/runs/`; each run keeps its logs, `config.toml`, `eval/*.png`, and probes.
- **Active trunk reference checkpoint:** `arm-v31-init-half-norm` (`step_0006000`, exact `main` trunk on `usuitrack 0.3.1`
  + `INIT_SCALE = 0.5`; held for G10 CPU probes).
- Pruned on 2026-12-16 upon C2 closure: `arm-v31-b95-lr0040`, `arm-v31-rf005`, `arm-v3-soft-raw`, `arm-v3-aim-polar-mtz`,
  `arm-init-half-norm`, and incompatible pre-`SplitRMSNorm` `trunk-6k`.
- Older pre-a6 references: `a5-1ep` (all), `a5-1ep-anneal6k` (36000, 38173), `a4-ref-1ep` (32173) + anneal (38173),
  and 8-block `a5-d8-base-6k`, `a5-d8-group128-6k`, `a5-d8-a7a5-3333-6k` (step 6000).
- Power limit: currently `220 W` after reboot (maintainer prefers `180 W` for quiet operation via `pkexec nvidia-smi -pl 180`; standard timed reference cap is `200 W`).
- Training: idle (GPU free).

## Branches

- `main`: upgraded WIP trunk with PyPI `usuitrack >= 0.3.1`, Python 3.15 / `torch 2.15+cu134`,
  blockwise adaLN, zero long skips, `SplitRMSNorm`, analytical Wiener `k(t)·x_t` start + `c_in(t)` readout,
  `INIT_SCALE = 0.5`, `usui_lr = 0.0025 / beta = 0.98 / rf = 0.10`, and `nanodit` paths/wandb (unpushed).
- G10 / C2 / C5 / `usuitrack 0.3.x` arm records: `arm/conv-group-softfloor` (`40be7b9`), `arm/inspan-tan-sq` (`2bae397`), `arm/v31-init-half-norm` (`f6e13f8`, merged), `arm/v3-soft-raw` (`b0225f3`),
  `arm/v3-hold-prepolar` (`12d06a9`), `arm/v3-hold-gate` (`7b7a826`), `arm/init-half-norm` (`5664388`),
  `arm/v3-maxnorm-polar-mtz` (`4695f4e`), `arm/v3-aim-polar-mtz` (`458ebcd`), `arm/v3-old-steplaw` (`8728e78`).
- Prior arm records: `arm/mlp-norm-2scalar` (`45959aa`, merged), `arm/mlp-pre-wdown-norm` (`4f210f4`),
  `arm/k3-wiener-notaps` (`8208a68`, merged), `arm/k3-unit-w-loss` (`265234b`), `arm/k3-bounded-inout` (`31df060`),
  `arm/mlp-norm-bare` (`63b1735`), `arm/mlp-norm-none` (`88e4496`), `arm/no-skips` (`f6efbec`, merged),
  `arm/sparse-meta-taps` (`d91c79a`), `arm/k3-wiener-taps` (`62edca9`), tables-replacement, optimizer upgrade, K3.
