# Handover

For the next agent session, starting cold. Read this, `FACTS.md` and `AGENTS.md` first; `SPEC.md` is the design,
`PLAN.md` the open questions.

## How to work with the maintainer

One topic at a time: the most valuable one, worked through with the maintainer. Everything else goes into PLAN or
here, not into the conversation. The score is the uniform loss on held-out and on Lunara at 256 px; short-run arms
compare on the **annealed** score of a single-run `6k` cooldown (`steps = 6000`, `warmup = 300`, constant lr through
step 5000, then trailing `anneal_steps = 1000` cosine cooldown to `1e-5`, `configs/trunk-6k.toml`).

## Where it stands (2026-12-14)

The trunk on `main` (`84e5c8a` + docs; unpushed, WIP ahead of finalized a6 — no 1-pass run yet) runs Python 3.15.2 /
`torch 2.15.0+cu134` / PyPI **`usuitrack >= 0.3.0`**, **blockwise bottleneck adaLN** (archive
`2026-11-28-blockwise-adaln`), **zero long skips** (archive `2026-11-28-remove-mirrored-skips`), **`SplitRMSNorm`**
2-scalar MLP norm (`f4bb562`, archive `2026-12-13-mlp-norm-2scalar`), and **analytical Wiener `k(t)·x_t` slice start +
`c_in(t)` readout** (`0d72ccc`, archive `2026-12-13-k3-wiener-notaps`).

### Active blocker / decision: `usuitrack 0.3.0` persistence-aim anti-tracking & half-norm init (PLAN C2)

Full isolation completed (`log/2026-12-14-usuitrack-v3-anti-tracking.md`, `log/2026-12-14-init-half-norm.md`):
- **Root cause found and proven:** Shipped PyPI `usuitrack 0.3.0` (`trunk-v3-6k` `1.23479` HO, `trunk-v3-lr0025-b98`
  `1.22979`, `arm-v3-old-steplaw` `1.22947`) trails pre-v0.3.0 `arm-k3-wiener-notaps` (`1.21794` HO / `1.26311` LU) by
  `+0.0115` to `+0.0169` HO regardless of lr, `beta`, or step law. Under negative plateau `grad_moment_cosine`,
  `A = G_t^T M_{t-1}` flips sign on oscillating modes and repels `Q` into `G`'s nullspace (step-5000 exact capture
  `0.188`, `0.102` on `attn.qkv`, 2.5–3.5× below random).
- **Fix proven in 6k runs (on diagnostic arm branches, not yet merged to `main` or `../usuitrack`):** right-aligning
  `A' = A @ polar(M_{t-1}^T Z_t)` restores step-5000 capture (`0.917` / `0.887`), `ada_proj.1` spectrum, and annealed
  loss:
  - `arm-v3-aim-polar-mtz` (`arm/v3-aim-polar-mtz` `458ebcd`, old step law `0.01 / 0.95` + full `patch_embed`): **HO
    `1.21815`** (`+0.00021` vs `k3`), **LU `1.26318`** (`+0.00007`), R² `0.63562 / 0.61720`.
  - `arm-v3-maxnorm-polar-mtz` (`arm/v3-maxnorm-polar-mtz` `4695f4e`, uniform `max_norm`, `0.0025 / 0.98`): **HO
    `1.22071`**, **LU `1.26402`**, new best LU R² **`0.61746`** (beats `k3` pre-anneal at 5k: `1.23969` vs `1.24207`).
  - `arm-init-half-norm` (`arm/init-half-norm` `5664388`, `INIT_SCALE = 0.5` on `arm/v3-maxnorm-polar-mtz`, `0.0025 /
    0.98`): **HO `1.21900`** (`-0.00171` vs full-norm init, `-0.00453` ahead of `k3` at 5k), **LU `1.26338`**
    (`-0.00064`), R² `0.63549 / 0.61728`, smooth `norm_ratio` climb `0.50 → 0.78 (@1k) → 0.95 (@2k) → 1.00 (@4k)`.
- **Waiting on maintainer:**
  1. Fix `usuitrack` upstream (e.g. `polar(M^T Z)` or alternative sign-safe aim in `../usuitrack` + release) vs temporary
     subclass on `nanodit` `main`.
  2. Lock `usui_lr = 0.0025, beta = 0.98` (or test `0.003`) under uniform `max_norm` and decide whether to merge
     `INIT_SCALE = 0.5` (`arm/init-half-norm`) into `SPEC.md` and `main`.
  3. Once C2 closes, start **PLAN G10** (conv block redesign).

## Parked topics (in priority order, one at a time)

1. **Close PLAN C2 (`usuitrack` aim fix + uniform `max_norm` lr + `INIT_SCALE = 0.5` merge).**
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
- Pruned on 2026-12-14 (superseded v0.3.0 investigation checkpoints): `trunk-v3-6k`, `trunk-v3-lr0025-b98`,
  `arm-v3-old-steplaw`, `arm-v3-maxnorm-polar-mtz`, plus `step_0005000` checkpoints on `arm-v3-aim-polar-mtz` and
  `arm-init-half-norm`.
- Held checkpoints pending C2 closure:
  - `trunk-6k` (`step_0006000`, pre-v0.3.0 reference, does not load on current `SplitRMSNorm` model).
  - `arm-v3-aim-polar-mtz` (`step_0006000`, best old-step-law + `polar_mtz` checkpoint).
  - `arm-init-half-norm` (`step_0006000`, best uniform `max_norm` + `polar_mtz` + half-norm init checkpoint).
- Older pre-a6 references: `a5-1ep` (all), `a5-1ep-anneal6k` (36000, 38173), `a4-ref-1ep` (32173) + anneal (38173),
  and 8-block `a5-d8-base-6k`, `a5-d8-group128-6k`, `a5-d8-a7a5-3333-6k` (step 6000).
- Power limit: 200 W (resets on reboot, `pkexec nvidia-smi -pl 200`).
- Training: idle (GPU free).

## Branches

- `main`: upgraded WIP trunk with PyPI `usuitrack >= 0.3.0`, Python 3.15 / `torch 2.15+cu134`, blockwise adaLN, zero
  long skips, `SplitRMSNorm`, and analytical Wiener `k(t)·x_t` start + `c_in(t)` readout (`84e5c8a` + docs; unpushed).
- C2 / init arm records: `arm/v3-old-steplaw` (`8728e78`), `arm/v3-aim-polar-mtz` (`458ebcd`),
  `arm/v3-maxnorm-polar-mtz` (`4695f4e`), `arm/init-half-norm` (`5664388`).
- Prior arm records: `arm/mlp-norm-2scalar` (`45959aa`, merged), `arm/mlp-pre-wdown-norm` (`4f210f4`),
  `arm/k3-wiener-notaps` (`8208a68`, merged), `arm/k3-unit-w-loss` (`265234b`), `arm/k3-bounded-inout` (`31df060`),
  `arm/mlp-norm-bare` (`63b1735`), `arm/mlp-norm-none` (`88e4496`), `arm/no-skips` (`f6efbec`, merged),
  `arm/sparse-meta-taps` (`d91c79a`), `arm/k3-wiener-taps` (`62edca9`), tables-replacement, optimizer upgrade, K3.
