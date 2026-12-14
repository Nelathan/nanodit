# Handover

For the next agent session, starting cold. Read this, `FACTS.md` and `AGENTS.md` first; `SPEC.md` is the design,
`PLAN.md` the open questions.

## How to work with the maintainer

One topic at a time: the most valuable one, worked through with the maintainer. Everything else goes into PLAN or
here, not into the conversation. The score is the uniform loss on held-out and on Lunara at 256 px; short-run arms
compare on the **annealed** score of a single-run `6k` cooldown (`steps = 6000`, `warmup = 300`, constant lr through
step 5000, then trailing `anneal_steps = 1000` cosine cooldown to `1e-5`, `configs/trunk-6k.toml`).

## Where it stands (2026-12-14)

The trunk on `main` (`7f5402f` + docs; unpushed, WIP ahead of finalized a6 — no 1-pass run yet) runs Python 3.15.2 /
`torch 2.15.0+cu134` / PyPI **`usuitrack >= 0.3.0`**, **blockwise bottleneck adaLN** (archive
`2026-11-28-blockwise-adaln`), **zero long skips** (archive `2026-11-28-remove-mirrored-skips`), **`SplitRMSNorm`**
2-scalar MLP norm (`f4bb562`, archive `2026-12-13-mlp-norm-2scalar`), and **analytical Wiener `k(t)·x_t` slice start +
`c_in(t)` readout** (`0d72ccc`, archive `2026-12-13-k3-wiener-notaps`).

### Active decision: `usuitrack` aim policy, `INIT_SCALE = 0.5` LR check, and `nanodit` rename (PLAN C2)

Full isolation, 4-model aim ladder, and `eigh`-free `soft_raw` validation completed
(`log/2026-12-14-usuitrack-v3-anti-tracking.md`, `log/2026-12-14-init-half-norm.md`,
`log/2026-12-14-usuitrack-v3-hold-gate.md`, `log/2026-12-14-usuitrack-v3-soft-raw.md`):
- **Anti-tracking isolated:** Shipped PyPI `usuitrack 0.3.0` (`trunk-v3-lr0025-b98` `1.22979` HO, `arm-v3-old-steplaw`
  `1.22947`) loses `+0.0115` to `+0.0169` HO vs pre-v0.3.0 `arm-k3-wiener-notaps` (`1.21794` HO / `1.26311` LU) because
  raw `G^T M` carries negative discretization bias `E[ḡ_{t+1} u_t] = -(ηh/2) E[u^2]` on stationary modes and ejects `Q`
  into `G`'s nullspace (`cap = 0.188`, below random).
- **4-model ladder & mode-local barrier:**
  - `+1` alignment (`polar(M^T Z)` or lagged `polar(S_{t-1})`) fixes `nanodit` (`arm-v3-maxnorm-polar-mtz` `1.22071` HO
    / `1.26402` LU, `arm-init-half-norm` `1.21900` HO / `1.26338` LU, `arm-v3-aim-polar-mtz` `1.21815` HO / `1.26318`
    LU), but regresses `belief_train` (`0.0128` / `0.0115` vs `0.0112`), `olmicro-275m` (`2.2785` / `2.2727` vs
    `2.2603`), and `genome_train` (`3.7620` vs `3.7564`) by locking onto walls.
  - `0` neutral hold gate (`U_H @ P(S_{t-1})`, `arm-v3-hold-gate` `4pcf2yu9`, `7b7a826`) **beats raw `G^T M` on 3 of 4
    models**: wins `belief_train` (`0.0098`, `-12.5%`, tying `2×` rank), wins `genome_train` (`3.7551` vs `3.7564`,
    `-0.0013`, wandb `tvh6cvt9`, `outputs/genome_prok_v2_ce_rad006_hold_gate_s1.json`), sits within `~0.001` of Pareto
    on `olmicro-275m` (`2.2656`), and improves `nanodit` by `-0.00421` HO / `-0.00384` LU (`1.22558 / 1.26891`,
    step-5000 capture `0.6826`, `ada_proj.1` SV1 `48.6%`, fastest `3k → 5k` descent `-0.01670` HO / `-0.01451` LU).
  - **300-step lag-autocorrelation and cross-batch trapezoid-work probe** from `arm-v3-hold-gate` step 5000 proves
    `nanodit`'s uncaptured modes (`qkv`, `10.out`, `conv_in`, `time_mlp`) have zero long-lag DC drift
    (`C(40..160) ≈ 0`), ~10-step oscillation (`C(1) = +0.14..+0.41`, `C(5) = -0.09..-0.28`), and zero net trapezoid work
    (`|t| <= 1.19`) — statistically identical to self-excited walls, while `22.out` / `22.w_down` (`W_trap` `t = +4.59,
    +7.44`) are already captured (`0.88–0.92` deterministic).
  - **Pre-polar & zero-`eigh` falsified (`arm-v3-hold-prepolar` `bts77o6c` + `belief_train`):** On `belief_train` at
    matched `0.00707 / 0.90`, **post-polar exact `eigh` (`0.0098`) beats both pre-polar zero-`eigh` (`0.0105`) and
    pre-polar exact `eigh` (`0.0109`)**. Mechanism: in `polar(H) @ P`, closed wall columns claim `v_wall` during
    orthogonalization and automatically project open columns *away* from quarantined walls before `@ P` zeroes the
    closed columns; pre-polar (`H @ P`) drops that shield so open columns dive back into walls (`cap @1k 0.433 → 0.518`).
    Real `s_ema` spectra also span `~6000:1`, causing polynomial `pos_projector` to leak on `37%` of negative
    eigenvalues, while exact `eigh` batched per rank shape takes only `4.62 ms/step` (`< 0.9%` on `nanodit`).
    `arm-v3-hold-prepolar` (`0.0025 / 0.95`) was also `1.59×` under-stepped in `lr_eff` (`norm_ratio` stalled at
    `0.955`), finishing `1.23330` HO / `1.27696` LU (`3k→5k -0.01794`, `ada_proj.1` SV1 `32.1%`).
- **Settled `usuitrack v0.3.1` direction (`soft_raw`, 2026-12-14):**
  - Replaced binary `eigh` column deletion with smooth `eigh`-free post-polar speed matrix
    `D = 0.5 * (I + s (s^2 + tau^2 I)^{-1/2})` (`s = S / ||S||_F`, `tau = 0.5 / r`, via `gram_polynomial`) on lagged
    frame-rotated `S = EMA(sym(M̂^T Ẑ))`.
  - Cleared the 3-lane upstream gate (`belief_train 0.0110` vs raw `0.0112`, `olmicro-275m 2.2645` vs `eigh` `2.2656`,
    `genome_train 3.7542` all-time record vs `3.7551` `eigh` / `3.7564` raw) and beat `eigh` `hold_gate` at all 6/6
    checkpoints on `nanodit` (`arm-v3-soft-raw` `63bz4vqc`: `1.22464` HO / `1.26808` LU, `-0.00515 / -0.00467` vs raw,
    step-5k/6k `cap = 0.6125 / 0.6682`, `ada_proj.1` SV1 `45.4%`, `469.2 img/s` before folding).
  - `nanodit` logging gaps fixed on `main` (`7f5402f`): all 4 global `weights/*` reads, per-role `norm_ratio/<role>`,
    and `train/lr_eff`.
  - **Next queued on `nanodit` after `usuitrack v0.3.1` is released:**
    1. Upgrade `nanodit` to `usuitrack >= 0.3.1` and test `soft_raw` at **`beta = 0.95` (`lr_eff`-matched
       `usui_lr = 0.0040`) and `rank_fraction = 0.05`** (`145/145` matrices at `r <= 64`, 100% Triton in-register).
    2. `INIT_SCALE = 0.5` LR check & merge into `SPEC.md` and `main`.
    3. Full `tiny-dit → nanodit` name/folder migration.
    4. **PLAN G10:** conv block redesign (`topics/block-design.md`).

## Parked topics (in priority order, one at a time)

1. **Close PLAN C2 (`usuitrack` aim policy + `0.003` half-norm check + `INIT_SCALE = 0.5` merge) & `tiny-dit` → `nanodit` rename.**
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
  `arm-v3-old-steplaw`, `arm-v3-maxnorm-polar-mtz`, `arm-v3-hold-gate`, `arm-v3-hold-prepolar`, `arm-v3-soft-raw`,
  plus `step_0005000` checkpoints on `arm-v3-aim-polar-mtz` and `arm-init-half-norm`.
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
  long skips, `SplitRMSNorm`, analytical Wiener `k(t)·x_t` start + `c_in(t)` readout, and full `weights/*` + `lr_eff`
  logging (`7f5402f` + docs; unpushed).
- C2 / init arm records: `arm/v3-old-steplaw` (`8728e78`), `arm/v3-aim-polar-mtz` (`458ebcd`),
  `arm/v3-maxnorm-polar-mtz` (`4695f4e`), `arm/init-half-norm` (`5664388`), `arm/v3-hold-gate` (`7b7a826`),
  `arm/v3-hold-prepolar` (`12d06a9`), `arm/v3-soft-raw` (`b0225f3`).
- Prior arm records: `arm/mlp-norm-2scalar` (`45959aa`, merged), `arm/mlp-pre-wdown-norm` (`4f210f4`),
  `arm/k3-wiener-notaps` (`8208a68`, merged), `arm/k3-unit-w-loss` (`265234b`), `arm/k3-bounded-inout` (`31df060`),
  `arm/mlp-norm-bare` (`63b1735`), `arm/mlp-norm-none` (`88e4496`), `arm/no-skips` (`f6efbec`, merged),
  `arm/sparse-meta-taps` (`d91c79a`), `arm/k3-wiener-taps` (`62edca9`), tables-replacement, optimizer upgrade, K3.
