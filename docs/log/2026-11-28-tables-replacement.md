# d768×24 at 5k + 1k anneal: replacing the per-block adaLN tables (PLAN G11)

Upgraded-trunk reference (`trunk-base-5k` + `trunk-base-anneal1k`, `main` `96329c4`, `usui_lr = 0.01`, `fallback_lr = 0.0025`, `5000` constant-lr steps with seed `41` plus `1000`-step cosine cooldown to `1e-5` with seed `42`) and five `5k + 1k` arms isolating what the per-block adaLN tables carry and how to replace them. Every run trains on `set_128` at batch `256` (`4 × 64`), `usuitrack` local `lab` (`04bc6b5`), with zero non-finite gradients.

| Arm | Branch / commit | Modulation parameterization (d768×24) | Modulation params (Usui + AdamW) | Read scaling & write residual |
|---|---|---|---|---|
| `trunk-base` | `main` `96329c4` | Shared `ada.1` `[3072, 768]` + 24 per-block `table` `[4, 768]` | `2,359,296 + 73,728 = 2,433,024` | Raw `1 + s`; slice `x_s + g·δ_s`, meta `hold(x_m + g·δ_m)` |
| `simple-tables-v2` | `arm/simple-tables-v2` `3def793` | Shared `ada.1` `[1536, 768]` (`N_MOD = 2`, gates only) + 24 × (`read_gain` `[4]` + `gate_base` `[4]`) | `1,179,648 + 192 = 1,179,840` | `1 + tanh(read_gain) ∈ (0, 2)`; `α = tanh(mod + by_part(gate_base)) ∈ (−1, 1)`; additive held meta |
| `tables-tread-ema` | `arm/tables-tread-ema` `3f1d525` | Shared `ada.1` `[3072, 768]` (`N_MOD = 4`) + 24 × (`read_base` `[4]` + `gate_base` `[4]`) | `2,359,296 + 192 = 2,359,488` | `(1 + tanh(0.5·(s + rb)))² ∈ (0, 4)`; `α = tanh(g + gb) ∈ (−1, 1)`; EMA meta `hold((1 − α²)·x_m + α·δ_m)` |
| `perblock-ada-raw` | `arm/perblock-ada-raw` `cf1cf46` | Bottleneck `ada_proj` (`SiLU → Linear(768, 32) → rms_norm`) + 3-D `ada_blocks` `[24, 3072, 32]` (full-rank Usui, zero-init, ceiling `√3072`); zero `table` | `2,383,872 + 32 = 2,383,904` | Raw `1 + s`; additive `x_s + g·δ_s`, `hold(x_m + g·δ_m)` |
| `perblock-ada-ema` | `arm/perblock-ada-ema` `319d642` | Same per-block Usui bottleneck `[24, 3072, 32]` | `2,383,872 + 32 = 2,383,904` | `(1 + tanh(0.5·s))² ∈ (0, 4)`; `α = tanh(g) ∈ (−1, 1)`; EMA meta `hold((1 − α²)·x_m + α·δ_m)` |
| `perblock-ada-tanh` | `arm/perblock-ada-tanh` `b4843f8` | Same per-block Usui bottleneck `[24, 3072, 32]` | `2,383,872 + 32 = 2,383,904` | `(1 + tanh(0.5·s))² ∈ (0, 4)`; `α = tanh(g) ∈ (−1, 1)`; additive held meta `hold(x_m + α·δ_m)` |

Each run directory under `/mnt/mars/ai/tiny-dit/runs/` keeps its `config.toml`, `train.jsonl`, `score.jsonl`, `score_lunara.jsonl`, and `eval/*.png`. Single seed per arm (`seed = 41` for 5k, `42` for anneal); seed spread at 6k is about `0.001` (log `2026-11-18-seed42`), so differences under `~0.002` are unresolved.

## Trunk reference probe (`trunk-base-anneal1k`, step 6000)

CPU probes on `trunk-base-anneal1k` step `6000` (`scripts/probe_modulation_parts.py`, `scripts/probe_gates.py`, and direct tensor reads over 20 uniform `t` values):

- **Sign-symmetry artifact on gates.** Over `[block, t, channel]`, `M = mod(t) + table(block)` on the gate rows is zero-mean across channels (48–52 % negative) because every channel of `out` and `w_down` has an arbitrary sign at init; averaging signed gates cancels to `0.00–0.01` scalar share (`probe_modulation_parts.py`), whereas the unsigned magnitude `|M|` has `0.57–0.76` scalar share per `(block, t, part)`.
- **Read scales are strongly `t`-dependent and nearly scalar across channels.** Under the upgraded `ada.1` ceiling (`√3072 = 55.43`, norm `55.33`), the `t`-part `B` rises to `0.50` of `scale_m` slice mean-square energy (up from `0.22` on a4), `0.21` of `scale_m` meta, and `0.16` of `scale_a` slice. Within `mod(t)`, a single scalar over channels explains `0.97` of `scale_a` slice, `0.99` of `scale_m` slice, and `0.75` of `scale_m` meta: averaged across blocks, `1 + scale_m` swings from `0.22` (slice) / `1.09` (meta) at `t = 0.025` to `1.88` / `0.45` at `t = 0.925` (`1 + scale_a` slice: `0.01 → 0.87`), compensating `linear_skip(t) = c(t)` on the slice.
- **Meta gates rotate orthogonally across `t`.** `cos(mod(t=0.075), mod(t=0.925))` on meta channels is `−0.05` for `gate_m` (RMS `0.452 → 0.212`) and `+0.21` for `gate_a`, while slice gates stay aligned (`+0.93` / `+0.96`, RMS `0.075` / `0.110`, `max |g| ≤ 0.48`).
- **Single-channel runaway on the trunk.** Channel `683` (meta) reaches `shared_rms = 1.452`, `table_rms = 0.601`, `max |g| = 3.02` on `gate_a` and `2.28` on `gate_m`; 99.7–99.8 % of other channels stay inside `[−1, 1]`.

## Scores at 5000 (constant lr) and 6000 (annealed)

Uniform grid (`score.jsonl` held-out 128 px, `score_lunara.jsonl` Lunara 256 px). Every Δ is against `trunk-base` from unrounded scores. Throughput is median `imgs_per_s` over the last 75 % of each run.

| Run | 5k HO | Δ 5k HO | 5k LU | Δ 5k LU | 6k HO | Δ 6k HO | 6k LU | Δ 6k LU | 6k HO R² | 6k LU R² | img/s (5k / an) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `trunk-base` | 1.24807 | | 1.28934 | | 1.22680 | | 1.27206 | | 0.63407 | 0.61535 | 453.0 / 456.8 |
| `simple-tables-v2` | 1.26170 | +0.01363 | 1.30217 | +0.01283 | 1.23985 | +0.01305 | 1.28387 | +0.01182 | 0.63141 | 0.61281 | 462.8 / 462.8 |
| `tables-tread-ema` | 1.25743 | +0.00937 | 1.29667 | +0.00733 | 1.23587 | +0.00908 | 1.27944 | +0.00738 | 0.63257 | 0.61440 | 461.0 / 461.1 |
| `perblock-ada-raw` | 1.24876 | +0.00069 | 1.28882 | −0.00052 | 1.22218 | −0.00462 | 1.26707 | −0.00499 | 0.63458 | 0.61604 | 463.2 / 463.0 |
| `perblock-ada-ema` | 1.24465 | −0.00342 | 1.28512 | −0.00422 | 1.21919 | −0.00760 | 1.26480 | −0.00725 | 0.63526 | 0.61643 | 456.8 / 457.0 |
| `perblock-ada-tanh` | **1.24385** | **−0.00421** | **1.28388** | **−0.00546** | **1.21911** | **−0.00769** | **1.26328** | **−0.00878** | **0.63533** | **0.61724** | 459.0 / 458.8 |

### Curve over steps (Δ HO / Δ LU against `trunk-base`)

| Step | `trunk-base` (HO / LU) | `simple-tables-v2` | `tables-tread-ema` | `perblock-ada-raw` | `perblock-ada-ema` | `perblock-ada-tanh` |
|---|---|---|---|---|---|---|
| 1000 | 1.3078 / 1.3407 | +0.0079 / +0.0074 | +0.0061 / +0.0057 | −0.0063 / −0.0062 | −0.0082 / −0.0072 | −0.0065 / −0.0034 |
| 2000 | 1.2765 / 1.3127 | +0.0112 / +0.0105 | +0.0094 / +0.0086 | −0.0035 / −0.0041 | −0.0090 / −0.0094 | −0.0092 / −0.0098 |
| 3000 | 1.2628 / 1.3016 | +0.0123 / +0.0103 | +0.0097 / +0.0076 | −0.0029 / −0.0044 | −0.0075 / −0.0079 | −0.0078 / −0.0091 |
| 4000 | 1.2546 / 1.2933 | +0.0134 / +0.0122 | +0.0098 / +0.0094 | −0.0022 / −0.0005 | −0.0068 / −0.0058 | −0.0075 / −0.0060 |
| 5000 | 1.2481 / 1.2893 | +0.0136 / +0.0128 | +0.0094 / +0.0073 | +0.0007 / −0.0005 | −0.0034 / −0.0042 | −0.0042 / −0.0055 |
| 5500 | 1.2368 / 1.2794 | +0.0137 / +0.0123 | +0.0095 / +0.0083 | −0.0023 / −0.0021 | −0.0055 / −0.0048 | −0.0058 / −0.0053 |
| 6000 | 1.2268 / 1.2721 | +0.0131 / +0.0118 | +0.0091 / +0.0074 | −0.0046 / −0.0050 | −0.0076 / −0.0073 | −0.0077 / −0.0088 |

### Loss by `t` at step 6000 (Δ against `trunk-base`)

Held-out 128 px:

| Run | 0.05 | 0.15 | 0.25 | 0.35 | 0.45 | 0.55 | 0.65 | 0.75 | 0.85 | 0.95 |
|---|---|---|---|---|---|---|---|---|---|---|
| `trunk-base` | 1.0927 | 1.1754 | 1.2246 | 1.2500 | 1.2656 | 1.3097 | 1.3362 | 1.3241 | 1.2253 | 1.0639 |
| `simple-tables-v2` | +0.0032 | +0.0110 | +0.0203 | +0.0254 | +0.0256 | +0.0207 | +0.0133 | +0.0065 | +0.0025 | +0.0024 |
| `tables-tread-ema` | +0.0040 | +0.0079 | +0.0159 | +0.0202 | +0.0195 | +0.0135 | +0.0072 | +0.0018 | +0.0008 | +0.0003 |
| `perblock-ada-raw` | −0.0028 | −0.0081 | −0.0112 | −0.0113 | −0.0083 | −0.0044 | −0.0006 | −0.0003 | +0.0007 | −0.0006 |
| `perblock-ada-ema` | −0.0027 | −0.0106 | −0.0154 | −0.0163 | −0.0139 | −0.0092 | −0.0052 | −0.0026 | −0.0002 | −0.0007 |
| `perblock-ada-tanh` | −0.0022 | −0.0103 | −0.0150 | −0.0162 | −0.0142 | −0.0102 | −0.0054 | −0.0027 | −0.0002 | −0.0010 |

Lunara 256 px:

| Run | 0.05 | 0.15 | 0.25 | 0.35 | 0.45 | 0.55 | 0.65 | 0.75 | 0.85 | 0.95 |
|---|---|---|---|---|---|---|---|---|---|---|
| `trunk-base` | 1.0942 | 1.2211 | 1.2861 | 1.3148 | 1.3449 | 1.3693 | 1.4002 | 1.3814 | 1.2538 | 1.0593 |
| `simple-tables-v2` | +0.0026 | +0.0090 | +0.0180 | +0.0238 | +0.0230 | +0.0183 | +0.0113 | +0.0063 | +0.0032 | +0.0032 |
| `tables-tread-ema` | +0.0031 | +0.0063 | +0.0141 | +0.0191 | +0.0178 | +0.0120 | +0.0041 | −0.0000 | −0.0013 | −0.0008 |
| `perblock-ada-raw` | −0.0021 | −0.0070 | −0.0109 | −0.0117 | −0.0099 | −0.0059 | −0.0020 | +0.0003 | −0.0002 | −0.0009 |
| `perblock-ada-ema` | −0.0019 | −0.0090 | −0.0147 | −0.0166 | −0.0148 | −0.0103 | −0.0050 | −0.0004 | +0.0005 | −0.0008 |
| `perblock-ada-tanh` | −0.0017 | −0.0086 | −0.0142 | −0.0165 | −0.0154 | −0.0118 | −0.0087 | −0.0068 | −0.0030 | −0.0016 |

### R² by spatial-frequency band and optimizer/gate diagnostics at step 6000

Gate maxima are from `scripts/probe_gates.py` (10 uniform `t`, matching the score grid; the 20-`t` read above gives `3.02 / 2.28` for `trunk-base`).

| Run | HO R² (low / mid / high) | LU R² (low / mid / high) | ada stable rank | max `\|gate\|` (mixer / MLP) | block 22 `mlp_norm` meta RMS (max) |
|---|---|---|---|---|---|
| `trunk-base` | 0.8129 / 0.6873 / 0.6244 | 0.7338 / 0.6503 / 0.6094 | `ada.1` 0.0446 | 3.04 / 2.30 | 1.08 (1.95) |
| `simple-tables-v2` | 0.8103 / 0.6845 / 0.6217 | 0.7311 / 0.6485 / 0.6068 | `ada.1` 0.0206 | 0.97 / 0.96 | 1.56 (3.03) |
| `tables-tread-ema` | 0.8126 / 0.6863 / 0.6228 | 0.7382 / 0.6495 / 0.6084 | `ada.1` 0.0295 | 0.92 / 0.83 | 1.26 (2.86) |
| `perblock-ada-raw` | 0.8132 / 0.6876 / 0.6249 | 0.7379 / 0.6510 / 0.6101 | `ada_blocks` 0.6179 | 5.56 / 7.06 | 0.72 (2.05) |
| `perblock-ada-ema` | 0.8140 / 0.6885 / 0.6256 | 0.7357 / 0.6509 / 0.6105 | `ada_blocks` 0.5238 | 1.00 / 1.00 | 0.90 (3.55) |
| `perblock-ada-tanh` | **0.8146 / 0.6887 / 0.6256** | **0.7413 / 0.6524 / 0.6112** | `ada_blocks` 0.4057 | 1.00 / 1.00 | 0.87 (2.39) |

Note on `usui/relative_step`: at step 5000, `perblock-ada-*` logs `0.00641–0.00643` vs `0.00478–0.00479` on the shared-`ada.1` runs strictly because `usuitrack`'s global Frobenius ratio `‖ΔW‖_F / ‖W‖_F` weights the 24 full-rank `[3072, 32]` slices (`rel_step = 1.0 × lr = 0.01`, ceiling² `24 × 3072`) alongside the subspace-tracked matrices; every non-modulation matrix takes the same step.

## Read

- **Scalar per-block replacements cannot replace per-channel modulation.** `simple-tables-v2` loses `+0.01305` HO / `+0.01182` LU (peaking `+0.0256` at `t = 0.45`), reproducing the mid-`t` crater seen on a4; `mlp_norm.weight` grows to `1.56` RMS / `3.03` max at block 22 to bypass the `tanh` gate cap. Restoring `t`-conditioned read scales (`N_MOD = 4`) and adding the EMA meta residual (`tables-tread-ema`) recovers a third of the loss (`−0.0040` HO / `−0.0044` LU) and matches `trunk-base` above `t = 0.75`, but leaves `+0.00908` HO / `+0.00738` LU overall, concentrated in mid-`t` (peaking `+0.0202` HO / `+0.0191` LU at `t = 0.35`).
- **Per-block Usui bottleneck adaLN beats `ada.1 + block.table` with fewer parameters and zero tables.** Replacing shared `ada.1` (`[3072, 768]`, collapsed `stable_rank = 0.0446`) and 24 unbounded `block.table`s (`73,728` AdamW params) with `ada_proj` (`768 → 32`, `rms_norm`) feeding a 3-D full-rank Usui stack `ada_blocks` (`[24, 3072, 32]`, `−49,120` net params, `32` fallback bias scalars) gives every block its own per-channel `t`-curve. Even with raw `1 + s` reads and additive writes (`perblock-ada-raw`), it beats `trunk-base` by `−0.00462` HO / `−0.00499` LU at 6k while running `+1.4–2.3 %` faster (full-rank `r = 32` hits the fused polar kernel, unlike `r = 160` on `ada.1`). Learned MLP read gains diverge sharply across depth (`perblock-ada-tanh` at `t = 0.025 → 0.975`: block 0 slice `1.02 → 1.23` / meta `0.27 → 0.07`; block 12 slice `0.42 → 1.51` / meta `0.89 → 0.64`; block 18 slice `0.19 → 1.04` / meta `0.92 → 0.85`; block 23 meta `1.54 → 1.09`), a depth-by-`t` coupling that shared `ada.1 + static table` cannot represent.
- **Bounding read gains and write gates adds a second large win and eliminates gate blowup.** Without bounds, `perblock-ada-raw` drives 20–42 % of gate channels past `1.0` (`max |g| = 5.56` mixer, `7.06` MLP) and loses its constant-lr lead by step 5000 (`+0.00069` HO). Bounding reads to `(1 + tanh(0.5·s))² ∈ (0, 4)` (`f(0) = 1, f'(0) = 1`) and write gates to `tanh(g) ∈ (−1, 1)` (`perblock-ada-tanh`) adds a further `−0.00307` HO / `−0.00379` LU over `perblock-ada-raw`, reaching **`−0.00769` HO / `−0.00878` LU** against `trunk-base` (ahead at every checkpoint from step 1000, across all 10 `t` bins on both sets, and across all three spatial-frequency bands), with `mlp_norm.weight` meta RMS staying below `trunk-base` (`0.56–0.87` vs `0.84–1.08`).
- **Additive held meta with `tanh` gates is preferable to the `(1 − α²)` EMA meta residual.** `perblock-ada-tanh` (`hold(meta + α·delta)`) ties `perblock-ada-ema` (`hold((1 − α²)·meta + α·delta)`) on held-out 128 px (`1.21911` vs `1.21919`) and leads on Lunara 256 px (`1.26328` vs `1.26480`, `−0.00152`, LU R² `0.61724` vs `0.61643`). While the overall `−0.00152` Lunara gap is inside the `~0.002` single-seed spread, the gain concentrates cleanly in high-`t` Lunara (`t = 0.65–0.85`: `−0.0035` to `−0.0064`, peaking at `t = 0.75`; `−0.0015` at `0.55`; `−0.0008` at `0.95`) and low-frequency R² (`0.7413` vs `0.7357`). Mechanistically, additive `hold(meta + α·delta)` keeps coefficient `1` on `meta` (so an orthogonal unit-RMS write retains over half the energy in `meta`, and overwriting requires active cancellation) instead of explicitly damping prior global meta state via `(1 − α²) → 0` whenever `|α| → 1`; `perblock-ada-tanh` also keeps unchanged `Block.write` semantics (simplifies back to `main`'s 2-arg `Block.write`) and holds block 22 `mlp_norm` max lower (`2.39` vs `3.55`).
- **Kept checkpoint:** `arm-perblock-ada-tanh-anneal1k` step `6000` is held as the candidate for maintainer review alongside `trunk-base-5k` (`5000`) and `trunk-base-anneal1k` (`6000`); all other arm checkpoints from this study are deleted.
