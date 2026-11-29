# Block MLP normalization as two parallel streams (6k single-run cooldown)

Single-run 6k reference (`trunk-6k`, `main` `496ed60`: zero-skip blockwise-adaLN trunk `2cd33bc` + trailing `anneal_steps = 1000` cooldown in `scripts/train.py`, `steps = 6000`, `warmup = 300`, `usui_lr = 0.01`, `fallback_lr = 0.0025`, `anneal_to = 1e-5`, `seed = 41`) and two G12 arms testing whether `Block.mlp_norm`'s 18,432 per-channel affine weights (`24 × 768` fallback params) can be replaced by two stream-level scalars or moved before `w_down`. `CaptionRefinerBlock.mlp_norm` is unchanged. Every run trains on `set_128` at batch `256` (`4 × 64`), `usuitrack` local `lab` (`04bc6b5`), with zero non-finite gradients.

- **Reference (`trunk-6k`, `main` `496ed60`):** `Block.mlp_norm = nn.RMSNorm(width)` (`18,432` fallback params).
- **`arm/mlp-norm-2scalar` (`45959aa`):** `Block.mlp_norm = SplitRMSNorm()` — bare `F.rms_norm(h, (width,), scale)` sharing one 768-channel RMS denominator with 2 learned fallback scalars `[s_slice, s_meta]` per block (`48` fallback params vs `18,432`, init `ones(2)`). Zero model init RNG or Usui random-frame drift (`StochasticAdamW` draws fewer stochastic-rounding bits for the removed 18,384 fallback scalars).
- **`arm/mlp-pre-wdown-norm` (`4f210f4`):** removes `Block.mlp_norm` (`−18,432` fallback params) and puts bare `F.rms_norm(..., (MLP_RATIO * width,))` on the SwiGLU hidden vector before `w_down` (`self.w_down(F.rms_norm(F.silu(self.w_gate(y)) * self.w_up(y), (MLP_RATIO * self.width,)))`). Zero post-projection norms remain in `Block`; zero model init RNG or Usui random-frame drift.

## Scores (5k constant-lr and 6k annealed)

Uniform grid (`score.jsonl` held-out 128 px, `score_lunara.jsonl` Lunara 256 px). Every Δ is against `trunk-6k` from unrounded scores. Throughput is median `imgs_per_s` over the last 75 % of the run (`q1..q4` quartile medians noted because background host activity slowed `trunk-6k` in `q4` and `arm-mlp-norm-2scalar` in `q1`; idle `main`-equivalent `Block` throughput on the same GPU is `473.2 img/s` in `arm-k3-wiener-notaps`).

| Run | 5k HO | Δ HO | 5k LU | Δ LU | 6k HO | Δ HO | 6k LU | Δ LU | 6k R² (HO / LU) | 6k LU R² (low / mid / high) | img/s (q1..q4) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `trunk-6k` (`nn.RMSNorm(768)`) | **1.24216** | — | 1.28268 | — | **1.21812** | — | 1.26321 | — | 0.63539 / 0.61689 | 0.7421 / 0.6520 / 0.6108 | 461.3 (462.6 / 462.5 / 461.8 / 354.1) |
| `arm/mlp-norm-2scalar` | 1.24234 | +0.00017 | **1.28212** | −0.00056 | 1.21826 | +0.00014 | **1.26297** | −0.00024 | 0.63539 / **0.61700** | 0.7411 / 0.6521 / 0.6110 | 472.6 (354.2 / 473.0 / 472.5 / 472.4) |
| `arm/mlp-pre-wdown-norm` | 1.25224 | +0.01008 | 1.29070 | +0.00802 | 1.22235 | +0.00423 | 1.26741 | +0.00419 | 0.63463 / 0.61588 | 0.7382 / 0.6508 / 0.6099 | **478.9** (478.5 / 479.0 / 479.0 / 478.6) |

### Curve over steps (Δ HO / Δ LU against `trunk-6k`)

| Step | `trunk-6k` (HO / LU) | `arm/mlp-norm-2scalar` | `arm/mlp-pre-wdown-norm` |
|---|---|---|---|
| 1000 | 1.29649 / 1.33057 | −0.00031 / −0.00040 | +0.00837 / +0.00588 |
| 2000 | 1.26540 / 1.30096 | −0.00079 / −0.00120 | +0.00851 / +0.00835 |
| 3000 | 1.25334 / 1.29214 | +0.00065 / −0.00120 | +0.00962 / +0.00940 |
| 4000 | 1.24619 / 1.28546 | +0.00004 / +0.00030 | +0.00904 / +0.00868 |
| 5000 | 1.24216 / 1.28268 | +0.00017 / −0.00056 | +0.01008 / +0.00802 |
| 6000 | 1.21812 / 1.26321 | +0.00014 / −0.00024 | +0.00423 / +0.00419 |

### Loss by `t` at step 6000 (Δ against `trunk-6k`)

Held-out 128 px:

| Run | 0.05 | 0.15 | 0.25 | 0.35 | 0.45 | 0.55 | 0.65 | 0.75 | 0.85 | 0.95 |
|---|---|---|---|---|---|---|---|---|---|---|
| `trunk-6k` | 1.0875 | 1.1638 | 1.2080 | 1.2326 | 1.2497 | 1.2986 | 1.3300 | 1.3214 | 1.2247 | 1.0637 |
| `arm/mlp-norm-2scalar` | +0.0011 | −0.0000 | +0.0001 | −0.0001 | −0.0001 | +0.0001 | +0.0007 | −0.0000 | +0.0001 | −0.0003 |
| `arm/mlp-pre-wdown-norm` | +0.0048 | +0.0040 | +0.0061 | +0.0068 | +0.0072 | +0.0058 | +0.0046 | +0.0016 | +0.0009 | +0.0005 |

Lunara 256 px:

| Run | 0.05 | 0.15 | 0.25 | 0.35 | 0.45 | 0.55 | 0.65 | 0.75 | 0.85 | 0.95 |
|---|---|---|---|---|---|---|---|---|---|---|
| `trunk-6k` | 1.0903 | 1.2112 | 1.2702 | 1.2968 | 1.3283 | 1.3569 | 1.3931 | 1.3786 | 1.2522 | 1.0584 |
| `arm/mlp-norm-2scalar` | +0.0008 | +0.0000 | −0.0000 | −0.0001 | −0.0003 | −0.0005 | −0.0010 | −0.0016 | +0.0003 | +0.0000 |
| `arm/mlp-pre-wdown-norm` | +0.0034 | +0.0027 | +0.0051 | +0.0062 | +0.0064 | +0.0056 | +0.0052 | +0.0045 | +0.0022 | +0.0006 |

## Weight spectra and stream-split probe (step 6000)

From `score.jsonl` (`weights.stable_rank`) and direct CPU tensor reads of `step_0006000/model.safetensors`:

| Run | `ada_blocks` SR | `conv.w_down` SR | `attn.w_down` SR | HO R² (low / mid / high) |
|---|---|---|---|---|
| `trunk-6k` | 0.4052 | 0.0346 | 0.0360 | 0.8138 / 0.6885 / 0.6257 |
| `arm/mlp-norm-2scalar` | 0.3881 | 0.0382 | 0.0423 | **0.8148** / **0.6886** / 0.6257 |
| `arm/mlp-pre-wdown-norm` | 0.4038 | 0.0666 | 0.0654 | 0.8128 / 0.6877 / 0.6250 |

Row L2 norms (`w_down` slice `0:128` vs meta `128:768`, and `mlp_norm.weight` mean `|w|` or `[s_slice, s_meta]` per block):

| Block | `trunk-6k` `w_down` sl / mt | `trunk-6k` `norm\|w\|` sl / mt (max) | `2scalar` `w_down` sl / mt | `2scalar` `[s_slice, s_meta]` | `pre-wdown` `w_down` sl / mt (mt/sl) |
|---|---|---|---|---|---|
| b00 | 0.944 / 0.981 | 0.0198 / 0.5727 (1.81) | 0.952 / 0.978 | 0.0603 / 1.0781 | 0.530 / 1.035 (1.95) |
| b05 | 1.124 / 0.958 | 0.0117 / 0.4859 (1.70) | 1.040 / 0.972 | 0.0104 / 0.2930 | 0.490 / 1.064 (2.17) |
| b11 | 1.090 / 0.962 | 0.1225 / 0.4476 (1.92) | 0.821 / 0.987 | 0.2100 / 0.3613 | 0.647 / 1.026 (1.59) |
| b17 | 1.166 / 0.939 | 0.2081 / 0.4330 (1.39) | 0.861 / 1.003 | 0.3203 / 0.1787 | 0.736 / 1.007 (1.37) |
| b22 | 1.068 / 0.970 | 0.1540 / 0.8627 (2.06) | 0.784 / 1.008 | 0.3691 / 0.7695 | 0.520 / 1.043 (2.01) |
| b23 | 1.388 / 0.844 | 0.1466 / 1.0000 (1.00) | 1.338 / 0.867 | 0.2021 / 1.0000 | 1.720 / 0.605 (0.35) |

Full 24-block learned `[s_slice, s_meta]` on `arm-mlp-norm-2scalar` step 6000:
- Prologue (`b00–b02`): `s_slice` = `0.0603, 0.0635, 0.0737`; `s_meta` = `1.0781, 0.7109, 0.5195`.
- Pure-meta phase (`b03–b08`): `s_slice` = `0.0002, −0.0006, 0.0104, 0.0322, 0.0135, 0.0000`; `s_meta` = `0.3379, 0.2393, 0.2930, 0.2314, 0.2129, 0.3438`.
- Epilogue (`b09–b23`): `s_slice` = `0.0776, 0.2451, 0.2100, 0.1309, 0.3027, 0.1426, 0.3887, 0.2812, 0.3203, 0.2139, 0.3535, 0.1885, 0.3887, 0.3691, 0.2021`; `s_meta` = `0.3203, 0.4316, 0.3613, 0.3086, 0.5039, 0.2754, 0.3359, 0.3086, 0.1787, 0.4023, 0.2812, 0.4922, 0.4492, 0.7695, 1.0000`.

## Read

- **Two scalars per block (`SplitRMSNorm`) close the entire gap of `mlp-norm-bare` and match full 768-channel affine `Block.mlp_norm`.** Replacing 18,432 per-channel affine weights (`24 × 768`) with 48 scalars (`[s_slice, s_meta]` per block over the shared 768-channel RMS denominator) lands at `+0.00014` HO / `−0.00024` LU (level within single-seed noise, beating `trunk-6k` on Lunara `t = 0.55–0.75` by `−0.0005` to `−0.0016` and HO low-frequency R² `0.8148` vs `0.8138`), raises `w_down` stable rank (`0.0382 / 0.0423` vs `0.0346 / 0.0360`), and runs at parity with idle `main` (`472.6` vs `473.2 img/s` on `arm-k3-wiener-notaps`). The learned scalars recover the three depth phases directly: `|s_slice|` drops to `0.000–0.032` across the pure-meta phase (`b03–b08`) and rises to `0.13–0.39` in the epilogue (`b10–b23`), showing that almost all of `nn.RMSNorm(768)`'s value over `mlp-norm-bare` (`+0.00033 / +0.00116`, log `2026-11-28-mlp-norm`) came from decoupling the two stream scales, not per-channel gains.
- **Pre-`w_down` bare `F.rms_norm` on the SwiGLU hidden vector loses decisively (`+0.00423` HO / `+0.00419` LU, worse at every step and every `t` bin) despite `+1.2 %` higher idle throughput (`478.9` vs `473.2 img/s`) and `~2×` higher `w_down` stable rank (`0.0666 / 0.0654`).** Placing `F.rms_norm` *after* the multiplicative gate `silu(w_gate y) * w_up y` re-inflates quiet tokens back to unit RMS before `w_down`, destroying per-token MLP abstention; in conv (`out(c * rms_norm(read))`) and attention (`out(sigmoid(gate) * sink * rms_norm(read))`), the per-token multiplicative gate sits *after* the norm so quiet tokens stay near zero. Post-`w_down` shared-RMS norm (`trunk-6k` and `arm/mlp-norm-2scalar`) preserves token-level slice abstention because the meta channels anchor the shared 768-channel RMS denominator.
- **Checkpoints:** `trunk-6k` (`step_0006000`) and `arm-mlp-norm-2scalar` (`step_0006000`, candidate for maintainer review) are kept; `arm-mlp-pre-wdown-norm` (`step_0006000`) is pruned.
