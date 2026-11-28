# Mirrored-skip removal, sparse meta taps, and K3 Wiener input taps on blockwise adaLN (5k + 1k anneal)

Three arms on the blockwise-adaLN trunk (`main` `7b21263`, reference `arm-perblock-ada-tanh` `b4843f8`, which carries 12 mirrored U-Net scalar skips `11−i → 12+i` and starts the slice at `c(t)·x_t`):

- **`arm/no-skips` (`f6efbec`):** removes `self.skips` and all 12 mirrored skip additions in `DiT.forward` (`−24` fallback params, `−12` uncompiled `cat + hold` ops, removes the degenerate `11→12` adjacent meta skip). Zero init RNG or Usui random-frame drift (`self.skips` were deterministic zeros in fallback AdamW).
- **`arm/sparse-meta-taps` (`d91c79a`):** built on `arm/no-skips`; adds 3 sparse `t`-conditioned bounded prologue→epilogue **meta-only** taps `((-1, 22), (2, 18), (6, 14))` (`embed` meta before block 22, block 2 meta before block 18, block 6 meta before block 14) via `hold(meta + tanh(z @ W^T)[:, k] * saved[src])`, `W = meta_tap_weights` `[3, 32]` zero-init, full-rank Usui (`norm_bounds = (None, √3)`). Zero slice modification; zero init RNG / random-frame drift (`[3, 32]` is full-rank).
- **`arm/k3-wiener-taps` (`62edca9`):** built on `arm/no-skips`; tests K3 with slice start `s0 = k(t)·x_t` (`k(t) = (1 − t) / ((1 − t)² + t²)`: `1` at `t = 0`, `1` at `t = 0.5`, `0` at `t = 1`), 3 sparse `t`-conditioned bounded epilogue **slice** input taps before attention blocks `(14, 18, 22)` (`slice += tanh(z @ W^T)[:, k] * s0`, `W = input_tap_weights` `[3, 32]` zero-init, full-rank Usui, `norm_bounds = (None, √3)`), and readout `F = c(t)·x + c_in(t)·unpatchify((slice − (1 + Σ g_k)·s0).float())` (subtracted in bf16 before `.float()` so forward and backward cancel identically to `0` at step 0). Note K3 confound: `c_in(t)` scales the trunk's effective output step on `F` by `1.0` at the ends and `√2` at `t = 0.5`.

All runs: `d768 × 24`, batch 256 (4 × 64), `usui_lr = 0.01`, `fallback_lr = 0.0025`, `5000` constant-lr steps (`seed = 41`) + `1000`-step cosine cooldown to `1e-5` (`seed = 42`), 198 W power limit. Scores from `score.jsonl` and `score_lunara.jsonl`; median img/s from `train.jsonl` skipping step 50.

## Summary (5k constant and 6k annealed)

Δ is arm minus `main` reference (`arm-perblock-ada-tanh`), computed from unrounded JSONL values.

| Arm | 5k HO | Δ 5k HO | 5k LU | Δ 5k LU | **6k HO** | **Δ 6k HO** | **6k LU** | **Δ 6k LU** | 6k R² (HO / LU) | 6k R² bands LU (low / mid / high) | Med img/s (5k / 6k) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `main` (12 mirrored skips) | 1.24385 | — | 1.28388 | — | 1.21911 | — | 1.26328 | — | 0.63533 / 0.61724 | 0.7413 / 0.6524 / 0.6112 | 459.1 / 459.3 |
| **`arm/no-skips`** | 1.24281 | −0.00104 | 1.28293 | −0.00095 | **1.21820** | **−0.00091** | **1.26306** | **−0.00022** | 0.63547 / 0.61700 | 0.7406 / 0.6521 / 0.6110 | 470.9 / 463.8 |
| `arm/sparse-meta-taps` | 1.24300 | −0.00085 | 1.28268 | −0.00120 | 1.21841 | −0.00069 | 1.26359 | +0.00031 | 0.63551 / 0.61693 | 0.7402 / 0.6517 / 0.6109 | 464.7 / 463.9 |
| `arm/k3-wiener-taps` | **1.24244** | **−0.00141** | 1.28308 | −0.00081 | 1.21886 | −0.00025 | 1.26431 | +0.00103 | **0.63558** / 0.61689 | 0.7387 / 0.6518 / 0.6109 | 464.1 / 471.5 |

## Over steps

Reference loss in its rows; Δ against `main` reference for each arm.

| Arm | Set | 1000 | 2000 | 3000 | 4000 | 5000 | 5500 | 6000 |
|---|---|---|---|---|---|---|---|---|
| `main` | HO | 1.30128 | 1.26731 | 1.25494 | 1.24705 | 1.24385 | 1.23096 | 1.21911 |
| `main` | LU | 1.33728 | 1.30292 | 1.29248 | 1.28732 | 1.28388 | 1.27406 | 1.26328 |
| `arm/no-skips` | HO Δ | −0.00331 | −0.00066 | −0.00116 | −0.00042 | −0.00104 | −0.00115 | −0.00091 |
| `arm/no-skips` | LU Δ | −0.00672 | −0.00154 | −0.00011 | −0.00085 | −0.00095 | −0.00056 | −0.00022 |
| `arm/sparse-meta-taps` | HO Δ | −0.00266 | −0.00085 | −0.00091 | +0.00075 | −0.00085 | +0.00035 | −0.00069 |
| `arm/sparse-meta-taps` | LU Δ | −0.00694 | +0.00104 | −0.00046 | +0.00098 | −0.00120 | +0.00065 | +0.00031 |
| `arm/k3-wiener-taps` | HO Δ | −0.00498 | −0.00157 | −0.00129 | +0.00024 | −0.00141 | −0.00048 | −0.00025 |
| `arm/k3-wiener-taps` | LU Δ | −0.00757 | +0.00128 | +0.00051 | −0.00047 | −0.00081 | −0.00030 | +0.00103 |

## By t at 6000 (annealed)

Δ against `main` reference in each tenth of `t`.

| Arm | Set | 0.05 | 0.15 | 0.25 | 0.35 | 0.45 | 0.55 | 0.65 | 0.75 | 0.85 | 0.95 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `main` | HO | 1.0905 | 1.1651 | 1.2096 | 1.2337 | 1.2513 | 1.2995 | 1.3308 | 1.3214 | 1.2251 | 1.0629 |
| `main` | LU | 1.0925 | 1.2125 | 1.2719 | 1.2984 | 1.3295 | 1.3574 | 1.3915 | 1.3746 | 1.2508 | 1.0577 |
| `arm/no-skips` | HO Δ | −0.0022 | −0.0010 | −0.0013 | −0.0011 | −0.0011 | −0.0009 | −0.0012 | +0.0002 | −0.0002 | −0.0002 |
| `arm/no-skips` | LU Δ | −0.0017 | −0.0013 | −0.0018 | −0.0018 | −0.0012 | −0.0005 | +0.0016 | +0.0030 | +0.0011 | +0.0002 |
| `arm/sparse-meta-taps` | HO Δ | −0.0016 | −0.0006 | −0.0007 | −0.0006 | −0.0007 | −0.0006 | −0.0004 | −0.0007 | −0.0003 | −0.0007 |
| `arm/sparse-meta-taps` | LU Δ | −0.0012 | −0.0006 | −0.0006 | −0.0007 | −0.0006 | −0.0001 | +0.0016 | +0.0039 | +0.0021 | −0.0008 |
| `arm/k3-wiener-taps` | HO Δ | −0.0015 | +0.0019 | +0.0016 | +0.0009 | −0.0004 | −0.0008 | −0.0009 | −0.0011 | −0.0009 | −0.0011 |
| `arm/k3-wiener-taps` | LU Δ | −0.0013 | +0.0008 | +0.0016 | +0.0014 | +0.0009 | +0.0010 | +0.0021 | +0.0031 | +0.0013 | −0.0005 |

## CPU probes at step 6000

### Stream & slice behavior: `main` vs `arm/no-skips`

`scripts/probe_stream.py` and `scripts/probe_slice_read.py` (32 held-out rows, CPU fp32) on `arm-perblock-ada-tanh-anneal1k` and `arm-no-skips-anneal1k` at step 6000:

- **Mirrored slice skips inflate then cancel on `main`:** `main`'s slice skips (`skips[0..11]`: `−0.075, +0.045, +0.101, +0.147, +0.122, +0.182, +0.059, +0.055, −0.028, −0.084, −0.213, −0.363`) drive the `t = 0.05` slice RMS from `2.00` (embed) up to `3.33` at block 19 (`writes' slope on start = +0.66`), then subtract it back down (`2.71` at block 22, `2.00` at block 23). At `t = 0.45`, slice RMS inflates from `0.88` to `1.63` before dropping to `1.30`.
- **Three depth phases on `arm/no-skips`:**
  - *Prologue (blocks 0–2):* writes `0.04–0.08` RMS to the slice; builds meta common mode (`0.53 → 0.85` at `t = 0.05`, `0.28 → 0.99` at `t = 0.95`).
  - *Pure-meta work phase (blocks 3–9):* slice writes stay flat for 7 blocks (`0.043 → 0.049` at `t = 0.05`, `0.040 → 0.050` at `t = 0.45`, `0.033 → 0.037` at `t = 0.95`).
  - *Epilogue / printing phase (blocks 10–23):* slice writes grow monotonically every block (`0.14 → 0.87` at `t = 0.45`, `0.04 → 0.40` at `t = 0.95`), raising cosine with `T − c(t)·x_t` from `+0.24` (into 11) to `+0.61` (out).
- **Per-block read gains on `arm/no-skips`:** direct tensor read of `ada_blocks` (`gain_a[:128]`, `gain_m[:128]`) shows blockwise adaLN already compensates `c(t)`'s range per depth: conv mixers suppress the slice at low `t` (`gain_a = 0.01–0.07` at `t = 0.05`, `0.04–0.39` at `t = 0.95`), attention mixers scale slice reads up monotonically with `t` (e.g. block 2 `0.27 → 1.85`, block 14 `0.17 → 1.15`, block 22 `0.24 → 1.06`), and MLPs scale similarly (block 9 `0.49 → 1.93`).
- **Linear part of `F`** (`scripts/probe_linear_skip.py`, 64 held-out rows, CPU fp32): both `arm/no-skips` and `arm/k3-wiener-taps` match the true slope `c(t) − 1` within `0.007` at every `t`.

### Learned tap gates at step 6000

Direct CPU read of `tanh(z @ W^T)` across `t` from step-6000 `model.safetensors`:

`arm/sparse-meta-taps` (`‖meta_tap_weights‖_F = 1.714`, ceiling `√3 = 1.732`):

| Tap | 0.05 | 0.15 | 0.25 | 0.35 | 0.45 | 0.55 | 0.65 | 0.75 | 0.85 | 0.95 |
|---|---|---|---|---|---|---|---|---|---|---|
| `embed → 22` | +0.266 | +0.316 | +0.318 | +0.296 | +0.262 | +0.226 | +0.192 | +0.164 | +0.123 | +0.033 |
| `blk 2 → 18` | +1.000 | +1.000 | +1.000 | +0.999 | +0.999 | +0.999 | +0.998 | +0.998 | +0.999 | +0.999 |
| `blk 6 → 14` | +0.967 | +0.954 | +0.938 | +0.909 | +0.861 | +0.790 | +0.709 | +0.665 | +0.713 | +0.801 |

`arm/k3-wiener-taps` (`‖input_tap_weights‖_F = 1.732`, at ceiling `√3 = 1.732`):

| Quantity | 0.05 | 0.15 | 0.25 | 0.35 | 0.45 | 0.55 | 0.65 | 0.75 | 0.85 | 0.95 |
|---|---|---|---|---|---|---|---|---|---|---|
| `k(t)` start | 1.050 | 1.141 | 1.200 | 1.193 | 1.089 | 0.891 | 0.642 | 0.400 | 0.201 | 0.055 |
| `g_14` | +0.967 | +0.921 | +0.815 | +0.602 | +0.325 | +0.109 | +0.002 | −0.003 | +0.090 | +0.288 |
| `g_18` | +0.953 | +0.874 | +0.689 | +0.391 | +0.155 | +0.041 | −0.030 | −0.113 | −0.242 | −0.287 |
| `g_22` | +0.908 | +0.789 | +0.584 | +0.327 | +0.149 | +0.074 | +0.045 | +0.031 | +0.018 | +0.084 |
| `G(t) = 1 + Σ g` | 3.829 | 3.584 | 3.088 | 2.320 | 1.629 | 1.225 | 1.017 | 0.915 | 0.866 | 1.084 |
| `G(t)·k(t)` on slice | 4.019 | 4.089 | 3.706 | 2.767 | 1.774 | 1.091 | 0.653 | 0.366 | 0.174 | 0.060 |
| `c(t)` reference | 1.994 | 1.940 | 1.800 | 1.550 | 1.198 | 0.802 | 0.450 | 0.200 | 0.060 | 0.006 |

## Read

- **Removing all 12 mirrored skips (`arm/no-skips`) wins cleanly on both sets and simplifies the trunk:** ahead of `main` at every step `1k..6k` on both held-out and Lunara (`−0.00104 / −0.00095` at 5k; `−0.00091 / −0.00022` at 6k annealed), ahead in 9 of 10 `t`-bins on HO (`−0.0002` to `−0.0022`, with `+0.0002` at `t = 0.75`) and in `t = 0.05–0.55` on LU (`−0.0005` to `−0.0018`), with `+1.0–2.6%` higher throughput (`470.9 / 463.8` vs `459.1 / 459.3 img/s`). The only notable area where `main` edged `arm/no-skips` is Lunara 256 px `t = 0.65–0.85` (`+0.0016, +0.0030, +0.0011`, plus `+0.0002` at `t = 0.95`), leaving `arm/no-skips` ahead overall on Lunara by `−0.00022` (within one seed's spread).
- **Sparse prologue→epilogue meta taps (`arm/sparse-meta-taps`) do not beat `arm/no-skips`:** despite opening strongly (`blk 2 → 18` at `+0.998–1.000`, `blk 6 → 14` at `+0.665–0.967`, `embed → 22` tapering from `+0.318` to `+0.033` at `t = 0.95`), 6k annealed lands behind `arm/no-skips` on both sets (`+0.00021` HO, `+0.00053` LU) and leaves Lunara `t = 0.65–0.85` unrecovered (`+0.0016, +0.0039, +0.0021`). Under blockwise adaLN, early-to-late meta skip paths are unnecessary.
- **K3 Wiener start + 3 bounded epilogue slice taps + `c_in(t)` readout (`arm/k3-wiener-taps`) protects `t = 0.95` and wins high-`t` HO, but loses low-`t` and Lunara 256 px to `arm/no-skips`:**
  - At 5k constant lr, `k3-wiener-taps` had the lowest HO loss (`1.24244`, `−0.00141` vs `main`, `−0.00037` vs `no-skips`), and at 6k annealed it achieved the highest HO R² (`0.63558`) and best HO loss across `t = 0.75–0.95` (`−0.0011, −0.0009, −0.0011` vs `main`; ahead of `main` across `t = 0.45–0.95`), confirming that starting at `k(t)·x_t` protects `t = 0.95` (`−0.0011` HO, `−0.0005` LU vs `main`).
  - However, at low `t` (`0.05–0.25`), all three bounded input taps pushed strongly positive (`g = +0.584` to `+0.967`, tapering to `+0.327` to `+0.602` at `t = 0.35`), piling `G(t)·k(t)` up to `4.09× x_t` at `t = 0.15` (more than `2× c(t)`) and losing `+0.0009` to `+0.0019` vs `main` on HO `t = 0.15–0.35` and `+0.0008` to `+0.0031` vs `main` across `t = 0.15–0.85` on Lunara 256 px (6k overall: `+0.00066` HO / `+0.00125` LU behind `arm/no-skips`).
  - Under blockwise bottleneck adaLN — which already learns depth- and `t`-dependent slice read gains — plain `c(t)·x_t` with zero skips (`arm/no-skips`) outperforms both the 12 mirrored skips and the added K3 readout/tap machinery across both datasets.
