# Conv drop-b and GQA-grouped value sharing on CONV_GROUP = 64

**Date:** 2026-12-17
**Topic:** PLAN G10 (`docs/topics/block-design.md`)
**Baseline:** `arm-v31-conv-g64` (`main` trunk, wandb `48wdhv4r`, `245.52M` params, `CONV_GROUP = 64`, `3W` `conv_in`, `220 W`)

## What ran

All four arms ran 6,000 steps (`steps = 6000`, `warmup = 300`, `anneal_steps = 1000`, `seed = 41`, `d768x24`, `CONV_GROUP = 64`, `usuitrack 0.3.1`, `usui_lr = 0.0025`, `beta = 0.98`, `rank_fraction = 0.1`, `INIT_SCALE = 0.5`) at the `180 W` GPU power limit (baseline `arm-v31-conv-g64` ran at `220 W`):

1. **`arm-v31-conv-drop-b`** (`ca005m8w`, branch `arm/conv-drop-b` `0e27646`, `234.90M` params, `−10.62M`): drops pre-conv sender gate `B` (`conv_in`: `width → 2 * width`, `c` and `v` only).
2. **`arm-v31-conv-gqa6`** (`prpmi4az`, branch `arm/conv-gqa6` `648e504`, `229.59M` params, `−5.31M` vs `drop-b`): `CONV_KV_RATIO = 2` (`6` shared `v` groups of `64` channels, `conv_in`: `768 → 1152`, `F.conv2d(..., groups=6)`), keeping `12` unshared `c` groups and `conv_weight` `[12, 64, 576]`.
3. **`arm-v31-conv-gqa4`** (`3wp0emgv`, branch `arm/conv-gqa4` `f590592`, `227.82M` params, `−7.08M` vs `drop-b`): `CONV_KV_RATIO = 3` (`4` shared `v` groups, `conv_in`: `768 → 1024`, `F.conv2d(..., groups=4)`).
4. **`arm-v31-conv-gqa3`** (`f8ctefhd`, branch `arm/conv-gqa3` `109b751`, `226.94M` params, `−7.96M` vs `drop-b`): `CONV_KV_RATIO = 4` (`3` shared `v` groups matching attention `KV_RATIO = 4`, `conv_in`: `768 → 960`, `F.conv2d(..., groups=3)`).

## Main table

| Run (wandb) | Params | Power | img/s | HO 5k | HO 6k (Δ vs g64 / drop-b) | HO R² | LU 5k | LU 6k (Δ vs g64 / drop-b) | LU R² |
|---|---|---|---|---|---|---|---|---|---|
| `arm-v31-conv-g64` (`48wdhv4r`) | 245.52M | 220 W | 499.3 | 1.24169 | 1.22419 (+0.00000) | 0.63460 | 1.28223 | 1.26779 (+0.00000) | 0.61652 |
| `arm-v31-conv-drop-b` (`ca005m8w`) | 234.90M | 180 W | 500.8 | 1.24311 | 1.22492 (+0.00073 / +0.00000) | 0.63432 | 1.28427 | 1.26882 (+0.00103 / +0.00000) | 0.61616 |
| `arm-v31-conv-gqa6` (`prpmi4az`) | 229.59M | 180 W | 488.8 | 1.24336 | 1.22649 (+0.00230 / +0.00157) | 0.63413 | 1.28289 | 1.26960 (+0.00181 / +0.00078) | 0.61621 |
| `arm-v31-conv-gqa4` (`3wp0emgv`) | 227.82M | 180 W | 504.4 | 1.24451 | 1.22667 (+0.00249 / +0.00175) | 0.63406 | 1.28559 | 1.26951 (+0.00172 / +0.00069) | 0.61613 |
| `arm-v31-conv-gqa3` (`f8ctefhd`) | 226.94M | 180 W | 503.1 | 1.24402 | 1.22585 (+0.00167 / +0.00093) | 0.63428 | 1.28452 | 1.26897 (+0.00118 / +0.00015) | 0.61635 |

All runs completed with `nonfinite_grads = 0.0`.

## Trajectory (1k..6k)

- **HO:**
  - `g64`: `1.30383 | 1.26974 | 1.25567 | 1.24696 | 1.24169 | 1.22419`
  - `drop-b`: `1.30429 | 1.27003 | 1.25600 | 1.24817 | 1.24311 | 1.22492`
  - `gqa6`: `1.30530 | 1.27187 | 1.25843 | 1.25013 | 1.24336 | 1.22649`
  - `gqa4`: `1.30575 | 1.27145 | 1.25781 | 1.24939 | 1.24451 | 1.22667`
  - `gqa3`: `1.30609 | 1.27133 | 1.25716 | 1.24836 | 1.24402 | 1.22585`
- **LU:**
  - `g64`: `1.33753 | 1.30589 | 1.29355 | 1.28686 | 1.28223 | 1.26779`
  - `drop-b`: `1.33691 | 1.30663 | 1.29363 | 1.28849 | 1.28427 | 1.26882`
  - `gqa6`: `1.33804 | 1.30890 | 1.29590 | 1.28888 | 1.28289 | 1.26960`
  - `gqa4`: `1.33890 | 1.30785 | 1.29513 | 1.28914 | 1.28559 | 1.26951`
  - `gqa3`: `1.33816 | 1.30761 | 1.29579 | 1.28727 | 1.28452 | 1.26897`

## Step-6k `loss_by_t` (0.05..0.95) and `r2_by_band`

- **`drop-b` HO `loss_by_t`:** `[1.08955, 1.17217, 1.22151, 1.24676, 1.26254, 1.30801, 1.33581, 1.32408, 1.22481, 1.06330]` (`r2_by_band = [0.81313, 0.68778, 0.62459]`)
- **`gqa6` HO `loss_by_t`:** `[1.08954, 1.17426, 1.22501, 1.25032, 1.26608, 1.31011, 1.33696, 1.32492, 1.22496, 1.06227]` (`r2_by_band = [0.81329, 0.68747, 0.62440]`)
- **`gqa4` HO `loss_by_t`:** `[1.09182, 1.17394, 1.22441, 1.24966, 1.26524, 1.31021, 1.33808, 1.32498, 1.22484, 1.06286]` (`r2_by_band = [0.81259, 0.68739, 0.62435]`)
- **`gqa3` HO `loss_by_t`:** `[1.09208, 1.17309, 1.22273, 1.24802, 1.26408, 1.30964, 1.33706, 1.32415, 1.22518, 1.06175]` (`r2_by_band = [0.81368, 0.68716, 0.62459]`)

## Mechanism probe (`step_0006000`, CPU fp32 on 8 eval rows)

| Run | `ε_g` mean ± std [min, max] | `conv_weight` sr / erank | `t = 0.05` blk0 `r/ε` (mean / p95) | `t = 0.85` `max/med` | `t = 0.85` `grp_mm` | `t = 0.85` `d_brd/int` | `t = 0.85` `cor` |
|---|---|---|---|---|---|---|---|
| `g64` | 0.689 ± 0.056 [0.541, 0.857] | 0.3551 / [0.818, 0.906] | 0.632 / 0.936 | 4.08–19.02× | 1.35–2.08 | 0.76–1.40 | +0.26..+0.86 |
| `drop-b` | 0.798 ± 0.065 [0.626, 0.970] | 0.3537 / [0.801, 0.886] | 0.554 / 0.789 | 1.25–1.98× | 1.23–2.36 | 0.83–1.39 | +0.32..+0.83 |
| `gqa6` | 0.808 ± 0.069 [0.647, 0.986] | 0.3650 / [0.802, 0.891] | 0.560 / 0.771 | 1.29–2.11× | 1.11–1.94 | 0.80–1.76 | +0.27..+0.87 |
| `gqa4` | 0.801 ± 0.072 [0.614, 0.981] | 0.3743 / [0.829, 0.895] | 0.597 / 0.745 | 1.29–2.18× | 1.14–2.07 | 0.80–1.73 | +0.24..+0.90 |
| `gqa3` | 0.801 ± 0.067 [0.598, 0.969] | 0.3818 / [0.826, 0.899] | 0.516 / 0.780 | 1.25–2.24× | 1.12–1.96 | 0.80–1.59 | +0.30..+0.87 |

- `scripts/probe_conv_taps.py` center-tap share across the 18 conv blocks: `drop-b` `0.076–0.133`, `gqa6` `0.085–0.126`, `gqa4` `0.079–0.123`, `gqa3` `0.081–0.127` (init `0.111`).

## Read

1. **Dropping `B` (`drop-b`, `3W → 2W`, `−10.62M` params) is a clean structural win.** Even at `180 W`, `drop-b` runs faster (`500.8 img/s`) than `g64` at `220 W` (`499.3 img/s`), sits within seed noise on loss (`+0.00073` HO / `+0.00103` LU at 6k), and eliminates the `t = 0.85` token-level read spiking (`max/med` drops from `4.08–19.02×` to `1.25–1.98×`) while `ε_g` rises slightly (`0.689 → 0.798`) to absorb un-gated `v`.
2. **Sharing `v` across output groups (GQA-conv) trades `~0.0009–0.0017` HO loss for `5.3–8.0M` fewer params, with `gqa3` (`4:1`, `226.94M`) as the best GQA point.** Sharing `v` forces output filter banks to diversify (`conv_weight` stable rank climbs monotonically `0.3537 → 0.3650 → 0.3743 → 0.3818`). `gqa6` (`groups=6`) pays a small cuDNN kernel penalty (`488.8 img/s`), while power-of-2 `gqa4` (`504.4 img/s`) and `gqa3` (`503.1 img/s`) run slightly faster than `drop-b`, with `gqa3` matching `drop-b` on Lunara (`+0.00015`, `R² = 0.61635`).
