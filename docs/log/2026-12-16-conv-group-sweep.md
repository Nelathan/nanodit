# Conv block redesign (G10): unconfounded `CONV_GROUP` sweep (`32, 64, 128, 256`) at 6k

Four-point diminishing-returns sweep over `CONV_GROUP` (`32, 64, 128, 256`) on the `main` trunk (`d768 × 24`, `usuitrack 0.3.1`, `INIT_SCALE = 0.5`, `usui_lr = 0.0025`, `beta = 0.98`, `rank_fraction = 0.1`, `fallback_lr = 0.0025`, `seed = 41`, 5000 constant-lr steps + 1000-step trailing cosine cooldown to `1e-5`, per-group soft-floor RMSNorm with `CONV_SINK_INIT = 0.5`, 220 W power limit).

Unlike the earlier 8-block sweep (`log/2026-11-24-conv-groups.md`, `log/2026-11-24-conv-groups-128-and-kernels.md`), which trained `conv.weight` under unbounded AdamW at fixed `fallback_lr` (confounding `G` with an `11.3×` relative-step sweep and norm drift behind bare `F.rms_norm`), every arm here routes 3-D `conv_weight` (`[768 // G, G, 9·G]`) to full-rank Usui (`rank_fraction = 1.0`, `max_norm = √G`), holding the spectral and relative step size fixed at `1.000 × lr` across all four group sizes.

Runs:
- **`arm-v31-conv-g32`** (`G = 32`, wandb `464f6la8`, branch `arm/conv-group-32` `0e8b79e`): `24` groups/block, `conv_weight` `[24, 32, 288]` (`3.98M`, `241.54M` total), `432` `conv_sink` scalars, `54m11s`, `9546 MiB` VRAM.
- **`arm-v31-conv-g64`** (`G = 64`, wandb `48wdhv4r`, branch `arm/conv-group-64` `4bd7f10`): `12` groups/block, `conv_weight` `[12, 64, 576]` (`7.96M`, `245.52M` total), `216` `conv_sink` scalars, `55m53s`, `8796 MiB` VRAM.
- **`arm-v31-conv-group-softfloor`** (`G = 128`, trunk reference, wandb `6bk9q6ym`, `main` `8c8f28d`): `6` groups/block, `conv_weight` `[6, 128, 1152]` (`15.93M`, `253.48M` total), `108` `conv_sink` scalars, `57m21s`, `9777 MiB` VRAM.
- **`arm-v31-conv-g256`** (`G = 256`, wandb `c90uxf0f`, branch `arm/conv-group-256` `44ee513`): `3` groups/block, `conv_weight` `[3, 256, 2304]` (`31.85M`, `269.40M` total), `54` `conv_sink` scalars, `60m48s`, `9677 MiB` VRAM.

All scores are the uniform loss of SPEC §8 from `score.jsonl` and `score_lunara.jsonl`; Δ is computed against `G = 128` from unrounded values (negative = ahead). Throughput is the median `imgs_per_s` over `step >= 500` from `train.jsonl`. `nonfinite_grads = 0` on all four runs.

## Summary at steps 5000 and 6000 (per step and equal wall-clock)

| `G` | `conv_w` (total) | img/s (Δ) | HO 5k (Δ) | HO 6k (Δ) | HO R² (Δ) | LU 5k (Δ) | LU 6k (Δ) | LU R² (Δ) | HO 6k eq-time (Δ) | LU 6k eq-time (Δ) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **32** | 3.98M (241.54M) | 508.0 (`+4.6%`) | 1.24262 (`+0.00165`) | 1.22521 (`+0.00150`) | 0.63424 (`−0.00061`) | 1.28376 (`+0.00284`) | 1.26940 (`+0.00210`) | 0.61572 (`−0.00097`) | 1.22419 (`+0.00048`) | 1.26841 (`+0.00111`) |
| **64** | 7.96M (245.52M) | 499.3 (`+2.8%`) | 1.24169 (`+0.00072`) | 1.22419 (`+0.00048`) | 0.63460 (`−0.00025`) | 1.28223 (`+0.00132`) | 1.26779 (`+0.00048`) | 0.61652 (`−0.00017`) | 1.22353 (`−0.00018`) | 1.26721 (`−0.00009`) |
| **128** | 15.93M (253.48M) | 485.5 (`0.0%`) | 1.24097 (`0.00000`) | 1.22371 (`0.00000`) | 0.63485 (`0.00000`) | 1.28092 (`0.00000`) | 1.26730 (`0.00000`) | 0.61669 (`0.00000`) | 1.22371 (`0.00000`) | 1.26730 (`0.00000`) |
| **256** | 31.85M (269.40M) | 451.3 (`−7.0%`) | 1.24094 (`−0.00003`) | 1.22290 (`−0.00081`) | 0.63492 (`+0.00007`) | 1.28131 (`+0.00040`) | 1.26699 (`−0.00031`) | 0.61686 (`+0.00017`) | 1.22451 (`+0.00080`) | 1.26851 (`+0.00120`) |

Equal-wall-clock loss adjusts each arm from step `s` to `s · (img/s_arm / img/s_128)` using that arm's own `4000 → 5000` log-step slope (`G = 128` slope: `−0.02692` HO / `−0.03235` LU per `ln(step)`, i.e. `−0.00027` HO / `−0.00032` LU per `+1%` steps). At constant-LR step 5000 eq-time, Δ vs `G = 128` is: `G = 32` `+0.00063` HO / `+0.00185` LU; `G = 64` `+0.00006` HO / `+0.00074` LU; `G = 256` `+0.00158` HO / `+0.00191` LU.

## Trajectory across steps `1000..6000`

| Step | HO `G = 32` (Δ) | HO `G = 64` (Δ) | HO `G = 128` | HO `G = 256` (Δ) | LU `G = 32` (Δ) | LU `G = 64` (Δ) | LU `G = 128` | LU `G = 256` (Δ) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1000 | 1.30423 (`+0.00108`) | 1.30383 (`+0.00068`) | 1.30315 | 1.30203 (`−0.00113`) | 1.33766 (`+0.00115`) | 1.33753 (`+0.00102`) | 1.33651 | 1.33411 (`−0.00240`) |
| 2000 | 1.27034 (`+0.00123`) | 1.26974 (`+0.00063`) | 1.26911 | 1.26957 (`+0.00046`) | 1.30732 (`+0.00147`) | 1.30589 (`+0.00005`) | 1.30584 | 1.30610 (`+0.00026`) |
| 3000 | 1.25668 (`+0.00194`) | 1.25567 (`+0.00093`) | 1.25474 | 1.25537 (`+0.00063`) | 1.29427 (`+0.00097`) | 1.29355 (`+0.00026`) | 1.29329 | 1.29343 (`+0.00014`) |
| 4000 | 1.24765 (`+0.00068`) | 1.24696 (`−0.00001`) | 1.24698 | 1.24585 (`−0.00113`) | 1.28866 (`+0.00053`) | 1.28686 (`−0.00127`) | 1.28814 | 1.28593 (`−0.00220`) |
| 5000 | 1.24262 (`+0.00165`) | 1.24169 (`+0.00072`) | 1.24097 | 1.24094 (`−0.00003`) | 1.28376 (`+0.00284`) | 1.28223 (`+0.00132`) | 1.28092 | 1.28131 (`+0.00040`) |
| 6000 | 1.22521 (`+0.00150`) | 1.22419 (`+0.00048`) | 1.22371 | 1.22290 (`−0.00081`) | 1.26940 (`+0.00210`) | 1.26779 (`+0.00048`) | 1.26730 | 1.26699 (`−0.00031`) |

## By `t` and spatial-frequency bands at step 6000

| `t` bin | HO `G = 128` | Δ `G = 32` | Δ `G = 64` | Δ `G = 256` | LU `G = 128` | Δ `G = 32` | Δ `G = 64` | Δ `G = 256` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.0–0.1 | 1.09522 | −0.00246 | −0.00416 | −0.00638 | 1.09663 | −0.00214 | −0.00355 | −0.00563 |
| 0.1–0.2 | 1.17058 | +0.00155 | +0.00110 | +0.00112 | 1.21662 | +0.00121 | +0.00116 | +0.00114 |
| 0.2–0.3 | 1.21937 | +0.00217 | +0.00114 | +0.00130 | 1.28022 | +0.00248 | +0.00191 | +0.00230 |
| 0.3–0.4 | 1.24421 | +0.00250 | +0.00156 | +0.00112 | 1.30786 | +0.00260 | +0.00186 | +0.00237 |
| 0.4–0.5 | 1.25990 | +0.00248 | +0.00142 | −0.00024 | 1.33697 | +0.00262 | +0.00156 | +0.00173 |
| 0.5–0.6 | 1.30559 | +0.00195 | +0.00107 | −0.00175 | 1.36175 | +0.00276 | +0.00123 | +0.00041 |
| 0.6–0.7 | 1.33333 | +0.00169 | +0.00091 | −0.00209 | 1.39317 | +0.00290 | +0.00074 | −0.00159 |
| 0.7–0.8 | 1.32192 | +0.00156 | +0.00083 | −0.00215 | 1.37510 | +0.00156 | −0.00084 | −0.00258 |
| 0.8–0.9 | 1.22415 | +0.00049 | +0.00067 | −0.00044 | 1.25095 | +0.00043 | −0.00075 | −0.00184 |
| 0.9–1.0 | 1.06187 | +0.00323 | +0.00053 | +0.00196 | 1.05819 | +0.00635 | +0.00150 | +0.00064 |
| **mean `0.1–1.0`** | **1.23788** | **+0.00196** | **+0.00102** | **−0.00013** | **1.28676** | **+0.00255** | **+0.00093** | **+0.00029** |

- **R² at `t = 0.0–0.1`:** identical to 5 decimal places across all four runs (`0.99652` HO, `0.99674` LU), because clean-estimate error scales as `t² · MSE(out, T)` (`0.05² × 0.0064 = 0.000016`).
- **R² by band at step 6000 (`over3tok` / `1to3tok` / `in1tok`, Δ vs `G = 128`):**
  - HO `G = 128`: `0.81395 / 0.68812 / 0.62513`
    - `G = 32`: `−0.00178 / −0.00058 / −0.00059`
    - `G = 64`: `−0.00017 / −0.00023 / −0.00026`
    - `G = 256`: `−0.00101 / +0.00054 / +0.00005`
  - LU `G = 128`: `0.74000 / 0.65213 / 0.61063`
    - `G = 32`: `−0.00445 / −0.00061 / −0.00094`
    - `G = 64`: `+0.00046 / +0.00019 / −0.00022`
    - `G = 256`: `+0.00022 / +0.00044 / +0.00015`

## Weights and CPU mechanism probes (`step_0006000`)

| Metric (step 6000) | `G = 32` | `G = 64` | `G = 128` | `G = 256` |
|---|---:|---:|---:|---:|
| `conv_weight` slices / total slices | `432 / 602` (`71.8%`) | `216 / 386` (`56.0%`) | `108 / 278` (`38.8%`) | `54 / 224` (`24.1%`) |
| global `weights/stable_rank` | `0.31249` | `0.25688` | `0.20882` | `0.17424` |
| global `weights/participation` | `0.63188` | `0.56600` | `0.49311` | `0.42865` |
| `conv.conv_weight` `sr` / `part` | `0.3835 / 0.7537` | `0.3551 / 0.7582` | `0.3279 / 0.7577` | `0.3074 / 0.7557` |
| `conv.conv_weight` normalized `erank` range | `0.785–0.898` | `0.818–0.906` | — | `0.816–0.898` |
| `conv.out` `sr` / `part` | `0.0559 / 0.1491` | `0.0563 / 0.1502` | `0.0588 / 0.1561` | `0.0576 / 0.1592` |
| Learned `ε_g = softplus(conv_sink)` mean [min, max] | `0.635 [0.470, 0.825]` | `0.689 [0.541, 0.857]` | `~0.71 [0.598, 0.823]` | `0.718 [0.600, 0.847]` |
| `t = 0.85` `rms_mm` (blks `11–23`) | `3.1–6.2×` | `2.4–4.4×` | `2.6–4.7×` | `1.8–3.8×` |
| `t = 0.85` top-8 `read` % (blks `11–23`) | `5.1–11.3%` | `4.2–8.5%` | `4–9%` | `2.5–7.3%` |
| Center-tap energy share (blks `11–23`, init `0.111`) | `0.097–0.134` | `0.102–0.135` | `0.090–0.154` | `0.122–0.187` |

Activation probes for `G = 32, 64, 256` used 8 held-out 128 px images (`seed = 0`, fp32 CPU) at `t = 0.05, 0.50, 0.85`; `G = 128` values are from `log/2026-12-16-conv-group-softfloor.md`.

## Read

- **Clean diminishing-returns knee at `CONV_GROUP = 128`:**
  - Across `t = 0.1–1.0` (90% of the noise schedule), doubling `G` gains **`−0.00093` HO / `−0.00162` LU** from `32 → 64` (`+4.0M` params, `−1.7%` speed) and **`−0.00102` HO / `−0.00093` LU** from `64 → 128` (`+8.0M` params, `−2.8%` speed), then **flattens to zero from `128 → 256`** (`−0.00013` HO / `+0.00029` LU at step 6000, and `+0.00077` HO / `+0.00103` LU behind at step 5000) while costing `+15.9M` params and **`−7.0%` throughput** (`485.5 → 451.3 img/s`).
  - On **equal wall-clock**, `G = 128` beats `G = 32` (`+0.00048 / +0.00111` at 6k, `+0.00063 / +0.00185` at 5k) and beats `G = 256` decisively (`+0.00080 / +0.00120` at 6k, `+0.00158 / +0.00191` at 5k). `G = 64` sits closest on equal wall-clock (`+0.00006 / +0.00074` behind at 5k; `−0.00018 / −0.00009` at 6k purely via the single `t = 0.05` bin), while trailing `G = 128` across all 9 bins `t = 0.15..0.95` and in R² on both sets.
- **Why `G = 256` headlined `−0.00081` HO / `−0.00031` LU per step:** `80%` of its HO lead (`−0.00064` of `−0.00081`) and `180%` of its LU lead (`−0.00056` of `−0.00031`) sit in the single `t = 0.0–0.1` bin (`−0.00638` HO / `−0.00563` LU, where `r2_by_t[0]` is identical at `0.99652` across all four runs). On `t = 0.55–0.85` `G = 256` does show a real small semantic gain (`−0.0016` to `−0.0026`, `R² +0.0005` to `+0.0013`), offset by `+0.0011` to `+0.0024` regression at `t = 0.15–0.35` and `+0.0020` at `t = 0.95` (`HO over3tok −0.00101`). Meanwhile late-block center-tap energy rises to `0.122–0.187` (vs `0.097–0.134` at `G = 32`), indicating wider conv groups increasingly spend capacity on pointwise `1×1` mixing already covered by `conv_in` and `out`.
- **Per-group soft-floor RMSNorm is healthy at every `G = 32, 64, 128, 256`:** zero emergent sink at any group size (`rms_mm = 1.8–6.2×`, `top8 = 2.5–11.3%`). Learned `ε_g` rises slightly with `G` (`0.635 → 0.689 → ~0.71 → 0.718`), staying in the near-linear soft-capped regime everywhere except block 0 at `t = 0.05` (`r/ε ≈ 0.48–0.63`).
- **Global `weights/stable_rank` and `weights/participation` are not directly comparable across `CONV_GROUP`:** `UsuiTrack.weight_reads` averages unweighted across all 2-D slices, and full-rank `conv_weight` slices (`sr ≈ 0.31–0.38`, `part ≈ 0.75–0.76`) swing from `71.8%` of all slices at `G = 32` (`432/602`) to `24.1%` at `G = 256` (`54/224`). Per-role `conv.conv_weight` `participation` stays flat across all four `G` (`0.7537–0.7582`) while normalized `stable_rank` falls smoothly (`0.3835 → 0.3551 → 0.3279 → 0.3074`) as wider groups concentrate slightly more coherent variance in their leading singular vector (`G · sv1` grows from `2.6` to `3.3`).
- **Checkpoints pruned:** `arm-v31-conv-g32/checkpoints`, `arm-v31-conv-g64/checkpoints`, and `arm-v31-conv-g256/checkpoints` deleted after scoring and probing; branches `arm/conv-group-32` (`0e8b79e`), `arm/conv-group-64` (`4bd7f10`), and `arm/conv-group-256` (`44ee513`) kept as the exact code records.
