# Smooth `eigh`-free rational alignment gate (`soft_raw`, PLAN C2)

*Measured* (2026-12-14). Validates the `eigh`-free smooth post-polar speed matrix `D = 0.5 * (I + s (s^2 + tau^2 I)^{-1/2})` (`soft_raw`, candidate for `usuitrack v0.3.1`) on `nanodit` at matched `rf = 0.10`, `0.0025 / 0.98`, after clearing the 3-lane upstream gate (`belief_train`, `olmicro-275m`, `genome_train`).

`arm-v3-soft-raw` (`63bz4vqc`, branch `arm/v3-soft-raw` `b0225f3`): identical to `trunk-v3-lr0025-b98`, `arm-v3-hold-gate`, and `arm-v3-maxnorm-polar-mtz` (d768 × 24, 128 px, batch 256, `steps = 6000`, `warmup = 300`, `anneal_steps = 1000`, uniform `max_norm = √fan_out`, `usui_lr = 0.0025`, `beta = 0.98`, `fallback_lr = 0.0025`, `rank_fraction = 0.1`, full-norm init, `seed = 41`), replacing `frame.follow` with post-polar tangent scaling `T = Q + tan(eta) * (U_perp @ D)` retracted by 2-step Polar Express on `T^T T`, where `D = 0.5 * (I + S (S^2 + tau^2 I)^{-1/2})` (`tau = 0.5 * ||S||_F / r`) is computed via `gram_polynomial(..., FOLLOW_SCHEDULE)` on the strictly lagged frame-rotated symmetric EMA `S` (`beta_s = beta`) of `sym((M_{t-1}/‖M‖)^T (Z_t/‖Z‖))`.

Run directory: `/mnt/mars/ai/tiny-dit/runs/arm-v3-soft-raw` (checkpoints pruned after scoring and probing). Upstream `../usuitrack` gate logs: `/home/djg/Projects/usuitrack/outputs/`.

## 1. Matched `nanodit` 6k ladder (`0.0025 / 0.98`, uniform `max_norm`, full-norm init)

| run (wandb) | aim / gate | HO 5k | **HO 6k (`Δ vs raw`)** | HO R² (`low / mid / high`) | LU 5k | **LU 6k (`Δ vs raw`)** | LU R² (`low / mid / high`) | img/s |
|---|---|---:|---:|---|---:|---:|---|---:|
| `trunk-v3-lr0025-b98` (`rn4sh289`) | raw `G^T M` (`-1`) | 1.24805 | 1.22979 (`+0.00000`) | `0.63337` (`0.8123 / 0.6864 / 0.6237`) | 1.28778 | 1.27274 (`+0.00000`) | `0.61534` (`0.7389 / 0.6509 / 0.6093`) | 482.2 |
| `arm-v3-hold-gate` (`4pcf2yu9`) | binary `eigh` `P_+(S_{t-1})` | 1.24376 | 1.22558 (`-0.00421`) | `0.63429` (`0.8131 / 0.6874 / 0.6246`) | 1.28360 | 1.26891 (`-0.00384`) | `0.61612` (`0.7399 / 0.6517 / 0.6100`) | 448.0 |
| **`arm-v3-soft-raw`** (`63bz4vqc`) | **smooth `eigh`-free `soft_raw`** | **1.24295** | **1.22464 (`-0.00515`)** | **`0.63443` (`0.8138 / 0.6876 / 0.6247`)** | **1.28191** | **1.26808 (`-0.00467`)** | **`0.61631` (`0.7401 / 0.6515 / 0.6103`)** | **469.2** |
| `arm-v3-maxnorm-polar-mtz` (`x4rmt5dp`) | `A @ polar(M^T Z)` (`+1`) | 1.23969 | 1.22071 (`-0.00908`) | `0.63522` (`0.8145 / 0.6886 / 0.6255`) | 1.27875 | 1.26402 (`-0.00872`) | `0.61746` (`0.7422 / 0.6528 / 0.6114`) | 477.8 |

Throughput is last-75% median `imgs_per_s` from `train.jsonl` (`+21.2 img/s` / `+4.7%` over `eigh` `hold_gate`, measured on the un-optimized prototype before folding `C @ (tan η · D)` into `frame.follow`). `nonfinite_grads = 0` on all runs.

### Held-out & Lunara trajectory (1k–6k) and plateau tracker telemetry (steps 3k–5k mean)

| run | HO 1k | HO 2k | HO 3k | HO 4k | HO 5k | HO 6k | `3k→5k` | `5k→6k` | plat `orth` | plat `cos` | plat `spd` | step-5k / 6k `cap` | `ada_proj.1` SV1 @6k |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `trunk-v3-lr0025-b98` | 1.31469 | 1.27655 | 1.26263 | 1.25295 | 1.24805 | 1.22979 | `-0.01458` | `-0.01826` | `0.973` | `-0.068` | `0.052` | — (`0.188` old) | `74.7%` |
| `arm-v3-hold-gate` | 1.31443 | 1.27540 | 1.26046 | 1.24999 | 1.24376 | 1.22558 | `-0.01670` | `-0.01818` | `0.670` | `-0.069` | `0.025` | `0.6826 / 0.6757` | `48.6%` (`47.9%` @5k) |
| **`arm-v3-soft-raw`** | **1.31314** | **1.27421** | **1.25813** | **1.24843** | **1.24295** | **1.22464** | `-0.01519` | `-0.01831` | `0.726` | `-0.070` | `0.023` | `0.6125 / 0.6682` | **`45.4%`** (`43.6%` @5k) |
| `arm-v3-maxnorm-polar-mtz` | 1.31301 | 1.27188 | 1.25523 | 1.24571 | 1.23969 | 1.22071 | `-0.01554` | `-0.01898` | `0.324` | `-0.057` | `0.048` | `0.8871 / —` | `36.9%` |

- **Lunara trajectory (1k–6k) on `arm-v3-soft-raw`:** `1.34465, 1.31149, 1.29553, 1.28721, 1.28191, 1.26808` (ahead of `arm-v3-hold-gate` at all 6/6 checkpoints).
- **HO `loss_by_t` `Δ vs raw` @6k (10 bins):** `[+0.0001, -0.0052, -0.0086, -0.0100, -0.0095, -0.0081, -0.0056, -0.0034, -0.0009, -0.0006]` — eliminates `arm-v3-hold-gate`'s `+0.0020` low-`t` regression and gains up to `-0.0100` in mid-`t`.
- **Weight geometry @6k (`arm-v3-soft-raw`):** `norm = 585.38`, `norm_ratio = 1.0000` (`[0.912, 0.945, 0.978, 1.000, 1.000, 1.000]` across `1k..6k`), `stable_rank_mean = 0.2086`, `participation_mean = 0.4964`, `projected_grad_norm @6k = 0.00178`.

## 2. Step-5000 / step-6000 exact capture & `ada_proj.1` SV1 (`arm-v3-soft-raw`)

Measured on two independent full batches (`4 × 64`, seeds `999` and `1000`) with unwrapped bf16 weights and saved checkpoint frames `Q` (`145` tracked matrices):

- **Step 5000 (plateau):** fleet mean capture **`0.6125`** (`min = 0.3223`, `max = 0.9027`, zero matrices below random), `ada_proj.1` SV1 energy **`43.6%`** (`sv1 = 3.090`). Selected layers: `blocks.0.conv_in 0.6620`, `blocks.10.out 0.3470`, `blocks.10.w_down 0.6032`, `blocks.22.qkv 0.5041`, `blocks.22.out 0.5777`, `blocks.22.w_down 0.6325`, `time_mlp.0 0.4342`, `time_mlp.2 0.6350`.
- **Step 6000 (post-anneal):** fleet mean capture **`0.6682`** (`min = 0.3592`, `max = 0.9059`), `ada_proj.1` SV1 energy **`45.4%`** (`sv1 = 3.179`). Selected layers: `blocks.0.conv_in 0.6700`, `blocks.10.out 0.8266`, `blocks.10.w_down 0.4854`, `blocks.22.qkv 0.8757`, `blocks.22.out 0.8239`, `blocks.22.w_down 0.4679`, `time_mlp.0 0.5888`, `time_mlp.2 0.8088`.

## 3. Complete 4-model gate (`../usuitrack` + `nanodit`, seed 1)

| model (metric, lower is better) | `raw` (`-1`) | `hold_gate` (`eigh`) | **`soft_raw` (`eigh`-free)** | `ab2` (`arm/ab2`) |
|---|---:|---:|---:|---:|
| `belief_train` (`gap @2.5k`, `r=32`, `0.00707 / 0.90`) | `0.0112` (`234s`) | **`0.0098`** (`271s`) | `0.0110` (`249s`) | `0.0113` (`250s`, `b12 0.875`) |
| `olmicro-275m` (`tgt / Δsrc @1k`, `4e-4 / 0.95`) | **`2.2609 / +0.2256`** | `2.2656 / +0.2328` (`28.7k tok/s`) | `2.2645 / +0.2347` (`29.4k tok/s`) | **`2.2620 / +0.2334`** (`29.5k tok/s`) |
| `genome_train` (`nll @2.5k`, `0.006 / 0.95`) | `3.7564` (`870.5s`) | `3.7551` (`888.5s`) | **`3.7542`** (record, `881.6s`) | `3.7557` (`880.4s`) |
| `nanodit` (`HO / LU @6k`, `0.0025 / 0.98`, `rf=0.10`) | `1.22979 / 1.27274` (`482.2`) | `1.22558 / 1.26891` (`448.0`) | **`1.22464 / 1.26808`** (`469.2`) | — (120-step `cap 0.718`, `453.9`) |

## Read

1. **`soft_raw` beats binary `eigh` `hold_gate` on 3 of 4 models (`nanodit`, `genome_train`, `olmicro-275m`) with zero `eigh` and zero binary column deletion.**
   - On `nanodit`, `arm-v3-soft-raw` beats `arm-v3-hold-gate` at every single checkpoint `1k–6k` on both held-out (`1.22464` vs `1.22558`, `-0.00094`) and Lunara (`1.26808` vs `1.26891`, `-0.00083`), recovers `56.7%` of the HO raw→polar gap (`53.6%` LU) and `77.5%` of the `ada_proj.1` SV1 excess (`74.7% → 45.4%`, healthier than `hold_gate`'s `48.6%`), eliminates `hold_gate`'s `+0.0020` low-`t` regression (`+0.0001`), and runs `+21.2 img/s` faster even before kernel folding.
   - Smooth rational damping `D = 0.5 * (I + s (s^2 + tau^2 I)^{-1/2})` brakes strong bouncing walls strongly while letting quiet near-zero modes keep turning calmly instead of hard-deleting them, preserving post-polar wall shielding and exact `O(r)` gauge equivariance.
2. **Next `nanodit` follow-up after `usuitrack v0.3.1` ships:** test `soft_raw` with **`beta = 0.95` (`lr_eff`-matched `usui_lr = 0.0040`) and `rank_fraction = 0.05`** (keeps all `145/145` tracked matrices at `r <= 64`, 100% inside Triton's single-CTA in-register kernel and `6.25×` better-conditioned `s^2 + tau^2 I`), followed by the `INIT_SCALE = 0.5` LR check & merge.
