# `usuitrack 0.3.1` (`soft_raw`) follow-up sweep: `beta = 0.95`, `rank_fraction = 0.05`, and `INIT_SCALE = 0.5`

*Measured* (2026-12-16). Three decoupled single-run 6k arms on `usuitrack 0.3.1` (`../usuitrack` `v0.3.1` `81162da` / `lab` `e820c9c`, smooth `eigh`-free post-polar alignment gate `soft_raw`) at d768 × 24, 128 px, batch 256 (`4 × 64`), `steps = 6000`, `warmup = 300`, trailing `anneal_steps = 1000` cosine decay to `1e-5`, `fallback_lr = 0.0025`, `seed = 41`, RTX 4070 Super at **220 W** (note: `arm-v3-soft-raw` ran at 200 W on the un-folded `soft_raw` prototype, so throughput compares among the three 220 W `0.3.1` runs).

- Baseline: `arm-v3-soft-raw` (`63bz4vqc`, `log/2026-12-14-usuitrack-v3-soft-raw.md`) — `usui_lr = 0.0025`, `beta = 0.98` (`lr_eff = 0.02488`), `rank_fraction = 0.10`, full-norm init (`INIT_SCALE = 1.0`).
- Arm 1 (`arm-v31-b95-lr0040`, wandb `0454qwp3`, `main` `6b27292`): `usui_lr = 0.0040`, `beta = 0.95` (`lr_eff = 0.02498`, matched within `0.4%`), `rank_fraction = 0.10`, full-norm init.
- Arm 2 (`arm-v31-rf005`, wandb `bpd4xx9z`, `main` `6b27292`): Arm 1 winner (`usui_lr = 0.0025`, `beta = 0.98`) with `rank_fraction = 0.05` (`49` tracked matrices at `r = 32`, `96` at `r = 64`; `145/145` in-register Triton), full-norm init.
- Arm 3 (`arm-v31-init-half-norm`, wandb `mf9rpoq6`, branch `arm/v31-init-half-norm` `f6e13f8`, merged into `main`): Arm 1 & 2 winner (`usui_lr = 0.0025`, `beta = 0.98`, `rank_fraction = 0.10`) with `INIT_SCALE = 0.5` in `fan_in_normal` (`std = 0.5 · fan_in^{-0.5}` on all `nn.Linear` weights and `0.5 · (128 · 9)^{-0.5}` on `conv_weight`; `ada_blocks = 0`).

Run directories under `/mnt/mars/ai/nanodit/runs/`: `arm-v3-soft-raw`, `arm-v31-b95-lr0040`, `arm-v31-rf005`, `arm-v31-init-half-norm` (`step_0006000` held on `arm-v31-init-half-norm` as the `main` trunk reference; Arms 1 & 2 pruned after probing).

## 1. 6k scores and R² (`Δ` vs `arm-v3-soft-raw`)

| run (wandb) | settings (`lr / β / rf / init`) | HO 5k | **HO 6k (`Δ`)** | HO R² (`low / mid / high`) | LU 5k | **LU 6k (`Δ`)** | LU R² (`low / mid / high`) | img/s |
|---|---|---:|---:|---|---:|---:|---|---:|
| `arm-v3-soft-raw` (`63bz4vqc`) | `0.0025 / 0.98 / 0.10 / 1.0` | 1.24295 | 1.22464 (`+0.00000`) | `0.63443` (`0.8138 / 0.6876 / 0.6247`) | 1.28191 | 1.26808 (`+0.00000`) | `0.61631` (`0.7401 / 0.6515 / 0.6103`) | 469.2* |
| `arm-v31-b95-lr0040` (`0454qwp3`) | `0.0040 / 0.95 / 0.10 / 1.0` | 1.24663 | 1.22722 (`+0.00258`) | `0.63404` (`0.8137 / 0.6875 / 0.6243`) | 1.28621 | 1.27150 (`+0.00342`) | `0.61552` (`0.7385 / 0.6505 / 0.6095`) | 483.9 |
| `arm-v31-rf005` (`bpd4xx9z`) | `0.0025 / 0.98 / 0.05 / 1.0` | 1.25747 | 1.23946 (`+0.01482`) | `0.63124` (`0.8087 / 0.6837 / 0.6217`) | 1.29604 | 1.28096 (`+0.01289`) | `0.61371` (`0.7375 / 0.6491 / 0.6077`) | **526.5** |
| **`arm-v31-init-half-norm`** (`mf9rpoq6`) | **`0.0025 / 0.98 / 0.10 / 0.5`** | **1.24170** | **1.22368 (`-0.00096`)** | **`0.63475`** (`0.8134 / 0.6881 / 0.6250`) | **1.28115** | **1.26760 (`-0.00047`)** | `0.61631` (`0.7396 / 0.6520 / 0.6102`) | 484.0 |

*\*`arm-v3-soft-raw` ran at 200 W on the un-folded prototype; the three `arm-v31-*` runs ran at 220 W on shipped `usuitrack 0.3.1`. `nonfinite_grads = 0` on all four runs.*

## 2. Held-out & Lunara trajectories (1k–6k) and plateau telemetry (steps 3k–5k mean)

| run | HO 1k | HO 2k | HO 3k | HO 4k | HO 5k | HO 6k | `3k→5k` | `5k→6k` | plat `orth` | plat `cos` | plat `spd` | plat `mpr` | `sr / part` @6k | `ada_proj.1` SV1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `arm-v3-soft-raw` | 1.31314 | 1.27421 | 1.25813 | 1.24843 | 1.24295 | 1.22464 | `-0.01519` | `-0.01831` | `0.726` | `-0.070` | `0.023` | `0.114` | `0.2086 / 0.4964` | `3.179` (`45.4%`) |
| `arm-v31-b95-lr0040` | 1.30454 | 1.27392 | 1.25869 | 1.25135 | 1.24663 | 1.22722 | `-0.01206` | `-0.01942` | `0.785` | `-0.106` | `0.023` | `0.112` | `0.2023 / 0.4907` | `3.058` (`46.3%`) |
| `arm-v31-rf005` | 1.32406 | 1.28726 | 1.27216 | 1.26236 | 1.25747 | 1.23946 | `-0.01469` | `-0.01801` | `0.820` | `-0.080` | `0.021` | `0.140` | `0.1851 / 0.4367` | `3.303` (`49.3%`) |
| **`arm-v31-init-half-norm`** | **1.30375** | **1.27027** | **1.25578** | **1.24725** | **1.24170** | **1.22368** | `-0.01409` | `-0.01802` | `0.723` | `-0.068` | `0.023` | `0.118` | `0.2078 / 0.4920` | `2.789` (`51.1%`) |

- **Lunara 1k–6k:**
  - `arm-v3-soft-raw`: `[1.34465, 1.31149, 1.29553, 1.28721, 1.28191, 1.26808]`
  - `arm-v31-b95-lr0040`: `[1.33675, 1.30921, 1.29814, 1.29110, 1.28621, 1.27150]`
  - `arm-v31-rf005`: `[1.35593, 1.32313, 1.30806, 1.30017, 1.29604, 1.28096]`
  - `arm-v31-init-half-norm`: `[1.33746, 1.30713, 1.29414, 1.28727, 1.28115, 1.26760]`
- **`norm_ratio` 1k–6k:**
  - `arm-v3-soft-raw`: `[0.9119, 0.9449, 0.9781, 0.9999, 1.0000, 1.0000]`
  - `arm-v31-b95-lr0040`: `[0.9120, 0.9460, 0.9796, 0.9998, 1.0000, 0.9999]` (`ada_proj.1` `0.7942`, `time_mlp.0` `0.9951`, `patch_embed` `0.9981` @6k)
  - `arm-v31-rf005`: `[0.9121, 0.9458, 0.9795, 1.0000, 1.0000, 1.0000]` (`ada_proj.1` `0.8318`, `patch_embed` `0.9976` @6k)
  - `arm-v31-init-half-norm`: `[0.7690, 0.9439, 0.9771, 0.9992, 0.9995, 0.9995]` (`ada_proj.1` `0.6900`, `patch_embed` `0.7080` @6k; every body/refiner/time_mlp role `≥ 0.999`)
- **HO `loss_by_t` `Δ vs arm-v3-soft-raw` @6k (10 uniform bins):**
  - `arm-v31-b95-lr0040`: `[+0.0019, +0.0031, +0.0051, +0.0055, +0.0044, +0.0034, +0.0021, -0.0005, -0.0001, +0.0009]`
  - `arm-v31-rf005`: `[+0.0008, +0.0135, +0.0224, +0.0271, +0.0273, +0.0243, +0.0180, +0.0102, +0.0033, +0.0017]`
  - `arm-v31-init-half-norm`: `[+0.0024, -0.0007, -0.0010, -0.0015, -0.0022, -0.0024, -0.0020, -0.0018, -0.0007, +0.0002]`
- **LU `loss_by_t` `Δ vs arm-v3-soft-raw` @6k (10 uniform bins):**
  - `arm-v31-b95-lr0040`: `[+0.0012, +0.0027, +0.0049, +0.0056, +0.0050, +0.0044, +0.0049, +0.0048, +0.0008, -0.0000]`
  - `arm-v31-rf005`: `[+0.0003, +0.0105, +0.0201, +0.0256, +0.0261, +0.0230, +0.0165, +0.0055, -0.0004, +0.0020]`
  - `arm-v31-init-half-norm`: `[+0.0021, -0.0005, -0.0008, -0.0011, -0.0018, -0.0018, -0.0019, -0.0021, -0.0001, +0.0030]`
- **Early `fallback_grad_norm` on `arm-v31-init-half-norm` (steps 50..500):** `0.0179, 0.1161, 0.4017, 0.2009, 0.1066, 0.0973, 0.0492, 0.0283, 0.0236, 0.0123` (transient peak at s=150 from `0.25×` init `out(v)`, settled cleanly by s=500). Eval grid (`eval/step_0006000.png`) is crisp across all 16 prompts.

## 3. Step-6000 exact gradient capture (two independent `4 × 64` batches, seeds `999` and `1000`, 145 tracked matrices)

Two distinct capture metrics are reported explicitly: **energy capture** `‖G Q‖²_F / ‖G‖²_F` (measured on all three `arm-v31-*` runs) and **norm capture** `‖G Q‖_F / ‖G‖_F` (matching earlier 2026-12-14 logs, measured on `arm-v3-soft-raw` and `arm-v31-init-half-norm`).

| run | energy capture `‖G Q‖² / ‖G‖²` (`mean / min / max`) | norm capture `‖G Q‖ / ‖G‖` (`mean / min / max`) | `0.conv_in` | `10.out` | `10.w_down` | `22.qkv` | `22.out` | `22.w_down` | `time_mlp.0` | `time_mlp.2` |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `arm-v3-soft-raw` | — | `0.6682 / 0.3592 / 0.9059` | `0.6700`* | `0.8266`* | `0.4854`* | `0.8757`* | `0.8239`* | `0.4679`* | `0.5888`* | `0.8088`* |
| `arm-v31-init-half-norm` | **`0.4666 / 0.1310 / 0.8229`** | **`0.6690 / 0.3619 / 0.9066`** | `0.5954` (`0.7707`*) | `0.7417` (`0.8612`*) | `0.2304` (`0.4799`*) | `0.7552` (`0.8690`*) | `0.5795` (`0.7613`*) | `0.2114` (`0.4598`*) | `0.5848` (`0.7647`*) | `0.8229` (`0.9066`*) |
| `arm-v31-b95-lr0040` | `0.4457 / 0.1289 / 0.8196` | — | `0.4735` | `0.6886` | `0.2570` | `0.6310` | `0.7379` | `0.2008` | `0.2871` | `0.3599` |
| `arm-v31-rf005` | `0.4071 / 0.1009 / 0.7367` | — | `0.4297` | `0.7367` | `0.1741` | `0.5654` | `0.6561` | `0.1281` | `0.4155` | `0.3523` |

*\*Norm capture `‖G Q‖_F / ‖G‖_F`; unmarked per-layer cells are energy capture `‖G Q‖²_F / ‖G‖²_F`.*

## Read

1. **`beta = 0.98 / usui_lr = 0.0025` beats `beta = 0.95 / usui_lr = 0.0040` at matched `lr_eff` (`-0.00258` HO / `-0.00342` LU).**
   - Matching `lr_eff = lr · √((1+β)/(1−β))` matched the macroscopic `norm_ratio` climb to `0.001` (`[0.912, 0.946, 0.980, 1.000, 1.000, 1.000]` vs `[0.912, 0.945, 0.978, 1.000, 1.000, 1.000]`) and accelerated early steps `1k–2k` (`-0.00860` HO at 1k).
   - On the plateau (`3k–5k`), the `1.6×` larger single-step radius (`0.0040` vs `0.0025`) and `2.5×` shorter EMA horizon (`β = 0.95` vs `0.98`) drove `grad_moment_cosine` `1.5×` more negative (`-0.106` vs `-0.070`), raised `aim_orthogonal_share` (`0.785` vs `0.726`), stalled plateau descent (`-0.01206` vs `-0.01519` HO), and reduced step-6k energy capture (`0.4457` vs `0.4666`), especially on `time_mlp` (`0.2871 / 0.3599` vs `0.5848 / 0.8229`).
2. **`rank_fraction = 0.05` is falsified on `nanodit` (`+0.01482` HO / `+0.01289` LU for `+8.8%` speed).**
   - Moving all 145 tracked Linears to `r ≤ 64` (`49` at `r = 32`, `96` at `r = 64`) gained `+42.6 img/s` (`526.5` vs `483.9 img/s` at 220 W), but starved wide SwiGLU layers (`w_down` input dim `3072` gets `r = 64`, `2.1%` vs `r = 160`, `5.2%`) from step 1k onward (`+0.01092` HO already at 1k). Energy capture dropped to `0.4071` (`10.w_down 0.1741`, `22.w_down 0.1281`), global `participation_mean` fell `0.4964 → 0.4367`, and `ada_proj.1` SV1 rose to `49.3%`. `rank_fraction = 0.10` stays.
3. **`INIT_SCALE = 0.5` wins cleanly on shipped `usuitrack 0.3.1` (`-0.00096` HO / `-0.00047` LU, winning 6/6 HO and 5/6 LU checkpoints).**
   - Consistent with its earlier win on `polar_mtz` (`log/2026-12-14-init-half-norm.md`), starting non-zero Usui matrices at `0.5 · max_norm` leads across `t = 0.15–0.85` on both sets (peak `-0.0024` HO at `t = 0.55`, `-0.0021` LU at `t = 0.75`), lifts HO R² `0.63443 → 0.63475`, matches step-6k norm capture (`0.6690` vs `0.6682`), matches throughput (`484.0` vs `483.9 img/s`), and keeps `ada_proj.1` raw `sv1` lower (`2.789` vs `3.179`, with `51.1%` share because `ada_proj.1` `norm_ratio` sits at `0.6900` vs `0.8341`). Merged into `main` (`f6e13f8`), closing C2.
