# Lagged hold-gate aim (`U_H @ P(S_{t-1})`), 4-model aim ladder, and plateau oscillation probe (PLAN C2)

*Measured* (2026-12-14). Tests whether a neutral hold gate on negative-correlation planes (`-1` raw vs `0` hold vs `+1` polar) can fix `nanodit`'s `usuitrack 0.3.0` anti-tracking regression without locking onto quadratic walls on `belief_train`, `olmicro-275m`, and `genome_train`.

`arm-v3-hold-gate` (`4pcf2yu9`, branch `arm/v3-hold-gate` `7b7a826`): identical to `trunk-v3-lr0025-b98` and `arm-v3-maxnorm-polar-mtz` (d768 × 24, 128 px, batch 256, `steps = 6000`, `warmup = 300`, `anneal_steps = 1000`, uniform `max_norm = √fan_out`, `usui_lr = 0.0025`, `beta = 0.98`, `fallback_lr = 0.0025`, `rank_fraction = 0.1`, full-norm init, `seed = 41`), replacing `frame.follow` with `_follow_gated` (`U_H ← newton_schulz(H) @ P(S_{t-1})`, where `S` is a frame-rotated symmetric EMA `beta_s = beta` of `sym((M_{t-1}/‖M‖)^T (Z_t/‖Z‖))` and `P(S_{t-1})` projects onto `λ > 0`, `tau = 0`).

Run directory: `/mnt/mars/ai/tiny-dit/runs/arm-v3-hold-gate` (checkpoints pruned after scoring and probing). Upstream `../usuitrack` probe logs: `/home/djg/Projects/usuitrack/outputs/`.

## 1. Matched `nanodit` 6k ladder (`0.0025 / 0.98`, uniform `max_norm`, full-norm init)

| run (wandb) | aim on `S < 0` | HO 5k | **HO 6k (`Δ vs raw`)** | HO R² (`low / mid / high`) | LU 5k | **LU 6k (`Δ vs raw`)** | LU R² (`low / mid / high`) | img/s |
|---|---|---:|---:|---|---:|---:|---|---:|
| `trunk-v3-lr0025-b98` (`rn4sh289`) | raw `G^T M` (`-1`) | 1.24805 | 1.22979 (`+0.00000`) | `0.63337` (`0.8123 / 0.6864 / 0.6237`) | 1.28778 | 1.27274 (`+0.00000`) | `0.61534` (`0.7389 / 0.6509 / 0.6093`) | 482.2 |
| **`arm-v3-hold-gate`** (`4pcf2yu9`) | **hold `U_H @ P(S_{t-1})` (`0`)** | **1.24376** | **1.22558 (`-0.00421`)** | `0.63429` (`0.8131 / 0.6874 / 0.6246`) | **1.28360** | **1.26891 (`-0.00384`)** | `0.61612` (`0.7399 / 0.6517 / 0.6100`) | 448.0 |
| `arm-v3-maxnorm-polar-mtz` (`x4rmt5dp`) | `A @ polar(M^T Z)` (`+1`) | 1.23969 | 1.22071 (`-0.00908`) | `0.63522` (`0.8145 / 0.6886 / 0.6255`) | 1.27875 | 1.26402 (`-0.00872`) | `0.61746` (`0.7422 / 0.6528 / 0.6114`) | 477.8 |

Throughput is last-75% median `imgs_per_s` from `train.jsonl` (`-7.1%` on `arm-v3-hold-gate` from `torch.linalg.eigh` on 145 tracked matrices per step). `nonfinite_grads = 0` on all runs.

### Held-out trajectory (1k–6k) and plateau tracker telemetry (steps 3k–5k mean)

| run | HO 1k | HO 2k | HO 3k | HO 4k | HO 5k | HO 6k | `norm_ratio` (1k–6k) | plateau `orth` | plateau `cos` | plateau `spd` | step-5k `cap` | `ada_proj.1` SV1 @6k |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| `trunk-v3-lr0025-b98` | 1.31469 | 1.27655 | 1.26263 | 1.25295 | 1.24805 | 1.22979 | `0.910, 0.939, 0.969, 0.996, 1.000, 1.000` | `0.973` | `-0.068` | `0.052` | — (`0.188` old-step) | `74.7%` |
| `arm-v3-hold-gate` | 1.31443 | 1.27540 | 1.26046 | 1.24999 | 1.24376 | 1.22558 | `0.912, 0.946, 0.980, 1.000, 1.000, 1.000` | `0.670` | `-0.069` | `0.025` | `0.6826` | `48.6%` (`47.9%` @5k) |
| `arm-v3-maxnorm-polar-mtz` | 1.31301 | 1.27188 | 1.25523 | 1.24571 | 1.23969 | 1.22071 | `0.913, 0.949, 0.984, 1.000, 1.000, 1.000` | `0.324` | `-0.057` | `0.048` | `0.8871` | `36.9%` |

- `arm-v3-hold-gate` HO `loss_by_t` `Δ vs raw` @6k (10 bins): `[+0.0020, -0.0044, -0.0074, -0.0085, -0.0084, -0.0066, -0.0047, -0.0031, -0.0006, -0.0008]`.
- `arm-v3-hold-gate` HO `loss_by_t` `Δ vs k3` @6k: `[+0.0059, +0.0077, +0.0123, +0.0143, +0.0135, +0.0108, +0.0067, +0.0039, +0.0014, +0.0001]`.
- `projected_grad_norm` @6k: `0.00165` on `arm-v3-hold-gate` (vs `0.00304` raw, `0.00152` polar).

## 2. Step-5000 / step-6000 exact capture & `G_in` vs `G_out` decomposition (`arm-v3-hold-gate`)

Measured on two independent full batches (`4 × 64`, seeds `999` and `1000`) with unwrapped bf16 model weights and saved checkpoint frames `Q` (`145` tracked matrices):

- **Step 5000 (plateau):** fleet mean capture **`0.6826`** (`min = 0.3169`, `max = 0.9358`; all body/refiner/`time_mlp` role means well above random `√(r/p)`, with only `patch_embed` at `0.462` vs random `0.500`), `ada_proj.1` SV1 energy `47.9%` (`sv1 = 3.379`).
- **Step 6000 (post-anneal):** fleet mean capture **`0.6757`** (`min = 0.3753`, `max = 0.9190`), `ada_proj.1` SV1 energy `48.6%` (`sv1 = 3.470`), while `cos(G1, G2)` on every block drops from `+0.24..+0.84` to `~0.00` (`attn.qkv` capture jumps `0.653 → 0.845`, `attn.out 0.652 → 0.798`, `time_mlp.0 0.457 → 0.737`, `time_mlp.2 0.800 → 0.919`).

Selected layers at step 5000 (`G = G_in + G_out` where `G_in = G Q Q^T`, `G_out = G (I - Q Q^T)`):

| layer | `cap` | `c12_in` | `c12_out` | `‖G‖` | `cos(M, Z)` | deterministic `cap` (weighted by `c12`) |
|---|---:|---:|---:|---:|---:|---:|
| `blocks.0.conv_in` | 0.702 | `+0.569` | `+0.511` | `0.00208` | `+0.185` | `0.72` |
| `blocks.10.out` | 0.552 | `+0.655` | `+0.638` | `0.0073`\* | `-0.157` | `0.56` |
| `blocks.10.w_down` | 0.619 | `+0.667` | `+0.119` | `0.0073`\* | `-0.096` | `0.88` |
| `blocks.22.qkv` | 0.759 | `+0.836` | `+0.711` | `0.01173` | `-0.171` | `0.78` |
| `blocks.22.out` | 0.838 | `+0.698` | `+0.309` | `0.00403` | `-0.106` | `0.92` |
| `blocks.22.w_down` | 0.592 | `+0.612` | `+0.094` | `0.00495` | `-0.074` | `0.88` |
| `time_mlp.0` | 0.470 | `+0.855` | `+0.915` | `0.00362` | `+0.182` | `0.46` |
| `time_mlp.2` | 0.793 | `+0.960` | `+0.933` | `0.00676` | `-0.095` | `0.80` |

(\* Role means: `attn.out 0.00725`, `conv.w_down 0.00730`.)

## 3. 300-step plateau lag-autocorrelation and cross-batch trapezoid-work probe

Resumed `arm-v3-hold-gate` from `step_0005000` at constant plateau lr (`0.0025`, `beta = 0.98`): 100 warmup steps to repopulate `S` (not serialized in `UsuiTrack.state_dict()`), followed by 200 measured steps. At every step `t`, an unwrapped copy computes `G(W_t; B_t)` on an independent 64-image probe batch `B_t` (independent of both training batches and `B_{t±k}`), measuring exact unbiased start work `W_start = -⟨G(W_t; B_t), ΔW_t⟩`, end work `W_end = -⟨G(W_{t+1}; B_{t+1}), ΔW_t⟩`, trapezoid work `W_trap = ½(W_start + W_end)`, and lag autocorrelation `C(k)` of `G_out` and `G_in` on fixed `Q_5100`:

| layer | `W_start` | `W_end` | `W_trap` ± SE | `t`-stat | `S > 0%` | `C_out(1)` | `C_out(5)` | `C_out(40..160)` | `C_in(1)` | `C_in(5)` | `C_in(40..160)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `blocks.0.conv_in` | `+1.389e-6` | `-1.769e-6` | `-1.90e-7 ± 1.73e-7` | `-1.10` | `18.0%` | `+0.137` | `-0.085` | `+0.0007` | `+0.201` | `-0.128` | `+0.0016` |
| `blocks.10.out` | `+6.953e-6` | `-7.741e-6` | `-3.94e-7 ± 3.33e-7` | `-1.19` | `23.4%` | `+0.254` | `-0.154` | `+0.0023` | `+0.274` | `-0.153` | `+0.0021` |
| `blocks.10.w_down` | `+2.826e-6` | `-2.734e-6` | `+4.58e-8 ± 1.20e-7` | `+0.38` | `30.0%` | `+0.035` | `-0.008` | `+0.0002` | `+0.266` | `-0.154` | `+0.0014` |
| `blocks.22.qkv` | `+7.921e-6` | `-7.761e-6` | `+8.01e-8 ± 5.17e-7` | `+0.15` | `21.9%` | `+0.306` | `-0.210` | `-0.0011` | `+0.407` | `-0.284` | `-0.0009` |
| `blocks.22.out` | `+4.327e-6` | `-2.965e-6` | **`+6.81e-7 ± 1.48e-7`** | **`+4.59`** | `31.2%` | `+0.097` | `-0.012` | `+0.0002` | `+0.287` | `-0.091` | `-0.0012` |
| `blocks.22.w_down` | `+3.247e-6` | `-1.627e-6` | **`+8.10e-7 ± 1.09e-7`** | **`+7.44`** | `31.9%` | `+0.028` | `+0.004` | `+0.0003` | `+0.257` | `-0.113` | `+0.0003` |
| `time_mlp.0` | `+1.355e-6` | `-1.878e-6` | `-2.61e-7 ± 3.00e-7` | `-0.87` | `15.6%` | `+0.244` | `-0.123` | `+0.0005` | `+0.234` | `-0.086` | `+0.0004` |
| `time_mlp.2` | `+2.511e-6` | `-2.884e-6` | `-1.87e-7 ± 4.12e-7` | `-0.45` | `14.1%` | `+0.312` | `-0.137` | `+0.0022` | `+0.373` | `-0.170` | `+0.0022` |

## 4. Complete 4-model aim ladder (`../usuitrack` scratch probes + `nanodit`)

| model (metric, lower is better) | raw `G^T M` (`-1`) | hold `U_H @ P(S_{t-1})` (`0`) | lagged polar `A @ polar(S_{t-1})` (`+1`) | same-batch `A @ polar(M^T Z)` (`+1`) |
|---|---:|---:|---:|---:|
| `belief_train` (gap @2.5k, `r=32`, `β=0.9`) | `0.0112` (`cap 0.30`) | **`0.0098`** (`-12.5%`, ties `r=64`, `cap 0.43–0.45`) | `0.0115` (`b6 0.465`) | `0.0128` (`+14%`, `cap 0.94`) |
| `olmicro-275m` (tgt / Δsrc @1k, `4e-4`, `β=0.95`) | **`2.2603 / +0.2213`** | `2.2656 / +0.2328` (`~0.001` off Pareto) | `2.2727 / +0.2356` (Pareto-dominated) | `2.2785 / +0.2674` |
| `genome_train` (nll @2.5k, `0.006`, `β=0.95`) | `3.7564` (`aos 0.975`) | **`3.7551`** (`-0.0013`, `aos 0.807`, `kv sr 0.207`) | `3.7620` (`+0.0056`, `aos 0.33–0.42`) | — |
| `nanodit` (HO / LU @6k, `0.0025`, `β=0.98`) | `1.22979 / 1.27274` | `1.22558 / 1.26891` (`-0.00421 / -0.00384`) | — (500-step `cap 0.914`) | **`1.22071 / 1.26402`** (`-0.00908 / -0.00872`) |

## 5. Pre-polar vs post-polar & zero-`eigh` isolation (`arm-v3-hold-prepolar` + `belief_train`)

Tested whether gating *before* `newton_schulz` (`U_H = polar(H @ P) @ P`) with a zero-`eigh` compiled sign projector (`P_+(S) = 0.5 * (I + sign(S))`, 5 Polar Express + 3 quadratic polish steps in `ieee_fp32`) improves over post-polar exact `eigh` (`U_H = polar(H) @ P`):

- **`arm-v3-hold-prepolar`** (`bts77o6c`, branch `arm/v3-hold-prepolar` `12d06a9`, `usui_lr = 0.0025`, `beta = 0.95`, uniform `max_norm`, full-norm init, `seed = 41`):
  - **HO 1k–6k:** `1.31790, 1.28376, 1.26595, 1.25543, 1.24800, 1.23330` (`R² @6k = 0.63287`, `3k→5k = -0.01794`, `5k→6k = -0.01470`).
  - **LU 1k–6k:** `1.34903, 1.31898, 1.30388, 1.29566, 1.28861, 1.27696` (`R² @6k = 0.61448`, `3k→5k = -0.01527`, `5k→6k = -0.01165`).
  - **Telemetry:** `med_ips = 466.2` (`+18.2 img/s` vs `eigh` `448.0`), `nonfinite_grads = 0`, plateau `orth = 0.780`, `cos = -0.107`, `spd = 0.025`, `mpr = 0.101`, `pgn @6k = 0.00196`, `norm_ratio (1k–6k) = [0.896, 0.909, 0.923, 0.937, 0.950, 0.955]` (never reached `1.0` because `beta = 0.95` at `lr = 0.0025` cuts `lr_eff = lr · √((1+β)/(1−β))` by `1.59×`, from `0.0249` to `0.0156`).
  - **Step-5000 exact probe (`145` matrices, saved `s_ema`):** fleet mean `cap = 0.5533` (`min 0.3114`, `max 0.8290`, `S > 0` mean `29.6%`), `ada_proj.1` SV1 energy **`32.1%`** (`stable_rank @6k = 0.0913`, healthier than `polar_b98` `0.0847`).
  - **Real `s_ema` spectrum audit (all 145 step-5000 matrices):** real `M^T Z` has a `~6000:1` eigenvalue dynamic range (`λ_min ≈ -0.24`, median negative `λ ≈ -0.00004` to `-0.00011`), causing `pos_projector` (5 PE + 3 polish) to leave `37.0%` of negative eigenvalues above `0.1` (`mean P = 0.1206`, `mean max P = 0.4076`, up to `89.6%` on `r=64`), which pre-polar `newton_schulz(H @ P)` amplifies back toward `1.0`.
- **Clean `belief_train` isolation at exact matched `lr / beta` (`0.00707 / 0.90`, `r=32`, 2.5k WSD, seed 1, zero `lr_eff` confound):**

| arm (`belief_train`) | `gap @1k` | `gap @2k` | **`gap @2.5k`** | `b6 / b12 / fc12` | `cap @1k → @2k → @2.5k` | `spd @1k` | time |
|---|---:|---:|---:|---|---|---:|---:|
| `raw (-1)` | 0.0327 | 0.0253 | `0.0112` | `0.361 / 0.863 / 0.939` | `0.297 → 0.309 → 0.362` | `0.061` | — |
| **`post-polar + eigh`** | 0.0293 | **0.0224** | **`0.0098`** | **`0.376 / 0.845 / 0.944`** | `0.433 → 0.428 → 0.447` | `0.028` | `271.0s` |
| `pre-polar + zero-eigh` | **0.0289** | 0.0245 | `0.0105` | `0.356 / 0.837 / 0.940` | `0.513 → 0.400 → 0.440` | `0.038` | **`244.5s`** |
| `pre-polar + exact eigh` | 0.0301 | 0.0238 | `0.0109` | `0.364 / 0.839 / 0.940` | `0.518 → 0.401 → 0.441` | `0.038` | `275s` |

## Read

1. **Neutral holding (`arm-v3-hold-gate`) stops ejection, wins 3 of 4 models over `raw`, and post-polar beats pre-polar by a wall-shielding mechanism.**
   - `arm-v3-hold-gate` landed in the middle of the `nanodit` ladder (`1.22558` HO / `1.26891` LU, recovering `46.4%` of HO and `44.0%` of LU loss between raw `1.22979` and `polar_mtz` `1.22071`, and `69.0%` of the `ada_proj.1` SV1 excess `74.7% → 48.6%` vs `36.9%`), with the fastest `3k → 5k` descent of all `beta = 0.98` arms (`-0.01670` HO / `-0.01451` LU).
   - **Why post-polar (`polar(H) @ P`) beats pre-polar (`polar(H @ P) @ P`) (`0.0098` vs `0.0109` on `belief_train` at exact `eigh`):** in `polar(H)`, closed bouncing wall columns still claim `v_wall` during orthogonalization, automatically projecting every open column *orthogonal* to `v_wall` into fresh directions before `@ P` zeroes the closed columns. Under pre-polar (`H @ P`), silencing closed columns lets open columns immediately rotate back into `v_wall` (`cap @1k` spikes `0.433 → 0.518`, `spd 0.028 → 0.038`), recreating a whack-a-mole wall trap.
   - **Why exact `eigh` beats polynomial `pos_projector`:** real `s_ema` spectra span `~6000:1`, so 5+3 NS steps leave `37%` of negative eigenvalues above `0.1`; meanwhile exact `torch.linalg.eigh` batched across `nanodit`'s 5 rank shapes costs only `4.62 ms/step` (`< 0.9%` of a step, vs `24.4 ms` when called 31 times per chunk).
2. **The 300-step probe proves the mode-local barrier empirically.**
   - On every layer where `hold_gate` under-captures (`blocks.0.conv_in`, `blocks.10.out`, `blocks.22.qkv`, `time_mlp.0`, `time_mlp.2`), the plateau dynamics match a **self-excited wall**: zero long-lag DC drift (`C(40..160) ≈ 0.000`), clean ~10-step oscillation (`C(1) = +0.14..+0.41`, `C(5) = -0.09..-0.28`), and zero net cross-batch trapezoid work (`W_start ≈ -W_end`, `W_trap` `|t| <= 1.19`). Conversely, on the two layers where `W_trap` is significantly positive (`blocks.22.out` `t = +4.59`, `blocks.22.w_down` `t = +7.44`), `hold_gate` already achieves `0.88–0.92` deterministic capture.
   - Because `nanodit`'s uncaptured `qkv` / `out` / `conv_in` / `time_mlp` modes have the same mode-local statistics (`DC = 0`, `W_trap = 0`, ~10-step oscillation) as self-excited walls on `olmicro-275m`, `belief_train`, and `genome_train`, **no mode-local sign law (including slow persistence or a cross-batch trapezoid work gate) can capture one while holding/repelling the other**.
3. **Implication for `usuitrack` vs `nanodit`:**
   - **Post-polar exact-`eigh` `hold_gate` (`U_H = polar(H) @ P(S_{t-1})`)** is the strongest single switch-free `usuitrack v0.3.1` candidate: it beats raw `G^T M` on 3 of 4 models (`belief_train -12.5%`, `genome_train -0.0013`, `nanodit -0.00421`), sits within `~0.001` of Pareto on `olmicro-275m`, avoids wall lock-in via post-polar wall shielding, and costs `< 1%` wall time once `eigh` is batched per rank shape.
   - Open on `nanodit`: testing post-polar `hold_gate` with `INIT_SCALE = 0.5` (which accelerates early arrival right where `hold_gate` spent steps `0–2k` warming up) and/or `beta = 0.95` at **matched `lr_eff`** (`usui_lr = 0.0040`).
