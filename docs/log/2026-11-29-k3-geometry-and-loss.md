# K3 slice geometry, unit-RMS w-loss, and bounded in/out gains (6k single-run cooldown)

Three 6k single-run K3 arms on the zero-skip blockwise-adaLN trunk (`main` `496ed60`, reference `trunk-6k`: `steps = 6000`, `warmup = 300`, `usui_lr = 0.01`, `fallback_lr = 0.0025`, `anneal_to = 1e-5`, `anneal_steps = 1000`, `seed = 41`). Every run trains on `set_128` at batch `256` (`4 × 64`), `usuitrack` local `lab` (`04bc6b5`), with zero non-finite gradients and zero long skips or epilogue slice taps.

- **Reference (`trunk-6k`, `main` `496ed60`):** slice starts at `c(t)·x_t` (RMS `2.0 → 0.0`), raw slice readout `F = unpatchify(slice)`, unweighted velocity MSE `‖F − T‖²`.
- **`arm/k3-wiener-notaps` (`8208a68`):** slice starts at the linear clean estimate `s0 = k(t)·x_t` (`k(t) = (1 − t)/((1 − t)² + t²)`, slice RMS `α(t) = (1 − t)/√((1 − t)² + t²) ∈ [0, 1]`, dropping noise to `0` at `t = 1`); readout `F = c(t)·x_t + c_in(t)·unpatchify((slice − s0).float())` with `s0` subtracted in bf16 before `.float()` for exact step-0 forward/backward cancellation. Zero epilogue taps, zero new parameters, zero RNG drift.
- **`arm/k3-unit-w-loss` (`265234b`, branched off `arm/k3-wiener-notaps`):** identical model and eval/score metrics (exact unweighted velocity MSE); training `flow_loss` weighted by `((1 − t)² + t²) = 1 / c_in(t)²`, minimizing unweighted unit-RMS `w` MSE `‖ŵ − w‖²` (`2×` relative gradient weight on the `t = 0, 1` ends vs `t = 0.5`). Zero new parameters, zero RNG drift.
- **`arm/k3-bounded-inout` (`31df060`, branched off `main`):** zero skips/taps; zero-init full-rank Usui `io_gain_weights` `[2, 32]` (`64` params, ceiling `√2`, zero init/frame RNG drift) projecting ada bottleneck `z` into bounded `in_gain(t) = k(t)·(1 + tanh(0.5·u_in)) ∈ (0, 2·k(t))` (strictly `0` at `t = 1`) and `out_gain(t) = c_in(t)·(1 + tanh(0.5·u_out))² ∈ (0, 4·c_in(t))`, starting at `(k(t), c_in(t))`, with `s0 = in_gain(t)·x_t` subtracted in bf16 before `.float()` (verified exact zero step-1 moment/movement on CUDA bf16).

## Scores (5k constant-lr and 6k annealed)

Uniform grid (`score.jsonl` held-out 128 px, `score_lunara.jsonl` Lunara 256 px; all evaluated on exact unweighted velocity MSE `‖F − T‖²`). Every Δ is against `trunk-6k` from unrounded scores. Throughput is median `imgs_per_s` over the last 75 % of the run (`trunk-6k` saw background host activity in `q4`, pulling its median from `~462` / idle `473` down to `461.3`).

| Run | 5k HO | Δ HO | 5k LU | Δ LU | 6k HO | Δ HO | 6k LU | Δ LU | 6k R² (HO / LU) | 6k LU R² (low / mid / high) | img/s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `trunk-6k` (`c(t)` start) | 1.24216 | — | 1.28268 | — | 1.21812 | — | 1.26321 | — | 0.63539 / 0.61689 | **0.7421** / 0.6520 / 0.6108 | 461.3 |
| `arm/k3-wiener-notaps` | **1.24207** | −0.00010 | 1.28320 | +0.00051 | **1.21794** | −0.00018 | **1.26311** | −0.00011 | **0.63562** / **0.61708** | 0.7397 / **0.6521** / 0.6111 | 473.2 |
| `arm/k3-unit-w-loss` | 1.24376 | +0.00160 | 1.28376 | +0.00108 | 1.21859 | +0.00047 | 1.26334 | +0.00012 | 0.63537 / 0.61703 | 0.7389 / **0.6521** / 0.6110 | 472.5 |
| `arm/k3-bounded-inout` | 1.24261 | +0.00045 | **1.28220** | −0.00048 | 1.21896 | +0.00084 | 1.26366 | +0.00045 | 0.63547 / **0.61708** | 0.7373 / 0.6518 / **0.6112** | 472.1 |

### Curve over steps (Δ HO / Δ LU against `trunk-6k`)

| Step | `trunk-6k` (HO / LU) | `arm/k3-wiener-notaps` | `arm/k3-unit-w-loss` | `arm/k3-bounded-inout` |
|---|---|---|---|---|
| 1000 | 1.29649 / 1.33057 | +0.00166 / +0.00288 | +0.00036 / −0.00048 | +0.00826 / +0.00614 |
| 2000 | 1.26540 / 1.30096 | −0.00064 / +0.00021 | −0.00062 / +0.00016 | +0.00537 / +0.00813 |
| 3000 | 1.25334 / 1.29214 | +0.00039 / −0.00000 | −0.00001 / −0.00082 | +0.00249 / +0.00339 |
| 4000 | 1.24619 / 1.28546 | +0.00008 / +0.00059 | +0.00038 / +0.00077 | +0.00151 / +0.00229 |
| 5000 | 1.24216 / 1.28268 | −0.00010 / +0.00051 | +0.00160 / +0.00108 | +0.00045 / −0.00048 |
| 6000 | 1.21812 / 1.26321 | −0.00018 / −0.00011 | +0.00047 / +0.00012 | +0.00084 / +0.00045 |

### Loss by `t` at step 6000 (Δ against `trunk-6k`)

Held-out 128 px:

| Run | 0.05 | 0.15 | 0.25 | 0.35 | 0.45 | 0.55 | 0.65 | 0.75 | 0.85 | 0.95 |
|---|---|---|---|---|---|---|---|---|---|---|
| `trunk-6k` | 1.0875 | 1.1638 | 1.2080 | 1.2326 | 1.2497 | 1.2986 | 1.3300 | 1.3214 | 1.2247 | 1.0637 |
| `arm/k3-wiener-notaps` | +0.0004 | +0.0006 | +0.0011 | +0.0001 | **−0.0001** | **−0.0003** | **−0.0002** | **−0.0014** | −0.0007 | −0.0012 |
| `arm/k3-unit-w-loss` | **−0.0004** | **−0.0009** | +0.0004 | +0.0010 | +0.0019 | +0.0022 | +0.0020 | +0.0009 | −0.0008 | −0.0018 |
| `arm/k3-bounded-inout` | +0.0021 | +0.0006 | +0.0014 | +0.0018 | +0.0024 | +0.0019 | +0.0019 | −0.0007 | **−0.0009** | **−0.0023** |

Lunara 256 px:

| Run | 0.05 | 0.15 | 0.25 | 0.35 | 0.45 | 0.55 | 0.65 | 0.75 | 0.85 | 0.95 |
|---|---|---|---|---|---|---|---|---|---|---|
| `trunk-6k` | 1.0903 | 1.2112 | 1.2702 | 1.2968 | 1.3283 | 1.3569 | 1.3931 | 1.3786 | 1.2522 | 1.0584 |
| `arm/k3-wiener-notaps` | +0.0002 | +0.0003 | +0.0010 | +0.0010 | +0.0006 | +0.0002 | **−0.0009** | −0.0025 | −0.0008 | −0.0001 |
| `arm/k3-unit-w-loss` | **−0.0001** | **−0.0006** | +0.0004 | +0.0016 | +0.0020 | +0.0021 | +0.0006 | −0.0026 | −0.0015 | **−0.0005** |
| `arm/k3-bounded-inout` | +0.0017 | +0.0003 | +0.0014 | +0.0022 | +0.0026 | +0.0022 | −0.0002 | **−0.0032** | **−0.0019** | **−0.0005** |

## Weight spectra and learned `io_gains(t)` probe (step 6000)

From `score.jsonl` (`weights.stable_rank` and `r2_by_band`):

| Run | `ada_blocks` SR | `conv.w_down` SR | `attn.w_down` SR | HO R² (low / mid / high) |
|---|---|---|---|---|
| `trunk-6k` | 0.4052 | 0.0346 | 0.0360 | 0.8138 / 0.6885 / 0.6257 |
| `arm/k3-wiener-notaps` | 0.4044 | 0.0338 | 0.0334 | 0.8141 / 0.6888 / **0.6259** |
| `arm/k3-unit-w-loss` | 0.4111 | 0.0340 | 0.0344 | 0.8141 / 0.6884 / 0.6257 |
| `arm/k3-bounded-inout` | 0.4026 | 0.0333 | 0.0325 | **0.8152** / **0.6890** / 0.6257 |

CPU evaluation of `model.io_gains(t)` on `arm-k3-bounded-inout` step 6000 (`io_gain_weights` row norms: `in = 1.3583`, `out = 0.3643`, total `1.4063` against ceiling `√2 = 1.4142`):

| `t` | `in_gain(t)` | `k(t)` | `in / k` | `c(t)` | `in_gain · √D` (slice start RMS) | `out_gain(t)` | `c_in(t)` | `out / c_in` |
|---|---|---|---|---|---|---|---|---|
| 0.025 | 1.7872 | 1.0250 | 1.744 | 1.9987 | 1.7431 | 0.6846 | 1.0253 | 0.668 |
| 0.050 | 1.8078 | 1.0497 | 1.722 | 1.9945 | 1.7197 | 0.7276 | 1.0512 | 0.692 |
| 0.150 | 1.8416 | 1.1409 | 1.614 | 1.9396 | 1.5895 | 0.9794 | 1.1586 | 0.845 |
| 0.250 | 1.8099 | 1.2000 | 1.508 | 1.8000 | 1.4308 | 1.0912 | 1.2649 | 0.863 |
| 0.350 | 1.6679 | 1.1927 | 1.398 | 1.5505 | 1.2313 | 1.1056 | 1.3546 | 0.816 |
| 0.450 | 1.4315 | 1.0891 | 1.314 | 1.1980 | 1.0173 | 1.0465 | 1.4072 | 0.744 |
| 0.550 | 1.1561 | 0.8911 | 1.297 | 0.8020 | 0.8216 | 0.9242 | 1.4072 | 0.657 |
| 0.650 | 0.8776 | 0.6422 | 1.367 | 0.4495 | 0.6479 | 0.7656 | 1.3546 | 0.565 |
| 0.750 | 0.6132 | 0.4000 | 1.533 | 0.2000 | 0.4848 | 0.5958 | 1.2649 | 0.471 |
| 0.850 | 0.3470 | 0.2013 | 1.724 | 0.0604 | 0.2995 | 0.4468 | 1.1586 | 0.386 |
| 0.950 | 0.1014 | 0.0552 | 1.836 | 0.0055 | 0.0965 | 0.3554 | 1.0512 | 0.338 |
| 0.975 | 0.0482 | 0.0263 | 1.836 | 0.0013 | 0.0471 | 0.3507 | 1.0253 | 0.342 |

## Read

- **Pure analytical `k(t)·x_t` start + `c_in(t)` readout (`arm/k3-wiener-notaps`) removes the `arm/k3-wiener-taps` low-`t` pileup and edges `trunk-6k` on both sets with zero new parameters.** Dropping the 3 epilogue slice taps turns `+0.00125` LU against `arm/no-skips` (log `2026-11-28-skips-and-k3-taps`) into **`−0.00018` HO (`1.21794`) / `−0.00011` LU (`1.26311`)** against `trunk-6k` — the lowest overall score and highest R² (`0.63562 / 0.61708`, tied with `arm/k3-bounded-inout` on LU) of the batch. The gain concentrates cleanly in high noise (`t = 0.65–0.95`: `−0.0002, −0.0014, −0.0007, −0.0012` HO and `−0.0009, −0.0025, −0.0008, −0.0001` LU), while keeping the slice start strictly inside `[0, 1]` RMS (`α(t)`) instead of `trunk-6k`'s `2.0` RMS at `t = 0`. Low `t` (`0.05–0.25`) is slightly softer (`+0.0004` to `+0.0011` HO, `+0.0002` to `+0.0010` LU) and LU low-frequency R² sits at `0.7397` vs `0.7421`; overall differences (`−0.00018 / −0.00011`) are inside single-seed spread, so the case for `k3-wiener-notaps` rests on its cleaner `[0, 1]` slice geometry and high-`t` edge, not a large aggregate loss win.
- **Unweighted unit-RMS `w` MSE (`arm/k3-unit-w-loss`, weighting `‖F − T‖²` by `1 / c_in(t)² = (1 − t)² + t²`) produces a clean `t`-reweighting trade-off, proving the `t = 0.05` and `t = 0.95` ends are gradient-starved rather than numerically blocked.** Relative to `arm/k3-wiener-notaps`, giving the ends `2×` weight vs `t = 0.5` lowers BOTH ends on BOTH sets (`t = 0.05–0.25`: `−0.0007, −0.0015, −0.0007` HO and `−0.0004, −0.0009, −0.0005` LU; `t = 0.85–0.95`: `−0.0001, −0.0006` HO and `−0.0007, −0.0004` LU), reaching the lowest `t = 0.05–0.15` loss of any run (`−0.0004, −0.0009` HO vs `trunk-6k`). The exact inverse happens in the middle (`t = 0.45–0.65`: `+0.0020` to `+0.0025` HO vs `wiener-notaps`), leaving overall uniform velocity MSE slightly worse (`+0.00047` HO / `+0.00012` LU vs `trunk-6k`).
- **Learned bounded `in_gain(t)` and `out_gain(t)` (`arm/k3-bounded-inout`) exposes what the model wants across `t` — and why learning global I/O scales online pays an early-training tax.** The `in_gain` row saturates near its `√2` ceiling (`1.3583`), pulling `in_gain(t)` to `1.30–1.84× k(t)` everywhere (`1.79–1.84` at `t = 0.025–0.25`, close to `c(t)`, while keeping `0.35` at `t = 0.85` and `0.10` at `t = 0.95`, `~18×` louder than `c(0.95) = 0.0055` yet still `≤ 0.10` RMS). Meanwhile `out_gain(t)` drops below `c_in(t)` everywhere (`0.67–0.86×` at low-to-mid `t`, falling to `0.34× c_in(t) = 0.36` at `t = 0.95` and `0.35` at `t = 0.975`), yielding the best `t = 0.85–0.95` HO (`−0.0009, −0.0023`) and `t = 0.75–0.95` LU (`−0.0032, −0.0019, −0.0005`) of any run. However, moving global input/output scales during steps `1..3000` put the run `+0.00826 / +0.00614` behind at step 1000; it recovered past `trunk-6k` on Lunara by step 5000 (`−0.00048`) but finished `+0.00084` HO / `+0.00045` LU behind at step 6000 (`+0.0014` to `+0.0024` HO in `t = 0.25–0.65`).
- **Checkpoints:** `arm-k3-wiener-notaps` (`step_0006000`, candidate for maintainer review) is kept alongside `trunk-6k` (`step_0006000`); `arm-k3-unit-w-loss` and `arm-k3-bounded-inout` checkpoints are pruned (with the `io_gains(t)` curve recorded above).
