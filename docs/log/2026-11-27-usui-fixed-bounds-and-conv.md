# a6 at 6000 steps (and 1500-step anneals): UsuiTrack `step_rule="fixed"`, expected norm ceilings, zero-init modulation, and grouped 3×3 conv on full-rank Usui

Two code arms and a 4-point LR + anneal sweep against `a6-base-6k` (`main` at `d9aa9a0`, `usuitrack@92b23bc`, `step_rule="trust"`, `usui_lr = 0.002`, relative `norm_bounds = (None, 1.0)`, `ADALN_STD = 0.02` on scale rows, grouped 3×3 conv on unbounded `StochasticAdamW` at `fallback_lr = 0.0025`):

- **Arm A (`a6-fixed-bounds-6k`)**, `arm/usui-fixed-bounds` `cc0de12`, `pyproject.toml` pinned to `usuitrack@311635f` (`lab`), executed in `.venv` carrying `stacked-3d` `eb7209a` (identical on 2D matrices): every tracked 2D `Linear` weight grouped by `fan_out` (`param.shape[0]`) with `step_rule = "fixed"`, `frame_init = "random"`, absolute Frobenius ceiling `norm_bounds = (None, √fan_out)` (the exact expected Frobenius norm under `fan_in_normal`, `std = 1/√fan_in`, and under identity init). Neutral zero-init on both `ada.1.weight` (ceiling `√3072 = 55.43`, against `21.72` on `a6-base-6k`) and every block's `table` (`scale = 0, gate = 0`). `usui_lr = 0.0045` (matching `a6-base-6k`'s MLP Frobenius/spectral step at `rank_fraction = 0.1`: `0.002 × √(768/160) = 0.00438`). Grouped 3×3 conv stays on `StochasticAdamW` fallback at `0.0025`.
- **Arm B (`a6-fixed-conv-usui-6k`)**, `arm/usui-fixed-conv` `ca9ee95`, `usuitrack` branch `stacked-3d` `eb7209a` (off `lab` `311635f`, local unpushed branch): on Arm A, replaces `nn.Conv2d` with a contiguous 3D parameter `conv_weight` of shape `[width // CONV_GROUP, CONV_GROUP, CONV_GROUP * 9]` (`[6, 128, 1152]`), zero-copy reshaped to `[768, 128, 3, 3]` in `F.conv2d(..., padding=1, groups=6)` and initialized with `std = 1/√1152`. Routed to `UsuiTrack` with `step_rule = "fixed"`, full space (`r = 128` automatically at `rank_fraction = 0.1`), and per-group ceiling `norm_bounds = (None, √128)` (`11.31`). `Molegrad` leaves full-space non-Linear stacks on `UsuiTrack`'s autograd path (`usuitrack/grad_capture = 1.0`). Same `usui_lr = 0.0045`.
- **LR sweep on Arm B** (`ca9ee95`, config-only): `a6-fixed-conv-usui-lr6e3-6k` (`usui_lr = 0.006`), `a6-fixed-conv-usui-lr9e3-6k` (`0.009`), `a6-fixed-conv-usui-lr14e3-6k` (`0.014`), all seed 41, `fallback_lr = 0.0025`, `warmup = 376`.
- **1500-step cosine anneals** (`ca9ee95`, config-only): `a6-fixed-conv-usui{,-lr6e3,-lr9e3,-lr14e3}-anneal1500` from each 6000-step checkpoint to step 7500 (`anneal_to = 1e-5`, `warmup = 0`, `seed = 42`, both Usui and fallback decayed by `anneal_to / usui_lr`).

**Confounds to keep in mind:**
- Moving from `trust` (`0.002`) to `fixed` (`0.0045`) at `rank_fraction = 0.1` shifts per-role step scale against `a6-base-6k` because `trust` fixed Frobenius step while `fixed` fixes spectral step: MLP `w_gate`/`w_up`/`w_down` are `1.03×`, `conv_in` `0.92×`, `qkv` `0.80×`, `out`/`gate`/`cross_kv` `0.65×`, `patch_embed` `2.25×`, and `ada.1` `2.62×` (from zero, ceiling `2.55×` higher).
- Arm B drops `nn.Conv2d.__init__`'s default `kaiming_uniform_` draw before `fan_in_normal`, shifting the init RNG stream relative to Arm A (`Stream` uses its own seed, so data order is identical).

All scores are the uniform loss of SPEC §8 from `score.jsonl` and `score_lunara.jsonl` in each run directory; Δ is computed from unrounded values (negative = ahead). Throughput, `relative_step`, and `grad_moment_cosine` are medians over `step >= 500` in `train.jsonl`.

## Constant-LR runs at 6000 steps

| Run | `usui_lr` | Held-out 6k | Δ base | Lunara 6k | Δ base | R² (HO / LU) | img/s | `rel_step` | `grad_mom_cos` | `ada.1` norm | conv grp norm | conv `stable_rank` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `a6-base-6k` (trust, AdamW conv) | `0.0020` | 1.2467 | | 1.2880 | | 0.6298 / 0.6123 | 469.6 | 0.00200 | −0.1114 | 21.72 | 59.34 | 0.1804 |
| `a6-fixed-bounds-6k` (Arm A) | `0.0045` | 1.2472 | +0.0005 | 1.2885 | +0.0005 | 0.6297 / 0.6121 | 467.7 | 0.00196 | −0.1152 | 31.50 | 59.31 | 0.1771 |
| `a6-fixed-conv-usui-6k` (Arm B) | `0.0045` | 1.2452 | −0.0015 | 1.2873 | −0.0007 | 0.6302 / 0.6123 | 464.5 | 0.00216 | −0.0924 | 31.59 | 11.31 | 0.3543 |
| `a6-fixed-conv-usui-lr6e3-6k` | `0.0060` | 1.2435 | −0.0032 | 1.2864 | −0.0016 | 0.6303 / 0.6122 | 464.3 | 0.00288 | −0.0883 | 41.08 | 11.31 | 0.3666 |
| `a6-fixed-conv-usui-lr9e3-6k` | `0.0090` | 1.2436 | −0.0031 | 1.2851 | −0.0028 | 0.6300 / 0.6124 | 464.5 | 0.00431 | −0.0855 | 55.43 | 11.31 | 0.4008 |
| `a6-fixed-conv-usui-lr14e3-6k` | `0.0140` | 1.2491 | +0.0024 | 1.2888 | +0.0009 | 0.6281 / 0.6117 | 464.0 | 0.00669 | −0.0933 | 55.43 | 11.31 | 0.4505 |

Zero non-finite gradients across all 6000 steps in every run. `conv grp norm` is the mean Frobenius norm per `[128, 1152]` group slice at step 6000 (init `√128 = 11.31`); `conv stable_rank` is `‖W_g‖²_F / σ²_max / 128` averaged over all 108 groups (from `score.jsonl` `weights.stable_rank["conv.conv_weight"]` on Arm B runs; `ada.1` norm, `conv grp norm`, and `a6-base-6k`/Arm A `conv stable_rank` were read in fp32 directly from step-6000 `model.safetensors` before pruning Arm A/B checkpoints, with `a6-base-6k` kept on disk).

## Score by step (constant LR, Δ against `a6-base-6k`)

| Run | Set | 1000 | 2000 | 3000 | 4000 | 5000 | 6000 |
|---|---|---|---|---|---|---|---|
| `a6-base-6k` | held-out | 1.3218 | 1.2878 | 1.2716 | 1.2608 | 1.2524 | 1.2467 |
| `a6-base-6k` | Lunara | 1.3529 | 1.3233 | 1.3099 | 1.3005 | 1.2928 | 1.2880 |
| Arm A (`4.5e-3`, AdamW conv) | held-out | +0.0016 | +0.0015 | +0.0012 | +0.0011 | +0.0004 | +0.0005 |
| Arm A (`4.5e-3`, AdamW conv) | Lunara | +0.0011 | +0.0006 | +0.0001 | +0.0009 | +0.0002 | +0.0005 |
| Arm B (`4.5e-3`, Usui conv) | held-out | +0.0026 | +0.0008 | −0.0009 | −0.0005 | −0.0010 | −0.0015 |
| Arm B (`4.5e-3`, Usui conv) | Lunara | +0.0032 | +0.0002 | −0.0021 | −0.0019 | +0.0002 | −0.0007 |
| Arm B minus Arm A (pure conv) | held-out | +0.0010 | −0.0007 | −0.0022 | −0.0016 | −0.0014 | −0.0020 |
| Arm B minus Arm A (pure conv) | Lunara | +0.0022 | −0.0004 | −0.0022 | −0.0028 | +0.0001 | −0.0012 |
| Arm B `lr = 6.0e-3` | held-out | −0.0042 | −0.0055 | −0.0053 | −0.0044 | −0.0038 | −0.0032 |
| Arm B `lr = 6.0e-3` | Lunara | −0.0031 | −0.0053 | −0.0064 | −0.0048 | −0.0013 | −0.0016 |
| Arm B `lr = 9.0e-3` | held-out | −0.0123 | −0.0103 | −0.0082 | −0.0061 | −0.0048 | −0.0031 |
| Arm B `lr = 9.0e-3` | Lunara | −0.0097 | −0.0092 | −0.0072 | −0.0065 | −0.0033 | −0.0028 |
| Arm B `lr = 14e-3` | held-out | −0.0176 | −0.0124 | −0.0075 | −0.0052 | −0.0015 | +0.0024 |
| Arm B `lr = 14e-3` | Lunara | −0.0143 | −0.0123 | −0.0077 | −0.0066 | −0.0028 | +0.0009 |

## By `t` at step 6000 (constant LR, Δ against `a6-base-6k` and Arm B minus Arm A)

| Comparison | Set | 0–0.1 | 0.1–0.2 | 0.2–0.3 | 0.3–0.4 | 0.4–0.5 | 0.5–0.6 | 0.6–0.7 | 0.7–0.8 | 0.8–0.9 | 0.9–1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `a6-base-6k` | held-out | 1.1010 | 1.1931 | 1.2536 | 1.2843 | 1.3010 | 1.3393 | 1.3576 | 1.3367 | 1.2313 | 1.0687 |
| `a6-base-6k` | Lunara | 1.0999 | 1.2351 | 1.3116 | 1.3469 | 1.3762 | 1.3953 | 1.4158 | 1.3866 | 1.2550 | 1.0626 |
| Arm A − base | held-out | +0.0014 | +0.0008 | +0.0006 | +0.0005 | −0.0001 | +0.0002 | +0.0004 | +0.0012 | +0.0008 | −0.0001 |
| Arm A − base | Lunara | +0.0008 | +0.0008 | +0.0007 | +0.0001 | −0.0001 | −0.0002 | +0.0007 | +0.0007 | +0.0009 | +0.0009 |
| Arm B − base | held-out | −0.0022 | −0.0001 | −0.0011 | −0.0018 | −0.0026 | −0.0020 | −0.0017 | +0.0003 | −0.0003 | −0.0030 |
| Arm B − base | Lunara | −0.0017 | −0.0005 | −0.0013 | −0.0024 | −0.0019 | −0.0011 | +0.0012 | +0.0013 | +0.0006 | −0.0009 |
| Arm B − Arm A | held-out | −0.0036 | −0.0008 | −0.0017 | −0.0023 | −0.0025 | −0.0021 | −0.0021 | −0.0009 | −0.0011 | −0.0028 |
| Arm B − Arm A | Lunara | −0.0024 | −0.0013 | −0.0020 | −0.0024 | −0.0018 | −0.0010 | +0.0006 | +0.0007 | −0.0003 | −0.0018 |
| `6.0e-3` − base | held-out | −0.0023 | −0.0023 | −0.0056 | −0.0073 | −0.0082 | −0.0052 | −0.0018 | +0.0019 | +0.0014 | −0.0024 |
| `6.0e-3` − base | Lunara | −0.0017 | −0.0024 | −0.0053 | −0.0073 | −0.0061 | −0.0031 | +0.0029 | +0.0060 | +0.0024 | −0.0011 |

## 1500-step cosine anneals (step 6000 → 7500, `→ 1e-5`, seed 42)

| Run | `usui_lr` | HO 6000 | HO 6500 | HO 7000 | HO 7500 | HO drop | Δ vs `4.5e-3` | LU 6000 | LU 7500 | LU drop | Δ vs `4.5e-3` | R² 7500 (HO / LU) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `anneal1500` | `0.0045` | 1.2452 | 1.2400 | 1.2324 | 1.2294 | −0.0158 | | 1.2873 | 1.2739 | −0.0134 | | 0.6341 / 0.6155 |
| `lr6e3-anneal1500` | `0.0060` | 1.2435 | 1.2378 | 1.2288 | 1.2254 | −0.0181 | −0.0040 | 1.2864 | 1.2710 | −0.0154 | −0.0028 | 0.6348 / 0.6158 |
| `lr9e3-anneal1500` | `0.0090` | 1.2436 | 1.2372 | 1.2261 | 1.2213 | −0.0223 | −0.0081 | 1.2851 | 1.2683 | −0.0168 | −0.0056 | 0.6353 / 0.6158 |
| `lr14e3-anneal1500` | `0.0140` | 1.2491 | 1.2415 | 1.2259 | 1.2193 | −0.0298 | −0.0101 | 1.2888 | 1.2647 | −0.0241 | −0.0091 | 0.6355 / 0.6169 |

### Annealed by `t` at step 7500 (Δ against `4.5e-3` anneal)

| Run | Set | 0–0.1 | 0.1–0.2 | 0.2–0.3 | 0.3–0.4 | 0.4–0.5 | 0.5–0.6 | 0.6–0.7 | 0.7–0.8 | 0.8–0.9 | 0.9–1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `4.5e-3` | held-out | 1.0959 | 1.1793 | 1.2317 | 1.2579 | 1.2720 | 1.3128 | 1.3353 | 1.3210 | 1.2240 | 1.0632 |
| `6.0e-3` | held-out | −0.0012 | −0.0038 | −0.0071 | −0.0084 | −0.0083 | −0.0058 | −0.0032 | −0.0014 | −0.0001 | −0.0009 |
| `9.0e-3` | held-out | −0.0039 | −0.0080 | −0.0145 | −0.0169 | −0.0165 | −0.0122 | −0.0070 | −0.0026 | −0.0001 | +0.0004 |
| `14e-3` | held-out | −0.0038 | −0.0107 | −0.0193 | −0.0229 | −0.0215 | −0.0156 | −0.0076 | −0.0021 | +0.0010 | +0.0007 |
| `4.5e-3` | Lunara | 1.0962 | 1.2247 | 1.2927 | 1.3221 | 1.3503 | 1.3712 | 1.3980 | 1.3768 | 1.2518 | 1.0596 |
| `6.0e-3` | Lunara | −0.0007 | −0.0034 | −0.0063 | −0.0075 | −0.0069 | −0.0049 | −0.0018 | +0.0016 | +0.0014 | −0.0001 |
| `9.0e-3` | Lunara | −0.0025 | −0.0068 | −0.0131 | −0.0157 | −0.0144 | −0.0098 | −0.0027 | +0.0041 | +0.0036 | +0.0012 |
| `14e-3` | Lunara | −0.0024 | −0.0089 | −0.0172 | −0.0212 | −0.0198 | −0.0140 | −0.0066 | −0.0009 | −0.0001 | −0.0006 |

### Annealed `R²` by spatial-frequency band at step 7500 (`>3 tok`, `1–3 tok`, `<1 tok`)

| Run | Held-out bands | Lunara bands |
|---|---|---|
| `4.5e-3` | 0.8145 / 0.6877 / 0.6243 | 0.7399 / 0.6513 / 0.6094 |
| `6.0e-3` | 0.8153 / 0.6885 / 0.6250 | 0.7360 / 0.6512 / 0.6098 |
| `9.0e-3` | 0.8150 / 0.6890 / 0.6256 | 0.7341 / 0.6509 / 0.6099 |
| `14e-3` | 0.8141 / 0.6891 / 0.6258 | 0.7391 / 0.6520 / 0.6109 |

## Read

- **Arm A (`step_rule="fixed"` + `√fan_out` ceilings + neutral zero-init `ada.1` / tables) is level with `a6-base-6k` at equal MLP step (`usui_lr = 0.0045`):** trails by `+0.0016 / +0.0011` at step 1000 (neutral zero-init `ada.1` and `0.65–0.80×` smaller step on `out`/`qkv`/`gate`) and closes to `+0.0005 / +0.0005` by step 6000 at identical speed (`467.7` vs `469.6` img/s). Zero-init `ada.1` grows naturally to `31.50` (`0.57×` of its `55.43` ceiling, vs pinned at `21.72` on `a6-base-6k`) with rising normalized stable rank (`0.026` at step 1000 → `0.042` at step 6000 in `score.jsonl`).
- **Moving grouped 3×3 conv onto full-rank Usui (Arm B vs Arm A at equal `usui_lr = 0.0045`) wins cleanly by `−0.0020` held-out and `−0.0012` Lunara at 6000** (`−0.0015 / −0.0007` against `a6-base-6k`), ahead in all 10/10 `t` bins on held-out and 8/10 on Lunara, at only `−0.7%` throughput vs Arm A (`−1.1%` vs `a6-base-6k`, `464.5` img/s).
- **Mechanism on the conv kernel:** behind `F.rms_norm(read, (width,))`, unbounded `StochasticAdamW` (`weight_decay = 0`) grows `conv.weight` **5.25×** its init norm (`59.34` per group vs `11.31` init on `a6-base-6k`; `59.31` on Arm A) and collapses its normalized stable rank to `0.180` / `0.177`. Full-rank Usui holds all 108 `[128, 1152]` group slices at `11.31` (`√128`) and **doubles to 2.5×** conv's normalized stable rank (`0.354` at `4.5e-3` up to `0.451` at `14e-3`), with stable rank turning upward mid-run (`0.341` at step 4000 → `0.354` at step 6000 in `score.jsonl` on `4.5e-3`). Ring-0 share stays near uniform (`0.126` at `4.5e-3`, `0.113` at `14e-3`, vs `0.148` on `a6-base-6k`; `scripts/probe_conv_taps.py`, saved as `probe_conv_taps_6000.txt` in run directories).
- **Constant-LR ranking inverts after cooldown (PLAN C2 / C4):** at step 6000 constant LR, `usui_lr = 0.014` reads `+0.0056` worse than `0.006` (`1.2491` vs `1.2435`) and `+0.0024` worse than `a6-base-6k`, because a larger constant step sits on a higher steady-state noise floor. After a 1500-step cosine anneal to `1e-5`, `0.014` drops `−0.0298` held-out / `−0.0241` Lunara and beats every lower LR: **`1.2193` held-out (`−0.0101` vs `4.5e-3`, `−0.0061` vs `6.0e-3`, `−0.0020` vs `9.0e-3`)** and **`1.2647` Lunara (`−0.0091` vs `4.5e-3`, `−0.0063` vs `6.0e-3`, `−0.0036` vs `9.0e-3`, all 10/10 `t` bins ahead of `4.5e-3`, Lunara R² `0.6169`)**.
- **Diminishing returns & operating range for `step_rule="fixed"`:** on annealed held-out loss, `4.5 → 6.0e-3` gains `−0.0040`, `6.0 → 9.0e-3` gains `−0.0041`, and `9.0 → 14e-3` slows to `−0.0020` (with held-out `t 0.8–1.0` ticking `+0.0007` to `+0.0010` vs `4.5e-3`, and `grad_moment_cosine` turning back more negative from `−0.0855` to `−0.0933`), while Lunara 256 px still gains `−0.0036` and fixes `9.0e-3`'s high-`t` Lunara dip. `usui_lr = 0.009` to `0.012` sits in the high-return, well-damped sweet spot for a 6k–1ep budget.
