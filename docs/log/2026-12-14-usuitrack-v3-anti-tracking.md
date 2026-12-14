# `usuitrack` 0.3.0 regression isolation and `polar(M^T Z)` persistence-aim alignment (PLAN C2)

*Measured* (2026-12-13–14). All runs: d768 × 24 hybrid DiT (`main` `84e5c8a` with `SplitRMSNorm` and analytical Wiener `k(t)·x_t` start + `c_in(t)` readout), 128 px, batch 256 (`4 × 64`), `steps = 6000`, `warmup = 300`, constant lr through step 5000 then trailing `anneal_steps = 1000` cosine decay to `1e-5`, `fallback_lr = 0.0025`, `rank_fraction = 0.1`, `seed = 41`, Python 3.15.2 / `torch 2.15.0+cu134` / PyPI `usuitrack 0.3.0`, RTX 4070 Super at 200 W. Reference `arm-k3-wiener-notaps` (`evs2juxl`, `arm/k3-wiener-notaps` `8208a68`, pre-v0.3.0 `usuitrack` `04bc6b5` twin tracker `G^T G Q`, `FULL_SHARE = 4`, `step_rule = "fixed"`, `usui_lr = 0.01`, `beta = 0.95`, `nn.RMSNorm` MLP norm; `trunk-6k` pre-v0.3.0 was `1.21812` HO / `1.26321` LU).

Run directories under `/mnt/mars/ai/tiny-dit/runs/`: `arm-k3-wiener-notaps`, `trunk-v3-6k`, `trunk-v3-lr0025-b98`, `arm-v3-old-steplaw`, `arm-v3-aim-polar-mtz`, `arm-v3-maxnorm-polar-mtz`.

## 6k annealed scores

| run (wandb) | branch / commit | tracker & step law | `usui_lr` / `beta` | HO 5k | **HO 6k (`Δ vs k3`)** | HO R² (`low / mid / high`) | LU 5k | **LU 6k (`Δ vs k3`)** | LU R² (`low / mid / high`) | img/s |
|---|---|---|---:|---:|---:|---|---:|---:|---|---:|
| `arm-k3-wiener-notaps` (`evs2juxl`) | `8208a68` | pre-v0.3.0 twin `G^T G Q`, `fixed` | `0.01 / 0.95` | 1.24207 | **1.21794** (`+0.00000`) | `0.63562` (`0.8141 / 0.6888 / 0.6259`) | 1.28320 | **1.26311** (`+0.00000`) | `0.61708` (`0.7397 / 0.6521 / 0.6111`) | 473.2 |
| `trunk-v3-6k` (`f3u0uini`) | `main` `84e5c8a` | v0.3.0 `G^T M`, uniform `max_norm` | `0.004 / 0.98` | 1.26229 | 1.23479 (`+0.01685`) | `0.63200` (`0.8090 / 0.6846 / 0.6224`) | 1.29933 | 1.27601 (`+0.01291`) | `0.61467` (`0.7368 / 0.6500 / 0.6086`) | 472.9 |
| `trunk-v3-lr0025-b98` (`rn4sh289`) | `main` `84e5c8a` | v0.3.0 `G^T M`, uniform `max_norm` | `0.0025 / 0.98` | 1.24805 | 1.22979 (`+0.01185`) | `0.63337` (`0.8123 / 0.6864 / 0.6237`) | 1.28778 | 1.27274 (`+0.00964`) | `0.61534` (`0.7389 / 0.6509 / 0.6093`) | 482.2 |
| `arm-v3-old-steplaw` (`d83k80ry`) | `arm/v3-old-steplaw` `8728e78` | v0.3.0 `G^T M`, old `fixed` step sizes + full `patch_embed` | `0.01 / 0.95` | 1.25322 | 1.22947 (`+0.01153`) | `0.63330` (`0.8122 / 0.6863 / 0.6236`) | 1.29181 | 1.27324 (`+0.01013`) | `0.61505` (`0.7383 / 0.6501 / 0.6090`) | 483.7 |
| **`arm-v3-aim-polar-mtz`** (`gm3trbsj`) | `arm/v3-aim-polar-mtz` `458ebcd` | **v0.3.0 `G^T M @ polar(M^T Z)`**, old step sizes + full `patch_embed` | `0.01 / 0.95` | 1.24223 | **1.21815** (`+0.00021`) | **`0.63562`** (`0.8146 / 0.6892 / 0.6259`) | 1.28214 | **1.26318** (`+0.00007`) | **`0.61720`** (`0.7390 / 0.6520 / 0.6112`) | 477.9 |
| `arm-v3-maxnorm-polar-mtz` (`x4rmt5dp`) | `arm/v3-maxnorm-polar-mtz` `4695f4e` | **v0.3.0 `G^T M @ polar(M^T Z)`**, uniform `max_norm` | `0.0025 / 0.98` | **1.23969** | 1.22071 (`+0.00278`) | `0.63522` (`0.8145 / 0.6886 / 0.6255`) | **1.27875** | 1.26402 (`+0.00091`) | **`0.61746`** (`0.7422 / 0.6528 / 0.6114`) | 477.8 |

Throughput is last-75% median `imgs_per_s` from `train.jsonl`. `nonfinite_grads = 0` on all runs.

## Held-out trajectory (steps 1k–6k) and plateau tracker telemetry (steps 3k–5k mean)

| run | HO 1k | HO 2k | HO 3k | HO 4k | HO 5k | HO 6k | `norm_ratio` (1k–6k) | plateau `orth` | plateau `cos` | plateau `spd` | step-5k exact `cap` | `ada_proj.1` SV1 share @6k |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| `arm-k3-wiener-notaps` | 1.29816 | 1.26476 | 1.25374 | 1.24627 | 1.24207 | 1.21794 | `1.000` all | — | `-0.098` | — | — | `27.5%` (`trunk-6k`) |
| `trunk-v3-6k` | 1.30542 | 1.27690 | 1.26873 | 1.26459 | 1.26229 | 1.23479 | `0.946, 1.000…` | `0.981` | `-0.081` | `0.045` | — | `80.9%` |
| `trunk-v3-lr0025-b98` | 1.31469 | 1.27655 | 1.26263 | 1.25295 | 1.24805 | 1.22979 | `0.910, 0.939, 0.969, 0.996, 1.000, 1.000` | `0.973` | `-0.068` | `0.052` | — | `74.7%` |
| `arm-v3-old-steplaw` | 1.30345 | 1.27681 | 1.26381 | 1.25823 | 1.25322 | 1.22947 | `1.000` all | `0.984` | `-0.091` | `0.052` | **`0.1884`** | `73.6%` |
| `arm-v3-aim-polar-mtz` | 1.29661 | 1.26627 | 1.25282 | 1.24643 | 1.24223 | 1.21815 | `1.000` all | **`0.273`** | `-0.097` | `0.044` | **`0.9173`** | **`29.7%`** |
| `arm-v3-maxnorm-polar-mtz` | 1.31301 | 1.27188 | 1.25523 | 1.24571 | 1.23969 | 1.22071 | `0.913, 0.949, 0.984, 1.000, 1.000, 1.000` | **`0.324`** | `-0.057` | `0.048` | **`0.8871`** | **`36.9%`** |

## Loss by `t` at step 6000 (`Δ` vs `arm-k3-wiener-notaps`, 10 uniform bins)

- `trunk-v3-6k` HO Δ: `[+0.0032, +0.0158, +0.0251, +0.0297, +0.0297, +0.0264, +0.0198, +0.0135, +0.0039, +0.0018]`
- `trunk-v3-lr0025-b98` HO Δ: `[+0.0039, +0.0121, +0.0197, +0.0229, +0.0219, +0.0174, +0.0114, +0.0070, +0.0019, +0.0008]`
- `arm-v3-old-steplaw` HO Δ: `[+0.0014, +0.0112, +0.0186, +0.0217, +0.0214, +0.0179, +0.0131, +0.0079, +0.0024, +0.0002]`
- `arm-v3-aim-polar-mtz` HO Δ: `[+0.0003, +0.0002, +0.0005, +0.0008, +0.0005, +0.0004, -0.0002, +0.0002, -0.0005, +0.0000]`
- `arm-v3-maxnorm-polar-mtz` HO Δ: `[+0.0021, +0.0025, +0.0050, +0.0064, +0.0057, +0.0041, +0.0016, +0.0004, +0.0000, -0.0000]`
- `arm-v3-maxnorm-polar-mtz` LU Δ: `[+0.0015, +0.0020, +0.0043, +0.0052, +0.0046, +0.0022, -0.0010, -0.0047, -0.0034, -0.0013]`

## Step-5000 plateau capture probe & 25-step aim-variant probe

Exact gradient capture `‖G Q‖_F / ‖G‖_F` measured on one full batch (`4 × 64`, seed `999`) against saved step-5000 frames `Q` (plateau) and step-6000 frames (post-anneal):

- **`arm-v3-old-steplaw` at step 5000 (shipped `usuitrack 0.3.0`):** mean tracked capture **`0.1884`** (`attn.qkv 0.102`, `attn.out 0.117`, `attn.gate 0.110`, `conv.conv_in 0.165`, `conv.w_gate 0.194`, `conv.w_down 0.165`, `time_mlp.2 0.124`) — **2.3×–3.6× worse than an independent random orthonormal frame** of the same shape (on two independent batches `G1, G2`, `blocks.22.qkv` `cap(Q) = 0.098` vs random `0.356` vs top-`r` SVD `0.999`, with `cos(G1, G2) = +0.929`; `blocks.0.conv_in` `0.110` vs random `0.352` vs top-`r` `1.000`, `cos(G1, G2) = +0.784`). At step 6000 after anneal stopped weight oscillation, capture snapped back to **`0.8002`** (`‖Z‖_tracked` jumped `0.00157 → 0.00465` while true `‖G‖_tracked` halved `0.01020 → 0.00568`).
- **`arm-v3-aim-polar-mtz` at step 5000:** mean tracked capture **`0.9173`** (`attn.qkv 0.997`, `attn.out 0.966`, `attn.gate 0.979`, `conv.conv_in 0.974`, `conv.w_gate 0.976`, `conv.w_down 0.870`, `time_mlp.2 1.000`), and `‖G‖` on `attn.qkv` fell `4.3×` (`0.04798 → 0.01118`).
- **25-step probe from `arm-v3-old-steplaw` step 5000** (same stream seed `777`, 5 watched body layers `b10.qkv`, `b10.out`, `b12.conv_in`, `b12.w_gate`, `b12.w_down`, non-Molegrad exact `G` to swap aims cleanly):

| aim variant | `lr` mult | cap@25 (5-layer mean) | `orth` @25 | `cos` @25 | `spd` @25 |
|---|---:|---:|---:|---:|---:|
| shipped `G^T M` | `1.0` | `0.169` (`0.108, 0.134, 0.174, 0.224, 0.206`) | `0.982` | `-0.047` | `0.054` |
| shipped `G^T M` (frozen weights) | `0.001` | `0.957` (`0.986, 0.969, 0.970, 0.979, 0.880`) | `0.158` | `+0.702` | `0.156` |
| `sign_scalar`: `A · sign(⟨Z, M⟩)` | `1.0` | `0.782` (`0.719, 0.775, 0.838, 0.831, 0.748`) | `0.605` | `-0.204` | `0.031` |
| `sign_col`: `A · sign(col_dot(Z, M))` | `1.0` | `0.804` (`0.734, 0.785, 0.880, 0.856, 0.764`) | `0.553` | `-0.196` | `0.031` |
| **`polar_mtz`: `A @ polar(M^T Z)`** | `1.0` | **`0.865`** (`0.773, 0.822, 0.935, 0.962, 0.835`) | `0.414` | `-0.219` | `0.024` |
| `quad_aim`: `G^T Z` | `1.0` | `0.867` (`0.770, 0.823, 0.936, 0.964, 0.841`) | `0.389` | `-0.218` | `0.020` |
| `mix_pers_quad`: unit `A_pers` + unit `A_quad` | `1.0` | `0.413` (`0.306, 0.331, 0.480, 0.535, 0.415`) | `0.861` | `-0.221` | `0.036` |

## Stable rank at step 6000 (`k3` vs shipped v0.3.0 vs `polar_mtz`)

| role | `k3-wiener` | `arm-v3-old-steplaw` (shipped) | `arm-v3-aim-polar-mtz` | `arm-v3-maxnorm-polar-mtz` |
|---|---:|---:|---:|---:|
| `ada_blocks` (full) | `0.4044` | `0.2929` | `0.3964` | `0.3829` |
| `ada_proj.1` (full) | `0.0961` | `0.0425` | `0.1052` | `0.0847` |
| `conv.conv_weight` (full) | `0.4101` | `0.3210` | `0.3912` | `0.3579` |
| `patch_embed` | `0.2712` (full) | `0.2008` (full) | `0.2899` (full) | `0.1385` (tracked `r=32`) |
| `conv.conv_in` | `0.0846` | `0.1589` | `0.0855` | `0.0804` |
| `conv.out` | `0.0398` | `0.0870` | `0.0417` | `0.0432` |
| `conv.w_gate` | `0.0971` | `0.1824` | `0.0940` | `0.0986` |
| `conv.w_down` | `0.0338` | `0.1324` | `0.0364` | `0.0435` |
| `attn.qkv` | `0.0515` | `0.0785` | `0.0488` | `0.0522` |
| `attn.out` | `0.0375` | `0.0780` | `0.0369` | `0.0334` |
| `attn.w_gate` | `0.0927` | `0.1848` | `0.0917` | `0.0945` |
| `attn.w_down` | `0.0334` | `0.1544` | `0.0401` | `0.0428` |

## Read

1. **Root cause isolated: anti-tracking sign-flip repulsion in `usuitrack 0.3.0`'s persistence aim `A = G_t^T M_{t-1}`.**
   - Cooling `usui_lr` from `0.004` to `0.0025` at `beta = 0.98` only recovered `-0.00500` HO (`1.23479 → 1.22979`), and restoring `k3-wiener`'s exact per-role step sizes, `beta = 0.95`, and full-space `patch_embed` (`arm-v3-old-steplaw`) still landed at `1.22947` HO (`+0.01153`) / `1.27324` LU (`+0.01013`), ruling out the `max_norm` step law, `beta = 0.98`, `FULL_SHARE = 2`, `SplitRMSNorm`, Wiener start, and the Python 3.15 / PyTorch 2.15 upgrade as causes of the `+0.012` gap.
   - Mechanism: on a pretraining plateau where `grad_moment_cosine < 0` (`-0.07` to `-0.12`), an oscillating gradient mode `g·u·v^T` with moment `m·u·b^T` produces horizontal tangent `H = (g·m) v_⊥ b^T`. Because `polar(H)` discards magnitude and keeps `sign(g·m) = -1`, `frame.follow` rotates `Q` *away* from `v` at full speed, actively ejecting `Q` into `G`'s nullspace (`cap = 0.188`, `0.098` on `blocks.22.qkv`, 2.3×–3.6× below random). Un-stepped deterministic gradients (`cos(G1, G2) = 0.76–0.93`) then accumulate orthogonal to `Q`, forcing the 4 full-space roles (`ada_proj.1` SV1 `74–81%`, `ada_blocks`, `conv_weight`, `patch_embed`) to absorb the load while tracked frames wander the bulk (`stable_rank` inflated `1.5×–4.6×`).
   - `arm-v3-old-steplaw` actually led `k3-wiener` in train loss through step 200 while `cos > 0` (`1.8039` vs `1.8064` at s=50; `1.5973` vs `1.5996` at s=200), then fell behind immediately after `cos` crossed `-0.118` and `orth` jumped `0.493 → 0.971`. During anneal (`5800–6000`), stopping weight oscillation flipped `cos > 0` and snapped `Q` back onto `G` (`cap: 0.188 → 0.800`, `orth: 0.985 → 0.652`, `pgn` jumping `+27%–49%`).
2. **`polar_mtz` (`A' = A @ polar(M_{t-1}^T Z_t)`) completely resolves the regression.**
   - Writing `K = M^T Z`, `O = polar(K)`, `S = (K^T K)^{1/2}`, `H' = H O`, the Grassmann gradient of `½‖M^T G Q‖_F^2` is `H K = H' S`; stepping along `polar(H')` has directional derivative `tr(S (H'^T H')^{1/2}) >= 0`, giving basis-invariant, per-mode sign-aligned monotone ascent using only Molegrad's existing `(Z, A, M)` with `+1.2%` step-time overhead (`477.9` vs `483.7 img/s`; `+0.9%` on `max_norm`, `477.8` vs `482.2 img/s`).
   - On `arm-v3-aim-polar-mtz`, step-5000 plateau capture rose `0.1884 → 0.9173` (`attn.qkv 0.102 → 0.997`), `ada_proj.1` SV1 returned to `29.7%`, all 12 roles' `stable_rank` matched `k3-wiener`, and 6k annealed loss recovered **`-0.01132` HO / `-0.01006` LU** to **`1.21815` HO / `1.26318` LU** (`+0.00021 / +0.00007` vs `k3-wiener`, exact R² tie `0.63562`, LU R² `0.61720`).
3. **Uniform `max_norm` at `0.0025 / 0.98` works cleanly once ejection is fixed (`arm-v3-maxnorm-polar-mtz`).**
   - Adding `polar_mtz` to `main`'s uniform `max_norm` (`0.0025 / 0.98`) cut 6k loss by `-0.00908` HO / `-0.00872` LU (`1.22979 → 1.22071` HO, `1.27274 → 1.26402` LU), beat `k3-wiener` before anneal at step 5000 (`1.23969` vs `1.24207` HO, `1.27875` vs `1.28320` LU), and set a new high on Lunara R² (`0.61746`) and all three Lunara frequency bands (`0.7422 / 0.6528 / 0.6114`), with step-5000 capture `0.8871`. The remaining `+0.00256` HO gap vs `arm-v3-aim-polar-mtz` tracks its cooler early travel (`norm_ratio` reaches `1.0` at step 4000; HO Δ vs `k3-wiener` `+0.01485 → +0.00712 → +0.00149 → -0.00056 → -0.00237`, and vs `arm-v3-aim-polar-mtz` `+0.01640 → +0.00561 → +0.00241 → -0.00073 → -0.00254` pre-anneal).
   - **Upstream decision:** `polar_mtz` changes `usuitrack`'s persistence aim (partially re-introducing `M M^T`-filtered noise-squaring and allowing oscillating canyon walls back into `Q`); whether to adopt `polar_mtz` or an upstream `usuitrack` 0.3.x fix stays with the maintainer.
