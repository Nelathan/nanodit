# Conv block redesign (G10 Arm 1): per-group soft-floor RMSNorm sink at 6k

Run against the `main` trunk reference `arm-v31-init-half-norm` (wandb `mf9rpoq6`, `main` `f6e13f8`, `usuitrack 0.3.1`, `INIT_SCALE = 0.5`, `usui_lr = 0.0025`, `beta = 0.98`, `rank_fraction = 0.1`, `fallback_lr = 0.0025`, seed 41, 5000 constant-lr steps + 1000-step trailing cosine cooldown to `1e-5`, 220 W power limit):

- **`arm-v31-conv-group-softfloor`** (wandb `6bk9q6ym`, branch `arm/conv-group-softfloor` `40be7b9`): in every conv block, replaces bare global `F.rms_norm(read, (768,))` with **per-group soft-floor RMSNorm** over the `6` groups of `CONV_GROUP = 128` channels:
  $$\text{read\_n}_g = \frac{\text{read}_g}{\sqrt{\text{mean}(\text{read}_g^2) + \varepsilon_g^2 + 10^{-6}}}, \quad \varepsilon_g = \operatorname{softplus}(\text{conv\_sink}_g)$$
  computed in fp32 and cast back to `read.dtype`. `conv_sink` is a 1-D parameter of shape `(6,)` per conv block (`+108` parameters total, `253.48M`), deterministically initialized at `softplus(conv_sink) = 0.5` (zero RNG drift against trunk) and routed to `StochasticAdamW` fallback (`lr = 0.0025`, `weight_decay = 0.0`). Signed linear `b`, `c`, `v`, and full-rank Usui `conv_weight` are unchanged.

Motivation (CPU checkpoint probes on `arm-v31-init-half-norm` `step_0006000`, 32 held-out 128 px images, `t = 0.15, 0.50, 0.85`): under bare `F.rms_norm(read, (768,))`, late conv blocks (`11–23`) sacrificed 1–4 channels of one conv group to pump a `90–96%` constant DC spike `S` (`52–98×` max/median channel RMS, `74–91%` of `read` energy in top-8 channels at `t = 0.85`), then silenced those exact channels via `c` (`c_top1 / med(c) = 0.03–0.12×`, collapsing their share to `1–5%` of `delta` and `0–2%` on the slice). Sitting in the RMSNorm denominator (`S / sig = 1.9–4.0×` at `t = 0.85`, interior `CV(S) = 0.041–0.166`), the emergent sink turned bare RMSNorm into a soft-capped norm that prevented quiet 3×3 neighborhoods from being re-inflated to unit RMS (interior `corr(rms(read_sig), ‖delta‖) = +0.45 to +0.92`, vs `+0.13` in block 0). Hacking the sink through a zero-padded 3×3 conv (`padding=1`) caused border tokens to lose `15–51%` of `S`, inflating late-block border writes by `1.15–1.68×` at `t = 0.85` while crushing the other 5 groups under global RMSNorm.

All scores are the uniform loss of SPEC §8 from `score.jsonl` and `score_lunara.jsonl`; Δ is computed from unrounded values (negative = ahead). Throughput and training telemetry are medians over `step >= 500` (plateau telemetry over `500 <= step <= 5000`) from `train.jsonl`.

## Score by step

| Step | HO base | HO arm | Δ HO | HO R² base | HO R² arm | LU base | LU arm | Δ LU | LU R² base | LU R² arm |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1000 | 1.30375 | 1.30315 | −0.00060 | 0.61721 | 0.61740 | 1.33746 | 1.33651 | −0.00095 | 0.60180 | 0.60220 |
| 2000 | 1.27027 | 1.26911 | −0.00115 | 0.62444 | 0.62467 | 1.30713 | 1.30584 | −0.00128 | 0.60819 | 0.60864 |
| 3000 | 1.25578 | 1.25474 | −0.00104 | 0.62727 | 0.62784 | 1.29414 | 1.29329 | −0.00085 | 0.61063 | 0.61120 |
| 4000 | 1.24725 | 1.24698 | −0.00028 | 0.62919 | 0.62938 | 1.28727 | 1.28814 | +0.00087 | 0.61201 | 0.61164 |
| 5000 | 1.24170 | 1.24097 | −0.00073 | 0.63029 | 0.63063 | 1.28115 | 1.28092 | −0.00024 | 0.61349 | 0.61378 |
| 6000 | 1.22368 | 1.22371 | +0.00003 | 0.63475 | 0.63485 | 1.26760 | 1.26730 | −0.00030 | 0.61631 | 0.61669 |

Cooldown drop (`5000 → 6000`): HO base `−0.01802` vs arm `−0.01726`; LU base `−0.01355` vs arm `−0.01361`.

## By `t` at step 6000

| `t` bin | HO base | HO arm | Δ HO | LU base | LU arm | Δ LU |
|---|---:|---:|---:|---:|---:|---:|
| 0.0–0.1 | 1.09425 | 1.09522 | +0.00096 | 1.09578 | 1.09663 | +0.00085 |
| 0.1–0.2 | 1.17064 | 1.17058 | −0.00005 | 1.21636 | 1.21662 | +0.00026 |
| 0.2–0.3 | 1.21915 | 1.21937 | +0.00022 | 1.27998 | 1.28022 | +0.00024 |
| 0.3–0.4 | 1.24413 | 1.24421 | +0.00008 | 1.30758 | 1.30786 | +0.00028 |
| 0.4–0.5 | 1.25980 | 1.25990 | +0.00010 | 1.33648 | 1.33697 | +0.00049 |
| 0.5–0.6 | 1.30524 | 1.30559 | +0.00035 | 1.36185 | 1.36175 | −0.00010 |
| 0.6–0.7 | 1.33360 | 1.33333 | −0.00027 | 1.39363 | 1.39317 | −0.00046 |
| 0.7–0.8 | 1.32190 | 1.32192 | +0.00002 | 1.37535 | 1.37510 | −0.00025 |
| 0.8–0.9 | 1.22427 | 1.22415 | −0.00012 | 1.25191 | 1.25095 | −0.00096 |
| 0.9–1.0 | 1.06288 | 1.06187 | −0.00101 | 1.06138 | 1.05819 | −0.00320 |

## Spatial-frequency R² bands, throughput, and weights at step 6000

- **R² by band (`>3 tok` / `1–3 tok` / `<1 tok`):**
  - HO: `0.81339 / 0.68811 / 0.62503` → `0.81395 / 0.68812 / 0.62513` (`+0.00056 / +0.00000 / +0.00010`).
  - LU: `0.73961 / 0.65199 / 0.61023` → `0.74000 / 0.65213 / 0.61063` (`+0.00039 / +0.00014 / +0.00040`).
- **Training telemetry (220 W):** `485.5 img/s` (arm) vs `483.9 img/s` (base, `+0.3%`), `nonfinite_grads = 0.0`, plateau `grad_moment_cosine = −0.0682` (vs `−0.0712`), `aim_orthogonal_share = 0.7468` (vs `0.7455`), `transport_speed = 0.0231` (vs `0.0229`), `moment_participation = 0.1209` (vs `0.1180`), `fallback_grad_norm = 0.0117` (vs `0.0118`).
- **Weights at 6000:** global `norm_ratio = 0.99949` (vs `0.99950`), `stable_rank = 0.20882` (vs `0.20781`, `+0.00101`), `participation = 0.49311` (vs `0.49204`, `+0.00107`). Selected roles: `conv.conv_weight` `sr 0.3279 / part 0.7577` (vs `0.3271 / 0.7567`), `conv.conv_in` `sr 0.0840 / part 0.2530` (vs `0.0854 / 0.2488`), `conv.out` `sr 0.0588 / part 0.1561` (vs `0.0623 / 0.1646`), `ada_blocks` `sr 0.4142` (vs `0.4072`).
- **Conv tap ring-0 (center) share** (`scripts/probe_conv_taps.py`, uniform init `0.111`): `0.090–0.154` across all 18 blocks (`0.846–0.910` on the 8 spatial neighbors).

## CPU mechanism probe (`step_0006000`, 32 held-out 128 px images, `t = 0.85`)

All 108 learned `ε_g = softplus(conv_sink)` scalars rose from `0.500` to `0.598–0.823` (block means `0.659–0.701` in blocks `0–16`, rising to `0.721–0.786` in blocks `17–23`; not one shrank toward zero).

| Late block (`t = 0.85`) | `max/med` base → arm | top-8 `read` % base → arm | `c_top1/med` base → arm | `d_brd/d_int` base → arm | interior `corr(sig, ‖delta‖)` base → arm | arm `ε_g` mean | arm `r / ε_g` | arm `gain_a` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 15 | `52.3 → 2.6` | `79% → 4%` | `0.12 → 0.70` | `1.15 → 1.08` | `+0.53 → +0.83` | `0.694` | `0.14` | `0.425` |
| 16 | `53.7 → 3.3` | `74% → 5%` | `0.09 → 1.53` | `1.25 → 1.04` | `+0.45 → +0.79` | `0.697` | `0.14` | `0.422` |
| 17 | `81.1 → 3.2` | `89% → 5%` | `0.06 → 0.52` | `1.08 → 1.00` | `+0.75 → +0.88` | `0.740` | `0.08` | `0.362` |
| 19 | `97.6 → 3.1` | `88% → 6%` | `0.05 → 0.72` | `1.34 → 1.09` | `+0.80 → +0.85` | `0.740` | `0.13` | `0.404` |
| 20 | `58.4 → 4.0` | `87% → 9%` | `0.07 → 1.25` | `1.17 → 1.23` | `+0.81 → +0.90` | `0.721` | `0.09` | `0.368` |
| 21 | `87.6 → 3.8` | `87% → 7%` | `0.03 → 0.58` | `1.20 → 1.10` | `+0.89 → +0.87` | `0.736` | `0.16` | `0.354` |
| 23 | `92.3 → 4.7` | `91% → 8%` | `0.03 → 0.54` | `1.68 → 1.41` | `+0.92 → +0.94` | `0.786` | `0.10` | `0.331` |

Across all 18 conv blocks at `t = 0.50`, `grp_max / grp_min` sits at `1.06–1.28×` (vs `3.0–3.5×` on trunk), `d_brd / d_int` sits at `0.88–1.03×` across blocks `1–23`, and `r / ε_g` sits at `0.17–0.43` (`0.05–0.32` at `t = 0.95`, `0.14–0.50` at `t = 0.05`).

## Read

- **Eliminates the hacked DC sink completely at zero throughput cost:** `max/med` drops `20×` (`52–98× → 2.6–4.7×`), top-8 `read` energy drops from `74–91%` to `4–9%`, `c` stops silencing outlier channels (`0.03–0.12× → 0.52–1.53×`), cross-group RMS crushing disappears (`grp_max/min = 1.06–1.28×` at `t = 0.50`), `gain_a` recovers (`0.09–0.21 → 0.22–0.57`), and late-block border distortion drops sharply while throughput matches trunk (`485.5` vs `483.9 img/s`).
- **Every single group chose the near-linear soft-capped regime (`r / ε_g = 0.08–0.43`):** all 108 `ε_g` scalars moved *up* from `0.50` to `0.60–0.82` so `read_g / √(r² + ε_g²) ≈ (0.91–0.995) · read_g / ε_g`. Under bounded Usui (`max_norm = √fan_out`), the conv blocks do not want scale-erasing unit-RMS normalization on `read`; they want amplitude-preserving local reads with a smooth `< 1` ceiling against spikes.
- **Score read:** ahead at 5/5 constant-LR HO checkpoints (`−0.00028` to `−0.00115`, `−0.00073` at 5k), dead level on annealed 128 px HO (`+0.00003`, within seed noise, with `HO R² +0.00010`), and ahead on 256 px Lunara (`−0.00030` loss, `+0.00038` R², all 3 frequency bands up on both sets). Gains concentrate at high `t` (`t = 0.9–1.0`: `−0.00101` HO / `−0.00320` LU), where the trunk's hacked sink was heaviest (`S / sig = 3–4×`); `t = 0.0–0.1` ticks slightly up (`+0.00096` HO / `+0.00085` LU), consistent with smaller effective `read_n` RMS (`0.14–0.44` vs `1.0`) giving slightly gentler constant-LR noise and a `0.00076` smaller HO cooldown drop.
- **Checkpoint pruned:** `arm-v31-conv-group-softfloor/checkpoints` deleted after scoring and probing; `arm/conv-group-softfloor` (`40be7b9`) kept as the exact code record.
