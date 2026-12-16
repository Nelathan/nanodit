# `usuitrack 0.3.1` (`soft_raw`), `usui_lr = 0.0025 / beta = 0.98 / rf = 0.10`, and half-norm init (`INIT_SCALE = 0.5`)

*Decided* (2026-12-16). Closes PLAN C2.

## Decision

1. **Optimizer:** `usuitrack >= 0.3.1` (smooth `eigh`-free post-polar alignment gate `soft_raw`: `D = 0.5 * (I + s (s^2 + tau^2 I)^{-1/2})` on lagged frame-rotated `S = EMA(sym(M̂^T Ẑ))`) with uniform `max_norm = √fan_out` per matrix slice, `usui_lr = 0.0025`, `beta = 0.98`, `rank_fraction = 0.1`, `fallback_lr = 0.0025` (`SPEC §6`).
2. **Initialization:** half-norm fan-in normal (`INIT_SCALE = 0.5`, `std = 0.5 / √fan_in` on all `nn.Linear` weights and `0.5 / √(128 × 9)` on `conv_weight`), starting every non-zero Usui matrix at `0.5 · max_norm` (`75%` clean squared-norm budget) while `ada_blocks` and refiner gates remain exact zero (`SPEC §5`, merged at `f6e13f8`).

## Reason

- **Anti-tracking isolation (`log/2026-12-14-usuitrack-v3-anti-tracking.md`, `log/2026-12-14-usuitrack-v3-hold-gate.md`, `log/2026-12-14-usuitrack-v3-soft-raw.md`):** Raw `G^T M_{t-1}` in `usuitrack 0.3.0` runs anti-PCA on equilibrated Edge-of-Stability modes (`E[ḡ_{t+1} u_t] = -(ηh/2) E[u^2] < 0`), ejecting `Q` below random capture (`0.188`) and costing `+0.0115` to `+0.0169` HO. Unconditional `+1` alignment (`polar(M^T Z)`) fixes `nanodit` but regresses `belief_train`, `olmicro-275m`, and `genome_train` by locking onto bouncing walls. `usuitrack 0.3.1`'s smooth `eigh`-free post-polar gate (`soft_raw`) clears all four models (beating raw on `belief_train`, `genome_train` all-time record, and `nanodit` by `-0.00515` HO / `-0.00467` LU while preserving post-polar wall shielding and `O(r)` gauge equivariance).
- **`beta = 0.98 / usui_lr = 0.0025` over `beta = 0.95 / usui_lr = 0.0040` (`log/2026-12-16-usuitrack-v31-c2-sweep.md`):** Matching `lr_eff = lr · √((1+β)/(1−β))` matches the macroscopic `norm_ratio` climb to `0.001`, but on diffusion the `1.6×` larger single-step radius and `2.5×` shorter EMA horizon deepen negative plateau `grad_moment_cosine` (`-0.106` vs `-0.070`), clamp `soft_gate` harder, stall plateau descent, and lose `+0.00258` HO / `+0.00342` LU.
- **`rank_fraction = 0.10` over `0.05` (`log/2026-12-16-usuitrack-v31-c2-sweep.md`):** Halving `rank_fraction` to `0.05` speeds steps by `+8.8%` (`526.5` vs `483.9 img/s` at 220 W, `145/145` matrices in Triton's `r ≤ 64` kernel), but starves wide SwiGLU layers (`w_down` drops from `r = 160` to `r = 64`), collapsing weight participation (`0.4964 → 0.4367`) and costing `+0.01482` HO / `+0.01289` LU.
- **Half-norm init (`INIT_SCALE = 0.5`, `log/2026-12-14-init-half-norm.md`, `log/2026-12-16-usuitrack-v31-c2-sweep.md`):** Wins consistently across both `polar_mtz` (`-0.00171` HO / `-0.00064` LU) and shipped `usuitrack 0.3.1` (`1.22368` HO / `1.26760` LU, `-0.00096` HO / `-0.00047` LU, ahead at 6/6 HO and 5/6 LU checkpoints, HO R² `0.63475`, zero throughput cost, `nonfinite_grads = 0`).
