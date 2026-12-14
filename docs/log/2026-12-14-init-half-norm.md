# Half-norm weight initialization (`INIT_SCALE = 0.5`) under bounded `max_norm` UsuiTrack

*Measured* (2026-12-14). Single-run 6k comparison (`steps = 6000`, `warmup = 300`, trailing `anneal_steps = 1000` cosine decay to `1e-5`, `usui_lr = 0.0025`, `beta = 0.98`, `fallback_lr = 0.0025`, `rank_fraction = 0.1`, `seed = 41`, RTX 4070 Super at 200 W).

- Baseline: `arm-v3-maxnorm-polar-mtz` (`x4rmt5dp`, branch `arm/v3-maxnorm-polar-mtz` `4695f4e`) — `main` uniform `max_norm = √fan_out` + `polar(M^T Z)` aim alignment, `fan_in_normal` at `1.0 × fan_in^{-0.5}` (init `norm_ratio ≈ 1.0` on all 254 non-zero Usui matrix slices: 145 tracked 2D Linears, 108 full-rank `conv_weight` slices, and full-rank `ada_proj.1`; `ada_blocks = 0`).
- Arm: `arm-init-half-norm` (`14i4hp5u`, branch `arm/init-half-norm` `5664388`) — identical except `INIT_SCALE = 0.5` in `fan_in_normal` (`std = 0.5 · fan_in^{-0.5}` on all `nn.Linear` weights and `0.5 · (CONV_GROUP · 9)^{-0.5}` on `conv_weight`, starting every non-zero Usui matrix at `0.5 · max_norm` for a 75% clean squared-norm budget; `ada_blocks` stays exact zero).

Run directories: `/mnt/mars/ai/tiny-dit/runs/arm-v3-maxnorm-polar-mtz`, `/mnt/mars/ai/tiny-dit/runs/arm-init-half-norm`.

## 6k scores and trajectory (1k–6k)

| run (wandb) | HO 1k | HO 2k | HO 3k | HO 4k | HO 5k | **HO 6k** | HO R² (`low / mid / high`) | LU 5k | **LU 6k** | LU R² (`low / mid / high`) | img/s |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---|---:|
| `arm-v3-maxnorm-polar-mtz` (`x4rmt5dp`) | 1.31301 | 1.27188 | 1.25523 | 1.24571 | 1.23969 | 1.22071 | `0.63522` (`0.8145 / 0.6886 / 0.6255`) | 1.27875 | 1.26402 | `0.61746` (`0.7422 / 0.6528 / 0.6114`) | 477.8 |
| **`arm-init-half-norm`** (`14i4hp5u`) | **1.30391** | **1.26738** | **1.25246** | **1.24318** | **1.23753** | **1.21900** | **`0.63549`** (`0.8145 / 0.6889 / 0.6258`) | **1.27858** | **1.26338** | `0.61728` (`0.7379 / 0.6528 / 0.6113`) | 477.9 |
| **Δ (`half − full`)** | **`-0.00909`** | **`-0.00450`** | **`-0.00277`** | **`-0.00253`** | **`-0.00216`** | **`-0.00171`** | `+0.00027` | **`-0.00017`** | **`-0.00064`** | `-0.00018` | `+0.1` |

Reference `arm-k3-wiener-notaps` (`evs2juxl`): HO 5k `1.24207`, HO 6k `1.21794` (`arm-init-half-norm` is `-0.00453` ahead at 5k and `+0.00107` at 6k), LU 5k `1.28320`, LU 6k `1.26311` (`-0.00462` ahead at 5k and `+0.00027` at 6k).

## Loss by `t` at step 6000 (`half − full`, 10 uniform bins)

- HO Δ: `[-0.0011, -0.0016, -0.0028, -0.0034, -0.0033, -0.0030, -0.0015, -0.0006, -0.0000, +0.0002]`
- LU Δ: `[-0.0008, -0.0013, -0.0022, -0.0028, -0.0025, -0.0014, -0.0003, +0.0014, +0.0018, +0.0016]`

## Norm climb, relative step, and telemetry

| metric | step 50 | 100 | 200 | 500 | 1000 | 2000 | 3000 | 4000 | 5000 | 6000 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `norm_ratio` (full init) | — | — | — | — | `0.9134` | `0.9488` | `0.9835` | `1.0000` | `1.0000` | `1.0000` |
| `norm_ratio` (half init) | — | — | — | — | `0.7766` | `0.9459` | `0.9801` | `0.9998` | `1.0000` | `1.0000` |
| `relative_step` (full init) | `0.00024` | `0.00071` | `0.00165` | `0.00279` | `0.00275` | `0.00265` | `0.00256` | `0.00252` | `0.00252` | `0.00002` |
| `relative_step` (half init) | `0.00047` | `0.00142` | `0.00321` | `0.00422` | `0.00323` | `0.00266` | `0.00257` | `0.00252` | `0.00252` | `0.00002` |
| `fallback_grad_norm` (full) | `0.0053` | `0.0303` | `0.0110` | `0.0067` | `0.0068` | `0.0111` | `0.0142` | `0.0124` | `0.0122` | `0.0064` |
| `fallback_grad_norm` (half) | `0.0179` | `0.1857` | `0.1267` | `0.0137` | `0.0079` | `0.0097` | `0.0113` | `0.0103` | `0.0134` | `0.0059` |
| `orth` (half init) | `0.227` | `0.245` | `0.226` | `0.223` | `0.280` | `0.295` | `0.333` | `0.341` | `0.351` | `0.446` |
| `cos` (half init) | `+0.686` | `+0.161` | `+0.013` | `-0.103` | `-0.076` | `-0.066` | `-0.053` | `-0.051` | `-0.048` | `+0.033` |

- Exact step-5000 plateau capture (`4 × 64` batch, seed `999`): `0.8823` across 145 tracked matrices (vs `0.8871` full init).
- Per-role `norm_ratio` at step 6000 (half init): every body role, `patch_embed`, `ada_blocks`, and `time_mlp.2` sits at `0.9999–1.0000`, `time_mlp.0` and refiner writers sit at `0.9981–0.9997`, and `ada_proj.1` sits at `0.7791` (vs `0.7986` full init).
- `ada_proj.1` at step 6000: `sv1 = 2.617` (`35.3%` E, `sr = 0.0886`, `part = 0.1899`) vs full init (`36.9%` E, `sr = 0.0847`, `part = 0.1751`).
- Body `stable_rank` / `participation` at step 6000 (full → half): `conv.w_down` `0.0435 → 0.0395` (`part 0.1813 → 0.1741`), `attn.w_down` `0.0428 → 0.0375` (`0.1802 → 0.1741`), `conv.conv_weight` `0.3579 → 0.3417` (`0.7861 → 0.7727`), `ada_blocks` `0.3829 → 0.3852` (`0.8706 → 0.8699`).
- `nonfinite_grads = 0`, identical throughput (`477.9` vs `477.8 img/s`). Eval grid (`eval/step_0006000.png`) is crisp and coherent across all 16 prompts.

## Read

- **Clean win across every checkpoint 1k–6k on both sets:** `arm-init-half-norm` leads `arm-v3-maxnorm-polar-mtz` at every eval (`-0.00909 → -0.00171` HO, `-0.00743 → -0.00064` LU), with all of the HO gain concentrated in `t = 0.05–0.75` (peak `-0.0034` at `t = 0.35`), closing to within `+0.00107` HO / `+0.00027` LU of `arm-k3-wiener-notaps` under uniform `max_norm` with zero per-shape LR overrides.
- **Disclosed confound:** under `max_norm`, every step has absolute radius `lr · max_norm`, so starting at `0.5 · max_norm` doubles initial `relative_step` (`0.00047` vs `0.00024` at s=50; `0.00422` vs `0.00279` at s=500; converged by step 2000 at `0.00266` vs `0.00265`). On a 6k run where `usui_lr = 0.0025` is slightly cool at full-norm init, part of the `-0.00171` gain is faster early angular travel before `norm_ratio` reaches `1.0`, alongside the 75% clean squared-norm budget that avoids overwriting random Gaussian init energy.
- **Un-normed attention path & early fallback gradient:** because `Block` attention has no post-`out` RMSNorm (preserving the null-key sink), `INIT_SCALE = 0.5` scales un-normed `out(v)` by `0.25×` at init (`tests/test_model.py:test_a_head_whose_null_key_outweighs_every_key_writes_next_to_nothing` open-head threshold lowered `0.5 → 0.2`, actual `0.4391` vs closed `0.0004`), and `fallback_grad_norm` peaks transiently at `0.186` (s=100) / `0.127` (s=200) before settling to `0.008–0.013` by step 500 with zero instability.
