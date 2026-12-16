# Soft-gated in-span tangential projection (`arm-v31-inspan-tan-sq`, PLAN C5)

*Measured* (2026-12-16). Single-run 6k probe testing whether projecting tracked Usui updates orthogonal to `W_in = W Q` (one-sided on outward pushes, soft-gated by `rho_sq = clamp(‖W‖²_F / max_norm², 0, 1)`) eliminates `max_norm`'s `O(lr · α)` radial forgetting on `W_out = W (I − Q Q^T)` and lets effective weight rank climb past `~1.5× r` without hurting 6k annealed loss.

- Baseline: `arm-v31-init-half-norm` (wandb `mf9rpoq6`, `main` trunk on `usuitrack 0.3.1`, `INIT_SCALE = 0.5`, `usui_lr = 0.0025`, `beta = 0.98`, `rank_fraction = 0.10`, `fallback_lr = 0.0025`, `steps = 6000`, `warmup = 300`, `anneal_steps = 1000` cosine to `1e-5`, `seed = 41`, 220 W).
- Arm: `arm-v31-inspan-tan-sq` (wandb `vj4gvghb`, branch `arm/inspan-tan-sq` `2bae397`): identical config, overriding `UsuiTrack._write_weights` on tracked matrices (`frames is not None`, `max_norm is not None`) with `O_eff = O + rho_sq * (max(-⟨W_in, O⟩, 0) / ‖W_in‖²_F) * W_in`, where `W_in = orient(W, side) @ Q`. Full-space matrices (`ada_blocks`, `conv_weight`, `ada_proj.1`) are unchanged. Power limit was lowered from `220 W` to `180 W` around step 1100 (`473.7 img/s` at 220 W pre-cap vs `484.0 img/s` baseline; `432.8 img/s` median for steps `≥ 1500` at 180 W).

Run directory: `/mnt/mars/ai/nanodit/runs/arm-v31-inspan-tan-sq` (checkpoint pruned after probing).

## 1. 6k scores, R², and telemetry (`Δ` vs `arm-v31-init-half-norm`)

| run (wandb) | HO 5k | **HO 6k (`Δ`)** | HO R² (`low / mid / high`) | LU 5k | **LU 6k (`Δ`)** | LU R² (`low / mid / high`) | `3k→5k` HO | `5k→6k` HO | plat `orth / cos / spd / mpr` | `sr / part` @6k | `ada_proj.1` SV1 |
|---|---:|---:|---|---:|---:|---|---:|---:|---|---|---:|
| `arm-v31-init-half-norm` (`mf9rpoq6`) | **1.24170** | **1.22368 (`+0.00000`)** | **`0.63475`** (`0.8134 / 0.6881 / 0.6250`) | **1.28115** | **1.26760 (`+0.00000`)** | **`0.61631`** (`0.7396 / 0.6520 / 0.6102`) | `-0.01409` | `-0.01802` | `0.723 / -0.068 / 0.0231 / 0.118` | `0.2078 / 0.4920` | `2.789` (`51.1%`, `nr 0.690`) |
| `arm-v31-inspan-tan-sq` (`vj4gvghb`) | 1.24435 | 1.22626 (`+0.00258`) | `0.63427` (`0.8132 / 0.6874 / 0.6246`) | 1.28415 | 1.26962 (`+0.00202`) | `0.61616` (`0.7382 / 0.6515 / 0.6101`) | `-0.01374` | `-0.01809` | **`0.696`** `/ -0.072 / 0.0224 / 0.115` | `0.2291 / 0.5711` | `2.847` (`62.4%`, `nr 0.637`) |

- `nonfinite_grads = 0` on both runs.
- **HO 1k–6k (`Δ` vs baseline):** `[1.30466 (+0.00091), 1.27110 (+0.00083), 1.25809 (+0.00231), 1.24913 (+0.00188), 1.24435 (+0.00265), 1.22626 (+0.00258)]`.
- **LU 1k–6k (`Δ` vs baseline):** `[1.33732 (-0.00014), 1.30873 (+0.00160), 1.29632 (+0.00218), 1.28974 (+0.00247), 1.28415 (+0.00300), 1.26962 (+0.00202)]`.
- **HO `loss_by_t` `Δ` @6k (10 uniform bins):** `[+0.0002, +0.0025, +0.0039, +0.0048, +0.0048, +0.0047, +0.0033, +0.0015, +0.0006, -0.0006]`.
- **LU `loss_by_t` `Δ` @6k (10 uniform bins):** `[-0.0003, +0.0022, +0.0039, +0.0045, +0.0049, +0.0038, +0.0031, +0.0020, -0.0004, -0.0034]`.
- **Global `norm_ratio` 1k–6k:** `[0.6788, 0.8291, 0.9154, 0.9651, 0.9814, 0.9861]` (body roles glided to `0.972–0.988`, never slamming `1.000`; `time_mlp.0/2` reached `0.863 / 0.859` vs `1.000` on baseline; `patch_embed` `0.664` vs `0.708`).
- **Global `participation_mean` 1k–6k:** `[0.6003, 0.5537, 0.5519, 0.5601, 0.5708, 0.5711]` (vs baseline `[0.5614, 0.5113, 0.4979, 0.4943, 0.4940, 0.4920]`). Every body role's `participation` climbed monotonically from step 2k to 6k.

## 2. Step-6000 `W_in / W_out` decomposition, bulk-SV retention, and exact gradient capture

Measured on `step_0006000` checkpoints (`W_in = W Q Q^T`, `W_out = W (I − Q Q^T)`, MP edge of half-norm init `W_0` at `std = 0.5 / √fan_in`):

| role (`r`) | base `f_out` | tan `f_out` | base `erank` (`er/r`) | **tan `erank` (`er/r`)** | base `#all > MP` | **tan `#all > MP`** | base `sv_max / W_0` | **tan `sv_max / W_0`** | base `sv_min / W_0` | **tan `sv_min / W_0`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `attn.qkv` (`96`) | `43.8%` | `59.4%` | `97.2` (`1.01×`) | **`158.0` (`1.65×`)** | `118.7` | **`161.3`** | `5.10×` | `3.83×` | `0.62×` | `1.19×` |
| `attn.out` (`64`) | `65.1%` | `78.1%` | `76.8` (`1.20×`) | **`131.9` (`2.06×`)** | `104.2` | **`149.2`** | `4.54×` | `3.93×` | `0.54×` | `1.08×` |
| `attn.w_gate` (`160`) | `61.7%` | `71.7%` | `239.1` (`1.49×`) | **`406.4` (`2.54×`)** | `289.8` | **`411.2`** | `3.69×` | `2.78×` | `0.70×` | `1.44×` |
| `attn.w_down` (`160`) | `66.7%` | `82.7%` | `151.9` (`0.95×`) | **`270.1` (`1.69×`)** | `218.5` | **`333.7`** | `5.63×` | `3.55×` | `0.73×` | `1.35×` |
| `conv.conv_in` (`128`) | `62.0%` | `73.2%` | `191.1` (`1.49×`) | **`323.4` (`2.53×`)** | `234.7` | **`325.8`** | `3.96×` | `3.07×` | `0.70×` | `1.37×` |
| `conv.out` (`64`) | `78.3%` | `85.1%` | `126.4` (`1.98×`) | **`194.1` (`3.03×`)** | `151.7` | **`192.9`** | `3.82×` | `3.22×` | `1.23×` | `1.95×` |
| `conv.w_down` (`160`) | `63.0%` | `80.1%` | `145.3` (`0.91×`) | **`257.1` (`1.61×`)** | `207.7` | **`321.2`** | `6.16×` | `3.95×` | `0.68×` | `1.32×` |
| `time_mlp.2` (`64`) | `30.3%` | `40.9%` | `73.7` (`1.15×`) | **`92.2` (`1.44×`)** | `66.0` | `66.0` | `5.95×` | `5.02×` | `1.21×` | `0.93×` |

*(Representative blocks `blocks.10.*` / `blocks.12.*` / `time_mlp.2` for `sv_max / W_0` and `sv_min / W_0`; role means across all blocks for `f_out`, `erank`, and `#all > MP`.)*

- **Step-6000 exact gradient capture** (two independent `4 × 64` batches, seeds `999` and `1000`, 145 tracked matrices):
  - **Energy capture `‖G Q‖² / ‖G‖²`:** **`0.5181`** (`min 0.1229 / max 0.8298`) vs baseline **`0.4666`** (`0.1310 / 0.8229`), **`+0.0515` higher**.
  - **Norm capture `‖G Q‖ / ‖G‖`:** **`0.7063`** (`min 0.3506 / max 0.9109`) vs baseline **`0.6690`** (`0.3619 / 0.9066`), **`+0.0373` higher**.
  - Selected layers (`energy / norm` vs baseline): `0.conv_in` `0.6183 / 0.7863` (`0.5954 / 0.7707`), `10.out` `0.6557 / 0.8097` (`0.7417 / 0.8612`), `10.w_down` `0.2704 / 0.5197` (`0.2304 / 0.4799`), `22.qkv` `0.8298 / 0.9109` (`0.7552 / 0.8690`), `22.out` `0.6832 / 0.8266` (`0.5795 / 0.7613`), `22.w_down` `0.3799 / 0.6163` (`0.2114 / 0.4598`), `time_mlp.0` `0.4161 / 0.6442` (`0.5848 / 0.7647`), `time_mlp.2` `0.7479 / 0.8636` (`0.8229 / 0.9066`).

## Read

1. **In-span tangential projection (`⊥ W Q`) breaks the Sisyphus ceiling and improves tracker health.**
   - Moving the `O(lr · α)` outward-push tax off `W_out` onto `W_in` made effective weight rank **climb monotonically from step 2k to 6k** on every body role, reaching **`1.61×–3.03× r`** (`+54% to +78%` higher `erank` than baseline; e.g. `w_gate 406`, `conv_in 323`, `w_down 257–270`, `qkv 158`, `out 132`, `conv.out 194`).
   - Exact step-6k gradient capture rose markedly (`0.4666 → 0.5181` energy, `0.6690 → 0.7063` norm; `22.w_down` jumped `+80%` in energy capture `0.211 → 0.380`), and plateau `aim_orthogonal_share` fell (`0.723 → 0.696`, `@6k 0.719 → 0.679`): because `W_out` stops decaying under radial capping, `Q` spends less effort re-chasing eroded modes.
2. **Why `g = rho²` from step 0 still lost `+0.00258` HO / `+0.00202` LU at 6k:**
   - **Random init noise `W_0` was never washed out:** On baseline, `max_norm` radial capping eroded untouched bulk singular values to `0.54–0.73×` of `W_0` (washing out `47–71%` of initial Gaussian noise energy). With `g = rho²` from step 0, body norms never slammed `1.000` (`0.972–0.988`) and untouched bulk SVs stayed at **`1.08–1.44×` `W_0`**, leaving ~`25%` of each matrix's norm budget occupied by random init noise + flat bulk.
   - **Dominant learned modes were choked `30–35%` lower (`sv_max / W_0` `2.78–3.95×` vs `3.69–6.16×`):** Taxing `W_in` from step 1 (`25%` at `rho = 0.5`, `81%` at `rho = 0.9`) capped the principal feature modes that mid-`t` (`0.15–0.65`, `+0.0039` to `+0.0049`) relies on, slowed `time_mlp` arrival (`nr 0.86` vs `1.00`), and shifted extra conditioning load onto untaxed full-space `ada_proj.1` (`SV1 share 62.4%` vs `51.1%`).
3. **Implication for multi-epoch runs (PLAN C5):**
   - On a 6k run from `INIT_SCALE = 0.5`, radial decay's early cleanup of `W_0` and freedom for principal modes to reach `4–6×` MP edge matters more than protecting `W_out`.
   - On a 1-epoch / multi-epoch run (where `W_0` is already washed out and the model is genuinely capacity-limited by `~1.5× r`), a **steeper or ceiling-only / delayed** in-span tangential gate (or smaller `INIT_SCALE` so `W_0` carries negligible energy, plus partial strength `λ < 1` so `sv_max` can still dominate) is worth testing—and can be fused into `usuitrack`'s existing `write_block` measure pass (`W @ Q` replacing Pass 1's `O @ Q^T`) at zero extra HBM reads and zero extra FLOPs.
