# Closure: 2-scalar block MLP normalization (`SplitRMSNorm`, closes G12)

**Status:** *Decided* (2026-12-13). Merged into `main` (`f4bb562`, from `arm/mlp-norm-2scalar` `45959aa`); `docs/SPEC.md` updated.

## Decision

Replace `Block.mlp_norm` (`nn.RMSNorm(width)`, `18,432` fallback parameters across 24 blocks) with `SplitRMSNorm`: one shared full-width RMS denominator with two learned fallback scalars `[s_slice, s_meta]` per block (initialized to `ones(2)`, `48` parameters total across 24 blocks).

## Reasons

Evidence: `docs/log/2026-11-28-mlp-norm.md` (`5k + 1k` cooldown on 12-skip blockwise adaLN) and `docs/log/2026-11-29-mlp-2stream-norm.md` (`d768 × 24`, single-run `6k` with `1k` cosine cooldown, `usui_lr = 0.01`, zero-skip blockwise-adaLN trunk `trunk-6k`).

1. **Closes the gap of parameter-free `mlp_norm` while dropping 99.7 % of its parameters:** On 12-skip blockwise adaLN, bare `nn.RMSNorm(width, elementwise_affine=False)` lost `+0.00033` HO / `+0.00116` LU and collapsed `w_down` normalized stable rank (`0.0341 / 0.0368 → 0.0211 / 0.0204`), while removing `mlp_norm` lost `+0.00113` HO / `+0.00166` LU. `SplitRMSNorm` (`48` fallback scalars vs `18,432`) recovers the entire gap, landing level on held-out and ahead on Lunara (`1.21826` HO `+0.00014`, `1.26297` LU `−0.00024`, R² `0.63539 / 0.61700`) with higher `w_down` stable rank (`0.0382 / 0.0423` vs `0.0346 / 0.0360`) and idle throughput parity (`472.6` vs `473.2 img/s`).
2. **Mechanism — two streams over one shared RMS divisor:** The block residual stream couples two different geometries (unnormed `128`-ch image slice vs held unit-RMS `640`-ch meta workspace). A single shared full-width RMS divisor forces both streams onto one scale unless per-stream scales decouple them; with `[s_slice, s_meta]`, learned `|s_slice|` drops to `0.000–0.032` across pure-meta blocks `3–8` and opens to `0.13–0.39` across epilogue printing blocks `10–23`, while keeping the shared denominator dominated by the meta part so quiet tokens still abstain on the slice.
3. **Pre-`w_down` norm rejected:** Placing bare `F.rms_norm` on the SwiGLU hidden vector before `w_down` (`arm/mlp-pre-wdown-norm` `4f210f4`) gained `+1.2%` idle speed (`478.9 img/s`) but lost `+0.00423` HO / `+0.00419` LU because normalizing *after* `silu(w_gate y) * w_up y` re-inflates quiet tokens to unit RMS and destroys per-token MLP abstention (unlike conv and attention, whose per-token gates `C` and `σ(W_g h)` sit *after* their norms).
