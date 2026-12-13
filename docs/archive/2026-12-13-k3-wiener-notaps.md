# Closure: analytical Wiener slice start and `c_in(t)` readout (closes K3)

**Status:** *Decided* (2026-12-13). Merged into `main` (`0d72ccc`, from `arm/k3-wiener-notaps` `8208a68`); `docs/SPEC.md` updated.

## Decision

Start the residual stream's 128-channel slice at the unit-variance linear clean estimate `s_0 = k(t)·x_t`, `k(t) = (1 − t) / ((1 − t)² + t²)` (RMS `α(t) = (1 − t) / √((1 − t)² + t²) ∈ [0, 1]`, falling to `0` at `t = 1`), and read out `F = c(t)·x_t + c_in(t)·unpatchify((slice − s_0).float())` with `c_in(t) = 1 / √((1 − t)² + t²)` and `s_0` subtracted in model dtype before `.float()`. Zero epilogue slice taps, zero new parameters, unweighted velocity MSE `‖F − T‖²` unchanged.

## Reasons

Evidence: `docs/log/2026-11-28-skips-and-k3-taps.md`, `docs/log/2026-11-29-k3-geometry-and-loss.md`, and `docs/topics/prediction-target.md` (`d768 × 24`, single-run `6k` with `1k` cosine cooldown, `usui_lr = 0.01`, zero-skip blockwise-adaLN trunk `trunk-6k`).

1. **Best overall score and R² with zero new parameters:** `arm/k3-wiener-notaps` edges `trunk-6k` on both held-out (`1.21794`, `−0.00018`, R² `0.63562`) and Lunara (`1.26311`, `−0.00011`, R² `0.61708`), winning `t = 0.65–0.95` on both sets at idle throughput parity (`473.2 img/s`) and preserving exact step-0 bf16 cancellation (`F = c(t)·x_t` bitwise at init).
2. **Clean bounded slice geometry:** Under `c(t)·x_t`, the slice enters at RMS `~2.0` at low `t` (`t → 0`) while `c(t)·x_t + c_in(t)·w` requires writes of RMS `√2` at `t = 0.5`. Starting at `k(t)·x_t` holds the slice start strictly in `[0, 1]` RMS across all `t` (`1.0` at clean `t = 0`, `0.0` at pure noise `t = 1`) and aligns the trunk's writes to the unit-RMS orthogonal target `w = βx − αε` everywhere.
3. **Why taps, reweighted `w`-loss, and online learned I/O gains were rejected:**
   - Epilogue slice taps (`arm/k3-wiener-taps` `62edca9`) piled up `4.09×` input gain at low `t` and lost `+0.00066` HO / `+0.00125` LU against zero skips.
   - Unweighted unit-`w` MSE (`arm/k3-unit-w-loss` `265234b`, weighting `‖F − T‖²` by `1/c_in(t)²`) sharpened both `t` ends (`t = 0.05–0.15` and `t = 0.85–0.95`) at the direct cost of `+0.0019–0.0022` in `t = 0.45–0.65` (`+0.00047 / +0.00012` overall on uniform velocity MSE), proving slow progress at the `t` ends is gradient-weight allocation rather than a numerical barrier.
   - Online learned bounded `in_gain(t)` / `out_gain(t)` (`arm/k3-bounded-inout` `31df060`) won `t = 0.75–0.95` (`−0.0023` HO at `0.95`, `−0.0032` LU at `0.75`) by pushing `in_gain` to `1.30–1.84× k(t)` and shrinking `out_gain` to `0.34–0.86× c_in(t)`, but early moving-scale drag (`+0.008` at step 1k) left it `+0.00084 / +0.00045` behind at 6k.
