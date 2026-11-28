# Closure: remove all 12 mirrored long skips

**Status:** *Decided* (2026-11-28). Merged into `main` (`2cd33bc`, from `arm/no-skips` `f6efbec`); `docs/SPEC.md` updated.

## Decision

Remove `self.skips` and all 12 mirrored U-Net long skips (`11 − i → 12 + i`) from `DiT`, leaving a plain sequential 24-block residual stream with no layer-to-layer long skips.

## Reasons

Evidence: `docs/log/2026-11-28-skips-and-k3-taps.md` (`d768 × 24`, `5k` constant lr + `1k` cosine cooldown, `usui_lr = 0.01`, on the blockwise-adaLN trunk).

1. **Better on both datasets at every eval step:** `arm/no-skips` beat the 12-skip trunk (`arm-perblock-ada-tanh`) at every step `1k..6k` on both held-out 128 px (`1.21820` vs `1.21911`, `−0.00091` at 6k annealed; `−0.00104` at 5k) and Lunara 256 px (`1.26306` vs `1.26328`, `−0.00022` at 6k; `−0.00095` at 5k), winning 9 of 10 `t`-bins on held-out and `t = 0.05–0.55` on Lunara.
2. **Mechanism:** CPU stream and slice probes (`scripts/probe_stream.py`, `scripts/probe_slice_read.py`) showed the static mirrored slice skips inflated `c(t)·x_t` from `2.00` up to `3.33` RMS by block 19 (`+66%`) before subtracting it back down (`−0.21, −0.36`) at blocks 22–23. Without skips, three clean depth phases emerge natively under blockwise adaLN (prologue `0–2`, pure-meta work `3–9`, epilogue printing `10–23`), and per-block read gains (`gain_a`, `gain_m`) adapt the slice scale across depth and `t` without static skip interference.
3. **Sparse meta taps did not beat zero skips:** 3 `t`-conditioned bounded prologue→epilogue meta-only taps (`arm/sparse-meta-taps` `d91c79a`, `embed → 22`, `blk 2 → 18`, `blk 6 → 14`) opened strongly (`+0.32 → +0.03`, `+0.998–1.000`, `+0.665–0.967`) yet landed behind `arm/no-skips` on both sets (`1.21841` HO, `1.26359` LU).
4. **Simpler and faster:** removes 12 uncompiled `torch.cat + hold` skip ops between compiled blocks, deletes the degenerate `11 → 12` adjacent meta skip (`FACTS.md`), drops 24 fallback scalars, and raises throughput by `+1.0–2.6%` (`470.9 / 463.8` vs `459.1 / 459.3 img/s`).
