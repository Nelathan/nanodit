# Blockwise bottleneck adaLN replaces shared adaLN + per-block tables (closes PLAN G11 and J7)

*Decided* (2026-11-28, merged to `main` `e29f7d8` from `arm/perblock-ada-tanh` `b4843f8`). Evidence:
`log/2026-11-28-tables-replacement.md`.

## Decision

Shared `ada.1` (`[3072, 768]`) and all 24 unbounded AdamW per-block tables (`73,728` params) are removed and replaced by
**blockwise bottleneck adaLN**:

- `ada_proj`: `SiLU → Linear(width, 32) → F.rms_norm(..., (32,))` (`24,576` full-rank Usui weight, `32` fallback bias
  scalars, ceiling `√32`).
- `ada_blocks`: one 3-D stacked full-rank Usui parameter `[depth, 4 × width, 32]` (`2,359,296` params at d768×24,
  zero-init, ceiling `√(4 × width)` per block slice; net `−49,120` parameters vs shared `ada.1 + tables`).
- Per block and per channel: bounded positive read gains `(1 + tanh(0.5 · scale))² ∈ (0, 4)` (`1` with unit slope at
  `0`) and bounded write gates `tanh(gate) ∈ (−1, 1)` (`0` with unit slope at `0`), with the existing 2-arg additive
  `Block.write` (raw additive on the slice, additive + `hold` on meta).

## Reason

1. **Scalar per-block bases cannot replace per-channel modulation.** Both `arm/simple-tables-v2` (`+0.01305` HO /
   `+0.01182` LU) and `arm/tables-tread-ema` (`+0.00908` / `+0.00738`) lose heavily in mid-`t`.
2. **Depth-dependent `t`-curves beat shared `ada.1 + static table`.** Early blocks read raw `c(t)·x_t` while late blocks
   read an already-formed prediction; shared `ada.1` (`stable_rank = 0.0446`) plus static tables cannot vary the `t`
   profile by depth. Per-block Usui bottleneck projection alone (`arm/perblock-ada-raw`) wins `−0.00462` HO /
   `−0.00499` LU at `+1.4–2.3 %` throughput (`r = 32` hits the fused polar kernel).
3. **Bounds on read gains and write gates add a second large gain and eliminate runaway channels.** Unbounded per-block
   modulation pushes 20–42 % of gate channels past `1.0` (`max |g| = 7.06`); bounding read gains and write gates
   (`arm/perblock-ada-tanh`) adds a further `−0.00307` HO / `−0.00379` LU to reach `−0.00769` HO (`1.21911`) /
   `−0.00878` LU (`1.26328`), ahead in all 10 `t` bins and all three spatial-frequency bands at `+0.4–1.3 %` throughput.
4. **Additive held meta beats the `(1 − α²)` EMA meta residual on OOD 256 px.** `arm/perblock-ada-tanh` ties
   `arm/perblock-ada-ema` on held-out 128 px (`1.21911` vs `1.21919`) and leads on Lunara 256 px (`−0.00152` overall —
   within the `~0.002` single-seed spread, but concentrated cleanly at `t = 0.65–0.85`, `−0.0035` to `−0.0064`, and
   low-frequency R² `0.7413` vs `0.7357`), keeping simpler 2-arg `Block.write` semantics and lower block-22 `mlp_norm`
   max (`2.39` vs `3.55`).
