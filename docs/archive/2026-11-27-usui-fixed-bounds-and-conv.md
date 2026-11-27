# UsuiTrack fixed step rule, expected norm ceilings, and full-rank Usui on grouped conv (PLAN G8)

*Decided* (2026-11-27): the trunk switches `UsuiTrack` to `step_rule="fixed"`, absolute Frobenius ceilings
`norm_bounds = (None, √fan_out)` grouped by `fan_out` (`param.shape[-2]`), and trains the grouped 3×3 conv as a
contiguous 3D stacked parameter `[width // 128, 128, 128 × 9]` on full-rank `UsuiTrack` (`r = 128`, per-group ceiling
`√128 = 11.31`; SPEC §3, §5, §6). Short-run reference protocol moves to `usui_lr = 0.01`, `5000` constant-LR steps plus
a `1000`-step cosine cooldown to `1e-5`, judged on annealed loss.

*Measured* (`log/2026-11-27-usui-fixed-bounds-and-conv.md`):
- **Fixed rule + `√fan_out` ceilings + zero-init modulation (`arm/usui-fixed-bounds`, `usui_lr = 0.0045`):** level with
  `a6-base-6k` at 6000 steps (`+0.0005 / +0.0005`, `467.7` vs `469.6` img/s) while enabling true zero-init on `ada.1`
  and rebalancing per-role step scale without tying ceilings to noisy random-init norms.
- **Full-rank Usui on grouped 3×3 conv (`arm/usui-fixed-conv` vs `arm/usui-fixed-bounds` at equal `0.0045`):** wins
  `−0.0020` held-out (all 10/10 held-out `t` bins) and `−0.0012` Lunara (`−0.0015 / −0.0007` vs `a6-base-6k`, 9/10
  held-out `t` bins) at `−1.1%` throughput vs `a6-base-6k` (`464.5` img/s). Fixes unbounded `StochasticAdamW`'s
  `5.25×` conv norm blowup behind scale-invariant `F.rms_norm` (`59.3` → `11.31`) and raises conv normalized stable
  rank `2.0–2.5×` (`0.180 → 0.354–0.451`).
- **4-point LR + 1500-step anneal sweep (`0.0045, 0.006, 0.009, 0.014` → `1e-5`):** constant-LR ranking inverts after
  cooldown (`0.014` reads `+0.0024` worse than `a6-base-6k` and `+0.0039` worse than `4.5e-3` at constant LR, yet lands
  `−0.0101` held-out / `−0.0091` Lunara ahead of `4.5e-3` after anneal, with diminishing returns on held-out above
  `0.009` and strong Lunara gain continuing). `usui_lr = 0.01` is chosen as the balanced trunk setting.

Requires `usuitrack` `lab` (`04bc6b5`, stacked 3D `[k, m, n]` matrices and subspace-only `Molegrad`; kept on local
editable path `../usuitrack` until pushed).
