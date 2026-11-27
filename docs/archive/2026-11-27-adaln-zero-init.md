# Neutral zero-init on adaLN modulation (PLAN F2)

*Decided* (2026-11-27): both the scale and gate rows of the shared adaLN projection (`ada.1.weight`) and every block's
per-block `table` initialize to exact zero (SPEC §5). `ADALN_STD = 0.02` is removed.

*Measured* (`log/2026-11-27-usui-fixed-bounds-and-conv.md`, `arm/usui-fixed-bounds` and `arm/usui-fixed-conv`):
- Under old relative norm bounds (`norm_bounds = (None, 1.0)`), `ADALN_STD = 0.02` started `(1 + scale)` away from 1
  and artificially pinned `ada.1.weight` at norm `21.72`.
- Under `step_rule="fixed"` with absolute ceiling `√3072 = 55.43`, zero-initialized `ada.1` and `table` start every
  block at exact identity (`1 + scale = 1, gate = 0`), move cleanly from step 1, and grow naturally (`31.50` at
  `usui_lr = 0.0045` up to ceiling `55.43` at `0.009+`) with rising normalized stable rank (`0.026` at step 1000 →
  `0.042` at step 6000 at `4.5e-3`).
