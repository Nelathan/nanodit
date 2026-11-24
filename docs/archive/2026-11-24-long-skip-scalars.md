# The long skips' weights: two scalars per skip

2026-11-24. Closes the long skips' weighting within PLAN G11 (the stream's scale).

Decided: each of the mirrored long skips adds the early stream by two scalars, one on the slice and one on the meta
channels, from zero, in place of a per-channel weight on the meta channels alone (SPEC §3).

Reasons:
- Measured (6000 steps, seed 41, a5; log 2026-11-24-skip-scalars-chain): two scalars are level with the per-channel
  weights on the plain loss (+0.0003 held-out, +0.0004 Lunara) with 2 parameters per skip instead of 640.
- The slice term is used: the outermost skips learn to subtract the early slice (−0.44 from block 0 into block 23,
  −0.27 from block 1 into 22). The early slice is mostly the linear skip c(t)·x_t, the noisy input, so near the
  output a share of it is taken back out directly.
- A chain of three skips around the thirds instead of the mirrored ones costs in mid t (same log); not taken.
