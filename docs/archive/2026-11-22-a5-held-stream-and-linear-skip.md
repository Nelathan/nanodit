# a5: the held meta stream, long skips and the linear skip

2026-11-22. Closes the t-dependent skip (PLAN K1) and long skips (PLAN M2), and the stream-scale question's stream
part (PLAN G11); the adaLN tables stay open under G11.

Decided: architecture a5 is a4 with three changes (SPEC §3).
- A branch reads the slice raw and the meta channels RMS-normed on their own; the meta channels are normed back to
  unit RMS after every write.
- Long skips: the meta channels after block i are added before block depth − 1 − i by a per-channel weight from zero.
- The slice starts at the linear skip c(t)·x_t, c(t) = 2(1 − t)² / ((1 − t)² + t²).

Reasons:
- Measured (6000 steps, seed 41; logs 2026-11-22-stream-arms, 2026-11-22-skip-arms): the three together are ahead
  of a4 by 0.009 to 0.0095 on the held-out and Lunara scores, on both grids, past the seed spread of about 0.001.
  Holding the meta channels gains in mid-t; long skips add −0.003 to −0.004 at t 0.35–0.65, unresolved overall; the
  linear skip gains at low t; the three close to additive.
- The held stream ends the meta part's growth by construction: a write's weight against it is its gate, and the
  slice's share of every read is fixed (log 2026-11-21-stream-scale).

Not taken:
- c_out on the slice's writes: within 0.0015 of the linear skip at every t (log 2026-11-22-skip-arms).
- The learned skip: learns most of c(t), behind the fixed one at low t (log 2026-11-22-skip-arms).
- The split read alone, without holding the meta channels: behind the held stream on all four scores, not
  resolved on Lunara (log 2026-11-22-stream-arms).

The arms stay on their branches: `arm/held-meta-skips-linear-skip` (`e271f72`, merged), `arm/linear-skip-cout`
(`1f224f3`), `arm/learned-skip` (`fe49426`).
