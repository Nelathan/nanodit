# The training t at σ 1

2026-11-23. Reverses archive 2026-11-18-timestep-sigma (σ 0.7); the timestep question (PLAN C3) stays open on
uniform t and a shift.

Decided: the training t is logit-normal with σ 1, shift 1 at 128 px (SPEC §4).

Reasons:
- Measured (6000 steps, seed 41, a5; log 2026-11-23-a5-sigma1): on the score at uniform t, σ 1 is ahead of σ 0.7 by
  0.0053 held-out and 0.0043 Lunara, past the seed spread of about 0.001; it gains at both ends of t and loses in
  mid-t.
- The earlier decision was read on the score at the midpoints of equal-probability bins of the σ 1 logit-normal,
  t 0.16 to 0.84: a grid that leaves out the ends, where σ 1 gains, and weighs mid-t, where σ 0.7 gains. The score
  now weighs t as the sampler steps it, uniformly (decided 2026-11-22).
- Its run was on a1 without the linear skip; a5 differs in what the ends cost.
