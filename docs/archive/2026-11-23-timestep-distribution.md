# The timestep distribution

2026-11-23. Closes the timestep question (PLAN C3). Follows archive 2026-11-23-timestep-sigma-1.

Decided: the training t is logit-normal with logit std 1, shift 1 at 128 px (SPEC §4); the std is no longer a
setting.

Reasons:
- Measured (6000 steps, seed 41, a5; log 2026-11-23-t-uniform-shift-floor): on the score at uniform t, uniform
  training t is behind by 0.0045 held-out and 0.0041 Lunara, and the logit-normal moved to median t 0.7 with a
  quarter of t uniform by 0.0107 and 0.0117, both past the seed spread of about 0.001.
- Measured (same log, by t): uniform t gains 0.005 to 0.008 below t 0.1 and above 0.9 and loses 0.004 to 0.014 from
  t 0.3 to 0.8. The median at 0.7 does not lower the loss at t 0.6 to 0.8 (−0.0015 to +0.0096) and costs 0.013 to
  0.030 from t 0.1 to 0.5.
- The reason the decision takes from it: a draw fitted to the loss by t fits the data, not the geometry of the
  noise path. Where the loss peaks the data is not more learnable, it has more entropy, so samples spent there buy
  little; the shift is for the resolution, not for the loss by t. A shift alone was not run (the median-0.7 arm
  also adds the uniform quarter).
- SD3 trains with the same distribution (logit-normal, std 1).
