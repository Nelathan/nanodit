# The score: the uniform loss only

2026-11-24. Decided: each score set gives the loss and R² (over all, by t, R² by band); the decoder-weighted loss
(the error's spatial frequencies weighted by the decoder's gain) leaves the score (SPEC §8).

Reason: the uniform loss on held-out and on Lunara at 256 px is the main loss runs are decided on.

`objective.spectral_weight` stays for `scripts/probe_target_spectrum.py`, whose numbers it backs. Log notes before
this date carry decoder-weighted columns; they stand as written.
