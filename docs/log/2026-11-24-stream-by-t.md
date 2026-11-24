# The slice and the meta channels through depth, by t: a5 after one pass, and a5 at 8 blocks

`scripts/probe_stream.py RUN_DIR STEP 64` on CPU over the first 64 held-out rows at the score's 10 t, seven of them
shown:

- `a5-1ep` step 32173, from the commit it trained on, `dac6799` (24 blocks; long skips on the meta channels by a
  per-channel weight).
- `a5-d8-group128-6k` step 6000, from `arm/conv-lr` `27a8648` (8 blocks, the conv over groups of 128).

Per block's output: the slice's RMS, and the meta channels' per-token part (the RMS of the meta channels about their
mean over an image's tokens). The meta channels are held at unit RMS, so the rest of their RMS is the common mode
(the per-image mean); the probe printed the meta RMS as 1.00 after every block. The `embed` row is the probe's read
after the patch embed, before the slice's c(t) and the hold. The target's RMS heads the first table; the second
table's rows and noise are the same.

## a5-1ep, 24 blocks

| Row | Part | t 0.05 | 0.25 | 0.45 | 0.65 | 0.75 | 0.85 | 0.95 |
|---|---|---|---|---|---|---|---|---|
| target | RMS | 2.257 | 1.984 | 1.718 | 1.460 | 1.336 | 1.217 | 1.104 |
| embed | meta per-token | 0.99 | 0.82 | 0.73 | 0.74 | 0.79 | 0.86 | 0.95 |
| 0 conv | slice | 1.99 | 1.49 | 0.88 | 0.35 | 0.17 | 0.06 | 0.02 |
| 0 conv | meta per-token | 0.57 | 0.59 | 0.53 | 0.44 | 0.41 | 0.38 | 0.36 |
| 2 attn | slice | 1.98 | 1.47 | 0.88 | 0.35 | 0.18 | 0.08 | 0.03 |
| 2 attn | meta per-token | 0.44 | 0.52 | 0.43 | 0.29 | 0.24 | 0.20 | 0.16 |
| 13 conv | slice | 1.96 | 1.47 | 0.90 | 0.38 | 0.20 | 0.10 | 0.05 |
| 13 conv | meta per-token | 0.53 | 0.67 | 0.63 | 0.49 | 0.37 | 0.26 | 0.20 |
| 18 attn | slice | 1.97 | 1.52 | 1.02 | 0.54 | 0.36 | 0.23 | 0.18 |
| 18 attn | meta per-token | 0.50 | 0.61 | 0.57 | 0.47 | 0.38 | 0.27 | 0.22 |
| 23 conv | slice | 2.01 | 1.66 | 1.31 | 0.90 | 0.69 | 0.52 | 0.42 |
| 23 conv | meta per-token | 0.47 | 0.61 | 0.56 | 0.46 | 0.38 | 0.30 | 0.25 |

## a5-d8-group128-6k, 8 blocks

| Row | Part | t 0.05 | 0.25 | 0.45 | 0.65 | 0.75 | 0.85 | 0.95 |
|---|---|---|---|---|---|---|---|---|
| 0 conv | slice | 1.99 | 1.49 | 0.88 | 0.34 | 0.16 | 0.06 | 0.02 |
| 0 conv | meta per-token | 0.66 | 0.70 | 0.66 | 0.56 | 0.51 | 0.45 | 0.37 |
| 4 conv | slice | 1.99 | 1.51 | 0.94 | 0.41 | 0.22 | 0.10 | 0.06 |
| 4 conv | meta per-token | 0.39 | 0.56 | 0.50 | 0.34 | 0.23 | 0.14 | 0.09 |
| 7 conv | slice | 2.01 | 1.63 | 1.26 | 0.86 | 0.66 | 0.51 | 0.41 |
| 7 conv | meta per-token | 0.59 | 0.62 | 0.54 | 0.43 | 0.36 | 0.28 | 0.21 |

## Read

- **Above t 0.8 the slice is a few hundredths to a tenth of the meta channels' RMS through the first half of the
  network**: 0.02 to 0.05 at t 0.95 and 0.06 to 0.10 at t 0.85 up to block 13 of 24, against 1. It starts at
  c(t)·x_t (SPEC §3) and the prediction is written in
  the last third (0.42 at the end against a target of 1.10).
- **Above t 0.8 the meta channels are almost all common mode**: their per-token part falls from 0.95 at the patch
  embed to 0.36 after block 0 and to 0.16 to 0.25 from block 2 on (a held RMS of 1, so the common mode is 0.97 to
  0.99). Below t 0.5 the per-token part stays at 0.43 to 0.67 from block 0 on.
- **8 blocks show the same shape**; the per-token meta part at t 0.95 falls to 0.09 by block 4 and is 0.21 at
  block 7.
