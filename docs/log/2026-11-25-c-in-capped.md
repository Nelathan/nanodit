# a5 at 6000 steps: the slice starting at min(c(t), c_in(t))·x_t

- `a5-c-in-capped-6k`, `arm/c-in-capped` `0ce6307`: `arm/c-in` (log 2026-11-24-c-in) with the slice's start scale
  min(c(t), c_in(t)): c_in(t) = 1/√((1−t)² + t²), x_t at unit RMS, below t ≈ 0.4, where c(t) is larger, and main's
  c(t) above it; the read-out adds (c(t) − min(c(t), c_in(t)))·x_t in fp32, zero above the crossing. No new
  parameters; config and seed 41 as in the references.
- References: `a5-skip-scalars-6k` (main's model before the grouped conv; the slice starts at c(t)·x_t) and
  `a5-c-in-6k`.

The loss is the uniform loss of the score (SPEC §8), from `score.jsonl` and `score_lunara.jsonl` in the run
directories. Throughput: median `imgs_per_s` in `train.jsonl` from step 500 on, 494, against 493 for the reference.

## Score by step

| Step | 1000 | 2000 | 3000 | 4000 | 5000 | 6000 |
|---|---|---|---|---|---|---|
| capped, held-out | 1.3256 | 1.2906 | 1.2736 | 1.2617 | 1.2538 | 1.2478 |
| Δ reference | +0.0001 | +0.0013 | +0.0013 | +0.0011 | +0.0018 | +0.0010 |
| Δ c_in | +0.0011 | +0.0011 | +0.0011 | +0.0013 | +0.0014 | +0.0012 |
| capped, Lunara | 1.3567 | 1.3244 | 1.3105 | 1.3010 | 1.2935 | 1.2880 |
| Δ reference | +0.0003 | +0.0006 | +0.0006 | +0.0007 | +0.0015 | +0.0009 |
| Δ c_in | +0.0008 | +0.0001 | +0.0015 | +0.0010 | +0.0023 | +0.0003 |

## By t

Δ in each tenth of t; against the reference at every score, against `a5-c-in-6k` at 6000.

| Step | Set | Against | 0–0.1 | 0.1–0.2 | 0.2–0.3 | 0.3–0.4 | 0.4–0.5 | 0.5–0.6 | 0.6–0.7 | 0.7–0.8 | 0.8–0.9 | 0.9–1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1000 | held-out | reference | −0.0004 | +0.0005 | +0.0013 | +0.0009 | +0.0003 | −0.0000 | −0.0003 | −0.0007 | −0.0004 | +0.0000 |
| 2000 | held-out | reference | −0.0012 | +0.0011 | +0.0030 | +0.0028 | +0.0028 | +0.0020 | +0.0007 | +0.0008 | +0.0007 | +0.0003 |
| 3000 | held-out | reference | −0.0032 | +0.0013 | +0.0036 | +0.0035 | +0.0035 | +0.0023 | +0.0010 | +0.0005 | +0.0007 | +0.0004 |
| 4000 | held-out | reference | −0.0047 | +0.0016 | +0.0041 | +0.0040 | +0.0035 | +0.0022 | +0.0008 | +0.0001 | −0.0002 | −0.0002 |
| 5000 | held-out | reference | −0.0023 | +0.0020 | +0.0041 | +0.0038 | +0.0038 | +0.0025 | +0.0011 | +0.0008 | +0.0012 | +0.0011 |
| 6000 | held-out | reference | −0.0016 | +0.0015 | +0.0032 | +0.0032 | +0.0035 | +0.0017 | +0.0005 | −0.0004 | −0.0011 | −0.0003 |
| 6000 | held-out | c_in | +0.0012 | +0.0022 | +0.0032 | +0.0032 | +0.0033 | +0.0014 | −0.0008 | −0.0009 | −0.0002 | −0.0005 |
| 1000 | Lunara | reference | −0.0008 | +0.0001 | +0.0008 | +0.0004 | +0.0002 | +0.0001 | +0.0002 | +0.0003 | +0.0001 | +0.0010 |
| 2000 | Lunara | reference | −0.0010 | +0.0005 | +0.0025 | +0.0029 | +0.0029 | +0.0019 | +0.0005 | +0.0000 | −0.0015 | −0.0021 |
| 3000 | Lunara | reference | −0.0020 | +0.0004 | +0.0023 | +0.0029 | +0.0029 | +0.0016 | −0.0005 | −0.0017 | −0.0006 | +0.0003 |
| 4000 | Lunara | reference | −0.0036 | +0.0007 | +0.0030 | +0.0040 | +0.0039 | +0.0024 | −0.0009 | −0.0025 | −0.0003 | +0.0007 |
| 5000 | Lunara | reference | −0.0022 | +0.0008 | +0.0029 | +0.0031 | +0.0032 | +0.0022 | +0.0013 | +0.0012 | +0.0016 | +0.0012 |
| 6000 | Lunara | reference | −0.0014 | +0.0004 | +0.0022 | +0.0030 | +0.0035 | +0.0025 | +0.0009 | −0.0014 | −0.0011 | +0.0002 |
| 6000 | Lunara | c_in | +0.0011 | +0.0020 | +0.0028 | +0.0030 | +0.0027 | +0.0012 | −0.0014 | −0.0030 | −0.0025 | −0.0025 |

## The linear part of F

`scripts/probe_linear_skip.py RUN_DIR 6000 256`, CPU, from `0ce6307`, as in log 2026-11-24-c-in; the output is
`probe_linear_skip_6000.txt` in the run directory.

| t | 0.05 | 0.15 | 0.25 | 0.35 | 0.45 | 0.55 | 0.65 | 0.75 | 0.85 | 0.95 |
|---|---|---|---|---|---|---|---|---|---|---|
| true | +1.000 | +0.962 | +0.847 | +0.627 | +0.297 | −0.097 | −0.469 | −0.748 | −0.914 | −0.988 |
| capped | +0.997 | +0.964 | +0.850 | +0.630 | +0.297 | −0.095 | −0.463 | −0.745 | −0.912 | −0.987 |

## The skip scalars at 6000

Innermost (block 11 into 12) to outermost (block 0 into 23); the arm's in `a5-c-in-capped-6k/skip_scalars.txt`, the
reference's and c_in's slice scalars from log 2026-11-24-c-in.

| Source → receiver | 11→12 | 10→13 | 9→14 | 8→15 | 7→16 | 6→17 | 5→18 | 4→19 | 3→20 | 2→21 | 1→22 | 0→23 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| reference, slice | 0.018 | 0.048 | 0.098 | 0.168 | 0.116 | 0.106 | 0.087 | 0.061 | −0.042 | −0.049 | −0.268 | −0.443 |
| c_in, slice | −0.032 | −0.007 | 0.039 | 0.094 | 0.089 | 0.113 | 0.036 | 0.036 | 0.022 | −0.011 | −0.171 | −0.258 |
| capped, slice | 0.022 | 0.059 | 0.106 | 0.155 | 0.119 | 0.115 | 0.064 | 0.049 | −0.050 | −0.053 | −0.320 | −0.449 |
| capped, meta | 1.539 | 0.235 | 0.093 | −0.045 | 0.043 | 0.117 | 0.256 | −0.030 | 0.152 | 0.158 | 0.234 | 0.064 |

Sums of the slice scalars, blocks 13–19 and 20–23: the arm +0.667 and −0.872; the reference +0.684 and −0.802, c_in
+0.400 and −0.418 (log 2026-11-24-c-in).

## The slice each block reads

`scripts/probe_slice_read.py RUN_DIR 6000 64`, CPU, the script from `4699a4a` on the arm's code at `0ce6307`: the
writes so far (blocks and skips) entering each block, as RMS / slope on the start / cosine with T − c(t)·x_t. The
start's RMS is 1.05 at t 0.05 and 0.25 (c_in there), 0.05 at t 0.85 and 0.01 at t 0.95 (c(t) there). Each run's output is
`probe_slice_read_6000.txt` in its run directory; c_in's cells at t 0.25 from `a5-c-in-6k`'s.

| Into | t 0.05 | t 0.25 | t 0.25, c_in | t 0.85 | t 0.95 |
|---|---|---|---|---|---|
| 12 | 0.052/+0.04/+0.01 | 0.085/+0.03/+0.16 | 0.097/−0.03/+0.13 | 0.040/+0.18/+0.25 | 0.034/+1.37/+0.20 |
| 15 | 0.399/+0.37/+0.01 | 0.429/+0.37/+0.13 | 0.195/+0.09/+0.21 | 0.082/+0.59/+0.28 | 0.060/+2.28/+0.25 |
| 18 | 0.757/+0.71/+0.01 | 0.797/+0.68/+0.17 | 0.475/+0.31/+0.25 | 0.158/+0.83/+0.33 | 0.120/+2.60/+0.30 |
| 21 | 0.754/+0.71/+0.02 | 0.865/+0.70/+0.24 | 0.604/+0.41/+0.30 | 0.313/+0.92/+0.38 | 0.238/+2.49/+0.34 |
| 22 | 0.442/+0.40/+0.03 | 0.640/+0.40/+0.34 | 0.538/+0.23/+0.39 | 0.338/+0.59/+0.39 | 0.260/+1.80/+0.35 |
| 23 | 0.137/−0.02/+0.09 | 0.525/+0.00/+0.45 | 0.506/+0.02/+0.44 | 0.450/+0.41/+0.42 | 0.354/+1.86/+0.37 |
| out | 0.142/+0.00/+0.11 | 0.580/+0.04/+0.47 | 0.573/+0.03/+0.48 | 0.513/+0.45/+0.42 | 0.402/+1.32/+0.38 |

## Read

Δ is the arm's loss minus the other's; positive is behind.

- **Behind overall**: +0.0010 / +0.0009 against the reference at 6000, behind at every score on both sets; behind
  c_in at every score, by 0.0001 to 0.0023.
- **The top of t comes back to the reference**: t 0.9–1 within 0.0011 of the reference at every score on held-out,
  and within 0.0021 on Lunara, −0.0003 / +0.0002 at 6000; ahead of c_in there at 6000 by 0.0005 / 0.0025.
- **The low-t gain shrinks**: t 0–0.1 ahead of the reference by 0.0004 to 0.0047, 0.0016 / 0.0014 at 6000, against
  c_in's 0.0028 / 0.0025 at 6000.
- **It loses in t 0.1–0.5, on both sides of the crossing**: behind the reference in t 0.1–0.2 at every score (+0.0001
  to +0.0020); in t 0.2–0.4, where its start is c_in's, by 0.0028 to 0.0041 on held-out and 0.0022 to 0.0040 on
  Lunara at every score from 2000, and behind c_in there at 6000 by 0.0028 to 0.0032; in t 0.4–0.5, where its start
  is main's, by 0.0028 to 0.0038 and 0.0029 to 0.0039 from 2000.
- **The skips' slice scalars are near the reference's**: they sum to +0.667 / −0.872, against the reference's
  +0.684 / −0.802 and c_in's +0.40 / −0.42. At t 0.25, with the start 1.05 on both arms, the writes entering blocks
  15–21 have slope 0.37 to 0.77 on the start against 0.09 to 0.41 under c_in, at cosine 0.13 to 0.24 with the
  residual target against 0.21 to 0.30; after the last block the two are alike (0.58 at +0.47 against 0.57 at
  +0.48).
- **F's linear part is right**: within 0.006 of the true slope at every t.
