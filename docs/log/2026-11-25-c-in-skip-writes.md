# a5 at 6000 steps: the c_in start, the long skips carrying only the early slice's writes

- `a5-c-in-skip-writes-6k`, `arm/c-in-skip-writes` `60b2651`: `arm/c-in` (log 2026-11-24-c-in; the slice starts at
  c_in(t)·x_t, the read-out adds (c(t) − c_in(t))·x_t) with each mirrored skip adding its slice scalar times the early
  slice minus the slice's start, so no skip carries any part of x_t. No new parameters; config and seed 41 as in the
  references.
- References: `a5-skip-scalars-6k` (main's model before the grouped conv; the slice starts at c(t)·x_t) and
  `a5-c-in-6k`.

The loss is the uniform loss of the score (SPEC §8), from `score.jsonl` and `score_lunara.jsonl` in the run
directories.

## Score by step

| Step | 1000 | 2000 | 3000 | 4000 | 5000 | 6000 |
|---|---|---|---|---|---|---|
| skip-writes, held-out | 1.3239 | 1.2888 | 1.2718 | 1.2605 | 1.2520 | 1.2464 |
| Δ reference | −0.0016 | −0.0005 | −0.0005 | −0.0001 | −0.0000 | −0.0003 |
| Δ c_in | −0.0007 | −0.0007 | −0.0007 | +0.0001 | −0.0004 | −0.0001 |
| skip-writes, Lunara | 1.3556 | 1.3237 | 1.3085 | 1.2998 | 1.2909 | 1.2876 |
| Δ reference | −0.0009 | −0.0000 | −0.0015 | −0.0004 | −0.0011 | +0.0005 |
| Δ c_in | −0.0004 | −0.0006 | −0.0006 | −0.0002 | −0.0003 | −0.0001 |

Throughput: median 492 images/s from step 500 on, against 493 for the reference. `a5-c-in-6k`'s 480 ran on
CPython 3.15.2, this arm and the reference on 3.14.10 (`wandb-metadata.json` in each run directory).

## By t

Δ in each tenth of t; against the reference at every score, against `a5-c-in-6k` at 6000.

| Step | Set | Against | 0–0.1 | 0.1–0.2 | 0.2–0.3 | 0.3–0.4 | 0.4–0.5 | 0.5–0.6 | 0.6–0.7 | 0.7–0.8 | 0.8–0.9 | 0.9–1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1000 | held-out | reference | −0.0029 | −0.0015 | −0.0007 | −0.0019 | −0.0041 | −0.0044 | −0.0010 | +0.0001 | +0.0003 | +0.0003 |
| 2000 | held-out | reference | −0.0040 | −0.0007 | +0.0010 | +0.0004 | −0.0017 | −0.0024 | −0.0007 | +0.0006 | +0.0007 | +0.0017 |
| 3000 | held-out | reference | −0.0061 | −0.0012 | +0.0006 | +0.0002 | −0.0007 | −0.0017 | +0.0001 | −0.0001 | +0.0010 | +0.0034 |
| 4000 | held-out | reference | −0.0041 | −0.0013 | +0.0007 | +0.0006 | −0.0001 | −0.0008 | +0.0006 | +0.0008 | −0.0001 | +0.0026 |
| 5000 | held-out | reference | −0.0032 | −0.0007 | +0.0007 | +0.0008 | +0.0008 | +0.0003 | +0.0011 | −0.0002 | −0.0009 | +0.0008 |
| 6000 | held-out | reference | −0.0030 | −0.0007 | +0.0002 | +0.0006 | +0.0005 | +0.0001 | +0.0011 | +0.0003 | −0.0016 | −0.0006 |
| 6000 | held-out | c_in | −0.0002 | +0.0000 | +0.0001 | +0.0006 | +0.0003 | −0.0002 | −0.0002 | −0.0003 | −0.0008 | −0.0007 |
| 1000 | Lunara | reference | −0.0034 | −0.0017 | −0.0007 | −0.0011 | −0.0028 | −0.0033 | −0.0010 | +0.0013 | +0.0005 | +0.0032 |
| 2000 | Lunara | reference | −0.0037 | −0.0015 | +0.0007 | +0.0016 | +0.0004 | −0.0003 | +0.0012 | +0.0021 | −0.0002 | −0.0005 |
| 3000 | Lunara | reference | −0.0049 | −0.0017 | −0.0007 | −0.0001 | −0.0012 | −0.0015 | −0.0019 | −0.0025 | −0.0018 | +0.0013 |
| 4000 | Lunara | reference | −0.0037 | −0.0018 | −0.0002 | +0.0011 | +0.0006 | +0.0001 | −0.0009 | −0.0015 | −0.0003 | +0.0020 |
| 5000 | Lunara | reference | −0.0033 | −0.0015 | −0.0003 | +0.0008 | +0.0008 | +0.0007 | −0.0012 | −0.0033 | −0.0026 | −0.0006 |
| 6000 | Lunara | reference | −0.0028 | −0.0013 | −0.0004 | +0.0003 | +0.0008 | +0.0013 | +0.0016 | +0.0010 | +0.0013 | +0.0030 |
| 6000 | Lunara | c_in | −0.0003 | +0.0003 | +0.0002 | +0.0003 | −0.0001 | −0.0000 | −0.0007 | −0.0007 | −0.0002 | +0.0003 |

`a5-c-in-6k`'s top bin against the reference at 1000–6000 (log 2026-11-24-c-in): held-out +0.0017, +0.0029,
+0.0049, +0.0033, +0.0025, +0.0002; Lunara +0.0044, +0.0011, +0.0026, +0.0023, +0.0009, +0.0027.

## The linear part of F

`scripts/probe_linear_skip.py RUN_DIR 6000 256`, CPU, from `60b2651`: the slope of F − x_t on x_t over the first 256
held-out rows with the score's noise, against the true slope c(t) − 1 for these latents.

| t | 0.05 | 0.15 | 0.25 | 0.35 | 0.45 | 0.55 | 0.65 | 0.75 | 0.85 | 0.95 |
|---|---|---|---|---|---|---|---|---|---|---|
| true | +1.000 | +0.962 | +0.847 | +0.627 | +0.297 | −0.097 | −0.469 | −0.748 | −0.914 | −0.988 |
| skip-writes | +1.005 | +0.973 | +0.861 | +0.648 | +0.318 | −0.081 | −0.455 | −0.741 | −0.911 | −0.990 |

## The skip scalars at 6000

Innermost (block 11 into 12) to outermost (block 0 into 23); the arm's in
`a5-c-in-skip-writes-6k/skip_scalars.txt`, `a5-c-in-6k`'s in `a5-c-in-6k/skip_scalars.txt`.

| Source → receiver | 11→12 | 10→13 | 9→14 | 8→15 | 7→16 | 6→17 | 5→18 | 4→19 | 3→20 | 2→21 | 1→22 | 0→23 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| c_in, slice | −0.032 | −0.007 | 0.039 | 0.094 | 0.089 | 0.113 | 0.036 | 0.036 | 0.022 | −0.011 | −0.171 | −0.258 |
| skip-writes, slice | −0.443 | −0.307 | −0.188 | −0.052 | −0.013 | 0.002 | 0.001 | −0.011 | 0.007 | 0.011 | −0.007 | −0.006 |
| c_in, meta | 1.625 | 0.173 | −0.068 | −0.125 | 0.195 | −0.003 | 0.264 | 0.029 | 0.136 | 0.038 | 0.299 | −0.028 |
| skip-writes, meta | 2.047 | 0.237 | −0.087 | −0.106 | 0.139 | 0.013 | 0.204 | 0.058 | 0.085 | 0.049 | 0.277 | −0.060 |

## The slice each block reads

`scripts/probe_slice_read.py RUN_DIR 6000 64`, CPU, each arm from its own commit: the slice entering each block,
split into its start (c_in(t)·x_t on both arms) and the writes so far (blocks and skips). Each cell: the writes' RMS
/ their slope on the start / their cosine with T − c(t)·x_t, the part of the target the linear prediction leaves.
The start's RMS is 1.05, 1.03, 1.00 and 1.00 at the four t. `out` is the slice after the last block.

| Into | t 0.05, c_in | t 0.05, skip-writes | t 0.45, c_in | t 0.45, skip-writes | t 0.85, c_in | t 0.85, skip-writes | t 0.95, c_in | t 0.95, skip-writes |
|---|---|---|---|---|---|---|---|---|
| 3 | 0.015/+0.00/−0.01 | 0.177/−0.03/+0.01 | 0.027/−0.00/+0.08 | 0.310/−0.10/+0.02 | 0.018/+0.00/+0.19 | 0.183/−0.05/−0.00 | 0.017/+0.00/+0.15 | 0.135/−0.02/+0.03 |
| 6 | 0.019/+0.00/−0.01 | 0.333/−0.06/+0.01 | 0.032/−0.00/+0.07 | 0.574/−0.15/+0.04 | 0.020/+0.00/+0.23 | 0.368/−0.07/+0.03 | 0.022/+0.00/+0.22 | 0.272/−0.03/+0.07 |
| 9 | 0.022/+0.00/−0.01 | 0.506/−0.08/+0.01 | 0.038/−0.01/+0.09 | 0.828/−0.17/+0.06 | 0.025/+0.00/+0.25 | 0.538/−0.07/+0.07 | 0.030/+0.00/+0.25 | 0.425/−0.03/+0.11 |
| 12 | 0.043/−0.03/+0.01 | 0.284/−0.04/+0.01 | 0.125/−0.04/+0.19 | 0.480/−0.09/+0.10 | 0.049/−0.03/+0.21 | 0.313/−0.04/+0.11 | 0.050/−0.03/+0.23 | 0.255/−0.02/+0.16 |
| 15 | 0.116/+0.10/+0.02 | 0.037/+0.00/+0.03 | 0.246/+0.08/+0.33 | 0.220/−0.00/+0.32 | 0.125/+0.10/+0.20 | 0.059/+0.00/+0.28 | 0.123/+0.10/+0.17 | 0.048/+0.00/+0.28 |
| 18 | 0.370/+0.34/+0.02 | 0.085/−0.01/+0.06 | 0.555/+0.31/+0.38 | 0.455/−0.03/+0.42 | 0.395/+0.35/+0.16 | 0.168/−0.00/+0.31 | 0.383/+0.35/+0.13 | 0.132/−0.00/+0.30 |
| 21 | 0.441/+0.41/+0.02 | 0.103/+0.00/+0.08 | 0.749/+0.41/+0.45 | 0.619/+0.02/+0.52 | 0.517/+0.41/+0.24 | 0.303/+0.01/+0.37 | 0.475/+0.40/+0.18 | 0.232/+0.00/+0.34 |
| 22 | 0.278/+0.24/+0.04 | 0.114/+0.00/+0.09 | 0.728/+0.24/+0.53 | 0.684/+0.02/+0.55 | 0.421/+0.25/+0.32 | 0.336/+0.01/+0.38 | 0.364/+0.24/+0.27 | 0.259/−0.00/+0.35 |
| 23 | 0.119/−0.01/+0.10 | 0.117/+0.01/+0.09 | 0.751/+0.04/+0.58 | 0.752/+0.06/+0.58 | 0.442/+0.01/+0.41 | 0.436/+0.02/+0.41 | 0.354/−0.01/+0.37 | 0.341/+0.00/+0.37 |
| out | 0.131/−0.00/+0.11 | 0.130/+0.01/+0.11 | 0.849/+0.06/+0.60 | 0.850/+0.08/+0.60 | 0.508/+0.02/+0.42 | 0.504/+0.02/+0.42 | 0.405/−0.01/+0.38 | 0.394/+0.00/+0.38 |

## Read

- **Level overall**: within 0.0007 of `a5-c-in-6k` at every score on both sets and within 0.0016 of the reference;
  at 6000 −0.0003 / +0.0005 against the reference, −0.0001 / −0.0001 against c_in. Throughput level with the
  reference; `a5-c-in-6k`'s 2.7 % lower throughput is not separable from its interpreter.
- **It keeps c_in's low-t gain**: ahead of the reference in t 0–0.1 at every score, by 0.0029 to 0.0061 on held-out and
  0.0028 to 0.0049 on Lunara.
- **The top of t is behind on Lunara at 6000**: t 0.9–1 against the reference is +0.0030 on Lunara (behind at four of
  six scores) and −0.0006 on held-out at 6000. Its deficit there is smaller than c_in's at every held-out score (by 0.0007 to 0.0017) and at five of six
  Lunara scores (by up to 0.0016), larger by 0.0003 at Lunara 6000.
- **The second half no longer carries the start**: the writes' slope on the start is within ±0.08 from block 15 to
  the read-out at every t shown, against +0.24 to +0.41 into blocks 18–22 under c_in. Into blocks 21–23
  at t 0.95 the writes are 0.23–0.34 at cosine +0.34 to +0.37 with the residual target, against 0.35–0.48 at +0.18 to
  +0.37 under c_in.
- **The first half's writes are large**: 0.14 to 0.83 into blocks 3–9, at cosine 0.11 or less with the
  residual target, against 0.015 to 0.04 under c_in. The innermost three skips' slice scalars turn negative (−0.44,
  −0.31, −0.19), and the writes fall to 0.04–0.22 by block 15.
- **F's linear part**: within 0.003 of the true slope from t 0.85 up, against 0.016 too negative at t 0.95 under c_in;
  0.007 to 0.021 too positive in t 0.15–0.75.
- **The final estimate is the same**: after the last block the writes match c_in's within 0.011 RMS and 0.00 cosine at
  every t shown.
