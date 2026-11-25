# a6 at 6000 steps: the slice starting at c_in(t)·x_t, the read-out scaling the writes by c_in(t)

- `a6-c-in-readout-6k`, `arm/c-in-readout` `a9d4d29`: the slice starts at z = c_in(t)·x_t, c_in = 1/√D,
  D = (1−t)² + t², and the read-out is F = c(t)·x_t + c_in(t)·(slice − z), in fp32, so the writes estimate the
  unit-scale w of T = c(t)·x_t + c_in(t)·w (`topics/prediction-target.md`, K3). No new parameters; config and seed 41
  as in the reference.
- Reference: `a6-base-6k`, `main` at `d9aa9a0` (the slice starts at c(t)·x_t and F is the slice).
- Confound: the step on F is c_in(t) times the reference's for the same step on the writes, 1.05 at t 0.05 and 0.95,
  1.16 at t 0.85, 1.41 at t 0.5.

The loss is the uniform loss of the score (SPEC §8), from `score.jsonl` and `score_lunara.jsonl` in the run
directories.

## Score by step

| Step | 1000 | 2000 | 3000 | 4000 | 5000 | 6000 |
|---|---|---|---|---|---|---|
| read-out, held-out | 1.3211 | 1.2867 | 1.2711 | 1.2595 | 1.2515 | 1.2461 |
| reference, held-out | 1.3218 | 1.2878 | 1.2716 | 1.2608 | 1.2524 | 1.2467 |
| Δ | −0.0008 | −0.0011 | −0.0005 | −0.0012 | −0.0009 | −0.0006 |
| read-out, Lunara | 1.3521 | 1.3216 | 1.3082 | 1.2997 | 1.2919 | 1.2874 |
| reference, Lunara | 1.3529 | 1.3233 | 1.3099 | 1.3005 | 1.2928 | 1.2880 |
| Δ | −0.0008 | −0.0017 | −0.0017 | −0.0008 | −0.0009 | −0.0005 |

Δ is computed from the unrounded scores. Throughput: median 469.3 images/s from step 500 on, against 469.6 for the
reference (`train.jsonl`).

## By t

Δ against the reference in each tenth of t.

| Step | Set | 0–0.1 | 0.1–0.2 | 0.2–0.3 | 0.3–0.4 | 0.4–0.5 | 0.5–0.6 | 0.6–0.7 | 0.7–0.8 | 0.8–0.9 | 0.9–1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1000 | held-out | −0.0049 | −0.0012 | +0.0003 | −0.0013 | −0.0029 | −0.0021 | −0.0002 | +0.0013 | +0.0011 | +0.0026 |
| 2000 | held-out | −0.0081 | −0.0012 | +0.0004 | −0.0010 | −0.0029 | −0.0023 | −0.0003 | +0.0017 | +0.0008 | +0.0029 |
| 3000 | held-out | −0.0063 | −0.0005 | +0.0009 | +0.0001 | −0.0025 | −0.0022 | −0.0004 | +0.0003 | +0.0018 | +0.0044 |
| 4000 | held-out | −0.0051 | −0.0007 | +0.0007 | −0.0005 | −0.0027 | −0.0028 | −0.0017 | −0.0011 | −0.0002 | +0.0021 |
| 5000 | held-out | −0.0028 | −0.0013 | +0.0001 | −0.0007 | −0.0025 | −0.0021 | −0.0010 | −0.0006 | −0.0003 | +0.0023 |
| 6000 | held-out | −0.0024 | −0.0011 | +0.0002 | −0.0005 | −0.0017 | −0.0008 | −0.0000 | +0.0004 | −0.0004 | +0.0004 |
| 1000 | Lunara | −0.0049 | −0.0015 | −0.0002 | −0.0012 | −0.0025 | −0.0023 | −0.0005 | +0.0012 | +0.0005 | +0.0030 |
| 2000 | Lunara | −0.0060 | −0.0019 | −0.0007 | −0.0017 | −0.0032 | −0.0029 | −0.0016 | −0.0022 | −0.0013 | +0.0039 |
| 3000 | Lunara | −0.0047 | −0.0017 | −0.0005 | −0.0011 | −0.0021 | −0.0023 | −0.0023 | −0.0045 | −0.0012 | +0.0036 |
| 4000 | Lunara | −0.0036 | −0.0019 | −0.0007 | −0.0010 | −0.0016 | −0.0018 | −0.0002 | −0.0003 | −0.0000 | +0.0024 |
| 5000 | Lunara | −0.0026 | −0.0020 | −0.0007 | −0.0007 | −0.0012 | −0.0007 | −0.0002 | −0.0012 | −0.0009 | +0.0010 |
| 6000 | Lunara | −0.0021 | −0.0020 | −0.0008 | −0.0013 | −0.0016 | −0.0008 | +0.0006 | +0.0003 | +0.0002 | +0.0019 |

## The linear part of F

`scripts/probe_linear_skip.py RUN_DIR 6000 256`, CPU, each run from its own commit: the slope of F − x_t on x_t over
the first 256 held-out rows with the score's noise, against the true slope c(t) − 1 for these latents
(`probe_linear_skip_6000.txt` in each run directory).

| t | 0.05 | 0.15 | 0.25 | 0.35 | 0.45 | 0.55 | 0.65 | 0.75 | 0.85 | 0.95 |
|---|---|---|---|---|---|---|---|---|---|---|
| true | +1.000 | +0.962 | +0.847 | +0.627 | +0.297 | −0.097 | −0.469 | −0.748 | −0.914 | −0.988 |
| reference | +0.994 | +0.960 | +0.849 | +0.631 | +0.303 | −0.089 | −0.462 | −0.746 | −0.915 | −0.992 |
| read-out | +1.001 | +0.965 | +0.849 | +0.629 | +0.297 | −0.096 | −0.471 | −0.752 | −0.916 | −0.996 |

## The skip scalars at 6000

The slice scalar of each mirrored skip, innermost (block 11 into 12) to outermost (block 0 into 23), read from
`checkpoints/step_0006000/model.safetensors` (`skips.0` to `skips.11`, the slice entry of each).

| Source → receiver | 11→12 | 10→13 | 9→14 | 8→15 | 7→16 | 6→17 | 5→18 | 4→19 | 3→20 | 2→21 | 1→22 | 0→23 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| reference | −0.070 | +0.002 | +0.021 | +0.096 | +0.142 | +0.112 | +0.090 | +0.049 | −0.037 | −0.044 | −0.152 | −0.326 |
| read-out | −0.124 | −0.051 | −0.011 | +0.024 | +0.053 | +0.066 | +0.031 | +0.054 | +0.004 | +0.029 | −0.010 | −0.101 |

## The slice each block reads

`scripts/probe_slice_read.py RUN_DIR 6000 64`, CPU, each run from its own commit (`probe_slice_read_6000.txt` in
each run directory): the slice entering each block, split into its start (the slice entering block 0) and the writes
so far (blocks and skips). Each cell: the writes' RMS / their slope on the start / their cosine with T − c(t)·x_t.
The reference's start is c(t)·x_t, RMS 1.99, 0.88, 0.05 and 0.01 at the four t; the arm's is z, RMS 1.05, 1.03, 1.00
and 1.00. The reference's writes are in the units of F, the arm's in those of w (F takes them times c_in(t): 1.05,
1.41, 1.16, 1.05). `out` is the slice after the last block.

| Into | t 0.05, ref | t 0.05, read-out | t 0.45, ref | t 0.45, read-out | t 0.85, ref | t 0.85, read-out | t 0.95, ref | t 0.95, read-out |
|---|---|---|---|---|---|---|---|---|
| 3 | 0.031/+0.01/+0.02 | 0.013/+0.00/+0.01 | 0.041/+0.01/+0.24 | 0.016/+0.00/+0.17 | 0.031/+0.21/+0.18 | 0.017/+0.00/+0.19 | 0.024/+1.58/+0.09 | 0.015/+0.00/+0.13 |
| 6 | 0.034/+0.01/+0.02 | 0.016/−0.00/+0.01 | 0.047/+0.02/+0.25 | 0.020/+0.00/+0.15 | 0.033/+0.22/+0.19 | 0.020/+0.00/+0.20 | 0.026/+1.68/+0.09 | 0.017/+0.00/+0.15 |
| 9 | 0.041/+0.01/+0.02 | 0.020/−0.00/+0.01 | 0.058/+0.02/+0.26 | 0.027/+0.00/+0.16 | 0.041/+0.25/+0.22 | 0.027/+0.00/+0.23 | 0.030/+1.81/+0.15 | 0.024/+0.00/+0.20 |
| 12 | 0.132/−0.06/+0.00 | 0.133/−0.13/−0.00 | 0.075/−0.05/+0.20 | 0.131/−0.12/−0.01 | 0.040/+0.17/+0.25 | 0.126/−0.12/+0.04 | 0.032/+1.64/+0.17 | 0.125/−0.12/+0.04 |
| 15 | 0.145/+0.06/+0.01 | 0.172/−0.16/+0.00 | 0.158/+0.09/+0.33 | 0.186/−0.16/+0.09 | 0.072/+0.38/+0.30 | 0.166/−0.16/+0.08 | 0.054/+2.14/+0.25 | 0.166/−0.16/+0.08 |
| 18 | 0.878/+0.44/+0.01 | 0.080/−0.01/+0.05 | 0.569/+0.44/+0.36 | 0.281/−0.02/+0.41 | 0.148/+0.74/+0.34 | 0.126/+0.00/+0.33 | 0.106/+2.66/+0.30 | 0.111/+0.00/+0.30 |
| 21 | 0.884/+0.44/+0.01 | 0.141/+0.09/+0.06 | 0.755/+0.46/+0.47 | 0.431/+0.10/+0.51 | 0.303/+0.73/+0.38 | 0.281/+0.10/+0.36 | 0.237/+1.94/+0.34 | 0.251/+0.10/+0.32 |
| 22 | 0.607/+0.30/+0.02 | 0.144/+0.08/+0.07 | 0.734/+0.31/+0.53 | 0.474/+0.09/+0.54 | 0.324/+0.51/+0.39 | 0.303/+0.10/+0.38 | 0.254/+1.22/+0.35 | 0.269/+0.09/+0.34 |
| 23 | 0.145/−0.01/+0.09 | 0.128/+0.00/+0.10 | 0.773/+0.05/+0.59 | 0.548/+0.03/+0.58 | 0.430/+0.35/+0.41 | 0.376/+0.01/+0.41 | 0.349/+1.04/+0.37 | 0.332/−0.00/+0.37 |
| out | 0.148/−0.00/+0.11 | 0.139/+0.01/+0.12 | 0.858/+0.08/+0.60 | 0.613/+0.05/+0.60 | 0.503/+0.40/+0.42 | 0.439/+0.02/+0.42 | 0.406/+0.58/+0.38 | 0.388/−0.00/+0.38 |

## Read

- **Ahead overall, by 0.0005 to 0.0017** at every score on both sets; −0.0006 / −0.0005 at 6000. Throughput level.
- **Low t gains, shrinking**: t 0–0.1 is ahead at every score, by 0.0081 at 2000 down to 0.0024 at 6000 on held-out,
  0.0060 down to 0.0021 on Lunara. The step-scale confound is 1.05 there.
- **Mid t gains where the confound is largest**: t 0.4–0.6 is ahead at every score on both sets, by 0.0007 to 0.0032;
  the step on F is 1.39 to 1.41 times the reference's there, so this part is not separable from the step scale.
- **The top bin is behind**: t 0.9–1 is behind at every score on both sets, by 0.0004 to 0.0044, the least at
  held-out 6000. The c_in-start arms on a5 were behind there too (logs 2026-11-24-c-in, 2026-11-25-c-in-skip-writes).
  F's linear part is 0.008 too negative at t 0.95, which costs about 0.0001 (0.008² times the mean square of x_t
  there, 0.905), so the deficit is not in the linear part.
- **The first half writes none of the start**: the writes' slope on z is 0.00 into blocks 1–11 at every t. From block 12 on it
  follows the running sum of the skips' slice scalars through block 18 (−0.124, −0.175, −0.186, −0.162, −0.109,
  −0.043, −0.012 against −0.13, −0.18, −0.19, −0.16, −0.11, −0.04, −0.01 measured into blocks 12–18), since each
  early slice carries z at slope 1; into blocks 19–23 the measured slope is above the sum by 0.01 to 0.07, so the
  last blocks write a little of z themselves. The slope varies over t by at most 0.02 into blocks 12–22 and
  0.03 into block 23: the arm's gain on the input over the trunk is set mostly by the skip scalars and does not
  depend on t.
- **The reference's blocks do write the start at high t**: into blocks 1–11 the slope is 0.86 to 1.82 at t 0.95 on a
  start of 0.0055·x_t, so the writes carry about 0.005 to 0.010·x_t there, where the slope is 0.00 to 0.02 at
  t ≤ 0.45. Its input gain at t 0.95 is at most 0.022 through the trunk; the arm's is 0.85 to 1.16.
- **The final estimate is the same**: after the last block the writes times c_in(t) are 0.146, 0.862, 0.509 and 0.408
  RMS at the four t, against the reference's 0.148, 0.858, 0.503 and 0.406, at the same cosine within 0.01.
