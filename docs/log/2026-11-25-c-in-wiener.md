# a6 at 6000 steps: the slice starting at the linear clean estimate k(t)·x_t, on the c_in read-out

- `a6-c-in-wiener-6k`, `arm/c-in-wiener` `6a983be`, on `arm/c-in-readout`: the slice starts at k(t)·x_t,
  k = (1−t)/((1−t)² + t²), the slope of x on x_t for unit-variance latents; F = c(t)·x_t + c_in(t)·(slice − k(t)·x_t),
  in fp32. No gains, no new parameters; config and seed 41 as in the references.
- References: `a6-base-6k` (`main` at `d9aa9a0`), `a6-c-in-readout-6k` (log 2026-11-25-c-in-readout: the same
  read-out, the start z = c_in(t)·x_t), `a6-c-in-input-gains-6k` (log 2026-11-25-c-in-input-gains: on the read-out
  arm, learned gains g_i(t)·z added before each attention block).
- Confound: against the reference the step on F is c_in(t) times as large (1.41 at t 0.5); against both arms it is
  the same.

The loss is the uniform loss of the score (SPEC §8), from `score.jsonl` and `score_lunara.jsonl` in the run
directories.

## Score by step

| Step | 1000 | 2000 | 3000 | 4000 | 5000 | 6000 |
|---|---|---|---|---|---|---|
| clean estimate, held-out | 1.3203 | 1.2867 | 1.2703 | 1.2596 | 1.2517 | 1.2461 |
| Δ reference | −0.0015 | −0.0011 | −0.0012 | −0.0012 | −0.0008 | −0.0006 |
| Δ read-out | −0.0008 | −0.0000 | −0.0007 | +0.0001 | +0.0001 | +0.0000 |
| Δ gains | +0.0008 | +0.0021 | +0.0016 | +0.0016 | +0.0016 | +0.0012 |
| clean estimate, Lunara | 1.3517 | 1.3220 | 1.3084 | 1.2993 | 1.2916 | 1.2872 |
| Δ reference | −0.0012 | −0.0014 | −0.0015 | −0.0012 | −0.0013 | −0.0007 |
| Δ read-out | −0.0003 | +0.0004 | +0.0002 | −0.0004 | −0.0004 | −0.0002 |
| Δ gains | +0.0006 | +0.0023 | +0.0021 | +0.0012 | +0.0006 | +0.0010 |

Δ is this arm minus the comparison, negative ahead, computed from the unrounded scores. Throughput: median 469.6 images/s from step 500 on, as the reference
(`train.jsonl`).

## By t

Δ in each tenth of t.

| Step | Set | Against | 0–0.1 | 0.1–0.2 | 0.2–0.3 | 0.3–0.4 | 0.4–0.5 | 0.5–0.6 | 0.6–0.7 | 0.7–0.8 | 0.8–0.9 | 0.9–1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1000 | held-out | reference | −0.0048 | −0.0013 | −0.0009 | −0.0017 | −0.0029 | −0.0021 | −0.0010 | −0.0001 | +0.0002 | −0.0005 |
| 2000 | held-out | reference | −0.0054 | −0.0008 | +0.0000 | −0.0002 | −0.0012 | −0.0013 | −0.0012 | −0.0005 | −0.0003 | +0.0001 |
| 3000 | held-out | reference | −0.0062 | −0.0007 | +0.0008 | +0.0008 | −0.0005 | −0.0016 | −0.0013 | −0.0010 | −0.0005 | −0.0017 |
| 4000 | held-out | reference | −0.0075 | −0.0005 | +0.0008 | +0.0007 | −0.0006 | −0.0015 | −0.0017 | −0.0006 | +0.0001 | −0.0003 |
| 5000 | held-out | reference | −0.0043 | −0.0004 | +0.0008 | +0.0010 | −0.0005 | −0.0009 | −0.0012 | −0.0014 | −0.0006 | +0.0000 |
| 6000 | held-out | reference | −0.0039 | −0.0005 | +0.0008 | +0.0010 | +0.0000 | −0.0002 | −0.0003 | −0.0008 | −0.0004 | −0.0012 |
| 1000 | Lunara | reference | −0.0044 | −0.0013 | −0.0008 | −0.0015 | −0.0021 | −0.0016 | −0.0007 | +0.0005 | −0.0003 | +0.0005 |
| 2000 | Lunara | reference | −0.0039 | −0.0015 | −0.0007 | −0.0009 | −0.0018 | −0.0016 | −0.0010 | −0.0011 | −0.0008 | −0.0002 |
| 3000 | Lunara | reference | −0.0046 | −0.0016 | −0.0005 | −0.0002 | −0.0010 | −0.0016 | −0.0017 | −0.0025 | −0.0013 | +0.0003 |
| 4000 | Lunara | reference | −0.0054 | −0.0017 | −0.0007 | −0.0004 | −0.0008 | −0.0012 | −0.0015 | −0.0011 | −0.0003 | +0.0004 |
| 5000 | Lunara | reference | −0.0038 | −0.0012 | −0.0000 | +0.0004 | −0.0003 | −0.0007 | −0.0019 | −0.0024 | −0.0022 | −0.0007 |
| 6000 | Lunara | reference | −0.0033 | −0.0015 | −0.0004 | −0.0002 | −0.0006 | −0.0004 | +0.0004 | +0.0003 | −0.0006 | −0.0009 |
| 1000 | held-out | read-out | +0.0001 | −0.0000 | −0.0012 | −0.0004 | −0.0000 | −0.0000 | −0.0008 | −0.0013 | −0.0008 | −0.0031 |
| 2000 | held-out | read-out | +0.0028 | +0.0004 | −0.0003 | +0.0008 | +0.0017 | +0.0010 | −0.0008 | −0.0022 | −0.0011 | −0.0028 |
| 3000 | held-out | read-out | +0.0001 | −0.0002 | −0.0001 | +0.0007 | +0.0020 | +0.0006 | −0.0009 | −0.0013 | −0.0022 | −0.0061 |
| 4000 | held-out | read-out | −0.0024 | +0.0001 | +0.0002 | +0.0012 | +0.0021 | +0.0012 | −0.0001 | +0.0005 | +0.0002 | −0.0024 |
| 5000 | held-out | read-out | −0.0015 | +0.0009 | +0.0007 | +0.0017 | +0.0020 | +0.0012 | −0.0002 | −0.0008 | −0.0003 | −0.0023 |
| 6000 | held-out | read-out | −0.0015 | +0.0006 | +0.0006 | +0.0015 | +0.0017 | +0.0006 | −0.0002 | −0.0012 | +0.0000 | −0.0016 |
| 1000 | Lunara | read-out | +0.0006 | +0.0002 | −0.0006 | −0.0003 | +0.0004 | +0.0007 | −0.0001 | −0.0007 | −0.0009 | −0.0025 |
| 2000 | Lunara | read-out | +0.0021 | +0.0003 | −0.0000 | +0.0008 | +0.0013 | +0.0013 | +0.0006 | +0.0011 | +0.0004 | −0.0041 |
| 3000 | Lunara | read-out | +0.0001 | +0.0001 | −0.0000 | +0.0009 | +0.0012 | +0.0007 | +0.0006 | +0.0019 | −0.0001 | −0.0033 |
| 4000 | Lunara | read-out | −0.0018 | +0.0002 | −0.0000 | +0.0006 | +0.0008 | +0.0006 | −0.0013 | −0.0007 | −0.0003 | −0.0020 |
| 5000 | Lunara | read-out | −0.0012 | +0.0008 | +0.0007 | +0.0011 | +0.0010 | −0.0000 | −0.0016 | −0.0012 | −0.0013 | −0.0017 |
| 6000 | Lunara | read-out | −0.0012 | +0.0005 | +0.0004 | +0.0011 | +0.0010 | +0.0004 | −0.0002 | −0.0000 | −0.0008 | −0.0028 |
| 1000 | held-out | gains | −0.0017 | +0.0005 | +0.0010 | +0.0022 | +0.0020 | +0.0019 | +0.0018 | +0.0008 | +0.0004 | −0.0009 |
| 2000 | held-out | gains | −0.0009 | +0.0010 | +0.0034 | +0.0056 | +0.0056 | +0.0044 | +0.0026 | +0.0009 | +0.0005 | −0.0015 |
| 3000 | held-out | gains | −0.0031 | +0.0004 | +0.0031 | +0.0051 | +0.0057 | +0.0040 | +0.0029 | +0.0015 | −0.0003 | −0.0026 |
| 4000 | held-out | gains | −0.0060 | −0.0001 | +0.0023 | +0.0042 | +0.0048 | +0.0039 | +0.0030 | +0.0028 | +0.0012 | −0.0004 |
| 5000 | held-out | gains | −0.0041 | +0.0002 | +0.0016 | +0.0038 | +0.0041 | +0.0038 | +0.0027 | +0.0019 | +0.0013 | +0.0006 |
| 6000 | held-out | gains | −0.0033 | −0.0006 | +0.0012 | +0.0035 | +0.0040 | +0.0033 | +0.0032 | +0.0014 | +0.0009 | −0.0013 |
| 1000 | Lunara | gains | −0.0011 | +0.0002 | +0.0010 | +0.0020 | +0.0022 | +0.0021 | +0.0017 | +0.0002 | −0.0008 | −0.0019 |
| 2000 | Lunara | gains | −0.0010 | +0.0002 | +0.0027 | +0.0050 | +0.0047 | +0.0042 | +0.0035 | +0.0035 | +0.0024 | −0.0020 |
| 3000 | Lunara | gains | −0.0026 | −0.0002 | +0.0020 | +0.0044 | +0.0046 | +0.0039 | +0.0039 | +0.0039 | +0.0014 | −0.0003 |
| 4000 | Lunara | gains | −0.0046 | −0.0007 | +0.0011 | +0.0032 | +0.0036 | +0.0035 | +0.0023 | +0.0021 | +0.0012 | +0.0004 |
| 5000 | Lunara | gains | −0.0032 | −0.0007 | +0.0007 | +0.0025 | +0.0028 | +0.0026 | +0.0005 | +0.0001 | +0.0001 | +0.0009 |
| 6000 | Lunara | gains | −0.0025 | −0.0010 | +0.0002 | +0.0023 | +0.0029 | +0.0031 | +0.0030 | +0.0027 | +0.0006 | −0.0010 |

## The canvas's gain on the input

`scripts/probe_slice_read.py RUN_DIR 6000 64` on the arm's branch, CPU (`probe_slice_read_6000.txt` in the run
directory): with s the writes' slope on the start, the slice entering a block holds k(t)·(1 + s)·x_t of the input;
the table gives k(t)·(1 + s). The gains arm's is in its log's canvas table.

| Into | t 0.05 | 0.15 | 0.25 | 0.35 | 0.45 | 0.55 | 0.65 | 0.75 | 0.85 | 0.95 |
|---|---|---|---|---|---|---|---|---|---|---|
| k(t), the start | 1.050 | 1.141 | 1.200 | 1.193 | 1.089 | 0.891 | 0.642 | 0.400 | 0.201 | 0.055 |
| 3 | 1.050 | 1.152 | 1.212 | 1.205 | 1.100 | 0.900 | 0.649 | 0.404 | 0.205 | 0.059 |
| 6 | 1.050 | 1.152 | 1.212 | 1.205 | 1.100 | 0.900 | 0.649 | 0.404 | 0.205 | 0.059 |
| 11 | 1.060 | 1.152 | 1.212 | 1.205 | 1.100 | 0.900 | 0.655 | 0.408 | 0.207 | 0.059 |
| 12 | 0.924 | 1.004 | 1.056 | 1.050 | 0.958 | 0.784 | 0.572 | 0.356 | 0.181 | 0.052 |
| 14 | 0.850 | 0.924 | 0.972 | 0.966 | 0.882 | 0.722 | 0.520 | 0.328 | 0.167 | 0.048 |
| 16 | 1.008 | 1.095 | 1.152 | 1.145 | 1.056 | 0.864 | 0.623 | 0.392 | 0.199 | 0.057 |
| 18 | 1.123 | 1.209 | 1.272 | 1.264 | 1.154 | 0.945 | 0.681 | 0.428 | 0.221 | 0.064 |
| 22 | 1.155 | 1.255 | 1.320 | 1.312 | 1.209 | 0.989 | 0.713 | 0.448 | 0.228 | 0.064 |
| out | 1.050 | 1.152 | 1.236 | 1.240 | 1.154 | 0.953 | 0.700 | 0.436 | 0.219 | 0.061 |

The slice skip scalars at 6000, innermost (11→12) to outermost (0→23), from `skips.0` to `skips.11` in
`checkpoints/step_0006000/model.safetensors`: −0.127, −0.055, −0.016, +0.050, +0.087, +0.083, +0.004, +0.031,
−0.028, +0.021, −0.039, −0.138.

## The linear part of F

`scripts/probe_linear_skip.py RUN_DIR 6000 256`, CPU, on the arm's branch (`probe_linear_skip_6000.txt`).

| t | 0.05 | 0.15 | 0.25 | 0.35 | 0.45 | 0.55 | 0.65 | 0.75 | 0.85 | 0.95 |
|---|---|---|---|---|---|---|---|---|---|---|
| true | +1.000 | +0.962 | +0.847 | +0.627 | +0.297 | −0.097 | −0.469 | −0.748 | −0.914 | −0.988 |
| clean estimate | +0.992 | +0.956 | +0.842 | +0.623 | +0.296 | −0.098 | −0.470 | −0.749 | −0.918 | −0.989 |

## Read

- **Level with the read-out arm, behind the gains arm**: within 0.0008 of the read-out arm at every score on both
  sets; behind the gains arm at every score, by 0.0006 to 0.0023; ahead of the reference by 0.0006 to 0.0015.
  Throughput level with the reference.
- **t 0.9–1 ahead, t 0.3–0.5 behind the read-out arm**: t 0.9–1 is ahead at every score on both sets, by 0.0016
  to 0.0061, and at most 0.0009 behind the gains arm; t 0.3–0.5 is behind the read-out arm at
  every score from 2000 on, by 0.0006 to 0.0021; the start there is 0.77 to 0.88 times the read-out arm's at t 0.35
  and 0.45.
- **t 0.3–0.7 behind, t 0–0.1 ahead of the gains arm**: t 0.3–0.7 is behind it at every score on both sets, by 0.0005 to
  0.0057; t 0–0.1 is ahead of it at every score, by 0.0009 to 0.0060.
- **The canvas stays within 0.81 to 1.22 times k(t)**: the canvas into every block is 0.81 to 1.22 times k(t)
  at every t: 1.00 to 1.07 times through block 11, 0.81 to 0.94 into blocks 12–14 and 1.05 to 1.22 into blocks
  17–22, the factor spreading over t by at most 0.11 in any block. The gains arm's canvas at t 0.35 and 0.45 is 1.20
  to 1.27 times k(t) into blocks 3–5 and rises from 1.20 to 1.32 into block 14 to 1.55 to 1.98 into block 22 (its
  log, canvas table, over the unit-variance k).
- **The linear part of F**: within 0.008 of the true slope at every t.
