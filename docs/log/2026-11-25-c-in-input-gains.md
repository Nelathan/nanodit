# a6 at 6000 steps: learned input gains by t before each attention block, on the c_in read-out

- `a6-c-in-input-gains-6k`, `arm/c-in-input-gains` `e836da3`, on `arm/c-in-readout` (log 2026-11-25-c-in-readout:
  the slice starts at z = c_in(t)·x_t, F = c(t)·x_t + c_in(t)·(slice − z)). Before each of the 6 attention blocks,
  after the skip's add, the slice gets g_i(t)·z, g_i a degree-4 Bernstein polynomial in t with 5 weights, zero at
  init: 6 × 5 fallback-optimizer scalars, unbounded. The read-out takes the total back out,
  F = c_in·slice + (c − G·c_in²)·x_t with G = 1 + Σ g_i, so the gains reach F only through the blocks' writes and the
  mirrored skips, which copy early slices with the z they carry. Config and seed 41 as in the references.
- References: `a6-base-6k` (`main` at `d9aa9a0`) and `a6-c-in-readout-6k`.
- Confounds: against the reference, the step on F is c_in(t) times as large (1.05 at t 0.05 and 0.95, 1.41 at
  t 0.5); against the read-out arm it is the same. The gains get no gradient but rounding noise until the blocks'
  write gates open.

The loss is the uniform loss of the score (SPEC §8), from `score.jsonl` and `score_lunara.jsonl` in the run
directories.

## Score by step

| Step | 1000 | 2000 | 3000 | 4000 | 5000 | 6000 |
|---|---|---|---|---|---|---|
| gains, held-out | 1.3195 | 1.2845 | 1.2687 | 1.2580 | 1.2501 | 1.2449 |
| Δ reference | −0.0023 | −0.0032 | −0.0029 | −0.0027 | −0.0023 | −0.0018 |
| Δ read-out | −0.0016 | −0.0022 | −0.0024 | −0.0015 | −0.0014 | −0.0012 |
| gains, Lunara | 1.3512 | 1.3196 | 1.3063 | 1.2981 | 1.2909 | 1.2862 |
| Δ reference | −0.0017 | −0.0037 | −0.0036 | −0.0025 | −0.0019 | −0.0018 |
| Δ read-out | −0.0009 | −0.0020 | −0.0019 | −0.0016 | −0.0010 | −0.0012 |

Δ is computed from the unrounded scores. Throughput: median 465.1 images/s from step 500 on, against 469.6 for the
reference and 469.3 for the read-out arm (`train.jsonl`).

## By t

Δ in each tenth of t.

| Step | Set | Against | 0–0.1 | 0.1–0.2 | 0.2–0.3 | 0.3–0.4 | 0.4–0.5 | 0.5–0.6 | 0.6–0.7 | 0.7–0.8 | 0.8–0.9 | 0.9–1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1000 | held-out | reference | −0.0031 | −0.0018 | −0.0019 | −0.0040 | −0.0049 | −0.0041 | −0.0028 | −0.0008 | −0.0001 | +0.0004 |
| 2000 | held-out | reference | −0.0045 | −0.0019 | −0.0034 | −0.0058 | −0.0068 | −0.0057 | −0.0038 | −0.0014 | −0.0008 | +0.0016 |
| 3000 | held-out | reference | −0.0031 | −0.0010 | −0.0023 | −0.0042 | −0.0062 | −0.0056 | −0.0042 | −0.0025 | −0.0002 | +0.0009 |
| 4000 | held-out | reference | −0.0015 | −0.0005 | −0.0015 | −0.0036 | −0.0055 | −0.0054 | −0.0047 | −0.0034 | −0.0011 | +0.0001 |
| 5000 | held-out | reference | −0.0001 | −0.0006 | −0.0009 | −0.0028 | −0.0046 | −0.0047 | −0.0039 | −0.0032 | −0.0019 | −0.0006 |
| 6000 | held-out | reference | −0.0006 | +0.0001 | −0.0004 | −0.0026 | −0.0040 | −0.0035 | −0.0035 | −0.0022 | −0.0012 | +0.0001 |
| 1000 | Lunara | reference | −0.0033 | −0.0015 | −0.0019 | −0.0035 | −0.0043 | −0.0037 | −0.0023 | +0.0003 | +0.0005 | +0.0024 |
| 2000 | Lunara | reference | −0.0030 | −0.0018 | −0.0034 | −0.0059 | −0.0066 | −0.0058 | −0.0045 | −0.0046 | −0.0032 | +0.0018 |
| 3000 | Lunara | reference | −0.0021 | −0.0014 | −0.0025 | −0.0046 | −0.0056 | −0.0055 | −0.0056 | −0.0064 | −0.0027 | +0.0006 |
| 4000 | Lunara | reference | −0.0008 | −0.0010 | −0.0018 | −0.0036 | −0.0044 | −0.0047 | −0.0038 | −0.0032 | −0.0015 | +0.0001 |
| 5000 | Lunara | reference | −0.0006 | −0.0005 | −0.0007 | −0.0021 | −0.0031 | −0.0033 | −0.0023 | −0.0025 | −0.0023 | −0.0016 |
| 6000 | Lunara | reference | −0.0008 | −0.0005 | −0.0006 | −0.0025 | −0.0035 | −0.0035 | −0.0026 | −0.0024 | −0.0012 | +0.0001 |
| 1000 | held-out | read-out | +0.0018 | −0.0005 | −0.0022 | −0.0027 | −0.0021 | −0.0020 | −0.0026 | −0.0021 | −0.0012 | −0.0022 |
| 2000 | held-out | read-out | +0.0036 | −0.0007 | −0.0037 | −0.0048 | −0.0039 | −0.0034 | −0.0034 | −0.0031 | −0.0016 | −0.0013 |
| 3000 | held-out | read-out | +0.0032 | −0.0006 | −0.0032 | −0.0043 | −0.0037 | −0.0034 | −0.0038 | −0.0028 | −0.0019 | −0.0035 |
| 4000 | held-out | read-out | +0.0036 | +0.0002 | −0.0021 | −0.0031 | −0.0027 | −0.0027 | −0.0031 | −0.0022 | −0.0009 | −0.0020 |
| 5000 | held-out | read-out | +0.0026 | +0.0008 | −0.0009 | −0.0021 | −0.0021 | −0.0026 | −0.0029 | −0.0027 | −0.0015 | −0.0029 |
| 6000 | held-out | read-out | +0.0018 | +0.0012 | −0.0007 | −0.0021 | −0.0022 | −0.0027 | −0.0035 | −0.0026 | −0.0008 | −0.0003 |
| 1000 | Lunara | read-out | +0.0017 | −0.0001 | −0.0016 | −0.0023 | −0.0018 | −0.0014 | −0.0018 | −0.0009 | −0.0000 | −0.0006 |
| 2000 | Lunara | read-out | +0.0030 | +0.0001 | −0.0027 | −0.0042 | −0.0034 | −0.0029 | −0.0029 | −0.0024 | −0.0019 | −0.0021 |
| 3000 | Lunara | read-out | +0.0026 | +0.0003 | −0.0020 | −0.0035 | −0.0034 | −0.0032 | −0.0033 | −0.0020 | −0.0015 | −0.0030 |
| 4000 | Lunara | read-out | +0.0027 | +0.0009 | −0.0011 | −0.0026 | −0.0027 | −0.0029 | −0.0036 | −0.0029 | −0.0015 | −0.0023 |
| 5000 | Lunara | read-out | +0.0020 | +0.0015 | +0.0000 | −0.0014 | −0.0019 | −0.0026 | −0.0021 | −0.0013 | −0.0013 | −0.0026 |
| 6000 | Lunara | read-out | +0.0012 | +0.0015 | +0.0002 | −0.0012 | −0.0018 | −0.0027 | −0.0032 | −0.0027 | −0.0014 | −0.0018 |

## The learned gains

`scripts/probe_input_gains.py RUN_DIR 6000` on the arm's branch, CPU (`probe_input_gains_6000.txt` in the run
directory): g_i(t) before each attention block, and their sum.

| Block | t 0 | 0.05 | 0.15 | 0.25 | 0.35 | 0.45 | 0.55 | 0.65 | 0.75 | 0.85 | 0.95 | 1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | +0.210 | +0.213 | +0.188 | +0.133 | +0.057 | −0.031 | −0.126 | −0.222 | −0.318 | −0.413 | −0.509 | −0.559 |
| 6 | −0.277 | −0.195 | −0.103 | −0.083 | −0.111 | −0.163 | −0.220 | −0.269 | −0.296 | −0.295 | −0.261 | −0.231 |
| 10 | −0.045 | −0.005 | +0.034 | +0.035 | +0.014 | −0.016 | −0.042 | −0.058 | −0.058 | −0.039 | −0.002 | +0.022 |
| 14 | +1.109 | +1.039 | +0.887 | +0.733 | +0.590 | +0.466 | +0.363 | +0.281 | +0.214 | +0.152 | +0.082 | +0.037 |
| 18 | +1.141 | +0.994 | +0.711 | +0.460 | +0.256 | +0.106 | +0.010 | −0.037 | −0.049 | −0.044 | −0.050 | −0.066 |
| 22 | +0.910 | +0.735 | +0.426 | +0.179 | −0.001 | −0.115 | −0.172 | −0.186 | −0.177 | −0.171 | −0.201 | −0.240 |
| sum | +3.048 | +2.781 | +2.144 | +1.458 | +0.806 | +0.247 | −0.188 | −0.492 | −0.684 | −0.810 | −0.941 | −1.037 |

## The canvas's gain on the input

`scripts/probe_slice_read.py RUN_DIR 6000 64` on the arm's branch, CPU (`probe_slice_read_6000.txt` in the run
directory; the reference's and the read-out arm's in theirs): the writes' slope s on the start z, gains and skips
included, so the slice entering a block holds c_in(t)·(1 + s)·x_t of the input. The table gives that gain,
c_in(t)·(1 + s); the reference's is c(t) entering every block plus its writes' share, at most 0.022 at t 0.95
(log 2026-11-25-c-in-readout); the read-out arm's is c_in(t) times 0.81 to 1.11.

| Into | t 0.05 | 0.15 | 0.25 | 0.35 | 0.45 | 0.55 | 0.65 | 0.75 | 0.85 | 0.95 |
|---|---|---|---|---|---|---|---|---|---|---|
| c(t), the reference's start | 1.994 | 1.940 | 1.800 | 1.550 | 1.198 | 0.802 | 0.450 | 0.200 | 0.060 | 0.006 |
| c_in(t), the arms' start | 1.051 | 1.159 | 1.265 | 1.355 | 1.407 | 1.407 | 1.355 | 1.265 | 1.159 | 1.051 |
| 3 | 1.282 | 1.390 | 1.442 | 1.436 | 1.365 | 1.238 | 1.057 | 0.860 | 0.684 | 0.515 |
| 6 | 1.072 | 1.263 | 1.341 | 1.287 | 1.140 | 0.929 | 0.691 | 0.493 | 0.336 | 0.242 |
| 11 | 1.072 | 1.309 | 1.391 | 1.314 | 1.126 | 0.872 | 0.623 | 0.417 | 0.301 | 0.242 |
| 13 | 0.725 | 0.881 | 0.936 | 0.880 | 0.760 | 0.591 | 0.420 | 0.278 | 0.197 | 0.158 |
| 14 | 1.713 | 1.796 | 1.733 | 1.571 | 1.309 | 1.013 | 0.731 | 0.506 | 0.348 | 0.221 |
| 18 | 2.796 | 2.665 | 2.365 | 1.951 | 1.463 | 1.013 | 0.637 | 0.392 | 0.243 | 0.116 |
| 22 | 3.879 | 3.522 | 2.985 | 2.357 | 1.689 | 1.098 | 0.664 | 0.392 | 0.209 | 0.042 |
| out | 3.973 | 3.661 | 3.137 | 2.506 | 1.829 | 1.210 | 0.745 | 0.443 | 0.243 | 0.074 |

The slice skip scalars at 6000, innermost (11→12) to outermost (0→23), from `skips.0` to `skips.11` in
`checkpoints/step_0006000/model.safetensors`: −0.210, −0.121, −0.090, −0.055, +0.001, +0.006, +0.033, +0.014, +0.007,
+0.060, +0.142, +0.043.

## The linear part of F

`scripts/probe_linear_skip.py RUN_DIR 6000 256`, CPU, on the arm's branch (`probe_linear_skip_6000.txt`).

| t | 0.05 | 0.15 | 0.25 | 0.35 | 0.45 | 0.55 | 0.65 | 0.75 | 0.85 | 0.95 |
|---|---|---|---|---|---|---|---|---|---|---|
| true | +1.000 | +0.962 | +0.847 | +0.627 | +0.297 | −0.097 | −0.469 | −0.748 | −0.914 | −0.988 |
| gains | +0.998 | +0.957 | +0.840 | +0.633 | +0.304 | −0.088 | −0.462 | −0.747 | −0.917 | −0.987 |

## Read

- **Ahead at every score on both sets**: by 0.0017 to 0.0037 against the reference and 0.0009 to 0.0024 against the
  read-out arm; −0.0018 / −0.0018 and −0.0012 / −0.0012 at 6000. Against the read-out arm the step scale is the
  same. Throughput 1.0 % below the reference.
- **The gain sits in t 0.3–0.8**: against the reference, t 0.3–0.7 is ahead at every score on both sets, by 0.0021 to
  0.0068, and t 0.7–0.8 at every score but Lunara 1000. Against the read-out arm, t 0.2–1 is ahead at every score on
  held-out, and t 0.3–1 on Lunara.
- **The top bin is level with the reference**: t 0.9–1 is within 0.0016 of the reference on held-out at every score
  and +0.0001 on both sets at 6000; Lunara is +0.0024 and +0.0018 at 1000 and 2000. The read-out arm's deficit there
  is gone: against it, −0.0003 to −0.0035 on held-out and −0.0006 to −0.0030 on Lunara.
- **Low t is lost against the read-out arm**: t 0–0.1 is behind it by 0.0012 to 0.0036 at every score on both sets;
  against the reference the arm is ahead there by up to 0.0045 early and within 0.0008 at 5000 and 6000.
- **The gains take the input off the canvas at high t and add it at low t**: their sum G − 1 runs from +2.78 at
  t 0.05 to −0.94 at t 0.95, monotone in t. Block 2's gain is negative from t 0.45 up and block 6's at
  every t; the last three (14, 18, 22) are large and positive at low t, up to +1.14.
- **The canvas gain is t-dependent and differs by depth**: entering blocks 6–11 it is 1.07 to 1.08 at t 0.05,
  1.13 to 1.15 at t 0.45 and 0.24 at t 0.95; entering block 23, 3.96, 1.80 and 0.084. At t 0.95 the canvas into every
  block from 6 on holds 0.04 to 0.24 of x_t, against 1.05 on the read-out arm's start and 0.006 on the reference's.
  At t 0.05 it holds 1.07 to 1.08 into blocks 6–11 and 1.28 into blocks 3–5, against 1.05 and 1.99, falls to 0.73 to
  0.85 into blocks 12–13 and rises to 1.67 to 3.97 from block 14 on.
- **The linear part of F is right**: within 0.009 of the true slope at every t, as in the references.
