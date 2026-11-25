# a6 at 6000 steps: the slice starting at x_t, no long skips, uniform t

- `raw-no-skips-6k`, `arm/raw-no-skips` `654b922`, on `main` `cd1c306`: the slice starts at x_t itself (no c(t)
  start), F is the slice after the last block; the twelve mirrored long skips are removed; t is drawn uniform, through
  the resolution shift (shift 1: plain uniform). Config and seed 41 as the reference.
- Reference: `a6-base-6k` (`main` at `d9aa9a0`): the c(t)·x_t start, the long skips, logit-normal t.
- The three changes come together; the comparison does not separate them. The arm is the reference for the input
  curves (log 2026-11-25-raw-input-curves), not a candidate for the trunk.

The loss is the uniform loss of the score (SPEC §8), from `score.jsonl` and `score_lunara.jsonl` in the run
directories.

## Score by step

| Step | 1000 | 2000 | 3000 | 4000 | 5000 | 6000 |
|---|---|---|---|---|---|---|
| raw start, held-out | 1.3390 | 1.3000 | 1.2822 | 1.2708 | 1.2627 | 1.2571 |
| Δ reference | +0.0171 | +0.0122 | +0.0106 | +0.0100 | +0.0102 | +0.0104 |
| raw start, Lunara | 1.3690 | 1.3333 | 1.3191 | 1.3092 | 1.3023 | 1.2977 |
| Δ reference | +0.0161 | +0.0100 | +0.0093 | +0.0087 | +0.0095 | +0.0098 |

Δ is this arm minus the reference, negative ahead, computed from the unrounded scores. Throughput: median 480.1
images/s from step 500 on, against 469.6 (`train.jsonl`).

## By t

Δ against the reference in each tenth of t.

| Step | Set | 0–0.1 | 0.1–0.2 | 0.2–0.3 | 0.3–0.4 | 0.4–0.5 | 0.5–0.6 | 0.6–0.7 | 0.7–0.8 | 0.8–0.9 | 0.9–1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1000 | held-out | −0.0049 | +0.0116 | +0.0213 | +0.0279 | +0.0333 | +0.0337 | +0.0282 | +0.0184 | +0.0063 | −0.0045 |
| 2000 | held-out | −0.0092 | +0.0079 | +0.0155 | +0.0215 | +0.0261 | +0.0267 | +0.0206 | +0.0125 | +0.0037 | −0.0031 |
| 3000 | held-out | −0.0098 | +0.0075 | +0.0149 | +0.0211 | +0.0249 | +0.0251 | +0.0192 | +0.0103 | +0.0008 | −0.0080 |
| 4000 | held-out | −0.0113 | +0.0063 | +0.0139 | +0.0203 | +0.0232 | +0.0235 | +0.0174 | +0.0100 | +0.0021 | −0.0046 |
| 5000 | held-out | −0.0063 | +0.0053 | +0.0130 | +0.0197 | +0.0229 | +0.0224 | +0.0174 | +0.0101 | +0.0023 | −0.0043 |
| 6000 | held-out | −0.0061 | +0.0058 | +0.0133 | +0.0199 | +0.0233 | +0.0236 | +0.0187 | +0.0110 | +0.0012 | −0.0066 |
| 1000 | Lunara | −0.0027 | +0.0103 | +0.0191 | +0.0263 | +0.0314 | +0.0311 | +0.0257 | +0.0168 | +0.0057 | −0.0018 |
| 2000 | Lunara | −0.0049 | +0.0066 | +0.0125 | +0.0186 | +0.0225 | +0.0221 | +0.0173 | +0.0070 | +0.0005 | −0.0020 |
| 3000 | Lunara | −0.0059 | +0.0064 | +0.0128 | +0.0183 | +0.0225 | +0.0230 | +0.0189 | +0.0052 | −0.0031 | −0.0049 |
| 4000 | Lunara | −0.0068 | +0.0054 | +0.0110 | +0.0179 | +0.0218 | +0.0211 | +0.0147 | +0.0063 | −0.0007 | −0.0033 |
| 5000 | Lunara | −0.0035 | +0.0055 | +0.0115 | +0.0181 | +0.0214 | +0.0212 | +0.0162 | +0.0066 | +0.0008 | −0.0025 |
| 6000 | Lunara | −0.0031 | +0.0057 | +0.0120 | +0.0187 | +0.0221 | +0.0208 | +0.0163 | +0.0069 | +0.0014 | −0.0028 |

## The slice

`scripts/probe_slice_read.py RUN_DIR 6000 64` on the arm's branch, CPU (`probe_slice_read_6000.txt` in the run
directory). Each cell: the RMS of x_t (the slice entering block 0) / the RMS of the blocks' writes so far / the writes'
slope on x_t / the writes' cosine with T − c(t)·x_t.

| Into | t 0.05 | 0.15 | 0.25 | 0.35 | 0.45 | 0.55 | 0.65 | 0.75 | 0.85 | 0.95 |
|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 1.00 / 0.072 / +0.05 / +0.01 | 0.91 / 0.080 / +0.06 / +0.06 | 0.83 / 0.079 / +0.06 / +0.13 | 0.77 / 0.076 / +0.05 / +0.21 | 0.73 / 0.074 / +0.04 / +0.28 | 0.73 / 0.071 / +0.01 / +0.30 | 0.75 / 0.073 / −0.01 / +0.26 | 0.80 / 0.081 / −0.03 / +0.18 | 0.87 / 0.090 / −0.05 / +0.12 | 0.95 / 0.108 / −0.06 / +0.07 |
| 8 | 1.00 / 0.236 / +0.17 / +0.00 | 0.91 / 0.208 / +0.17 / +0.03 | 0.83 / 0.176 / +0.16 / +0.08 | 0.77 / 0.142 / +0.12 / +0.17 | 0.73 / 0.116 / +0.07 / +0.29 | 0.73 / 0.113 / −0.00 / +0.32 | 0.75 / 0.139 / −0.07 / +0.23 | 0.80 / 0.197 / −0.14 / +0.13 | 0.87 / 0.270 / −0.21 / +0.07 | 0.95 / 0.398 / −0.29 / +0.03 |
| 12 | 1.00 / 0.435 / +0.40 / +0.00 | 0.91 / 0.371 / +0.37 / +0.03 | 0.83 / 0.310 / +0.33 / +0.09 | 0.77 / 0.247 / +0.24 / +0.21 | 0.73 / 0.202 / +0.11 / +0.35 | 0.73 / 0.200 / −0.03 / +0.38 | 0.75 / 0.246 / −0.18 / +0.27 | 0.80 / 0.343 / −0.34 / +0.15 | 0.87 / 0.465 / −0.47 / +0.07 | 0.95 / 0.667 / −0.64 / +0.03 |
| 16 | 1.00 / 0.537 / +0.51 / +0.00 | 0.91 / 0.464 / +0.48 / +0.05 | 0.83 / 0.399 / +0.42 / +0.14 | 0.77 / 0.339 / +0.31 / +0.28 | 0.73 / 0.303 / +0.14 / +0.42 | 0.73 / 0.307 / −0.06 / +0.43 | 0.75 / 0.350 / −0.25 / +0.32 | 0.80 / 0.447 / −0.45 / +0.19 | 0.87 / 0.568 / −0.60 / +0.10 | 0.95 / 0.770 / −0.78 / +0.05 |
| 20 | 1.00 / 0.764 / +0.74 / +0.01 | 0.91 / 0.701 / +0.70 / +0.11 | 0.83 / 0.653 / +0.62 / +0.25 | 0.77 / 0.618 / +0.46 / +0.41 | 0.73 / 0.599 / +0.19 / +0.51 | 0.73 / 0.594 / −0.10 / +0.51 | 0.75 / 0.605 / −0.38 / +0.41 | 0.80 / 0.669 / −0.63 / +0.26 | 0.87 / 0.763 / −0.79 / +0.14 | 0.95 / 0.917 / −0.92 / +0.08 |
| out | 1.00 / 1.007 / +0.99 / +0.02 | 0.91 / 0.952 / +0.95 / +0.15 | 0.83 / 0.917 / +0.85 / +0.32 | 0.77 / 0.893 / +0.62 / +0.49 | 0.73 / 0.877 / +0.28 / +0.59 | 0.73 / 0.857 / −0.10 / +0.58 | 0.75 / 0.839 / −0.45 / +0.49 | 0.80 / 0.866 / −0.74 / +0.34 | 0.87 / 0.927 / −0.90 / +0.21 | 0.95 / 1.024 / −0.99 / +0.15 |

## The linear part of F

`scripts/probe_linear_skip.py RUN_DIR 6000 256`, CPU, on the arm's branch (`probe_linear_skip_6000.txt`): the slope
of F − x_t on x_t.

| t | 0.05 | 0.15 | 0.25 | 0.35 | 0.45 | 0.55 | 0.65 | 0.75 | 0.85 | 0.95 |
|---|---|---|---|---|---|---|---|---|---|---|
| true | +1.000 | +0.962 | +0.847 | +0.627 | +0.297 | −0.097 | −0.469 | −0.748 | −0.914 | −0.988 |
| raw start | +0.995 | +0.951 | +0.850 | +0.630 | +0.286 | −0.090 | −0.445 | −0.736 | −0.902 | −0.985 |

## Read

- **Behind the reference at every score**: by 0.0100 to 0.0171 on held-out and 0.0087 to 0.0161 on Lunara, from
  three changes at once.
- **Ahead at both ends of t, behind in the middle**: t 0–0.1 and 0.9–1 are ahead at every score on both sets, by
  0.0018 to 0.0113; t 0.1–0.8 is behind at every score, most at t 0.4–0.6, by 0.0208 to 0.0337.
- **The blocks learn c(t)**: the linear part of F is within 0.025 of the true slope at every t, the largest gap at
  t 0.65 (−0.445 against −0.469); after the last block the writes' slope on x_t is +0.99 at t 0.05 and −0.99 at
  t 0.95, and the writes' RMS 0.84 to 1.02 at every t.
- **Throughput**: 480.1 images/s against 469.6.
