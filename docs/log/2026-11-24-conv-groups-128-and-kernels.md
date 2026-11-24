# a5 at 8 blocks, 6000 steps: groups of 64 and 128, the 5×5 and 7×7 over groups of 128, a 5 5 5 a 5 5 5

Runs against `a5-d8-base-6k` (log 2026-11-24-d8-kernel-layouts: a5's layout c3 c3 a c3 c3 c3 a c3 at d768 × 8,
`a` attention, every conv a depthwise 3×3), seed 41, the same config but the conv or the layout. The grouped conv is
the one of log 2026-11-24-conv-groups. On `arm/conv-lr` the conv kernels are their own AdamW group, at the fallback lr
unless `conv_lr_scale` is set; only `a5-d8-conv-lr32-6k` sets it.

- `arm/conv-lr` `1c82909`: `a5-d8-group128-6k`, every conv 3×3 over groups of 128; `a5-d8-conv-lr32-6k`, every
  conv a depthwise 3×3 with the conv kernels' lr at √32 times the fallback lr (the step relative to its scale that
  groups of 32 take); `a5-d8-a555-6k`, layout a c5 c5 c5 a c5 c5 c5, depthwise, read against
  `a5-d8-attn-first-6k` (a c3 c3 c3 a c3 c3 c3).
- `arm/conv-lr` `450780e`: `a5-d8-group64-6k`, 3×3 over groups of 64; `a5-d8-k5-group128-6k` and
  `a5-d8-k7-group128-6k`, every conv 5×5 or 7×7 over groups of 128, read against groups of 128 at 3×3.

The rows for groups of 32 and for the 5×5 and 7×7 depthwise everywhere are the runs of logs 2026-11-24-conv-groups
and 2026-11-24-d8-kernel-layouts. The numbers are the lines of `score.jsonl` and `score_lunara.jsonl` in each run
directory; the decoder-weighted loss is SPEC §8's; images/s is `imgs_per_s` in `train.jsonl` at step 6000, on a GPU
shared with other jobs. The ring shares are `scripts/probe_conv_taps.py` at step 6000.

## Score at 6000

| Run | Held-out | Δ | Lunara | Δ | Decoder-weighted held-out Δ | Lunara Δ | images/s |
|---|---|---|---|---|---|---|---|
| base, depthwise 3×3 | 1.2731 | | 1.3095 | | | | 1232 |
| groups of 32 | 1.2708 | −0.0023 | 1.3081 | −0.0015 | −0.0064 | −0.0015 | 1230 |
| groups of 64 | 1.2721 | −0.0011 | 1.3088 | −0.0007 | −0.0041 | −0.0020 | 1117 |
| groups of 128 | 1.2700 | −0.0031 | 1.3069 | −0.0027 | −0.0045 | −0.0058 | 1186 |
| depthwise 3×3 at √32 × lr | 1.2730 | −0.0002 | 1.3091 | −0.0004 | −0.0015 | −0.0003 | 1248 |
| 5×5 depthwise | 1.2751 | +0.0020 | 1.3117 | +0.0022 | +0.0030 | +0.0139 | 1232 |
| 5×5, groups of 128 | 1.2715 | −0.0016 | 1.3085 | −0.0011 | −0.0030 | −0.0057 | 1013 |
| 7×7 depthwise | 1.2736 | +0.0004 | 1.3103 | +0.0007 | −0.0011 | +0.0025 | 1221 |
| 7×7, groups of 128 | 1.2709 | −0.0022 | 1.3095 | −0.0001 | −0.0054 | +0.0018 | 915 |
| a 3 3 3 a 3 3 3 | 1.2732 | +0.0001 | 1.3089 | −0.0007 | +0.0046 | +0.0042 | 1164 |
| a 5 5 5 a 5 5 5 | 1.2730 | −0.0001 | 1.3086 | −0.0009 | +0.0039 | +0.0014 | 1239 |

a 5 5 5 a 5 5 5 against a 3 3 3 a 3 3 3, Δ by step from 1000 to 6000: held-out −0.0008, −0.0006, −0.0006, −0.0005,
−0.0005, −0.0002; Lunara −0.0011, −0.0017, −0.0020, −0.0017, −0.0007, −0.0002. Decoder-weighted at 6000: −0.0007 /
−0.0028.

## Over steps

Δ loss against the base by step; the base's loss in its row.

| Run | Set | 1000 | 2000 | 3000 | 4000 | 5000 | 6000 |
|---|---|---|---|---|---|---|---|
| base, depthwise 3×3 | held-out | 1.3442 | 1.3102 | 1.2955 | 1.2850 | 1.2784 | 1.2731 |
| base, depthwise 3×3 | Lunara | 1.3739 | 1.3435 | 1.3310 | 1.3203 | 1.3149 | 1.3095 |
| groups of 64 | held-out | −0.0044 | −0.0016 | −0.0012 | −0.0007 | −0.0006 | −0.0011 |
| groups of 64 | Lunara | −0.0048 | −0.0010 | −0.0015 | +0.0008 | −0.0009 | −0.0007 |
| groups of 128 | held-out | −0.0074 | −0.0039 | −0.0035 | −0.0031 | −0.0033 | −0.0031 |
| groups of 128 | Lunara | −0.0081 | −0.0040 | −0.0046 | −0.0029 | −0.0041 | −0.0027 |
| depthwise 3×3 at √32 × lr | held-out | −0.0019 | −0.0006 | −0.0005 | +0.0000 | −0.0001 | −0.0002 |
| depthwise 3×3 at √32 × lr | Lunara | −0.0025 | −0.0013 | −0.0009 | −0.0000 | −0.0005 | −0.0004 |
| 5×5, groups of 128 | held-out | −0.0064 | −0.0024 | −0.0020 | −0.0018 | −0.0020 | −0.0016 |
| 5×5, groups of 128 | Lunara | −0.0055 | −0.0030 | −0.0009 | −0.0004 | −0.0023 | −0.0011 |
| 7×7, groups of 128 | held-out | −0.0051 | −0.0029 | −0.0029 | −0.0025 | −0.0026 | −0.0022 |
| 7×7, groups of 128 | Lunara | −0.0026 | −0.0001 | −0.0013 | +0.0005 | −0.0012 | −0.0001 |
| a 5 5 5 a 5 5 5 | held-out | −0.0022 | −0.0012 | −0.0015 | −0.0008 | −0.0006 | −0.0001 |
| a 5 5 5 a 5 5 5 | Lunara | −0.0033 | −0.0026 | −0.0029 | −0.0008 | −0.0014 | −0.0009 |

## By t

By t at 6000, the mean in each tenth of t; Δ against the base.

| Run | Set | 0–0.1 | 0.1–0.2 | 0.2–0.3 | 0.3–0.4 | 0.4–0.5 | 0.5–0.6 | 0.6–0.7 | 0.7–0.8 | 0.8–0.9 | 0.9–1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base, depthwise 3×3 | held-out | 1.1002 | 1.2127 | 1.2904 | 1.3314 | 1.3518 | 1.3859 | 1.3935 | 1.3585 | 1.2378 | 1.0693 |
| base, depthwise 3×3 | Lunara | 1.0984 | 1.2507 | 1.3444 | 1.3912 | 1.4229 | 1.4369 | 1.4458 | 1.3974 | 1.2538 | 1.0606 |
| groups of 64 | held-out | +0.0006 | −0.0003 | −0.0003 | −0.0004 | −0.0012 | −0.0024 | −0.0032 | −0.0022 | −0.0008 | −0.0004 |
| groups of 64 | Lunara | +0.0005 | −0.0005 | −0.0006 | −0.0009 | −0.0015 | −0.0024 | −0.0028 | −0.0016 | +0.0006 | +0.0021 |
| groups of 128 | held-out | +0.0013 | −0.0024 | −0.0036 | −0.0046 | −0.0054 | −0.0055 | −0.0057 | −0.0039 | −0.0014 | −0.0000 |
| groups of 128 | Lunara | +0.0009 | −0.0017 | −0.0033 | −0.0046 | −0.0053 | −0.0053 | −0.0052 | −0.0027 | −0.0001 | +0.0007 |
| depthwise 3×3 at √32 × lr | held-out | +0.0003 | +0.0000 | +0.0004 | +0.0007 | +0.0001 | −0.0002 | +0.0001 | −0.0009 | −0.0011 | −0.0011 |
| depthwise 3×3 at √32 × lr | Lunara | +0.0003 | −0.0002 | +0.0001 | −0.0002 | −0.0006 | −0.0007 | −0.0005 | −0.0009 | −0.0012 | −0.0003 |
| 5×5, groups of 128 | held-out | −0.0004 | −0.0007 | −0.0009 | −0.0006 | −0.0011 | −0.0025 | −0.0041 | −0.0046 | −0.0018 | +0.0010 |
| 5×5, groups of 128 | Lunara | −0.0002 | −0.0009 | −0.0010 | −0.0010 | −0.0011 | −0.0020 | −0.0038 | −0.0027 | +0.0002 | +0.0016 |
| 7×7, groups of 128 | held-out | −0.0027 | −0.0010 | −0.0011 | −0.0010 | −0.0012 | −0.0028 | −0.0046 | −0.0051 | −0.0022 | −0.0004 |
| 7×7, groups of 128 | Lunara | −0.0018 | −0.0008 | −0.0002 | +0.0006 | +0.0008 | +0.0007 | −0.0008 | −0.0007 | +0.0012 | +0.0003 |
| a 5 5 5 a 5 5 5 | held-out | +0.0025 | −0.0000 | +0.0001 | −0.0002 | −0.0006 | −0.0012 | −0.0016 | −0.0007 | −0.0000 | +0.0007 |
| a 5 5 5 a 5 5 5 | Lunara | +0.0018 | −0.0002 | −0.0003 | −0.0015 | −0.0027 | −0.0037 | −0.0038 | −0.0020 | +0.0004 | +0.0027 |


## Rings

Share of the kernel's squared weight per ring of taps at 6000 (ring r: Chebyshev distance r from the centre), the
init share in brackets; blocks 2 and 6 are attention.

| Run | Block | Ring 0 | Ring 1 | Ring 2 | Ring 3 |
|---|---|---|---|---|---|
| 5×5, groups of 128 | 0 | 0.086 (0.040) | 0.496 (0.320) | 0.418 (0.640) | |
| 5×5, groups of 128 | 1 | 0.072 | 0.575 | 0.353 | |
| 5×5, groups of 128 | 3 | 0.087 | 0.592 | 0.321 | |
| 5×5, groups of 128 | 4 | 0.112 | 0.604 | 0.284 | |
| 5×5, groups of 128 | 5 | 0.117 | 0.673 | 0.210 | |
| 5×5, groups of 128 | 7 | 0.120 | 0.735 | 0.145 | |
| 7×7, groups of 128 | 0 | 0.057 (0.020) | 0.333 (0.163) | 0.256 (0.327) | 0.354 (0.490) |
| 7×7, groups of 128 | 1 | 0.046 | 0.442 | 0.213 | 0.298 |
| 7×7, groups of 128 | 3 | 0.066 | 0.433 | 0.213 | 0.288 |
| 7×7, groups of 128 | 4 | 0.077 | 0.500 | 0.182 | 0.241 |
| 7×7, groups of 128 | 5 | 0.068 | 0.583 | 0.150 | 0.199 |
| 7×7, groups of 128 | 7 | 0.083 | 0.668 | 0.111 | 0.137 |

## Read

- **Groups of 128 gain most: 0.0031 / 0.0027, decoder-weighted 0.0045 / 0.0058**, ahead of the base at every step
  on both sets, the lead falling from 0.0074 at 1000 to 0.0039 at 2000 and 0.0031 to 0.0035 after. The gain sits from t 0.1 to 0.8,
  0.0046 to 0.0057 from t 0.3 to 0.7 on held-out, 0.0046 to 0.0053 on Lunara; below t 0.1 they are behind (+0.0013 / +0.0009).
- **The gain is not monotone in the group at 6000**: 32, 64 and 128 end at −0.0023, −0.0011 and −0.0031 held-out.
  At 1000 it is: −0.0041, −0.0044, −0.0074. 128 against 64 is 0.0020 / 0.0020.
- **The kernel's lr alone does not carry the groups' gain**: the depthwise 3×3 at √32 times the lr ends at −0.0002 /
  −0.0004.
- **At groups of 128 a larger kernel loses to the 3×3**: the 5×5 by 0.0015 / 0.0016, the 7×7 by 0.0009 / 0.0026, at
  15 % and 23 % less throughput than the 3×3 over groups of 128. Grouping gains on the 5×5 about as on the 3×3 (−0.0036
  / −0.0033 against its depthwise), on the 7×7 less on Lunara (−0.0026 / −0.0008). Against the 3×3 over groups of 128 on held-out the larger kernels lose from t 0.1 to
  0.7, by up to 0.0043, and gain below t 0.1 (the 5×5 by 0.0017, the 7×7 by 0.0040) and from t 0.7 to 0.8 (0.0007,
  0.0012).
- **The larger kernels put their weight on ring 1**: the outer ring sits below its init share in every block and
  falls with depth, from 0.42 to 0.15 of 0.64 on the 5×5 and from 0.35 to 0.14 of 0.49 on the 7×7.
- **a 5 5 5 a 5 5 5 is level with a 3 3 3 a 3 3 3 at 6000** (−0.0002 / −0.0002), ahead on Lunara by up to 0.0020
  through 4000; against the base it is level on loss and behind decoder-weighted (+0.0039 / +0.0014).
- **Throughput against the base**: groups of 32 cost nothing, groups of 128 3.7 %, the 5×5 and 7×7 over groups of
  128 18 % and 26 %.
  Groups of 64 read 9 % below the base, below groups of 128; the in-run number on a shared GPU, not a benchmark.
