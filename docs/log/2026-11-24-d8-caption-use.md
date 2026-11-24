# a5 at 8 blocks, 6000 steps: how much eight layouts use the caption, and where their attention reads it

`scripts/probe_caption_use.py RUN_DIR 6000 OUT_JSON` from `arm/conv-groups-lr` `e94b314` (which loads the kernel
study's block types) on eight runs of log 2026-11-24-d8-kernel-layouts, over the first 256 rows of the eval set at the
score's 10 t; the output is `caption_use_6000.json` in each run directory `a5-d8-NAME-6k`. Layouts read block 0 to 7,
`a` an attention block, a digit a conv of that kernel.

## The caption gap

The loss with the null prompt in place of each row's caption, minus the loss with it, by t.

| Run | Layout | 0.05 | 0.15 | 0.25 | 0.35 | 0.45 | 0.55 | 0.65 | 0.75 | 0.85 | 0.95 | Mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 3 3 a 3 3 3 a 3 | 0.0000 | 0.0002 | 0.0006 | 0.0013 | 0.0025 | 0.0051 | 0.0099 | 0.0167 | 0.0178 | 0.0209 | 0.0075 |
| attn-first | a 3 3 3 a 3 3 3 | -0.0000 | 0.0002 | 0.0006 | 0.0012 | 0.0024 | 0.0052 | 0.0110 | 0.0169 | 0.0173 | 0.0229 | 0.0077 |
| a7a5-3333 | a 7 a 5 3 3 3 3 | 0.0000 | 0.0002 | 0.0007 | 0.0014 | 0.0027 | 0.0056 | 0.0115 | 0.0175 | 0.0182 | 0.0219 | 0.0080 |
| funnel-attn | 7 5 3 a 5 3 a 3 | 0.0000 | 0.0001 | 0.0005 | 0.0013 | 0.0025 | 0.0050 | 0.0098 | 0.0167 | 0.0172 | 0.0220 | 0.0075 |
| period-rotated | 3 a 7 5 3 a 7 5 | -0.0000 | 0.0001 | 0.0006 | 0.0012 | 0.0024 | 0.0050 | 0.0103 | 0.0169 | 0.0187 | 0.0229 | 0.0078 |
| a75a5-333 | a 7 5 a 5 3 3 3 | 0.0000 | 0.0002 | 0.0006 | 0.0013 | 0.0024 | 0.0050 | 0.0108 | 0.0171 | 0.0176 | 0.0212 | 0.0076 |
| period | a 7 5 3 a 7 5 3 | 0.0000 | 0.0002 | 0.0006 | 0.0011 | 0.0020 | 0.0044 | 0.0104 | 0.0167 | 0.0172 | 0.0210 | 0.0073 |
| graded | 7 7 a 5 5 3 a 3 | 0.0000 | 0.0002 | 0.0006 | 0.0013 | 0.0025 | 0.0051 | 0.0101 | 0.0175 | 0.0184 | 0.0227 | 0.0078 |

## Where attention reads it

Per attention block, means over the 10 t: the RMS of its write on the stream (all channels), the RMS of the part read from the caption keys, and the caption's softmax mass times the head's openness, a mean over the 12 heads.

| Run | Block | Write | Caption part | Caption × open | Block | Write | Caption part | Caption × open |
|---|---|---|---|---|---|---|---|---|
| base | 2 | 0.468 | 0.196 | 0.130 | 6 | 0.443 | 0.067 | 0.025 |
| attn-first | 0 | 0.789 | 0.289 | 0.179 | 4 | 0.660 | 0.146 | 0.043 |
| a7a5-3333 | 0 | 0.747 | 0.290 | 0.140 | 2 | 0.411 | 0.129 | 0.073 |
| funnel-attn | 3 | 0.516 | 0.217 | 0.147 | 6 | 0.485 | 0.070 | 0.023 |
| period-rotated | 1 | 0.407 | 0.192 | 0.139 | 5 | 0.554 | 0.114 | 0.039 |
| a75a5-333 | 0 | 0.743 | 0.293 | 0.158 | 3 | 0.487 | 0.128 | 0.048 |
| period | 0 | 0.747 | 0.330 | 0.190 | 4 | 0.562 | 0.131 | 0.043 |
| graded | 2 | 0.447 | 0.200 | 0.151 | 6 | 0.457 | 0.065 | 0.023 |

## Read

- **The layouts use the caption about equally at 6000 steps.** The caption gap is 0.0073 to 0.0080 averaged over t,
  near zero below t 0.3 and 0.021 to 0.023 at t 0.95, the same shape in every layout. a7a5-3333 has the largest mean
  (0.0080), the period the smallest (0.0073); attention first with 3×3s is at 0.0077 against the base's 0.0075.
- **Attention at block 0 writes the most and reads the caption the most.** At block 0 its write is 0.74 to 0.79
  RMS and the caption part of it 0.29 to 0.33; the first attention at blocks 1 to 3 writes 0.41 to 0.52, its caption
  part 0.19 to 0.22. Attention at block 0 is not a weak reader here.
- **The second attention block reads the caption less than the first in every layout** (caption × open 0.023 to
  0.073 against 0.130 to 0.190): 0.073 when it sits right after the first, at block 2 (a7a5-3333), 0.023 to 0.025 at
  block 6 (base, funnel-attn, graded).
