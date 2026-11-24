# a5 at 8 blocks, 6000 steps: attention in four and in three of the eight blocks, over the conv on groups of 128

Two layouts against `a5-d8-group128-6k` (log 2026-11-24-conv-groups-128-and-kernels: a5's layout c3 c3 a c3 c3 c3 a
c3 at d768 × 8, `a` attention, every conv 3×3 over groups of 128), seed 41, the same config but the layout;
`arm/conv-lr` `27a8648`.

- `a5-d8-half-attn-group128-6k`: a c3 a c3 a c3 a c3.
- `a5-d8-third-attn-group128-6k`: a c3 c3 a c3 c3 a c3.

The numbers are the lines of `score.jsonl` and `score_lunara.jsonl` in each run directory; Lunara is scored at
256 px, twice the training resolution (SPEC §8); the decoder-weighted loss is SPEC §8's; images/s is the median of
`imgs_per_s` in `train.jsonl` after step 1000, on a GPU shared with other jobs. The caption tables are
`scripts/probe_caption_use.py RUN_DIR 6000 OUT_JSON` from the same commit over the first 256 rows of the eval set,
written to `caption_use_6000.json` in each run directory.

## Score at 6000

| Run | Held-out | Δ | Lunara | Δ | Decoder-weighted held-out Δ | Lunara Δ | images/s |
|---|---|---|---|---|---|---|---|
| c3 c3 a c3 c3 c3 a c3 | 1.2700 | | 1.3069 | | | | 1188 |
| a c3 a c3 a c3 a c3 | 1.2680 | −0.0021 | 1.3074 | +0.0005 | −0.0043 | +0.0207 | 1100 |
| a c3 c3 a c3 c3 a c3 | 1.2675 | −0.0026 | 1.3053 | −0.0016 | −0.0069 | +0.0135 | 1106 |

## Over steps

Δ loss against groups of 128 by step; its loss in its rows.

| Run | Set | 1000 | 2000 | 3000 | 4000 | 5000 | 6000 |
|---|---|---|---|---|---|---|---|
| c3 c3 a c3 c3 c3 a c3 | held-out | 1.3368 | 1.3064 | 1.2921 | 1.2820 | 1.2751 | 1.2700 |
| c3 c3 a c3 c3 c3 a c3 | Lunara | 1.3658 | 1.3394 | 1.3264 | 1.3174 | 1.3108 | 1.3069 |
| a c3 a c3 a c3 a c3 | held-out | −0.0010 | −0.0017 | −0.0020 | −0.0008 | −0.0020 | −0.0021 |
| a c3 a c3 a c3 a c3 | Lunara | −0.0005 | −0.0001 | −0.0008 | +0.0004 | +0.0007 | +0.0005 |
| a c3 c3 a c3 c3 a c3 | held-out | −0.0016 | −0.0028 | −0.0032 | −0.0016 | −0.0029 | −0.0026 |
| a c3 c3 a c3 c3 a c3 | Lunara | −0.0016 | −0.0017 | −0.0033 | −0.0020 | −0.0012 | −0.0016 |

## By t

By t at 6000, the mean in each tenth of t; Δ against groups of 128.

| Run | Set | 0–0.1 | 0.1–0.2 | 0.2–0.3 | 0.3–0.4 | 0.4–0.5 | 0.5–0.6 | 0.6–0.7 | 0.7–0.8 | 0.8–0.9 | 0.9–1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| c3 c3 a c3 c3 c3 a c3 | held-out | 1.1015 | 1.2104 | 1.2868 | 1.3268 | 1.3464 | 1.3805 | 1.3877 | 1.3546 | 1.2365 | 1.0693 |
| c3 c3 a c3 c3 c3 a c3 | Lunara | 1.0992 | 1.2490 | 1.3411 | 1.3865 | 1.4176 | 1.4315 | 1.4407 | 1.3947 | 1.2537 | 1.0613 |
| a c3 a c3 a c3 a c3 | held-out | −0.0037 | −0.0004 | −0.0018 | −0.0023 | −0.0030 | −0.0025 | −0.0015 | −0.0007 | −0.0018 | −0.0027 |
| a c3 a c3 a c3 a c3 | Lunara | −0.0023 | −0.0003 | −0.0006 | −0.0016 | −0.0021 | −0.0019 | +0.0008 | +0.0047 | +0.0053 | +0.0032 |
| a c3 c3 a c3 c3 a c3 | held-out | −0.0030 | −0.0021 | −0.0042 | −0.0052 | −0.0048 | −0.0031 | −0.0007 | +0.0000 | −0.0005 | −0.0022 |
| a c3 c3 a c3 c3 a c3 | Lunara | −0.0019 | −0.0021 | −0.0044 | −0.0064 | −0.0068 | −0.0052 | −0.0017 | +0.0037 | +0.0045 | +0.0040 |

Decoder-weighted Lunara loss by t at 6000, Δ against groups of 128:

| Run | 0–0.1 | 0.1–0.2 | 0.2–0.3 | 0.3–0.4 | 0.4–0.5 | 0.5–0.6 | 0.6–0.7 | 0.7–0.8 | 0.8–0.9 | 0.9–1 |
|---|---|---|---|---|---|---|---|---|---|---|
| a c3 a c3 a c3 a c3 | −0.0065 | +0.0019 | −0.0003 | −0.0010 | −0.0009 | +0.0005 | +0.0172 | +0.0548 | +0.0816 | +0.0552 |
| a c3 c3 a c3 c3 a c3 | −0.0032 | −0.0046 | −0.0067 | −0.0063 | −0.0053 | −0.0003 | +0.0136 | +0.0449 | +0.0545 | +0.0450 |

## The caption gap

The loss with the null prompt in place of each row's caption, minus the loss with it, by t.

| Run | Layout | 0.05 | 0.15 | 0.25 | 0.35 | 0.45 | 0.55 | 0.65 | 0.75 | 0.85 | 0.95 | Mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| group128 | 3 3 a 3 3 3 a 3 | 0.0000 | 0.0002 | 0.0007 | 0.0015 | 0.0027 | 0.0050 | 0.0101 | 0.0170 | 0.0181 | 0.0219 | 0.0077 |
| half-attn-group128 | a 3 a 3 a 3 a 3 | 0.0000 | 0.0003 | 0.0008 | 0.0016 | 0.0028 | 0.0053 | 0.0103 | 0.0164 | 0.0175 | 0.0216 | 0.0077 |
| third-attn-group128 | a 3 3 a 3 3 a 3 | −0.0000 | 0.0002 | 0.0008 | 0.0014 | 0.0025 | 0.0050 | 0.0102 | 0.0171 | 0.0183 | 0.0220 | 0.0077 |

## Where attention reads it

Per attention block, means over the 10 t: the RMS of its write on the stream (all channels), the RMS of the part
read from the caption keys, and the caption's softmax mass times the head's openness, a mean over the 12 heads.

| Run | Block | Write | Caption part | Caption × open |
|---|---|---|---|---|
| group128 | 2 | 0.422 | 0.197 | 0.155 |
| group128 | 6 | 0.446 | 0.067 | 0.020 |
| half-attn-group128 | 0 | 0.776 | 0.274 | 0.146 |
| half-attn-group128 | 2 | 0.330 | 0.173 | 0.124 |
| half-attn-group128 | 4 | 0.678 | 0.103 | 0.047 |
| half-attn-group128 | 6 | 0.391 | 0.057 | 0.025 |
| third-attn-group128 | 0 | 0.820 | 0.322 | 0.187 |
| third-attn-group128 | 3 | 0.570 | 0.172 | 0.086 |
| third-attn-group128 | 6 | 0.449 | 0.060 | 0.021 |

## Read

- **On held-out both gain**: three attention blocks −0.0026, four −0.0021, decoder-weighted −0.0069 and −0.0043. On
  Lunara three gain 0.0016, four are level (+0.0005).
- **Both lose on Lunara's decoder-weighted loss above t 0.6**, by 0.014 to 0.082, and are about level or ahead below
  it; over all t three are +0.0135, four +0.0207. On held-out, at the training resolution, they do not lose at high t.
- **The caption gap is unchanged**: 0.0077 averaged over t in all three. Attention at block 0 writes most (0.78 and
  0.82, caption part 0.27 and 0.32), as in the layouts of log 2026-11-24-d8-caption-use; the last attention block
  reads the caption least (caption × open 0.020 to 0.025).
- **Both cost 7 % of throughput** (1100 and 1106 against 1188 images/s).
- *Hypothesis*: attention trained at 128 px meets a grid twice as wide on Lunara and carries the layout worse there
  at high t than the conv, whose reach does not depend on the grid; the more attention blocks, the larger the loss.
  Both layouts also put attention at block 0, and a c3 c3 c3 a c3 c3 c3 lost on Lunara's decoder-weighted loss over
  the top three tenths of t against the base (+0.012; its runs are those of log 2026-11-24-d8-kernel-layouts), so
  the place and the count are not separated here.
