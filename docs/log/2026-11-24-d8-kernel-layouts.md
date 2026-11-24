# a5 at 8 blocks, 6000 steps: the conv kernel and where attention sits, ten layouts against 3×3 everywhere

Eleven runs from `arm/kernel-study` `4780ac2` (`BlockType.kernel`, the conv's kernel per block type), a5 at d768 × 8
(87M parameters), seed 41, 6000 steps, otherwise a5's settings; each scored itself on the seeded uniform score (SPEC
§8). The base, `a5-d8-base-6k`, is a5's layout cut to 8 blocks, every conv 3×3. Layouts read block 0 to 7: `a` an
attention block, a digit a conv of that kernel. The numbers are the lines of `score.jsonl` and `score_lunara.jsonl` in
each run directory `a5-d8-NAME-6k`; the decoder-weighted loss is SPEC §8's. The rings are
`scripts/probe_conv_taps.py RUN_DIR 6000` from the same commit. The seed spread is measured at 24 blocks (about
0.001, log 2026-11-18-seed42), not at 8.

## Score at 6000

| Run | Layout | Held-out | Δ | Lunara | Δ | Decoder-weighted held-out Δ | Lunara Δ |
|---|---|---|---|---|---|---|---|
| base | 3 3 a 3 3 3 a 3 | 1.2731 | | 1.3095 | | | |
| attn-first | a 3 3 3 a 3 3 3 | 1.2732 | +0.0001 | 1.3089 | −0.0007 | +0.0046 | +0.0042 |
| period | a 7 5 3 a 7 5 3 | 1.2744 | +0.0012 | 1.3103 | +0.0008 | +0.0021 | +0.0005 |
| period-5last | a 7 5 3 a 7 5 5 | 1.2750 | +0.0018 | 1.3110 | +0.0015 | +0.0001 | −0.0009 |
| period-rotated | 3 a 7 5 3 a 7 5 | 1.2720 | −0.0011 | 1.3087 | −0.0009 | −0.0023 | −0.0022 |
| graded | 7 7 a 5 5 3 a 3 | 1.2729 | −0.0002 | 1.3093 | −0.0002 | +0.0032 | +0.0002 |
| funnel-attn | 7 5 3 a 5 3 a 3 | 1.2721 | −0.0011 | 1.3090 | −0.0005 | −0.0003 | +0.0004 |
| a75a5-333 | a 7 5 a 5 3 3 3 | 1.2720 | −0.0011 | 1.3082 | −0.0013 | +0.0002 | −0.0004 |
| a7a5-3333 | a 7 a 5 3 3 3 3 | 1.2708 | −0.0024 | 1.3077 | −0.0019 | −0.0011 | +0.0013 |
| k5 | 5 5 a 5 5 5 a 5 | 1.2751 | +0.0020 | 1.3117 | +0.0022 | +0.0030 | +0.0139 |
| k7 | 7 7 a 7 7 7 a 7 | 1.2736 | +0.0004 | 1.3103 | +0.0007 | −0.0011 | +0.0025 |

## Over steps

Δ loss against the base by step, held-out; the base's loss in its row.

| Run | 1000 | 2000 | 3000 | 4000 | 5000 | 6000 |
|---|---|---|---|---|---|---|
| base | 1.3442 | 1.3102 | 1.2955 | 1.2850 | 1.2784 | 1.2731 |
| attn-first | −0.0014 | −0.0007 | −0.0010 | −0.0003 | −0.0001 | +0.0001 |
| period | −0.0008 | +0.0011 | +0.0005 | +0.0010 | +0.0009 | +0.0012 |
| period-5last | −0.0009 | +0.0011 | +0.0009 | +0.0016 | +0.0016 | +0.0018 |
| period-rotated | −0.0011 | −0.0008 | −0.0010 | −0.0007 | −0.0011 | −0.0011 |
| graded | −0.0011 | −0.0004 | −0.0006 | +0.0000 | −0.0007 | −0.0002 |
| funnel-attn | −0.0020 | −0.0012 | −0.0014 | −0.0008 | −0.0015 | −0.0011 |
| a75a5-333 | −0.0014 | −0.0002 | −0.0012 | −0.0007 | −0.0012 | −0.0011 |
| a7a5-3333 | −0.0006 | −0.0007 | −0.0018 | −0.0018 | −0.0026 | −0.0024 |
| k5 | −0.0010 | +0.0012 | +0.0014 | +0.0018 | +0.0019 | +0.0020 |
| k7 | −0.0007 | +0.0010 | +0.0009 | +0.0009 | +0.0003 | +0.0004 |

Δ loss against the base by step, Lunara; the base's loss in its row.

| Run | 1000 | 2000 | 3000 | 4000 | 5000 | 6000 |
|---|---|---|---|---|---|---|
| base | 1.3739 | 1.3435 | 1.3310 | 1.3203 | 1.3149 | 1.3095 |
| attn-first | −0.0022 | −0.0010 | −0.0010 | +0.0009 | −0.0007 | −0.0007 |
| period | −0.0008 | +0.0014 | +0.0006 | +0.0016 | +0.0001 | +0.0008 |
| period-5last | −0.0015 | +0.0012 | +0.0003 | +0.0022 | +0.0009 | +0.0015 |
| period-rotated | −0.0007 | −0.0007 | −0.0013 | −0.0001 | −0.0011 | −0.0009 |
| graded | −0.0000 | +0.0004 | +0.0002 | +0.0000 | −0.0000 | −0.0002 |
| funnel-attn | −0.0021 | −0.0012 | −0.0017 | −0.0007 | −0.0014 | −0.0005 |
| a75a5-333 | −0.0015 | −0.0006 | −0.0015 | −0.0007 | −0.0015 | −0.0013 |
| a7a5-3333 | −0.0006 | −0.0010 | −0.0017 | −0.0013 | −0.0025 | −0.0019 |
| k5 | −0.0019 | +0.0016 | +0.0008 | +0.0023 | +0.0017 | +0.0022 |
| k7 | +0.0000 | +0.0018 | +0.0016 | +0.0016 | +0.0004 | +0.0007 |

## By t

By t at 6000, the mean in each tenth of t, held-out; Δ against the base.

| t | 0–0.1 | 0.1–0.2 | 0.2–0.3 | 0.3–0.4 | 0.4–0.5 | 0.5–0.6 | 0.6–0.7 | 0.7–0.8 | 0.8–0.9 | 0.9–1 |
|---|---|---|---|---|---|---|---|---|---|---|
| base | 1.1002 | 1.2127 | 1.2904 | 1.3314 | 1.3518 | 1.3859 | 1.3935 | 1.3585 | 1.2378 | 1.0693 |
| attn-first | +0.0014 | −0.0001 | −0.0002 | −0.0006 | −0.0009 | −0.0004 | −0.0002 | +0.0009 | +0.0000 | +0.0005 |
| period | +0.0003 | +0.0008 | +0.0019 | +0.0024 | +0.0028 | +0.0029 | +0.0020 | +0.0003 | −0.0005 | −0.0008 |
| period-5last | +0.0009 | +0.0016 | +0.0034 | +0.0043 | +0.0049 | +0.0038 | +0.0018 | +0.0004 | −0.0009 | −0.0021 |
| period-rotated | +0.0020 | −0.0007 | −0.0011 | −0.0014 | −0.0016 | −0.0018 | −0.0019 | −0.0022 | −0.0017 | −0.0010 |
| graded | +0.0011 | +0.0001 | −0.0006 | −0.0004 | −0.0001 | +0.0000 | −0.0002 | −0.0011 | −0.0010 | −0.0001 |
| funnel-attn | +0.0001 | −0.0007 | −0.0014 | −0.0018 | −0.0023 | −0.0020 | −0.0015 | −0.0005 | +0.0000 | −0.0006 |
| a75a5-333 | −0.0001 | −0.0007 | −0.0014 | −0.0015 | −0.0018 | −0.0016 | −0.0016 | −0.0015 | −0.0009 | −0.0003 |
| a7a5-3333 | −0.0008 | −0.0019 | −0.0036 | −0.0046 | −0.0044 | −0.0035 | −0.0018 | −0.0014 | −0.0016 | −0.0003 |
| k5 | +0.0008 | +0.0021 | +0.0038 | +0.0049 | +0.0052 | +0.0030 | +0.0007 | −0.0005 | −0.0007 | +0.0007 |
| k7 | +0.0002 | +0.0009 | +0.0021 | +0.0024 | +0.0022 | +0.0007 | −0.0011 | −0.0019 | −0.0014 | +0.0004 |

By t at 6000, the mean in each tenth of t, Lunara; Δ against the base.

| t | 0–0.1 | 0.1–0.2 | 0.2–0.3 | 0.3–0.4 | 0.4–0.5 | 0.5–0.6 | 0.6–0.7 | 0.7–0.8 | 0.8–0.9 | 0.9–1 |
|---|---|---|---|---|---|---|---|---|---|---|
| base | 1.0984 | 1.2507 | 1.3444 | 1.3912 | 1.4229 | 1.4369 | 1.4458 | 1.3974 | 1.2538 | 1.0606 |
| attn-first | +0.0010 | −0.0004 | −0.0009 | −0.0019 | −0.0028 | −0.0032 | −0.0021 | +0.0003 | +0.0007 | +0.0023 |
| period | +0.0003 | +0.0001 | +0.0011 | +0.0011 | +0.0008 | +0.0003 | −0.0002 | +0.0006 | +0.0014 | +0.0022 |
| period-5last | +0.0007 | +0.0009 | +0.0024 | +0.0032 | +0.0033 | +0.0025 | +0.0011 | +0.0001 | −0.0002 | +0.0008 |
| period-rotated | +0.0016 | −0.0009 | −0.0014 | −0.0023 | −0.0026 | −0.0025 | −0.0031 | −0.0016 | +0.0014 | +0.0026 |
| graded | +0.0007 | +0.0000 | −0.0006 | −0.0009 | −0.0005 | −0.0001 | +0.0002 | −0.0004 | −0.0003 | −0.0004 |
| funnel-attn | +0.0001 | −0.0006 | −0.0012 | −0.0023 | −0.0029 | −0.0026 | −0.0013 | +0.0002 | +0.0026 | +0.0025 |
| a75a5-333 | −0.0001 | −0.0009 | −0.0020 | −0.0035 | −0.0041 | −0.0039 | −0.0024 | +0.0009 | +0.0016 | +0.0014 |
| a7a5-3333 | −0.0004 | −0.0015 | −0.0037 | −0.0056 | −0.0060 | −0.0043 | −0.0018 | +0.0010 | +0.0020 | +0.0014 |
| k5 | +0.0005 | +0.0011 | +0.0029 | +0.0037 | +0.0034 | +0.0020 | +0.0005 | +0.0008 | +0.0026 | +0.0041 |
| k7 | −0.0001 | +0.0002 | +0.0011 | +0.0014 | +0.0009 | +0.0006 | −0.0001 | +0.0005 | +0.0009 | +0.0017 |

## Where the conv's weight sits

Share of the squared kernel weight on each ring of taps (ring 0 the centre), summed over channels; the share a kernel
drawn at init has in parentheses.

| Run | Block | Kernel | Ring 0 | Ring 1 | Ring 2 | Ring 3 |
|---|---|---|---|---|---|---|
| base | 0, 1 | 3×3 | 0.121, 0.110 (0.111) | 0.879, 0.890 (0.889) | | |
| | 3, 4, 5, 7 | 3×3 | 0.228, 0.228, 0.187, 0.167 (0.111) | 0.772, 0.772, 0.813, 0.833 (0.889) | | |
| a7a5-3333 | 1 | 7×7 | 0.042 (0.020) | 0.632 (0.163) | 0.154 (0.327) | 0.172 (0.490) |
| | 3 | 5×5 | 0.172 (0.040) | 0.647 (0.320) | 0.181 (0.640) | |
| | 4–7 | 3×3 | 0.185–0.264 (0.111) | 0.736–0.815 (0.889) | | |
| funnel-attn | 0 | 7×7 | 0.037 (0.020) | 0.356 (0.163) | 0.246 (0.327) | 0.360 (0.490) |
| | 1 | 5×5 | 0.054 (0.040) | 0.710 (0.320) | 0.237 (0.640) | |
| | 2 | 3×3 | 0.121 (0.111) | 0.879 (0.889) | | |
| | 4 | 5×5 | 0.207 (0.040) | 0.648 (0.320) | 0.145 (0.640) | |
| | 5, 7 | 3×3 | 0.140, 0.111 (0.111) | 0.860, 0.889 (0.889) | | |
| period | 1 | 7×7 | 0.041 (0.020) | 0.515 (0.163) | 0.185 (0.327) | 0.259 (0.490) |
| | 2 | 5×5 | 0.086 (0.040) | 0.735 (0.320) | 0.179 (0.640) | |
| | 3 | 3×3 | 0.169 (0.111) | 0.831 (0.889) | | |
| | 5 | 7×7 | 0.236 (0.020) | 0.585 (0.163) | 0.090 (0.327) | 0.089 (0.490) |
| | 6 | 5×5 | 0.152 (0.040) | 0.790 (0.320) | 0.058 (0.640) | |
| | 7 | 3×3 | 0.111 (0.111) | 0.889 (0.889) | | |
| k7 | 0, 1 | 7×7 | 0.041, 0.044 (0.020) | 0.451, 0.651 (0.163) | 0.235, 0.144 (0.327) | 0.274, 0.161 (0.490) |
| | 3, 4, 5 | 7×7 | 0.087, 0.120, 0.100 (0.020) | 0.677, 0.714, 0.797 (0.163) | 0.119, 0.087, 0.055 (0.327) | 0.117, 0.079, 0.048 (0.490) |
| | 7 | 7×7 | 0.091 (0.020) | 0.853 (0.163) | 0.033 (0.327) | 0.023 (0.490) |

## Read

- **a 7 a 5 3 3 3 3 leads.** It is ahead by 0.0024 / 0.0019 at 6000, twice the next layouts (0.0011 / 0.0013 at
  best); its lead on held-out grows from 0.0006 at 1000 to 0.0018 at 3000, where it passes the others, and to 0.0024
  to 0.0026 from 5000.
  The gain is in mid t: 0.0036 to 0.0046 held-out and 0.0037 to 0.0060 on Lunara from t 0.2 to 0.5. On the
  decoder-weighted loss, which weights high t, it is ahead on held-out and behind on Lunara.
- **Across the layouts the gains sit in mid t and the costs at the ends.** Nearly every layout is ahead of the base
  from t 0.2 to 0.6 and behind on Lunara from t 0.8 (by 0.0014 to 0.0041) or held-out below t 0.1 (attn-first,
  period-rotated, graded by 0.0011 to 0.0020); the leader is behind on Lunara above t 0.7 as well.
- **At 1000 every layout is level with or ahead of the base**, the large-kernel ones as well; at this depth an early
  lead does not separate the layouts. Funnel-attn leads on held-out at 1000 (0.0020) and keeps about half of it
  there, a quarter on Lunara.
- **Large kernels everywhere, or one at the very end, cost**: 5×5 everywhere +0.0020 / +0.0022 (+0.014
  decoder-weighted on Lunara), 7×7 everywhere +0.0004 / +0.0007, and ending the period on a 5×5 instead of a 3×3
  costs 0.0006 against the period. A 7×7 or 5×5 early in the stack does not: the three layouts ahead by 0.0011 or more
  besides the period-rotated carry one after their first attention. The period, which gained at 24 blocks (log
  2026-11-22-conv-kernel-layouts), is behind here.
- **A 7×7 puts more of its weight on ring 1 the deeper it sits**: in k7 0.45 at block 0 up to 0.85 at block 7, rings
  2 and 3 falling with it; the period's two 7×7s, 0.52 at block 1 and 0.59 at block 5, follow it. *Hypothesis*: a
  late large kernel trains toward a 3×3 and pays for its outer rings in noise; the rings do not show the cost
  itself.
- **Attention first with 3×3s (a 3 3 3 a 3 3 3) is level on loss** (+0.0001 / −0.0007) and behind on the
  decoder-weighted loss (+0.0046 / +0.0042). The leader differs from it in three ways at once: the second attention
  at block 2 instead of 4, a 7×7 and a 5×5 between and after the attentions, and four 3×3s at the end; the runs do
  not separate them. Attention at 1 and 5 (period-rotated) and at 3 and 6 (funnel-attn) reach 0.0011 without
  attention first. What attention at block 0 adds to the prompt's use does not show on loss; the caption gap by t
  (`scripts/probe_caption_use.py`) reads it.
