# a5 at 6000 steps: uniform t, and the logit-normal moved to t 0.7 over a uniform floor, against σ 1

Both arms ran from `arm/t-uniform-share` `98acb5e` (`t_uniform_share`: the share of each batch's t drawn uniformly on
(0, 1) instead of from the logit-normal), seed 41, and scored themselves on the seeded uniform score (SPEC §8).
`a5-t-uniform-6k`: every t uniform. `a5-t-shift-floor-6k`: shift 2.3333, which puts the logit-normal's median at t 0.7,
in the tenths from 0.6 to 0.8 where the loss by t of `a5-1ep-anneal6k` peaks (its `score.jsonl` and `score_lunara.jsonl`
at step 38173), σ 1, and a quarter of t uniform. The base is `a5-sigma1-6k` (log 2026-11-23-a5-sigma1): logit-normal, σ
1, shift 1. The seed spread is about 0.001; under about 0.002 is not resolved (log 2026-11-18-seed42). The numbers are
the last lines of `score.jsonl` and `score_lunara.jsonl` in each run directory; the decoder-weighted loss is SPEC §8's.

## Score

| Run | Held-out | Δ | Lunara | Δ | Decoder-weighted held-out Δ | Lunara Δ |
|---|---|---|---|---|---|---|
| base, logit-normal σ 1 | 1.2465 | | 1.2867 | | | |
| uniform t | 1.2510 | +0.0045 | 1.2908 | +0.0041 | +0.0047 | +0.0023 |
| median at 0.7, quarter uniform | 1.2572 | +0.0107 | 1.2984 | +0.0117 | +0.0098 | +0.0194 |

By t, the mean in each tenth of t; Δ against the base.

| t | 0–0.1 | 0.1–0.2 | 0.2–0.3 | 0.3–0.4 | 0.4–0.5 | 0.5–0.6 | 0.6–0.7 | 0.7–0.8 | 0.8–0.9 | 0.9–1 |
|---|---|---|---|---|---|---|---|---|---|---|
| base, held-out | 1.0969 | 1.1910 | 1.2513 | 1.2828 | 1.3001 | 1.3403 | 1.3600 | 1.3395 | 1.2324 | 1.0704 |
| uniform, Δ held-out | −0.0075 | +0.0006 | +0.0057 | +0.0101 | +0.0136 | +0.0136 | +0.0109 | +0.0064 | −0.0002 | −0.0077 |
| median 0.7, Δ held-out | −0.0033 | +0.0164 | +0.0272 | +0.0302 | +0.0274 | +0.0184 | +0.0074 | −0.0015 | −0.0048 | −0.0085 |
| base, Lunara | 1.0965 | 1.2330 | 1.3089 | 1.3443 | 1.3744 | 1.3945 | 1.4167 | 1.3862 | 1.2545 | 1.0628 |
| uniform, Δ Lunara | −0.0051 | +0.0002 | +0.0044 | +0.0090 | +0.0120 | +0.0124 | +0.0092 | +0.0039 | −0.0003 | −0.0046 |
| median 0.7, Δ Lunara | −0.0024 | +0.0130 | +0.0245 | +0.0300 | +0.0270 | +0.0195 | +0.0096 | +0.0020 | −0.0003 | −0.0051 |

## Read

- *Measured*: **the logit-normal at σ 1, shift 1 is ahead of both, past the spread**: uniform t by 0.004 to 0.005 on the
  plain score, the median at 0.7 by 0.011 to 0.012.
- *Measured*: **uniform t gains only at the ends and loses the middle.** Below t 0.1 and above 0.9 it is 0.005 to 0.008
  ahead; from t 0.3 to 0.8 it is 0.004 to 0.014 behind. The ends that σ 1 gained over σ 0.7 do not keep paying as more
  samples go there, while the middle gives back more.
- **Moving the draw to where the loss peaks does not lower the peak.** With the median at 0.7 the loss from t 0.6 to 0.8
  is level with the base or behind (−0.002 to +0.010); the gain is above 0.8: 0.005 to 0.009 on held-out, on Lunara only
  0.005 above 0.9; the cost from t 0.1 to 0.5 is 0.013 to 0.030. The arm moves the median and adds the uniform quarter
  together, so it does not isolate a shift. *Hypothesis*: the loss at t 0.6 to 0.8 is mostly what the data leaves
  unpredictable there, not undertraining, so samples spent on it buy little.
