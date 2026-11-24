# a5 at 6000 steps: long skips by a slice and a meta scalar, mirrored and as a chain of three

Two arms against `a5-sigma1-6k` (log 2026-11-23-a5-sigma1), a5 as on main, whose twelve long skips add the meta
channels after block i to those before block 23 − i, each by a per-channel weight from zero (SPEC §3). Same config
but the name, seed 41; each run scored itself on the seeded uniform score (SPEC §8).

- `a5-skip-scalars-6k`, `arm/skip-scalars` `9c493f6`: the same twelve mirrored skips, each adding the early slice
  by one scalar and the early meta channels by another, from zero, the meta then held at unit RMS.
- `a5-skip-chain-6k`, `arm/skip-chain` `757225d`: three skips instead, a chain: block 0's output into block 8, the
  stream entering block 8 into block 16, the stream entering block 16 into block 22 (the last attention block);
  each by a slice and a meta scalar from zero.

The numbers are the lines of `score.jsonl` and `score_lunara.jsonl` in each run directory; the decoder-weighted loss
is SPEC §8's. The scalars are read from each run's checkpoint at 6000 (`skips.N` in `model.safetensors`).

## Score at 6000

| Run | Held-out | Δ | Lunara | Δ | Decoder-weighted held-out Δ | Lunara Δ |
|---|---|---|---|---|---|---|
| base: twelve mirrored skips, meta, per-channel weight | 1.2465 | | 1.2867 | | | |
| twelve mirrored skips, a slice and a meta scalar | 1.2468 | +0.0003 | 1.2871 | +0.0004 | +0.0004 | −0.0043 |
| a chain of three, a slice and a meta scalar | 1.2482 | +0.0017 | 1.2880 | +0.0013 | +0.0022 | +0.0041 |

## Over steps

Δ loss against the base by step; the base's loss in its row.

| Run | Set | 1000 | 2000 | 3000 | 4000 | 5000 | 6000 |
|---|---|---|---|---|---|---|---|
| a5-sigma1-6k | held-out | 1.3246 | 1.2896 | 1.2724 | 1.2606 | 1.2521 | 1.2465 |
| a5-sigma1-6k | Lunara | 1.3558 | 1.3239 | 1.3093 | 1.2995 | 1.2921 | 1.2867 |
| a5-skip-scalars-6k | held-out | +0.0009 | −0.0003 | −0.0002 | −0.0000 | −0.0000 | +0.0003 |
| a5-skip-scalars-6k | Lunara | +0.0007 | −0.0001 | +0.0007 | +0.0007 | −0.0001 | +0.0004 |
| a5-skip-chain-6k | held-out | +0.0005 | +0.0006 | +0.0008 | +0.0015 | +0.0018 | +0.0017 |
| a5-skip-chain-6k | Lunara | +0.0006 | +0.0006 | +0.0006 | +0.0007 | +0.0011 | +0.0013 |

## By t

By t at 6000, the mean in each tenth of t; Δ against the base.

| Run | Set | 0–0.1 | 0.1–0.2 | 0.2–0.3 | 0.3–0.4 | 0.4–0.5 | 0.5–0.6 | 0.6–0.7 | 0.7–0.8 | 0.8–0.9 | 0.9–1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| a5-sigma1-6k | held-out | 1.0969 | 1.1910 | 1.2513 | 1.2828 | 1.3001 | 1.3403 | 1.3600 | 1.3395 | 1.2324 | 1.0704 |
| a5-sigma1-6k | Lunara | 1.0965 | 1.2330 | 1.3089 | 1.3443 | 1.3744 | 1.3945 | 1.4167 | 1.3862 | 1.2545 | 1.0628 |
| a5-skip-scalars-6k | held-out | +0.0013 | +0.0016 | +0.0014 | +0.0001 | −0.0009 | −0.0004 | −0.0005 | −0.0006 | +0.0005 | +0.0002 |
| a5-skip-scalars-6k | Lunara | +0.0014 | +0.0016 | +0.0017 | +0.0007 | −0.0006 | −0.0004 | +0.0001 | +0.0006 | −0.0000 | −0.0005 |
| a5-skip-chain-6k | held-out | +0.0008 | +0.0017 | +0.0033 | +0.0037 | +0.0039 | +0.0036 | +0.0022 | +0.0009 | −0.0009 | −0.0020 |
| a5-skip-chain-6k | Lunara | +0.0006 | +0.0012 | +0.0022 | +0.0028 | +0.0029 | +0.0027 | +0.0021 | +0.0006 | −0.0008 | −0.0012 |

## The learned scalars at 6000

Mirrored skips, from the innermost (block 11 into 12) to the outermost (block 0 into 23); slice, meta.

| Source → receiver | 11→12 | 10→13 | 9→14 | 8→15 | 7→16 | 6→17 | 5→18 | 4→19 | 3→20 | 2→21 | 1→22 | 0→23 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| slice | 0.018 | 0.048 | 0.098 | 0.168 | 0.116 | 0.106 | 0.087 | 0.061 | −0.042 | −0.049 | −0.268 | −0.443 |
| meta | 1.281 | 0.281 | 0.075 | −0.051 | 0.032 | 0.085 | 0.309 | −0.038 | 0.135 | 0.090 | 0.270 | 0.061 |

The chain; slice, meta.

| Link | out 0 → in 8 | in 8 → in 16 | in 16 → in 22 |
|---|---|---|---|
| slice | 0.412 | 0.088 | −0.393 |
| meta | 0.586 | 0.633 | 0.461 |

## Read

- **Two scalars per mirrored skip are level with the per-channel meta weights** on the plain loss (+0.0003 /
  +0.0004), ahead on Lunara's decoder-weighted loss by 0.0043, behind below t 0.3 by 0.0013 to 0.0017 on both sets
  and ahead on held-out from t 0.4 to 0.8. Two scalars, one of them a slice term the base does not have, replace 640
  per-channel weights per skip.
- **The outermost skips subtract the early slice**: −0.44 from block 0 into block 23, −0.27 from block 1 into 22,
  and the chain's last link −0.39 into block 22; the slice scalars are positive from 11→12 to 4→19 (up to 0.17) and
  negative from 3→20 outward. *Hypothesis*: near the output the net takes part of the early working latent back out
  of the slice.
- **Correction (2026-11-24) on the innermost skip (`11→12`, meta `1.281`):** at even depth, `len(self.skips) = depth // 2`
  saves block 11's output and pops it immediately before block 12 (`early == tokens`, zero blocks skipped). On the meta
  channels, `hold((1 + s) · u) == hold(u)` is mathematically invariant for every `s > -1`, so `1.281` is bf16
  rounding-noise drift under `StochasticAdamW` rather than a learned meta skip (and `0.018` on the slice is a plain
  scalar rescaling between blocks 11 and 12). Excluding `11→12`, the mirrored meta scalars range from `−0.051` to
  `+0.309`; the chain's meta scalars stay positive (`0.46` to `0.63`).
- **The chain costs 0.0017 / 0.0013**, growing from 0.0005 at 1000, in mid t: 0.0033 to 0.0039 held-out from t 0.2
  to 0.6; it is ahead above t 0.8. Three links carry less than twelve mirrored ones; the runs do not separate the
  count from the chain's shape.
