# a5 at 8 blocks, 6000 steps: the conv over groups of channels, and the groups' gain under a matched step

Runs against `a5-d8-base-6k` (log 2026-11-24-d8-kernel-layouts: a5's layout at d768 × 8, every conv a depthwise
3×3), seed 41, the same config but the conv. In a grouped conv each output channel reads its group's inputs at each
tap; its kernel trains under the AdamW fallback as the depthwise one does, and its init std, 1/√(9 · inputs per
group), falls with the group while AdamW's step does not.

- `a5-d8-group{8,16,32}-6k`, `arm/conv-groups` `5eae93b`: groups of 8, 16 and 32 channels.
- `a5-d8-group32-lr-6k`, `arm/conv-groups-lr` `e94b314`: groups of 32 with the kernel's lr over √32, so its step
  relative to its init scale is the depthwise kernel's.

The numbers are the lines of `score.jsonl` and `score_lunara.jsonl` in each run directory; the decoder-weighted loss
is SPEC §8's; throughput is `imgs_per_s` in `train.jsonl` at step 6000: 1232, 1230 and 1235 images/s for the base,
groups of 32 and groups of 32 at the lower lr.

## Score at 6000

| Run | Held-out | Δ | Lunara | Δ | Decoder-weighted held-out Δ | Lunara Δ |
|---|---|---|---|---|---|---|
| base, depthwise | 1.2731 | | 1.3095 | | | |
| groups of 8 | 1.2731 | −0.0001 | 1.3098 | +0.0003 | −0.0014 | +0.0021 |
| groups of 16 | 1.2737 | +0.0005 | 1.3108 | +0.0012 | −0.0003 | +0.0011 |
| groups of 32 | 1.2708 | −0.0023 | 1.3081 | −0.0015 | −0.0064 | −0.0015 |
| groups of 32, lr over √32 | 1.2725 | −0.0006 | 1.3098 | +0.0002 | −0.0026 | +0.0058 |

## Over steps

Δ loss against the base by step; the base's loss in its row.

| Run | Set | 1000 | 2000 | 3000 | 4000 | 5000 | 6000 |
|---|---|---|---|---|---|---|---|
| base, depthwise | held-out | 1.3442 | 1.3102 | 1.2955 | 1.2850 | 1.2784 | 1.2731 |
| base, depthwise | Lunara | 1.3739 | 1.3435 | 1.3310 | 1.3203 | 1.3149 | 1.3095 |
| groups of 8 | held-out | −0.0021 | −0.0003 | −0.0003 | +0.0001 | +0.0001 | −0.0001 |
| groups of 8 | Lunara | −0.0027 | −0.0006 | −0.0011 | +0.0005 | +0.0002 | +0.0003 |
| groups of 16 | held-out | −0.0025 | −0.0001 | +0.0002 | +0.0006 | +0.0008 | +0.0005 |
| groups of 16 | Lunara | −0.0024 | −0.0006 | −0.0006 | +0.0015 | +0.0007 | +0.0012 |
| groups of 32 | held-out | −0.0041 | −0.0023 | −0.0020 | −0.0019 | −0.0024 | −0.0023 |
| groups of 32 | Lunara | −0.0043 | −0.0026 | −0.0028 | −0.0009 | −0.0028 | −0.0015 |
| groups of 32, lr over √32 | held-out | −0.0000 | +0.0005 | −0.0004 | −0.0002 | −0.0007 | −0.0006 |
| groups of 32, lr over √32 | Lunara | −0.0011 | +0.0001 | −0.0004 | +0.0006 | +0.0001 | +0.0002 |

## By t

By t at 6000, the mean in each tenth of t; Δ against the base.

| Run | Set | 0–0.1 | 0.1–0.2 | 0.2–0.3 | 0.3–0.4 | 0.4–0.5 | 0.5–0.6 | 0.6–0.7 | 0.7–0.8 | 0.8–0.9 | 0.9–1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base, depthwise | held-out | 1.1002 | 1.2127 | 1.2904 | 1.3314 | 1.3518 | 1.3859 | 1.3935 | 1.3585 | 1.2378 | 1.0693 |
| base, depthwise | Lunara | 1.0984 | 1.2507 | 1.3444 | 1.3912 | 1.4229 | 1.4369 | 1.4458 | 1.3974 | 1.2538 | 1.0606 |
| groups of 8 | held-out | +0.0009 | −0.0001 | −0.0001 | −0.0002 | +0.0001 | +0.0003 | −0.0001 | +0.0000 | −0.0009 | −0.0010 |
| groups of 8 | Lunara | +0.0006 | −0.0001 | −0.0006 | −0.0008 | −0.0008 | −0.0002 | +0.0003 | +0.0013 | +0.0018 | +0.0012 |
| groups of 16 | held-out | −0.0004 | +0.0007 | +0.0019 | +0.0026 | +0.0027 | +0.0011 | −0.0001 | −0.0005 | −0.0011 | −0.0013 |
| groups of 16 | Lunara | −0.0001 | +0.0007 | +0.0020 | +0.0026 | +0.0026 | +0.0019 | +0.0009 | +0.0004 | +0.0005 | +0.0008 |
| groups of 32 | held-out | +0.0022 | −0.0016 | −0.0029 | −0.0037 | −0.0042 | −0.0045 | −0.0039 | −0.0030 | −0.0017 | −0.0003 |
| groups of 32 | Lunara | +0.0016 | −0.0015 | −0.0025 | −0.0034 | −0.0039 | −0.0034 | −0.0023 | −0.0016 | +0.0002 | +0.0019 |
| groups of 32, lr over √32 | held-out | +0.0014 | −0.0008 | −0.0012 | −0.0013 | −0.0009 | −0.0010 | −0.0005 | −0.0003 | −0.0009 | −0.0008 |
| groups of 32, lr over √32 | Lunara | +0.0011 | −0.0008 | −0.0012 | −0.0015 | −0.0016 | −0.0009 | +0.0006 | +0.0019 | +0.0026 | +0.0019 |

## Read

- **Groups of 32 gain 0.0023 / 0.0015 at the depthwise kernel's lr, and lose the gain at a matched relative step**:
  with the lr over √32 they are at −0.0006 / +0.0002. The gain came with a kernel stepping √32 further relative to
  its scale, not with the grouping. Groups of 8 (√8 times the relative step) end level, groups of 16 slightly behind (+0.0005 /
  +0.0012); the gain is not monotone in the relative step either.
- **Groups of 32 lead most at 1000** (0.0041 / 0.0043) and keep about half of it on held-out, a third on Lunara. The gain sits in mid t, 0.0029 to 0.0045 held-out from t 0.2 to 0.7; below t 0.1 they are behind
  (+0.0022 / +0.0016).
- **At the matched step groups of 32 keep 0.0008 to 0.0016 from t 0.1 to 0.6 on both sets**, and lose it on Lunara
  above t 0.6 (up to +0.0026) and on Lunara's decoder-weighted loss (+0.0058).
- **A grouped conv of 32 costs no throughput** at d768 × 8.
- *Hypothesis*: the depthwise kernel steps too little for its scale at the fallback lr; a depthwise kernel at
  √32 times the lr reads that directly; groups of 8 and 16 level or behind at √8 and 4 times the step argue against a
  simple monotone gain.
