# What the network predicts: the target, its geometry and the skip

Topic doc for PLAN Group K (K2, K3, the slice as a canvas; K1 closed in archive 2026-11-22-a5-held-stream-and-linear-skip). It explains the objective from the ground up: what the network is asked for,
why the x0-velocity target behaves as it does, where the noisy input enters the prediction, and what the model
measurably does with it. Sources: Ostris's thread (`references/ostris-x0-velocity-thread.md`, the figure
`references/x0-velocity-targets.jpg`), the residual-gating handover §3.2 (the skip), EDM (Karras et al. 2022,
`c_skip` and `c_out`), the Gemini thread (AnisoFlow). Measured numbers live in `log/`, closures in `archive/`.

## The objective as built (SPEC §4)

- **Noising.** A clean latent x and a noise draw ε mix on a straight line: `x_t = (1 − t)·x + t·ε`, t = 0 clean,
  t = 1 pure noise. The velocity along the line is `v = ε − x`, the same at every t.
- **Target.** `T = x_t − v = x + (1 − t)(x − ε)`. The network's output F is the stream's first 128 channels after the
  last block (the slice), read out raw.
- **Loss.** `‖F − T‖²`, which is identically `‖v̂ − v‖²` with `v̂ = x_t − F`: the plain flow-matching velocity loss,
  unweighted. The sampler gets `v̂ = x_t − F` and runs unchanged.
- **The skip.** The slice starts at x_t: the patch embed concatenates the raw patch with a projection of it. With
  the gates at zero the model outputs `F = x_t`, so `v̂ = 0`, and each block adds a correction to the slice.

## x0 velocity as Ostris states it

The design takes its target from Ostris's thread (`references/ostris-x0-velocity-thread.md`). What it states, kept
here so that a change can be argued against it.

**Target.** `x_t − (ε − x) = x + (1 − t)(x − ε)`: plain x0 prediction at the pure-noise end, below that x0
extrapolated one unit along the flow line.

**Principles.**
1. **The forward process and the sampling trajectory of flow matching, exactly.**
2. **One subtraction back to a velocity,** `v̂ = x_t − F`, so any flow-matching sampler, scheduler or guidance runs
   unchanged. (No division by t follows from it; the thread's reply from @grok says so, Ostris does not.)
3. **An image-shaped output at every t,** never a noise field.
4. **A correction of one size at every t.** The difference between the network's input and its target is `−v`,
   neither shrinking at the clean end, which starves the fine-detail steps (x0), nor growing there, where the network
   has to reproduce and invert its own input (velocity).
5. **The loss is exactly the flow-matching velocity loss,** unweighted, with no timestep weighting.

**Claims.** It trains more stably than velocity or x0 prediction, and it is more tolerant of high-frequency content,
so models do better with more latent channels and deeper compression. A model has to be trained to use it, but
both kinds warm-start and convert with a little fine-tuning: x0 models pick it up quickly, flow-matching models need
their output negated.

**Evidence offered.** Qualitative only: MOSS-Image converted to 64× latent compression (patch 8 on the latent in
place of 2), one day on one GPU per target, still training; samples of each shown side by side, described in the
reference file's summary as sharper and more coherent for x0 velocity. No metric, no ablation.

**How a4 holds to them.** a4 keeps all five. Principle 4 follows directly here: the slice starts at x_t and is read out
raw, so the trunk writes exactly the correction `−v`. In a DiT whose output comes through a final projection there
is no such path, and the correction is only the difference between what goes in and what comes out.

*Decided* (2026-11-21): the design is called x0 velocity only while it keeps the five principles. A change that
gives one up says which, and the design is then named for what it is.

## Three targets, one line

The figure `references/x0-velocity-targets.jpg` shows one image under the three targets, at five noise levels, on
one colour scale. What changes between them is the correction the network must make, its target less its input,
`target − x_t`. For unit-variance latents:

| Target | Output at t = 1 | Output at t = 0 | Correction | Its variance, t = 1 → 0.5 → 0 |
|---|---|---|---|---|
| velocity (flow matching) | ε − x | ε − x | `(1 − t)·ε − (2 − t)·x` | 1 → 2.5 → 5 |
| x0 | x | x | `t·(x − ε)` | 2 → 0.5 → 0 |
| x0 velocity | x | 2x − ε | `−v` | 2 → 2 → 2 |

- **Velocity:** the output is a noise field. Its correction grows toward the clean end, where the network has to
  reproduce its input and invert it.
- **x0:** the output is an image. Its correction vanishes at the clean end, and its loss, `t²` times the velocity
  loss, weighs the fine-detail steps least.
- **x0 velocity:** the output is image-shaped at every t, and the correction is `−v`, of one size at every t, with
  the velocity loss unchanged. At t = 1 it is x0 prediction; below that it is x0 carried on along the line, so at
  t = 0 it asks for `2x − ε`: the clean image with the noise subtracted, the speckle in the figure's last column.

## The geometry: everything happens on one line

In high dimensions a noise draw is almost exactly orthogonal to any fixed image (cosine about `1/√D`), and both have
about the same length. So the whole objective lives in the plane of x and ε, and can be drawn with x = (1, 0),
ε = (0, 1), the origin O being the zero latent, the mean (taken here to decode to grey; not checked by a decode):

```
  ε ●  (0, 1)
    │ ╲
    │   ╲
    │     ●     x_t = (1 − t, t): from x at t = 0 to ε at t = 1
    │       ╲
    │         ╲
  O ●───────────● x  (1, 0)
                  ╲
                    ╲
                      ●     T = x_t − v = (2 − t, t − 1): from x at t = 1 to 2x − ε at t = 0
                        ╲
                          ╲
                            ● 2x − ε  (2, −1)
```

- **The line.** ε, x and 2x − ε lie on one line, `x + y = 1`. The noisy input x_t walks its segment from x to ε.
  The velocity `v = ε − x = (−1, 1)` is the line's direction, of squared length 2.
- **The target is the input moved back one chord.** `T = x_t − v` sits exactly one chord length, |v|, from x_t, toward x
  and past it: where the path would be at time `t − 1`. That fixed distance is the constant correction.
- **The best linear skip is T's shadow on x_t.** A prediction `c·x_t` can only move along the line through O and
  x_t. The best c is the projection of T onto that ray:

  **c(t) = 2(1 − t)² / ((1 − t)² + t²) = 1 − (2t − 1) / ((1 − t)² + t²)**

  (`c = Cov(T, x_t) / Var(x_t)`; the handover's form is the second). What is left, the part of T perpendicular to
  x_t, has length `1/|x_t|`, with `|x_t|² = (1 − t)² + t²`.
- **Why 0 to 2, not 0 to 1.** At t = 1, x_t = ε is orthogonal to T = x: the shadow is zero, c = 0. At t = 0,
  x_t = x and T = 2x − ε: the shadow is 2x, c = 2. The 2 is the target's overshoot past x. For the plain x0 target
  the shadow is `c = (1 − t)/((1 − t)² + t²)`, which runs from 1 to 0.
- **Why the linear error peaks at t = 0.5.** The line comes closest to O at its midpoint, `|x_t| = 1/√2`, and there
  x_t is perpendicular to v: the input says nothing linear about which way along the line to go, and all of v is
  left, `1/|x_t|² = 2`. Toward either end x_t turns toward the line, and part of v shows in it. With a latent
  variance s² (x at (s, 0) in the plane) the closest point is at `t = s²/(1 + s²)`; a4's latents (mean square
  1.114) put it at t 0.53.
- **Grey.** As t → 1, c → 0: the best linear guess is O, the mean latent, grey. Cancelling the noise without
  replacing it with structure leaves grey. *Hypothesis*: grey patches in samples are regions where the high-t
  predictions stayed near the conditional mean, which the low-t steps, mostly scaling what is there (c near 2),
  cannot fill.

This picture is exact for Gaussian latents. Real latents are not Gaussian, so part of the perpendicular remainder is
predictable from the image's structure and the caption: that part is what the trunk learns. The linear numbers
below measure how much work the skip leaves, not irreducible error.

| t | 0 | 0.1 | 0.25 | 0.5 | 0.65 | 0.75 | 0.9 | 1 |
|---|---|---|---|---|---|---|---|---|
| c(t), the linear skip | 2.00 | 1.98 | 1.80 | 1.00 | 0.45 | 0.20 | 0.02 | 0 |
| remainder variance with the identity (c = 1) | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| remainder variance with c(t), `1/|x_t|²` | 1.00 | 1.22 | 1.60 | 2.00 | 1.84 | 1.60 | 1.22 | 1.00 |
| c_out(t), its RMS `1/|x_t|` | 1.00 | 1.10 | 1.26 | 1.41 | 1.36 | 1.26 | 1.10 | 1.00 |

The identity is the best skip exactly at the line's midpoint, which is why the design works without a skip
coefficient; toward both ends it leaves up to twice the variance the best linear skip does.

## What a4 does with it

*Measured* on the annealed one-pass reference (log 2026-11-21-linear-skip-probe, `scripts/probe_linear_skip.py`):

- **The trunk learns the rescale exactly.** The correction it writes, regressed on x_t, has the slope `c(t) − 1` to
  within 0.007 at every t.
- **At the ends the rescale is most of what it writes:** 0.78 of its correction's energy at t 0.16, 0.69 at t 0.84;
  none at the midpoint. *Hypothesis*: this is a capacity cost. The branch norms bound each write, so a correction
  is assembled from many writes, and the rescale takes most of them where it is large.
- **The loss peaks at t 0.66 to 0.74, not at the midpoint.** The best linear predictor's loss peaks at t 0.53; a4's
  loss is lowest against it there (about 0.61 of it) and peaks later, in the upper-middle noise. *Hypothesis*: the
  weak band is where the image's layout has to be committed from little signal.

## K1. Where the noisy input enters the prediction

The question: should the prediction start from x_t, or from the best linear prediction `c(t)·x_t`, so that the trunk
writes only what a rescale of its input cannot give?

**Forms.**
- (a) **The skip at the input.** The slice starts at `c(t)·x_t`. The read-out stays the raw slice, and the slice is
  the prediction so far from the first block on; with the gates at zero the model is the best linear predictor. The
  meta channels still embed x_t itself, so no information is lost. At t → 0 the slice starts at twice x_t.
- (b) **The skip at the read-out, EDM's `c_skip`.** The slice starts at x_t and `F = slice + (c(t) − 1)·x_t` after
  the last block. The trunk's task is the same remainder, but the slice is never the prediction so far: every block
  reads a slice off by `(c − 1)·x_t`, corrected only at the end, and the read-out gains a term.
- **c_out on the slice's writes (EDM's `c_out`),** on (a). The gates on the slice are scaled by `c_out(t) = 1/|x_t|`,
  so what the trunk produces before the scale is of unit size at every t, as the correction `−v` is with the
  identity, and `c_out(t)` scales it to the remainder's RMS. The adaLN gates already depend on t and could learn
  the same scale; the arm reads whether the prior helps.

*Decided* for the arms (2026-11-21): (a), alone and with c_out. Branches: `arm/linear-skip`, the slice starts at
`c(t)·x_t` (`linear_skip` in the model); `arm/linear-skip-cout`, on it, a block's gates multiplied by a
`write_scale` that is `c_out(t)` on the slice and 1 on the meta channels (`skip_out`). Both take unit-variance
latents; against a4's 1.114 the slope is off by at most 0.03.

**Against the principles.** The target, the loss and the sampler are unchanged in both arms, so principles 1, 2, 3
and 5 hold: F still regresses onto `x_t − v`. Principle 4 does not hold for the linear skip alone: the target's
correction is still `−v`, but the skip hands the trunk the rescale, and what the trunk writes is the remainder, of
RMS 1 at the ends and √2 at the midpoint. c_out does not restore it: the blocks' output before the scale is of one
size at every t, but what they write on the slice is c_out times that, the same remainder. What both arms keep is
principle 4's stated reasons: the remainder never vanishes at the clean end, and the trunk never has to reproduce
and invert its input. Merging either arm gives up principle 4 as stated, and the design is then named for it, x0
velocity with a linear skip.

*Prediction:* the linear skip lowers the loss at the ends of t (below 0.25 and above 0.75), with little change at the
midpoint; c_out, against the linear skip, moves the middle and upper-middle t, where its writes are larger.

**Settle:** the linear skip against the reference, and c_out against the linear skip, on `loss_by_t` on both sets
(SPEC §8), and on samples for the grey patches. A further arm clamps c to [0, 1] if the factor 2 at low t proves
unstable.

**Interaction with the t distribution.** Training t is logit-normal with σ 1 at shift 1 (SPEC §4); it was σ 0.7
until the score moved to uniform t (archive 2026-11-23-timestep-sigma-1). *Measured*: at d768x12 over 3000 steps shift 1.5 was worse at every step (archive
2026-11-04-timestep-sigma); at depth 24 over one pass σ 0.7 led σ 1 at every eval, one seed each, the lead near one
seed's resolution (archive 2026-11-18-timestep-sigma). The skip changes the work at the ends, so the arms' loss by t is where to read whether
the distribution still fits.

## K3. The slice as a canvas: what depends on t and what does not

**The target in unit coordinates.** With `D = (1 − t)² + t²`, `α = (1 − t)/√D`, `β = t/√D` (α² + β² = 1), the input
at unit RMS is `z = c_in(t)·x_t = αx + βε`, `c_in = 1/√D`, and its orthogonal direction is `w = βx − αε`, of unit
variance for unit-variance latents. Exactly:

**T = c(t)·x_t + c_in(t)·w**

- The objective's own coefficients do not depend on t: `T = x_t + x − ε`, the full noise taken off and the full image
  added at every t. What depends on t is only what x_t shows of each, and it is carried by two known functions,
  c(t) (the linear part) and c_in(t) (the remainder's scale, 1 at the ends, √2 at the midpoint).
- What the network has to produce is `ŵ = E[w | z]`, of unit scale at every t, turning from `−ε̂` at t = 0 to `x̂` at
  t = 1. Its predictable part is the nonlinear structure; the rest of `w` is irreducible.
- *Measured* (`scripts/probe_linear_skip.py`, the `linear` column of
  `a5-c-in-skip-writes-6k/probe_linear_skip_6000.txt`): the loss of
  `c(t)·x_t` on the held-out rows is `c_in(t)²·E[w²]`, with E[w²] from the latents' mean square 1.108, within 0.3 % at
  every t: 1.105 against 1.1052 at t 0.05, 2.108 against 2.1025 at t 0.55, 1.224 against 1.2244 at t 0.95.

**The canvas.** The slice is a canvas: a start plus every write, read raw by every block. A start `g(t)·x_t` holds
the input's own mix of image and noise at every t; only its size can change, never its content. A block that
refines its estimate reads the estimate and the start together; the read's per-channel scale scales both alike, and
the meta channels cannot cancel the start, because the hold drops each token's amplitude. Only the mirrored skips,
which carry early slices, can take the start back out, and their scalars are the same at every t.

- **c(t) at the start** (the a5 reference, `a5-skip-scalars-6k`). At high t the canvas is clean (0.005·x_t at t 0.95) and the estimate `≈ x̂` is
  written on nothing. At low t the canvas is `≈ 2x`, 0.44 of the read's energy against 0.17 at unit RMS, and the
  estimate is a small write on a large image.
- **c_in at the start** (log 2026-11-24-c-in). Unit RMS at every t, like the meta channels. At low t the canvas is
  `≈ x` at half the reference's size: ahead by about 0.003 in t 0–0.1 at every score. At high t the canvas is `≈ ε` at RMS 1
  and the image estimate is written on noise: behind at the top of t. The skips carry 0.24 to 0.41 of the start
  into blocks 18–22 at every t (log 2026-11-25-c-in-skip-writes). The read-out took the writes unscaled, so they had
  to be `c_in·ŵ`, largest at t 0.5, and the slice grew to 1.6 by block 21.
- **The skips carrying only writes** (log 2026-11-25-c-in-skip-writes): the second half carries none of the start;
  the top of t is still behind on Lunara, and the first half's writes grow to 0.14–0.83 while the innermost skips
  take them off. With no t-dependent way to take the start out, the model builds one from the writes.
- **min(c, c_in) at the start** (log 2026-11-25-c-in-capped): the top of t back at the reference, but behind by about
  0.003 in t 0.2–0.5, at every score from 2000 on: below the crossing at t 0.4, where its start equals c_in's, and
  above it, where it equals the reference's. Not explained by the canvas reading.
- **The learned start** (a4, log 2026-11-22-skip-arms): a gain from 1.74 at t 0 to 0.27 at t 1, never zero at the
  top, ahead of c(t) at t 0.95 on Lunara and behind at low t. Its gain was also F's linear part, so the loss pulled it
  toward c(t).

*Hypothesis*: every start tried fixes one gain of the input on the canvas for all t, and the two ends want opposite
gains: low t wants the image on the canvas at unit size, high t wants the noise off it. The model has no gain on the
input that it can set by t.

**Design.** The inductive bias kept clean, so the target stays fully aligned:
- The slice starts at `z = c_in(t)·x_t`: the canvas at unit RMS at every t, as the meta channels are.
- `F = c(t)·x_t + c_in(t)·(slice − z)`: the known t-dependence carried by the two exact functions; the writes aim at
  `ŵ`, of unit scale at every t, and the slice stays near unit RMS, below √2.
- The input's gain on the canvas set by t through skips: z added into the slice before chosen blocks with a gain
  `g_i(t)` from zero (a degree-4 Bernstein polynomial in t, five fallback scalars per skip), so the model can take the
  noise off at high t and keep the image at low t. The learned `g_i(t)` are themselves the read of what the model
  needs.

**Settle:** the read-out alone (start z, `c_in` on the writes) against main, then with the input gains, on loss by
t on both sets, the learned `g_i(t)`, and `scripts/probe_slice_read.py`. If the arms fail or are ambiguous, the
reading goes back to this derivation before any further arm.

**Read** (a6, 6000 steps, against `a6-base-6k`):
- **The read-out alone** (log 2026-11-25-c-in-readout): ahead by 0.0005 to 0.0017 at every score, in t 0–0.1 and
  t 0.4–0.6, the latter where the step on F is 1.4 times the reference's; behind in t 0.9–1 at every score, as the
  c_in starts on a5 were. No block writes z in the first half; the input's gain over the trunk is set mostly by the
  skip scalars and does not depend on t.
- **With the input gains** (log 2026-11-25-c-in-input-gains): ahead at every score, by 0.0017 to 0.0037, and by 0.0009
  to 0.0024 against the read-out alone at the same step scale; the gain sits in t 0.3–0.8 and the top-bin deficit is
  gone. The learned gains take the input off the canvas at high t and add it at low t: their sum runs from +2.78 at
  t 0.05 to −0.94 at t 0.95, monotone, the direction the hypothesis gives.

**What the gains converge to.** The best linear estimate of the clean latent from x_t, for unit-variance latents, is
`k(t)·x_t` with `k(t) = (1 − t)/((1 − t)² + t²) = c_in(t)²·(1 − t)`: the image at unit size at low t, the noise
share `t(1 − t)/D` at most 0.5 and falling to zero at t 1. The canvas the gains arm builds entering blocks 6–11 is
within 0.90 to 1.15 times `k(t)` for t ≤ 0.75, and above it at the top (1.35 to 1.51 times at t 0.85, about 4 times
at t 0.95, where `k` is 0.061); entering block 22 it is within 0.69 to 1.16 times `k(t)` for t ≥ 0.55, and 1.5
to 3.7 times at t ≤ 0.45 (log 2026-11-25-c-in-input-gains, canvas table; `k` here with the latents' mean square 1.108,
log 2026-11-24-c-in;
the arm below uses the unit-variance `k`, 0.055 at t 0.95).
The reference's start is `c(t)·x_t = 2(1 − t)·k(t)·x_t`: twice the estimate at low t, a tenth of it at t 0.95.

*Hypothesis* (tested below): the canvas wants the linear clean estimate, and the 30 learned scalars mostly rebuild
that one function.

**The clean-estimate start** (`arm/c-in-wiener`, log 2026-11-25-c-in-wiener): the slice starts at `k(t)·x_t`,
`F = c(t)·x_t + c_in(t)·(slice − k(t)·x_t)`, no gains, no new parameters. Level with the read-out arm overall (within
0.0008 at every score) and behind the gains arm at every score, by 0.0006 to 0.0023. Against the read-out arm it is
ahead in t 0.9–1 (by 0.0016 to 0.0061) and behind in t 0.3–0.5 from 2000 on (by 0.0006 to 0.0021), where `k` is 0.77 to 0.88
times `c_in`; against the gains arm it is behind in t 0.3–0.7 (by 0.0005 to 0.0057) and ahead in t 0–0.1. Its canvas
stays within 0.81 to 1.22 times `k(t)` through the depth, set by the skip scalars alike at every t. At t 0.35 and
0.45 the gains arm's canvas is 1.20 to 1.27 times `k` into blocks 2–5, 1.03 to 1.10 into blocks 6–11, 0.70 to 0.87
into blocks 12–13, and rises from 1.20 to 1.32 into block 14 to 1.55 to 1.98 into block 22 (unit-variance `k`;
`probe_slice_read_6000.txt` in the run directories).

So the hypothesis fails at mid t: the fixed estimate carries the gains arm's top of t, and not its middle. At t
0.3–0.5 the loss is ordered clean estimate behind read-out behind gains at every score from 2000 on, on both sets.
The clean-estimate canvas is below the read-out arm's in every block there; the gains arm's is above the read-out
arm's only in blocks 2–5 and from block 14 on, below it in blocks 6–13. *Hypothesis*: what the gains arm adds at mid t
is the input put back into the second half, more of it than any fixed start leaves there, and the start only sets
the ends: low t wants the canvas near `k` (the gains arm, whose canvas from block 22 on is about 3.7 to 3.8 times `k`
at t 0.05, is behind the clean-estimate start in t 0–0.1), high t wants the noise off.

**The curves on the raw start** (*Decided*, for observation; branch-only, a distilled curve merges later). The arms
above confound the start with the skips and with logit-normal t, which leaves the ends of t with few samples. A new
baseline without either: the slice starts at x_t itself, no c(t), no long skips, t uniform (`arm/raw-no-skips`,
log 2026-11-25-raw-no-skips). On it, 26 curves, each a degree-4 Bernstein polynomial in t, unbounded
(`arm/raw-input-curves`, log 2026-11-25-raw-input-curves): inject_i(t)·x_t added to the slice before every block,
from zero, each injection rounded to bf16 stochastically; `F = out_gain(t)·(slice − (1 + Σ inject_i)·x_t) +
out_skip(t)·x_t`, both from one. The curves are the read; which to drop or replace is decided from them.

**Read** (6000 steps):
- The raw start is behind `a6-base-6k` by about 0.010 at 6000, ahead in t 0–0.1 and 0.9–1, where uniform t puts
  more samples than logit-normal, and behind in between; the blocks learn c(t) themselves (F's linear part within 0.025 of it).
- The curves are ahead of the raw start at every score, by 0.0044 to 0.0080, most at t 0.4–0.5; 0.0033 (held-out) and 0.0031
  (Lunara) behind `a6-base-6k` at 6000.
- Every inject curve is largest at t 0 on the sampled t; the injections before blocks 10–23 are the large ones (0.45 to 1.24 at
  t 0). The canvas into the last block is 14.5 times x_t at t 0.05, 4.8 at t 0.45, 1.39 at t 0.95. At high t the
  injections before blocks 0–6 are negative and the canvas falls to 0.37 into block 6.
- The blocks' own writes keep one scale across t (RMS 1.44 to 1.83 after the last block); the canvas is 10 times
  them at t 0.05 and 0.87 times at t 0.95. out_gain is 0.41 to 0.49 from t 0.25 on, 0.17 at t 0.05; out_skip follows
  c(t) up to t 0.5 and stays at 0.56 at the top, where the writes carry the rest of the slope.

*Hypothesis*: the input's loudness on the canvas against the writes is what each t wants the blocks to read: at low
t the input is nearly the image and dominates the read in every block, deeper more; at high t it is mostly noise and
sits at the writes' scale, taken under it in the first blocks. The blocks write at one scale, and out_gain sets
what that scale means on F.

**Zero-skip blockwise-adaLN reads** (`log/2026-11-28-skips-and-k3-taps.md`, `log/2026-11-29-k3-geometry-and-loss.md`,
6k single-run cooldown on `trunk-6k` `main` `496ed60`):
- **Analytical `k(t)·x_t` start + `c_in(t)` readout, zero taps (`arm/k3-wiener-notaps`):** removes the `4.09×` low-`t`
  pileup of `arm/k3-wiener-taps` and edges `trunk-6k` on both sets (`−0.00018` HO / `−0.00011` LU, R² `0.63562 / 0.61708`),
  winning `t = 0.65–0.95` on both sets while holding the slice start RMS strictly in `[0, 1]` (`α(t)`).
- **Unweighted unit-RMS `w` MSE (`arm/k3-unit-w-loss`):** weighting `‖F − T‖²` by `((1 − t)² + t²) = 1/c_in(t)²` gives
  `2×` relative gradient weight to `t = 0, 1` vs `t = 0.5`; both ends improve on both sets (`−0.0004, −0.0009` at
  `t = 0.05–0.15` HO; `−0.0008, −0.0018` at `t = 0.85–0.95` HO) while mid-`t` (`0.45–0.65`) trades `+0.0019–0.0022`,
  confirming the ends are gradient-starved rather than numerically unreachable.
- **Bounded learned `in_gain(t) ∈ (0, 2k(t))` and `out_gain(t) ∈ (0, 4c_in(t))` from `z` (`arm/k3-bounded-inout`):**
  pushes `in_gain` to `1.30–1.84× k(t)` (`1.79–1.84` at `t ≤ 0.25`, `0.10` at `t = 0.95`) and shrinks `out_gain` to
  `0.34–0.86× c_in(t)` (best `t = 0.75–0.95` scores: `−0.0023` HO at `t = 0.95`, `−0.0032` LU at `t = 0.75`), but moving
  global I/O scales during early steps (`+0.008` at 1k) leaves it `+0.00084` HO / `+0.00045` LU behind at 6k.

**Closure (2026-12-13, `archive/2026-12-13-k3-wiener-notaps.md`):** K3 closed on `arm/k3-wiener-notaps` (`k(t)·x_t`
start + `c_in(t)` readout, zero taps, zero new params; merged `0d72ccc`). Old K3 checkpoints were pruned; logs remain.

## K2. An anisotropic target (AnisoFlow)

Source: Zirvi, Chen et al., "Learning Anisotropic Prediction Targets for Flow Models", https://hanshengchen.com/anisoflow/.
Known here only through the thread's summary; **not read**.

As the thread gives it:
- **Target:** the network predicts `u_W = Wε − x`, with `W = B diag(w) Bᵀ` and `w_i ≥ 0`. B is a learned
  orthonormal basis (patch PCA or orthogonal rotations), and velocity is recovered by a closed form.
- **Limits:** all `w = 0` is x0 prediction; all `w = 1` is velocity prediction; `w ∈ {0, 1}` is AsymFlow: velocity on
  the top principal components, x0 on the tail.
- **Claimed cost:** W and B fold into the patch projection and the readout, so none at inference.
- **Claimed results:** on SD-VAE latents the learned w goes back to about 1, so no gain. In pixel space (JiT) FID
  goes from 1.90 to 1.55 over x0 prediction.

Relevance here:
- **This latent is nearer pixel space than SD-VAE.** A token is one 8×8 patch of the 2-channel Primal latent at 2×
  downsample: 128 spatially correlated values, against SD-VAE's 4–16 channels at 8×. *Hypothesis*: the 128-d token
  space is strongly anisotropic, dominated by its low spatial frequencies.
- **Our target is also isotropic, but t-dependent:** `T = (2 − t)·x − (1 − t)·ε`. How it maps onto their family is
  for the paper read.

Settle, cheapest first:
1. A probe: the eigenvalue spectrum of the 128-d token covariance over a sample of training latents. If the spectrum
   is nearly flat, K2 is moot here.
2. Read the paper.
3. Only then, an arm with a fixed PCA basis and a few w values before anything learned.

## Checked, not applicable

- **The thread's "1/t amplification" of x0 prediction** and its advice to clamp t near 0 at sampling. Here
  `v̂ = x_t − F` (SPEC §4): no division by t at training or at sampling, which is the point of Ostris's form
  (`references/ostris-x0-velocity-thread.md`). An output error passes one to one into v̂. No clamp is needed. The thread's patch-seam artifacts under FP8 inference
  rest on the same division and on quantized inference, which is not planned.
- **The thread's advice to decay the weight rows that write the slice, against "1/t overshoot".** It falls with the
  point above; the question of per-row bounds stays in G8.
