# Handover

For the next agent session, starting cold. Read this, `FACTS.md` and `AGENTS.md` first; `SPEC.md` is the design,
`PLAN.md` the open questions.

## How to work with the maintainer

One topic at a time: the most valuable one, worked through with the maintainer. Everything else goes into PLAN or
here, not into the conversation. The score is the uniform loss on held-out and on Lunara at 256 px; the
decoder-weighted loss left the score (2026-11-24, archive
2026-11-24-uniform-loss-only); log notes and PLAN entries before that date still cite it.

## Where it stands (2026-11-25)

The trunk is **a6** on `main` (SPEC §3): d768 × 24 at 128 px, the layout (conv, conv, attention, conv) × 6, the conv
LFM2's gated short conv with a 3×3 over groups of 128 channels, joint attention with GQA (12 query heads, 3 KV heads)
and a null key, every branch reading the stream as held (the slice raw, the meta channels at unit RMS), one shared
adaLN projection without bias beside the per-block tables, twelve mirrored long skips each a slice and a meta scalar,
the slice starting at c(t)·x_t (the linear skip), logit-normal t (σ 1, shift 1).

The grouped conv, the read without the meta norm and the adaLN without bias came in together, and no earlier
checkpoint loads (the ada bias is gone). `a6-base-6k` (`configs/a6-base-6k.toml`, from `d9aa9a0`) is the reference
for 24-block arms: against the a5 reference `a5-skip-scalars-6k` at 6000 steps −0.0001 on held-out and +0.0008 on
Lunara (`score.jsonl`, `score_lunara.jsonl` in both run directories), 469.6 img/s against 493.4 (median `imgs_per_s`
from step 500).

## The topic: the slice's start and the input's gain on it by t

The derivation and the reads are in `topics/prediction-target.md` (K3 section): the target is `c(t)·x_t +
c_in(t)·w`, w of unit scale at every t; every fixed start gives one gain of the input on the canvas for all t. Read
so far, against `a6-base-6k`:
- `arm/c-in-readout` `a9d4d29`, `a6-c-in-readout-6k`: the slice starts at `z = c_in(t)·x_t`,
  `F = c(t)·x_t + c_in(t)·(slice − z)`. Slightly ahead, behind at the top of t (log 2026-11-25-c-in-readout).
- `arm/c-in-input-gains` `e836da3`, `a6-c-in-input-gains-6k`: on it, z added before each attention block with a
  learned degree-4 Bernstein gain `g_i(t)` (6 × 5 fallback scalars). Ahead at every score; the gains take the input
  off the canvas at high t and add it at low t (log 2026-11-25-c-in-input-gains). `scripts/probe_input_gains.py`
  lives on that branch.
- `arm/c-in-wiener` `6a983be`, `a6-c-in-wiener-6k`: on the read-out arm, the slice starts at `k(t)·x_t`,
  `k = (1−t)/((1−t)²+t²)`, the linear clean estimate; no gains. Level with the read-out arm, behind the gains arm
  at every score (mid t), ahead of the read-out arm and level with the gains arm at the top of t (log 2026-11-25-c-in-wiener).
The hypothesis that the gains rebuild `k` fails at mid t (topic, K3 read). The read-out arms scale the step on F by
c_in(t) against main (up to 1.41 at t 0.5); `probe_residual_writes.py` takes F as the slice and does not apply on
them.

Then, for observation, on a baseline without the confounds (topic, K3, "The curves on the raw start"):
- `arm/raw-no-skips` `654b922`, `raw-no-skips-6k`: the slice starts at x_t, no long skips, t uniform. 0.0104 behind
  `a6-base-6k` at 6000, ahead at both ends of t (log 2026-11-25-raw-no-skips).
- `arm/raw-input-curves` `420c8dc`, `raw-input-curves-6k`: 24 Bernstein curves
  inject_i(t)·x_t before every block (bf16 stochastic rounding), out_gain(t) and out_skip(t) at the read-out.
  0.0071 ahead of the raw start, 0.0033 behind `a6-base-6k` on held-out; the canvas loud at low t and growing with depth, the
  first blocks taking the input off at high t (log 2026-11-25-raw-input-curves). `scripts/probe_input_curves.py`
  lives on that branch.
Waiting on the maintainer: which curves to drop or distil.
Each arm's final checkpoint is kept until the topic closes, on the maintainer's word (intermediate ones may go). The
c_in, skip-writes and capped arms' were deleted while it was open; their probe outputs and skip scalars stay in their
run directories.

## The goal: the hero run

The long run is sized at 50 image tokens per parameter (`topics/scaling.md`, The budget). SPEC §7 splits it as eleven
passes of `set_128` and three at 256 px; the 128 px part is planned first. Disk space for the 256 px set is not
solved yet.

## Open beside the topic

| Feature | State | Where |
|---|---|---|
| Skips: taps at the last residual points, in place of the mirrored skips | Waits for the topic; meta taps included. The mirrored skips go only once a replacement is designed and tested | PLAN G12 |
| The prompt supplied to the conv part (into the patch embed, or parallel to the conv) | Open, no design yet | PLAN J8 |
| The conv block's B, C, v projections thinned; conv padding | Open, no arm | PLAN G10 |

## Waiting, not now

- Repin usuitrack to `lab` `311635f` (pinned at `92b23bc`); not while a run uses the venv.
- Inits and bounds: the conv kernel as a Usui matrix; the groups on the fixed rule with ceilings.
- `arm/simple-tables`: work in `stash@{0}`.
- The innermost mirrored skip (block 11 into 12) adds a block's output to itself: a no-op on the meta channels and a
  scale on the slice (FACTS). Not changed while the mirrored skips stand.
- Pageable host-to-device copies per micro-batch in `data.py` (from the outside audit).

## Runs and checkpoints

Under `/mnt/mars/ai/tiny-dit/runs/`; each run keeps its logs and `config.toml`. Kept checkpoints:
`a6-base-6k`, `a6-c-in-readout-6k`, `a6-c-in-input-gains-6k`, `a6-c-in-wiener-6k`, `raw-no-skips-6k`,
`raw-input-curves-6k` (step 6000,
until the topic closes; each arm loads from its branch). Older ones, none of which loads on main (they have the ada bias;
`a5-1ep`'s skips also the old per-channel shape), so a probe runs them from the commit they trained on: `a5-1ep` (all,
on the maintainer's word), `a5-1ep-anneal6k` (36000, 38173), `a4-ref-1ep`
(32173) and its anneal (38173), and the 8-block references `a5-d8-base-6k`, `a5-d8-group128-6k`,
`a5-d8-a7a5-3333-6k` (step 6000). The power limit is 198 W (default 220 W); it resets on reboot
(`pkexec nvidia-smi -pl 198`).

Training: none. An arm runs from its committed
branch in a worktree under `/tmp`, on the main checkout's environment (`PYTHONPATH=<worktree>/src:<worktree>/scripts
.venv/bin/python`; a worktree's own
`uv sync` does not fit in `/tmp`), under `systemd-inhibit --what=sleep:idle`; the worktree is removed after the run.

## Branches

`main`: a6. The topic's arms: `arm/c-in-readout`, `arm/c-in-input-gains`, `arm/c-in-wiener`, `arm/raw-no-skips`,
`arm/raw-input-curves` (above). Read and kept
as records: `arm/c-in`, `arm/c-in-skip-writes`, `arm/c-in-capped` (built on a5, before the grouped conv),
`a6/conv-groups` (merged), `arm/conv-groups`, `arm/conv-groups-lr`, `arm/conv-lr` (the conv kernels'
lr as a setting; not wanted, the lr is not the lever), `arm/skip-chain`, `arm/x0-skip`. The older arms are records;
`git branch --list 'arm/*'`.

## Code facts that are not obvious from SPEC

- `scripts/train.py` compiles each block on its own (`compile_blocks`); anything between blocks in `DiT.forward`
  (the skips) runs eagerly, unfused, once per block.
- The attention blocks' caption projections keep the names `cross_kv` and `cross_k_norm` from the cross-attention
  era; renaming them would break every checkpoint.
- `Config.eval_set` is the held-out rows and must be out of the training stream (asserted at start); `lunara_set` at
  `lunara_resolution` is the out-of-distribution score.
- `scripts/probe_caption_use.py` needs the GPU (flex attention); `scripts/probe_conv_taps.py` runs on the CPU.
- Scripts load a run through `train.load_run` and a config through `train.load_config`; `score_checkpoint.py`
  rescores a checkpoint on any set and resolution into `score_NAME_RESOLUTION.jsonl`.
- The RMS norm on the caption tokens in `DiT.forward` sets the scale of the refiner's residual stream; the first
  refiner block's own pre-norm is then an identity on it, kept because every refiner block shares the one shape.
- Tests: 101 on main at the last collection, all passing on the GPU (2026-11-25) (`uv run python -m pytest tests/`); the `cuda` ones are skipped with `CUDA_VISIBLE_DEVICES=""`.
