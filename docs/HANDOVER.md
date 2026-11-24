# Handover

For the next agent session, starting cold. Read this, `FACTS.md` and `AGENTS.md` first; `SPEC.md` is the design,
`PLAN.md` the open questions.

## How to work with the maintainer

One topic at a time: the most valuable one, worked through with the maintainer. Everything else goes into PLAN or
here, not into the conversation. The score is the uniform loss on held-out and on Lunara at 256 px; the
decoder-weighted loss left the score (2026-11-24, archive
2026-11-24-uniform-loss-only); log notes and PLAN entries before that date still cite it.

## Where it stands (2026-11-25)

The trunk is **a5** on `main` (SPEC §3): d768 × 24 at 128 px, the layout (conv, conv, attention, conv) × 6, the conv
LFM2's gated short conv with a depthwise 3×3, joint attention with GQA (12 query heads, 3 KV heads) and a null key,
the split read (the slice raw, the meta normed), the meta channels held at unit RMS, twelve mirrored long skips each
a slice and a meta scalar (the conv over groups of 128 is decided, ready on a branch: below), the slice starting at
c(t)·x_t (the linear skip), logit-normal t (σ 1, shift 1).
`a5-skip-scalars-6k` is a5 as on main at 6000 steps, the reference for 24-block arms.

## The goal: the hero run

The long run is sized at 50 image tokens per parameter (`topics/scaling.md`, The budget). About half its wall time
goes to 128 px, about 16 passes of `set_128`; the 128 px part is planned first. Disk space for the 256 px set is not
solved yet.

## a6: what goes in, and the state of each

a6 is the next trunk: a5 with the decided rows below merged, and the open ones as they settle.

| Feature | State | Where |
|---|---|---|
| Conv over groups of 128 channels, 3×3 | *Decided* (2026-11-24): kept. Ready to merge on `a6/conv-groups` `299b3cc` (from main at `39969d1`): `CONV_GROUP = 128` in the model, SPEC, README, probe_conv_taps, a test, archive note 2026-11-24-conv-groups-128, PLAN G10 down to the projections and padding; CPU and GPU suites pass on the branch (102, 2026-11-25). Its HANDOVER conflicts with this one; on merge, keep this one and mark the row merged | log 2026-11-24-conv-groups-128-and-kernels |
| 5×5 and 7×7 kernels | *Decided* (2026-11-24): dropped; no gain even over groups of 128 | same log |
| Layout: three convs per attention, conv first and last, (conv, conv, attention, conv) × 6 | *Decided* (2026-11-24): kept; attention first is bad, more attention not worth its wall time and worse at 256 px | logs 2026-11-24-d8-kernel-layouts, 2026-11-24-attention-share |
| The slice's start | **The current topic.** Under c(t) the slice is near zero above t 0.8 for half the depth. c_in (`arm/c-in`, run `a5-c-in-6k`: the start at x_t at unit RMS, the read-out adding (c(t) − c_in(t))·x_t) is level overall, ahead by about 0.003 in t 0–0.1, behind at the top of t. With the skips carrying only writes (`arm/c-in-skip-writes`, `a5-c-in-skip-writes-6k`) the same; the top deficit smaller on held-out and at five of six Lunara scores, still behind on Lunara at 6000. Training: `a5-c-in-capped-6k` (`arm/c-in-capped` `0ce6307`), the start at min(c(t), c_in(t))·x_t; read against `a5-skip-scalars-6k` and `a5-c-in-6k` by t, then main's `scripts/probe_slice_read.py` (not on the arm's branch) with `PYTHONPATH=/tmp/nanodit-c-in-capped/src:/tmp/nanodit-c-in-capped/scripts`, and `probe_linear_skip.py`, on its checkpoint, scalars saved before it goes | logs 2026-11-24-c-in, 2026-11-25-c-in-skip-writes; PLAN K3 |
| Skips: taps at the last residual points, in place of the mirrored skips | Designed after the slice's start is read, on top of the winner; meta taps included. The mirrored skips go only once a replacement is designed and tested | PLAN G11 |
| The prompt supplied to the conv part (into the patch embed, or parallel to the conv) | Open, no design yet | PLAN J8 |
| The conv block's B, C, v projections thinned | Open, no arm | PLAN G10 |
| Conv padding | Open, no arm | PLAN G10 |

## Waiting, not now

- Repin usuitrack to `lab` `311635f` (pinned at `92b23bc`); not while a run uses the venv.
- Inits and bounds: the conv kernel as a Usui matrix; the groups on the fixed rule with ceilings.
- `arm/simple-tables`: work in `stash@{0}`.
- The innermost mirrored skip (block 11 into 12) adds a block's output to itself: a no-op on the meta channels and a
  scale on the slice (FACTS). Not changed while the mirrored skips stand.
- From the outside audit (merged), not yet acted on: pageable host-to-device copies per micro-batch in `data.py`; the meta channels
  RMS-normed in every read although held at unit RMS; `ada.1.bias` redundant with the per-block tables.

## Runs and checkpoints

Under `/mnt/mars/ai/tiny-dit/runs/`; each run keeps its logs and `config.toml`. Kept checkpoints: `a5-1ep` (all,
kept on the maintainer's word; they do not load on main, their skips have the old per-channel shape, so a probe runs
them from the commit they trained on), `a5-1ep-anneal6k` (36000, 38173), `a4-ref-1ep` (32173) and its anneal
(38173), and the 8-block references `a5-d8-base-6k`, `a5-d8-group128-6k`, `a5-d8-a7a5-3333-6k` (step 6000). The
power limit is 198 W (default 220 W); it resets on reboot (`pkexec nvidia-smi -pl 198`).

`a5-c-in-capped-6k` is training, from the worktree `/tmp/nanodit-c-in-capped` (detached at `0ce6307`) on the main
checkout's environment (`PYTHONPATH=<worktree>/src:<worktree>/scripts .venv/bin/python`; a worktree's own `uv sync`
does not fit in `/tmp`); its log is `/tmp/nanodit-c-in-capped.out`. Remove the worktree when the run ends.
`a5-c-in-6k` and `a5-c-in-skip-writes-6k` keep no checkpoint; their skip scalars are in `skip_scalars.txt` in each run directory.

## Branches

`main`: a5. `a6/conv-groups`: the grouped conv, to merge (above). Read and kept as records: `arm/conv-groups`, `arm/c-in`, `arm/c-in-skip-writes`, `arm/conv-groups-lr`, `arm/conv-lr`
(the conv kernels' lr as a setting; not wanted, the lr is not the lever), `arm/skip-chain`, `arm/x0-skip`. Training:
`arm/c-in-capped`. The older arms are records; `git branch --list 'arm/*'`.

## Code facts that are not obvious from SPEC

- `scripts/train.py` compiles each block on its own (`compile_blocks`); anything between blocks in `DiT.forward`
  (the skips) runs eagerly, unfused, once per block.
- The attention blocks' caption projections keep the names `cross_kv` and `cross_k_norm` from the cross-attention
  era; renaming them would break every checkpoint.
- `Config.eval_set` is the held-out rows and must be out of the training stream (asserted at start); `lunara_set` at
  `lunara_resolution` is the out-of-distribution score.
- `scripts/probe_caption_use.py` needs the GPU (flex attention); `scripts/probe_conv_taps.py` runs on the CPU.
- Tests: 101 on main at the last collection (`uv run python -m pytest tests/`); the `cuda` ones are skipped with `CUDA_VISIBLE_DEVICES=""`.
