# Handover

For the next agent session, starting cold. Read this, `FACTS.md` and `AGENTS.md` first; `SPEC.md` is the design,
`PLAN.md` the open questions.

## How to work with the maintainer

One topic at a time: the most valuable one, worked through with the maintainer. Everything else goes into PLAN or
here, not into the conversation. The score is the uniform loss on held-out and on Lunara at 256 px; the
decoder-weighted loss left the score (2026-11-24, archive
2026-11-24-uniform-loss-only); log notes and PLAN entries before that date still cite it.

## Where it stands (2026-11-27)

The trunk is **a6** on `main` (SPEC §3): d768 × 24 at 128 px, the layout (conv, conv, attention, conv) × 6, the conv
LFM2's gated short conv with a 3×3 over groups of 128 channels, joint attention with GQA (12 query heads, 3 KV heads)
and a null key, every branch reading the stream as held (the slice raw, the meta channels at unit RMS), one shared
adaLN projection without bias beside the per-block tables, twelve mirrored long skips each a slice and a meta scalar,
the slice starting at c(t)·x_t (the linear skip), logit-normal t (σ 1, shift 1).

`a6-base-6k` (`configs/a6-base-6k.toml`, from `d9aa9a0`) is the reference for 24-block arms (`1.2467` held-out, `1.2880`
Lunara at 6000 steps, `469.6` img/s).

## Active topic: Optimizer upgrade (`usuitrack` pin, `step_rule="fixed"`, expected norm ceilings, full-rank Usui on grouped conv)

Complete measurement log: `docs/log/2026-11-27-usui-fixed-bounds-and-conv.md`. Waiting on maintainer merge decision:

- **`usuitrack` branch `stacked-3d` (`eb7209a`, local in `/home/djg/Projects/usuitrack`, off `lab` `311635f`, unpushed):**
  adds contiguous 3D `[k, m, n]` stacked-matrix support (stepped as `k` independent `[m, n]` slices inside existing
  `Block` batching and Triton pointer-table write, per-slice norm bounds, live slice resolution for `param.data`
  replacement) and allows `Molegrad` to leave full-space non-Linear params on autograd (`178/178` tests passing).
- **Arm A (`arm/usui-fixed-bounds` `cc0de12`, pinned to `usuitrack@311635f`, run `a6-fixed-bounds-6k`):**
  `step_rule="fixed"` at `usui_lr = 0.0045`, absolute ceilings `(None, √fan_out)` per `fan_out` group, neutral zero-init
  on `ada.1` (ceiling `55.43` vs old `21.72`) and all block `table`s. Level with `a6-base-6k` at 6000 (`+0.0005 /
  +0.0005`, `467.7` img/s); `ada.1` grows naturally to `31.50` with rising stable rank (`0.026 → 0.042`).
- **Arm B (`arm/usui-fixed-conv` `ca9ee95`, uses `usuitrack` `stacked-3d` `eb7209a`, run `a6-fixed-conv-usui-6k`):**
  replaces `nn.Conv2d` with contiguous 3D `conv_weight` `[6, 128, 1152]` zero-copy reshaped in `F.conv2d`, trained by
  full-rank Usui (`r = 128`, ceiling `√128 = 11.31` per group). Beats Arm A by `−0.0020 / −0.0012` (`−0.0015 / −0.0007`
  vs `a6-base-6k`, winning all 10/10 `t` bins on held-out) at `464.5` img/s (`−1.1%` vs base).
  Fixes unbounded AdamW's `5.25×` conv norm blowup (`59.3` → `11.31`) and doubles conv normalized stable rank
  (`0.180 → 0.354`).
- **4-point LR + 1500-step cosine anneal sweep on Arm B (`0.0045, 0.006, 0.009, 0.014` → `1e-5`, seed 42):**
  constant-LR ranking inverts after cooldown (`0.014` reads `+0.0024` worse at step 6000 constant LR with step-6000
  conv normalized stable rank `0.451`, yet lands best after anneal: `1.2193` held-out / `1.2647` Lunara, `−0.0101 /
  −0.0091` ahead of `4.5e-3`). Diminishing returns on held-out above `0.009` (`−0.0040`, `−0.0041`, `−0.0020`).

**Environment note:** `.venv` currently has local `/home/djg/Projects/usuitrack` (`eb7209a`) installed (so do not run
`main`'s old relative-bounds `optim.py` without `uv sync`). Once the maintainer pushes `usuitrack` `stacked-3d` (or
merges it to `lab`), repin `pyproject.toml` + `uv.lock` to that GitHub commit and merge `arm/usui-fixed-conv` into `main`
(and update `SPEC.md` §3/§5/§6, close PLAN A3, F2 & G8 zero-init/per-role bounds).

## Parked topics (in priority order, one at a time)

1. **Tables replacement (`arm/simple-tables`, pre-a6 work in `stash@{0}`, PLAN G11):** rebuild cleanly on the upgraded
   optimizer trunk once merged.
2. **Slice start / input curves (PLAN K3, paused until after optimizer + tables):** all 6 K3 checkpoints still kept
   (`a6-base-6k`, `a6-c-in-readout-6k`, `a6-c-in-input-gains-6k`, `a6-c-in-wiener-6k`, `raw-no-skips-6k`,
   `raw-input-curves-6k`).
3. **Skips replacement (PLAN G12):** replace mirrored skips (including degenerate `11→12`) with speedrun-style taps
   after K3 settles.
4. **Conv group size recheck at 24 blocks (PLAN G10):** re-check `CONV_GROUP` (depthwise vs 32 vs 128) now that conv
   trains on full-rank Usui without the 11× AdamW LR confound.
5. **Harness & scaling:** pinned non-blocking H2D copies in `data.py` (PLAN H1), prompt into conv (PLAN J8), prompt
   binding metric (PLAN D7), hero run (SPEC §7: 11 passes 128 px + 3 passes 256 px).

## Runs and checkpoints

Under `/mnt/mars/ai/tiny-dit/runs/`; each run keeps its logs, `config.toml`, `eval/*.png`, and probes.
- Scored checkpoints of the overnight optimizer arms (`a6-fixed-bounds-6k`, `a6-fixed-conv-usui-*`, `*-anneal1500`)
  were deleted after probing (`probe_conv_taps_6000.txt` kept in run dirs).
- Kept checkpoints: `a6-base-6k`, `a6-c-in-readout-6k`, `a6-c-in-input-gains-6k`, `a6-c-in-wiener-6k`,
  `raw-no-skips-6k`, `raw-input-curves-6k` (step 6000, until K3 closes); older pre-a6 references `a5-1ep` (all),
  `a5-1ep-anneal6k` (36000, 38173), `a4-ref-1ep` (32173) + anneal (38173), and 8-block `a5-d8-base-6k`,
  `a5-d8-group128-6k`, `a5-d8-a7a5-3333-6k` (step 6000).
- Power limit: 198 W (resets on reboot, `pkexec nvidia-smi -pl 198`).
- Training: none.

## Branches

- `main`: a6 (`66322a8` + optimizer logs/docs).
- Optimizer upgrade arms: `arm/usui-fixed-bounds` (`cc0de12`, `usuitrack@311635f`), `arm/usui-fixed-conv` (`ca9ee95`,
  `usuitrack` `stacked-3d` `eb7209a`).
- K3 arms (kept as records): `arm/c-in-readout`, `arm/c-in-input-gains`, `arm/c-in-wiener`, `arm/raw-no-skips`,
  `arm/raw-input-curves`. Older arms: `git branch --list 'arm/*'`.
- `stash@{0}`: pre-a6 `arm/simple-tables` (do not drop until rebuilt on the new trunk).
