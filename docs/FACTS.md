# Facts

What holds in this project and has to be in mind before designing, running or reading anything: principles and
gotchas, each a statement that stays true until the code or the data changes. No measurements and no history; each
entry points to where its evidence lives. The measurements that stood here before 2026-11-20 are in
`log/2026-11-20-measurements-from-facts.md`.

## Reading a result

- The averaged loss is flat over long stretches and says little. Read the loss and R² by t, and R² across steps at
  one t, never across t: it falls with t by construction.
- One seed is one draw. When a decision hangs on a small difference, weigh it against the seed spread at that length
  and size; only one pair is measured (log 2026-11-18-seed42). A same-seed rerun of the same config reproduces its
  score, so two same-seed arms differ by the change and by the trajectory it sets off.
- Loss does not measure prompt following: the caption-against-null gap is small at every width. Prompt following is
  judged on samples and, partly, by the caption-use probe (`scripts/probe_caption_use.py`, a manual tool, run on a
  checkpoint when a conditioning change is read).
- The held-out set's captions are longer than Lunara's; a change to how the caption is read can show on one and not
  the other (log 2026-11-20-joint-attention-and-caption-refiner). Lunara is scored at 256 px, off the training
  resolution, so it reads how a model carries over to a larger grid.
- Throughput compares only at the same power limit and on a GPU shared with nothing; the limit runs are made at is in
  HANDOVER. Compare arms at the same wall-clock as well as the same step when their speeds differ.
- Short runs measure cost, not stability: the spikes of a run without the norm ceiling began late and grew with the
  run (log 2026-11-20-measurements-from-facts, Spikes).
- A constant-lr run understates where an anneal takes it; a cooldown can be run as trailing `anneal_steps` or a
  separate short run (SPEC §6). Under bounded Usui (`max_norm`), constant-lr ranking can invert after cooldown: a
  higher lr can read worse at constant lr (higher steady-state noise floor) while landing well ahead after cooldown
  (log 2026-11-27-usui-fixed-bounds-and-conv). The late gain of a run follows its relative step.

## Model and optimizer

- The function is tied to the weight norms. Without a ceiling the norms grow without end and the run spikes; inside
  the ball of their init norm the matrices train without spikes (archive 2026-11-12-norm-ceiling).
- The slice is anchored by the loss, the meta channels only by the hold. The slice writes are read out unnormed through
  fixed `c_in(t)` onto `T − c(t)·x_t`, with no final norm or projection, so their scale is anchored to unit-RMS `w`. The meta channels are read through RMS norms, blind to their
  scale, and nothing in the loss holds their size: without the hold after every write it grows with depth, partly as
  a per-image common mode (log 2026-11-21-stream-scale). Under the hold a write's weight against the meta part is its
  gate.
- Unbounded adaLN gates grow large on the meta channels while staying small on the slice; the branch norms cap a write
  before its gate, not the gate itself (logs 2026-11-21-gate-sizes, 2026-11-21-stream-scale). On blockwise bottleneck
  adaLN (`SPEC §3`), bounding read gains to `(1 + tanh(0.5·scale))² ∈ (0, 4)` and write gates to `tanh(gate) ∈ (−1, 1)`
  with additive held meta prevents gate blowup and keeps coefficient 1 on the prior meta state instead of damping it via
  `(1 − α²) → 0` (log 2026-11-28-tables-replacement).
- Averaging signed zero-init gates across channels cancels to near zero because each channel's writer row sign is
  arbitrary at init; read write-gate uniformity on unsigned `|gate|`, not signed `gate` (log
  2026-11-28-tables-replacement).
- Shared `ada.1` plus static per-block `table` cannot represent depth-dependent `t`-curves (early blocks read the raw
  `c(t)·x_t` slice while late blocks read an already-formed prediction); blockwise bottleneck projections give each block
  its own `t`-curve under Usui norm bounds without unbounded AdamW tables (archive 2026-11-28-blockwise-adaln).
- A read normed over all channels lets a growing meta part drown the slice, x_t and the prediction so far; the read
  takes the stream as held, the slice raw and the meta channels at unit RMS. A probe of the stream reads slice and meta apart
  (`scripts/probe_stream.py`).
- The gates' size builds up over the pass: a 6000-step arm sees their start, not the regime
  a bound on them is for. Read such an arm on the probes as well as on loss (log
  2026-11-21-conv-kernel-and-tanh-gates).
- Behind the zero gates every block starts as the identity and every upstream gradient is zero: on the first step
  of the Usui matrices only `ada_blocks` moves; `ada_proj`, the patch embed, and the blocks follow as the gates open,
  and a frame fitted to the first gradient has nothing to fit (SPEC §5, §6).
- On CUDA, Usui moves a matrix whose gradient is zero by a small relative amount on its first step; on the CPU the move
  is exactly zero. A test of "nothing moved" holds to a tolerance on CUDA.
- Under `Molegrad`, `G` is never materialized so `usuitrack` omits `grad_capture`; tracker health is read via
  `moment_participation`, `aim_orthogonal_share`, and `transport_speed` (`usuitrack.diagnostics.READS`).
- `UsuiTrack.weight_reads` computes global `weights/stable_rank` and `weights/participation` as an unweighted mean over
  every 2-D matrix and every slice of every 3-D stack; changing a 3-D stack's slice count (such as `CONV_GROUP` changing
  `conv_weight` from `54` to `432` full-rank slices) shifts the global averages by slice-count reweighting alone.
  Compare per-role `stable_rank/<role>` and `participation/<role>` across architectures with different slice counts
  (`log/2026-12-16-conv-group-sweep.md`).
- A grouped conv behind scale-invariant `F.rms_norm` trained by unbounded `StochasticAdamW` (`weight_decay = 0`)
  drifts far above its init norm and collapses in normalized stable rank compared to the same kernel trained by
  full-rank Usui under a per-group `√fan_out` Frobenius ceiling (log 2026-11-27-usui-fixed-bounds-and-conv).
- Bare global `F.rms_norm(read, (width,))` on the conv block's read erases whether a token's 3×3 neighborhood had
  signal, forcing late conv blocks to sacrifice a few channels of one group to pump a near-constant DC spike into the
  RMS denominator and silence those channels with `c` (turning bare RMSNorm into a soft-capped norm at the cost of
  cross-group crushing and zero-padded border write inflation). Replacing it with per-group soft-floor RMSNorm
  (`read_g / √(mean(read_g²) + ε_g²)`) removes the hacked sink and border distortion cleanly; every group moves `ε_g`
  above its operating read RMS into the near-linear soft-capped regime (log 2026-12-16-conv-group-softfloor).
- `usuitrack` (`frame.follow`) steps along the persistence aim `G^T M_{t-1}` with a coherence-scaled Grassmann geodesic
  and two Polar Express retraction steps, with no per-step host sync. Under unit-polar steps (`‖U‖ = 1` regardless of
  `‖M‖`), step length `η` does not shrink as `g → 0`, so stationary modes enter deterministic limit cycles whose
  curvature adapts to `h ~ 1/η` (Edge of Stability); neither larger batch size nor lower constant `lr` flips
  `grad_moment_cosine > 0` on plateau (only cooldown does, because `lr` falls faster than curvature re-sharpens). Raw
  `G^T M_{t-1}` samples the endpoint statistic `E[ḡ_{t+1} u_t] = -(ηh/2) E[u²] < 0` and runs anti-PCA on equilibrated
  modes, ejecting `Q` below random capture on `nanodit` and dumping load onto full-space roles (`ada_proj.1`,
  `ada_blocks`, `conv_weight`, `patch_embed`). Right-aligning by `polar(M_{t-1}^T Z_t)` restores plateau capture on
  `nanodit` but locks `Q` onto bouncing walls elsewhere (`log/2026-12-14-usuitrack-v3-anti-tracking.md`).
- Strictly lagged **post-polar** hold gating (`U_H = polar(H) @ P_+(S_{t-1})`, where `S` is a frame-rotated symmetric
  EMA of `sym((M_{t-1}/‖M‖)^T (Z_t/‖Z‖))`) stops anti-PCA ejection without wall lock-in: closed wall columns still
  claim `v_wall` inside `polar(H)`, automatically projecting open drift columns orthogonal to `v_wall` before `@ P_+`
  zeroes the closed columns. Gating *before* `polar` (`polar(H @ P_+)`) loses that wall shield and lets open columns
  dive back into quarantined walls, while polynomial sign approximations (`0.5*(I + sign(S))`) leak on real `S` spectra
  whose condition numbers span thousands-to-one (`log/2026-12-14-usuitrack-v3-hold-gate.md`).
- Under unit-polar steps, coherent displacement scales as `lr_eff = lr · √((1 + β) / (1 − β))`; lowering `β` without
  raising `lr` to hold `lr_eff` constant under-steps the run (`norm_ratio` stalls below `1.0`) and weakens cooldown
  (`log/2026-12-14-usuitrack-v3-hold-gate.md`). Even at matched `lr_eff`, a shorter `β` with larger single-step `lr`
  deepens negative plateau `grad_moment_cosine` on diffusion and clamps `soft_raw`'s alignment gate harder, stalling
  plateau descent (`β = 0.98` beats `β = 0.95`, `log/2026-12-16-usuitrack-v31-c2-sweep.md`).
- Halving `rank_fraction` to `0.05` places every tracked `Linear` in Triton's `r ≤ 64` in-register kernel for a
  wall-clock speedup, but starves wide SwiGLU layers (`w_down`) of rank from early training onward and degrades weight
  participation and annealed loss far more than the throughput gain (`log/2026-12-16-usuitrack-v31-c2-sweep.md`).
- Under bounded `max_norm = √fan_out`, initializing non-zero Usui matrices below the ceiling (`0.5 · fan_in_normal`,
  leaving a clean squared-norm budget while `ada_blocks` stays zero) gives faster early angular travel
  (`lr · max_norm / ‖W‖`) until `norm_ratio` climbs to `1.0`, scales the un-normed attention `out(v)` path by the
  square of the init factor, and improves annealed loss across both `polar_mtz` and `usuitrack 0.3.1` (`soft_raw`)
  (`log/2026-12-14-init-half-norm.md`, `log/2026-12-16-usuitrack-v31-c2-sweep.md`).
- On the `max_norm` sphere, radial rescaling and global Gram-Schmidt tangent projection (`ΔW − ⟨Ŵ, ΔW⟩ Ŵ`) share the
  exact same first-order `O(lr · α)` decay on out-of-frame weight modes `W_out = W (I − Q Q^T)`, which washes out
  random init noise early but caps steady-state effective rank near `~1.2–2.0× r`. Only **in-span** tangential
  projection (`⊥ W Q`) eliminates `O(lr · α)` decay on `W_out` (leaving `½ lr²` curvature), letting effective rank
  climb past `2–3× r` and lifting gradient capture; applied from step 0 via `g = ‖W‖² / max_norm²`, however, it
  freezes random init noise `W_0` in `W_out` and caps dominant singular values, hurting short 6k loss
  (`log/2026-12-16-inspan-tan-sq.md`).
- With `hold()` norming meta channels back to unit RMS after every add, an adjacent skip from block `i` straight into
  block `i + 1` (such as `11 → 12` when `depth // 2` mirrored skips are used at even depth) adds
  a vector to itself: `hold((1 + s) · u) == hold(u)` is invariant to `s > -1`, so its meta scalar drifts purely on bf16
  rounding noise (log 2026-11-24-skip-scalars-chain). Under blockwise bottleneck adaLN, static mirrored skips inflate
  `c(t)·x_t` on the slice at low `t` before subtracting it back off; removing them beats the 12-skip trunk and renders
  sparse prologue-to-epilogue meta taps unnecessary (log 2026-11-28-skips-and-k3-taps).
- `Block.mlp_norm` normalizes slice and meta outputs together by one per-token RMS divisor; decoupling the two stream
  scales (even with just 2 scalars `[s_slice, s_meta]` per block in `SplitRMSNorm`) is what keeps `w_down` stable rank
  healthy and matches full 768-channel affine weights, while placing bare `F.rms_norm` on the SwiGLU hidden vector
  *after* `silu(w_gate y) * w_up y` re-inflates quiet tokens to unit RMS and destroys per-token MLP abstention (logs
  `2026-11-28-mlp-norm`, `2026-11-29-mlp-2stream-norm`).
- Unweighted velocity MSE `‖F − T‖² = c_in(t)² · ‖ŵ − w‖²` weights `t = 0.5` (`c_in² = 2`) twice as heavily in unit-RMS
  orthogonal `w` space as `t = 0, 1` (`c_in² = 1`). Training on unweighted `‖ŵ − w‖²` immediately sharpens both `t` ends
  at the direct expense of mid-`t`, showing that slow progress at `t = 0.05` and `t = 0.95` is gradient-weight allocation
  rather than a numerical barrier (log `2026-11-29-k3-geometry-and-loss`).
- When a readout subtracts a canvas term added to the bf16 residual stream, subtracting in fp32 after casting leaks a
  bf16-vs-fp32 reduction mismatch onto the tap gate's step-1 gradient, which bounded Usui (`max_norm`) amplifies into a
  full polar step; subtracting in model dtype before `.float()` cancels both forward and backward to exact zero at init
  (branch `arm/k3-wiener-taps` `62edca9`).
- Blocks are compiled per block at startup (`train.py`, `compile_blocks`) since `UsuiTrack` draws random frames at
  group build, leaving no Molegrad frame waiting for a first-gradient fit. Compiled bf16 gradients are closer to fp32
  than eager.
- flex_attention has no backward on the CPU and refuses parameters that require grad even in a forward: tests that
  take gradients run on CUDA (`tests/conftest.py`). A mask built inside the compiled graph fails to lower under
  no_grad; the mask is built by the caller (`model.joint_attention`).
- A checkpoint loads only into the model it was trained with.

## Data and encoders

- Primal's encoder is not equivariant to flips or rotations; its decoder is. A flipped latent decodes to the flipped
  image but is not what the encoder gives for it (PLAN B4).
- EmbeddingGemma 2 runs in bf16 or fp32, never fp16. On the CPU fp32 is the faster. Captions are encoded with no
  prompt prefix (archive 2026-11-12-no-prefix). Its text-only load needs torchvision installed and the vision and
  audio configs switched off (`scripts/precompute.py`).
- The same caption can give embeddings that differ by bf16 rounding; repeats are found by the latent's bytes, not
  the embedding's.
- Captions have rare outliers of thousands of tokens and defects (escaped markup, repeats); they are cut at 512 token
  states and the defective rows excluded (SPEC §1). An outlier in a micro-batch pads every row to its length.
- TF32 convolutions in the precompute change a latent by less than rounding it to bf16 does.
- A copy from pageable CPU memory into a CUDA tensor blocks the host until the queued GPU work has run; a pinned
  source copied `non_blocking` does not.
- pyarrow's int32 offsets cap a binary column chunk at 2 GB: take slices, or cast to `large_binary`.

## Machine and tooling

- The GPU (RTX 4070 Super, 12 GB) is shared. Without a desktop login the LUKS drive with the training set is not
  mounted, and the machine can suspend while a run trains: launch under `systemd-inhibit --what=sleep:idle`.
- `nvidia-smi -pl` needs `pkexec`, which opens a dialog on the desktop. After a driver update `nvidia-smi` fails with a
  driver/library mismatch until the reboot.
- `pgrep -f <name>` matches the shell wrapper of any agent command containing the name; find and kill runs by PID.
- wandb groups series on the first slash only: keep keys one level deep. A run's console ends with `shutdown can only
  be called once` from wandb; it is not a fault.
