# Where a training step goes, d768×24 upgraded trunk on `usuitrack` `lab` `04bc6b5` (2026-11-27)

`scripts/probe_step.py configs/trunk-base-5k.toml` at `main` `1b10837`, `usuitrack` `lab` `04bc6b5` (`step_rule="fixed"`,
`norm_bounds=(None, √fan_out)`, full-rank Usui on grouped 3×3 conv `[6, 128, 1152]`, subspace-only `Molegrad`):
depth 24, width 768, batch 256 as 4 × 64, 40 warm-up steps, 30 whole steps, 30 synchronised phase steps, and 3 profiled
steps on an idle GPU (198 W limit). Output: `/mnt/mars/ai/tiny-dit/probes/step_d768x24_usui_lab_04bc6b5.txt`.

| Phase (synchronised, 30 steps) | ms per step | share |
|---|---:|---:|
| data (`Stream.draw`, 4 micro-batches) | 9.2 | 1.7 % |
| forward + backward | 474.8 | 85.3 % |
| UsuiTrack step (146 Linears + 108 conv slices) | 72.0 | 12.9 % |
| StochasticAdamW fallback step | 0.7 | 0.1 % |
| **sum** | **556.7** (`460 img/s`) | 100 % |

Note: the unsynchronised `whole` loop timed `649.6 ms` (`394 img/s`) because 40 warm-up steps did not yet draw all
seven aspect buckets, catching cold Inductor compilations; the synchronised phase loop ran fully warm (`556.7 ms`,
matching the `464.5 img/s` steady-state training throughput of `log/2026-11-27-usui-fixed-bounds-and-conv.md`). Peak
memory `5.4 GiB`.

Profiler over 3 warm steps: `1.570 s` self CUDA time (`523.3 ms/step`, ~94 % GPU-busy against the `556.7 ms` warm step)
and `1.717 s` self CPU time (`572.3 ms/step`):
- `Optimizer.step#UsuiTrack.step` (CPU table): `38.4 ms/step` CUDA total (`115.3 ms / 3`) against `100.4 ms/step` CPU
  total under profiler overhead (`72.0 ms/step` synchronised wall time without profiler), indicating `~33.6 ms/step` of
  host/launch gap inside the optimizer step.
- `aten::bmm`: `434 calls/step` (`15.9 ms/step` CUDA), because `usuitrack`'s `KERNEL_RANK = 96` sends `r = 128`
  (`conv_in`, `conv_weight`) and `r = 160` (`MLP`) onto the eager batched `bmm` polar loop rather than `gram.py`.
- `cudaStreamSynchronize`: `12 calls/step` (`26.5 ms/step` CPU), matching the 3 pageable H2D copies × 4 micro-batches
  in `Stream` (PLAN H1).
- Total launches: `18,673 / step` (`36,544` `cudaLaunchKernel` + `19,475` `cuLaunchKernel` over 3 steps).

## Read

- **Forward + backward dominates at 85.3 % (`474.8 ms/step`)** on the current `a6` WIP trunk (grouped 128 conv, held
  stream, 4 × 64 micro-batches).
- **`UsuiTrack.step` is 12.9 % of the step (`72.0 ms` wall / `38.4 ms` GPU)** for 254 matrix slices (`146` Linears +
  `108` full-rank `[128, 1152]` conv groups), up `+14.4 ms` from `57.6 ms` on the pre-refiner, pre-conv-Usui `92b23bc`
  profile (`log/2026-11-16-step-profile-d24.md`, 131 Linears), reflecting `+15` Linears, `+108` conv slices (`+123`
  slices total), the `norm_bounds` measure pass under `step_rule="fixed"`, and `KERNEL_RANK = 96`.
- **Two clear speed levers (parked cleanly in PLAN H1 and `usuitrack` PLAN V2):** (1) pinned non-blocking H2D copies
  in `Stream` (eliminating 12 `cudaStreamSynchronize` calls/step); (2) in `usuitrack`, end-to-end re-verifying
  `KERNEL_RANK` (`96` vs `128`), `FULL_SHARE`, and host launch overhead in `UsuiTrack.step`.
